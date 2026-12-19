"""Replay the three private Humble recordings through the default video pipeline."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
import torch

from searchdiffusion_universal.pipeline import Pipeline, Candidate
from searchdiffusion_universal.tracking import iou

SCENES = {'inside': ('with_laptop_instide_box', 389), 'on_top': ('with_laptop_on_drone', 354),
          'empty': ('no_laptop', 628)}


def read(path):
    with AnyReader([path]) as reader:
        rgb = [c for c in reader.connections if c.topic == '/nti3/d455/color/image_raw']
        if len(rgb) != 1:
            raise ValueError(f'Expected one RGB stream in {path}')
        for conn, _, raw in reader.messages(connections=rgb):
            msg = reader.deserialize(raw, conn.msgtype)
            bgr = msg.data.reshape(msg.height, msg.step)[:, :3*msg.width].reshape(msg.height, msg.width, 3)
            if msg.encoding == 'rgb8':
                bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR)
            elif msg.encoding != 'bgr8':
                raise ValueError(msg.encoding)
            yield msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9, bgr.copy()


def replay(pipe, root, scene, frames):
    """Reuse recorded proposals and normalized features, checking RGB identity first."""
    cache = root / 'results/c1-c4-1371' / f'{scene}.npz'
    with np.load(cache, allow_pickle=False) as data:
        rows, ts, hashes, features = (data[k] for k in ('rows', 'stamps', 'hashes', 'vectors'))
    sims, margins = pipe.gallery.compare(pipe.target, features, bank=pipe.profile.bank)
    index = 0
    for i, (stamp, frame) in enumerate(frames):
        if stamp != ts[i] or hashlib.sha256(frame).hexdigest() != hashes[i]:
            raise ValueError(f'Frame mismatch at {scene} {i}')
        start = index
        while index < len(rows) and rows[index, 0] == i:
            index += 1
        floor = pipe.floor()
        candidates = [Candidate(tuple(rows[j, 1:5]), float(rows[j, 5]), float(sims[j]), float(margins[j]))
                      for j in range(start, index) if rows[j, 5] >= floor]
        yield stamp, pipe.update(frame, stamp, candidates)
    assert index == len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay', action='store_true', help='Use cached detector and encoder outputs')
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    pipe = Pipeline(args.weights, args.device)
    with (args.dataset / 'results/rosbag-full-frame/priority/review.csv').open() as stream:
        gt = {(r['scene'], int(r['frame'])): tuple(float(r[k]) for k in ('x1', 'y1', 'x2', 'y2'))
              for r in csv.DictReader(stream)}
    assert len(gt) == 308
    total = Counter()
    records = []
    for scene, (bag, count) in SCENES.items():
        pipe.select('laptop')
        stats = Counter()
        frames = read(args.dataset / 'dataset/rosbags' / bag)
        predictions = (replay(pipe, args.dataset, scene, frames) if args.replay else
                       ((stamp, pipe.predict(frame, stamp)) for stamp, frame in frames))
        for i, (stamp, outputs) in enumerate(predictions):
            truth = gt.get((scene, i))
            overlaps = [iou(box, truth) for _, box, _ in outputs] if truth else []
            hit = int(max(overlaps, default=0.) >= .5)
            stats.update(frames=1, visible=int(bool(truth)), hits=hit,
                         fp_frames=int(len(outputs) > hit), fp_boxes=len(outputs)-hit,
                         absent_fp=int(not truth and bool(outputs)), disjoint=int(0 in overlaps))
            records.append(dict(scene=scene, frame=i, stamp=stamp, detections=outputs, hit=hit))
            if (i+1) % 100 == 0:
                print(scene, i+1, flush=True)
        assert stats['frames'] == count
        print(scene, dict(stats), flush=True)
        total.update(stats)
        pipe.select('stop')
    print('Total', dict(total))
    if args.output:
        args.output.write_text(json.dumps(records) + '\n')


if __name__ == '__main__':
    main()
