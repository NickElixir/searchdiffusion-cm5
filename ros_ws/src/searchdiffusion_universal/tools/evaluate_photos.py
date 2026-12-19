"""Fresh single-image inference on all photo/target pairs, excluding same-photo references."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from searchdiffusion_universal.pipeline import Pipeline, LABELS
from searchdiffusion_universal.tracking import iou


def matched(outputs, truth):
    if not outputs or not truth:
        return 0
    overlaps = np.array([[iou(box, g['box']) for g in truth] for _, box, _ in outputs])
    weights = np.where(overlaps >= .5, 1 + min(overlaps.shape) + overlaps, 0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return int(np.count_nonzero(weights[rows, cols]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    pipe = Pipeline(args.weights, args.device, input_mode='photo')
    objects = json.loads((args.dataset / 'results/photo-transfer-pilot/annotations-objects-44.json').read_text())
    frames = json.loads((args.dataset / 'dataset/annotations-44.json').read_text())
    assert len(frames) == len({row['id'] for row in frames}) == 44
    assert set(objects) == set(LABELS)
    records = []
    for key in LABELS:
        pipe.select(key)
        for row in frames:
            n = int(row['id'])
            frame = cv2.imread(str(args.dataset / row['file']))
            if frame is None:
                raise FileNotFoundError(row['file'])
            outputs = pipe.predict(frame, 0., exclude=n)
            truth = objects[key].get(str(n), [])
            tp = matched(outputs, truth)
            records.append(dict(label=key, photo=n, gt=len(truth), tp=tp, fp=len(outputs)-tp,
                                detections=outputs))
        group = records[-len(frames):]
        print(key, pipe.profile.bank, pipe.profile.method,
              {k: sum(row[k] for row in group) for k in ('gt', 'tp', 'fp')}, flush=True)
    print('Totals', len(records), {k: sum(row[k] for row in records) for k in ('gt', 'tp', 'fp')},
          'distinct photos with extras', len({r['photo'] for r in records if r['fp']}))
    if args.output:
        args.output.write_text(json.dumps(records) + '\n')


if __name__ == '__main__':
    main()
