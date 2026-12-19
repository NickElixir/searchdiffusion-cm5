"""One held-out photo per class. These repeated frames only exercise wiring."""
import argparse
import json
from pathlib import Path
import cv2
import torch

from searchdiffusion_universal.pipeline import Pipeline, LABELS
from searchdiffusion_universal.tracking import iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    pipe = Pipeline(args.weights, args.device, drone_guard=False)
    annotations = json.loads((args.dataset / 'results/photo-transfer-pilot/annotations-objects-44.json').read_text())
    frames = {str(r['id']): r['file'] for r in json.loads((args.dataset / 'dataset/annotations-44.json').read_text())}
    for key, names in LABELS.items():
        pipe.select(names[-1])
        assert pipe.target == key and not pipe.tracker.tracks
        feats = pipe.ov._text_feats_cache[1].clone()
        pipe.ov._text_feats_cache = None
        assert torch.allclose(feats, pipe.ov._class_text_feats().cpu(), atol=1e-4)
        pipe.ov._text_feats_cache = ((names[0],), feats)
        number = max(annotations[key], key=lambda n: len(annotations[key][n]))
        frame = cv2.imread(str(args.dataset / frames[number]))
        candidates = pipe.candidates(frame, exclude=int(number))
        pipe.update(frame, 1., candidates)
        detections = pipe.update(frame, 1.2, candidates)
        unmatched = [obj['box'] for obj in annotations[key][number]]
        hits = 0
        for uid, box, score in detections:
            if unmatched:
                best = max(unmatched, key=lambda ref: iou(box, ref))
                if iou(box, best) >= .5:
                    unmatched.remove(best)
                    hits += 1
        print(key, number, 'hits', hits, 'gt', len(annotations[key][number]),
              'published', len(detections), 'scores', [round(r[2], 3) for r in detections], flush=True)
        assert len({r[0] for r in detections}) == len(detections)
    pipe.select('stop')
    assert not pipe.predict(frame, 2.) and not pipe.tracker.tracks


if __name__ == '__main__':
    main()
