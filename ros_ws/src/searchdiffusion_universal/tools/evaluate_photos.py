"""Rescore cached OV proposals on 44 photos. Exclude every crop from the test photo."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import cv2
import torch

from searchdiffusion_universal.models import Encoder, LABELS, patch
from searchdiffusion_universal.pipeline import Gallery
from searchdiffusion_universal.tracking import iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = args.dataset
    pilot = root / 'results/photo-transfer-pilot'
    ensemble = root / 'results/photo-ensemble44'
    objects = json.loads((pilot / 'annotations-objects-44.json').read_text())
    frames = json.loads((root / 'dataset/annotations-44.json').read_text())
    prompts = json.loads((ensemble / 'prompts.json').read_text())
    gallery = Gallery()
    encoder = Encoder(args.weights, args.device)
    for key, (prompt, *_) in LABELS.items():
        path = pilot / f'{key}-44.json'
        if prompt != prompts['short'][key]:
            assert prompt == prompts['specific'][key]
            path = ensemble / f'ov-specific-{key}.json'
        proposals = json.loads(path.read_text())
        todo = []
        scored = defaultdict(list)
        for row in frames:
            n = str(row['id'])
            frame = cv2.imread(str(root / row['file']))
            for *box, score in proposals[n]:
                if score >= .10:
                    todo.append((n, box, score, patch(frame, box)))
        for start in range(0, len(todo), 16):
            group = todo[start:start+16]
            features = encoder([r[-1] for r in group])
            for (n, box, score, _), vec in zip(group, features, strict=True):
                sim, diff = gallery.compare(key, vec[None], int(n))
                if sim[0] >= .35 and diff[0] > .05:
                    scored[n].append((score, box))
        stats = []
        for threshold in (.10, .15, .18, .20, .22, .25, .30):
            hits = errors = 0
            for n, rows in scored.items():
                unmatched = [r['box'] for r in objects[key].get(n, [])]
                seen = []
                for score, box in sorted(rows, reverse=True):
                    if score < threshold or any(iou(box, b) >= .5 for b in seen):
                        continue
                    seen.append(box)
                    best = max(unmatched, key=lambda b: iou(box, b), default=None)
                    if best and iou(box, best) >= .5:
                        unmatched.remove(best)
                        hits += 1
                    else:
                        errors += 1
            stats.append(f'{threshold:.2f}={hits}/{errors}')
        print(key, 'matched/extra', *stats, flush=True)


if __name__ == '__main__':
    main()
