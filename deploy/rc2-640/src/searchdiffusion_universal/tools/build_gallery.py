"""Run from the package root with PYTHONPATH=. Private photos stay local."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from searchdiffusion_universal.models import DATA, LABELS, HASHES, digest, patch, detector, Encoder


def refs(root):
    objects = json.loads((root / 'results/photo-transfer-pilot/annotations-objects-44.json').read_text())
    frames = {row['id']: row for row in json.loads((root / 'dataset/annotations-44.json').read_text())}
    assert set(objects) == set(LABELS)
    for label, annotations in objects.items():
        for number, boxes in annotations.items():
            frame = cv2.imread(str(root / frames[int(number)]['file']))
            for item in boxes:
                yield label, int(number), patch(frame, item['box'])
    for n in (1, 2, 3):
        yield 'tote', n, patch(cv2.imread(str(root / frames[n]['file'])), frames[n]['tote'])
    folder = root / 'results/rosbag-full-frame'
    for label, path, box in json.loads((folder / 'dino-small/references.json').read_text()):
        if label == 'lid':
            yield label, -1, patch(cv2.imread(str(folder / 'visual-prompts' / Path(path).name)), box)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--out', type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    labels, ids, crops = zip(*refs(args.dataset))
    assert set(labels) == set(LABELS) | {'lid', 'tote'}
    encoder = Encoder(args.weights, args.device)
    visual = np.vstack([encoder(crops[i:i+16]) for i in range(0, len(crops), 16)])
    ov = detector(args.weights, 'cpu')
    text = []
    for prompt, *_ in LABELS.values():
        ov.set_classes([prompt])
        text.append(ov._class_text_feats().cpu().numpy())
    text = np.vstack(text)
    target = args.out / 'gallery.npz'
    np.savez_compressed(target, labels=labels, photo=ids, visual=visual, text=text,
                        keys=list(LABELS), prompts=[v[0] for v in LABELS.values()])
    meta = dict(counts=dict(Counter(labels)), visual=list(visual.shape), text=list(text.shape),
                sha256=digest(target), checkpoints=HASHES)
    (args.out / 'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(meta)


if __name__ == '__main__':
    main()
