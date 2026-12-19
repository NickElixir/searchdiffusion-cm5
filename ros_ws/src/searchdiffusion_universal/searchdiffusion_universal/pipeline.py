import json
import numpy as np

from .models import DATA, HASHES, LABELS, Encoder, detector, digest, patch
from .tracking import Candidate, Tracker


# Photo pilot defaults. The old 5 Hz laptop profile is opt-in.
THRESHOLDS = dict(laptop=.25, mug=.18, pot=.10, spoon=.15, bottle=.30,
                  remote=.15, battery=.18, backpack=.15, charger=.18, cup=.18)


def normalize(value):
    return ' '.join(value.casefold().split())


ALIASES = {normalize(word): key for key, names in LABELS.items() for word in [key, *names]}


def resolve(value):
    name = normalize(value)
    if name in ('', 'stop', 'off', 'стоп'):
        return None
    if name not in ALIASES:
        raise ValueError('Unknown target. Available: ' + ', '.join(LABELS))
    return ALIASES[name]


class Gallery:
    def __init__(self, path=DATA):
        meta = json.loads((path / 'manifest.json').read_text())
        archive = path / 'gallery.npz'
        if digest(archive) != meta['sha256'] or meta['checkpoints'] != HASHES:
            raise ValueError('Gallery checksum or model version mismatch')
        with np.load(archive, allow_pickle=False) as data:
            self.labels = data['labels']
            self.visual = data['visual']
            self.photo = data['photo']
            self.text = dict(zip(data['keys'], data['text'], strict=True))
            prompts = dict(zip(data['keys'], data['prompts'], strict=True))
        if (prompts != {k: v[0] for k, v in LABELS.items()}
                or set(self.labels) != set(LABELS) | {'lid', 'tote'}
                or self.visual.shape != (len(self.labels), 384)
                or not np.allclose(np.linalg.norm(self.visual, axis=1), 1, atol=1e-4)):
            raise ValueError('Incompatible gallery')

    def compare(self, key, features, exclude=None):
        scores = features @ self.visual.T
        active = self.photo != exclude if exclude is not None else np.ones(len(self.labels), bool)
        pos = scores[:, active & (self.labels == key)].max(axis=1)
        neg = scores[:, active & (self.labels != key)].max(axis=1)
        return pos, pos-neg


class Pipeline:
    def __init__(self, weights, device, *, drone_guard=False, margin=.05, similarity=.35,
                 confidence=None):
        if not (0 <= margin < 2 and -1 <= similarity <= 1
                and (confidence is None or .025 <= confidence <= 1)):
            raise ValueError('Invalid detector thresholds')
        self.gallery = Gallery()
        self.device = device
        self.ov = detector(weights, device)
        self.encoder = Encoder(weights, device)
        self.tracker = Tracker()
        self.target = None
        self.drone_guard = drone_guard
        self.margin, self.similarity, self.confidence = margin, similarity, confidence

    def select(self, text):
        import torch
        try:
            key = resolve(text)
        except ValueError:
            self.select('')
            raise
        if key == self.target:
            return key
        self.target = None
        self.tracker.reset()
        if key:
            prompt = LABELS[key][0]
            self.ov.set_classes([prompt])
            # LibreYOLO 1.8.0 caches normalized MobileCLIP features by vocabulary.
            self.ov._text_feats_cache = ((prompt,), torch.from_numpy(self.gallery.text[key][None]))
            self.target = key
        return key

    def threshold(self):
        if self.confidence is not None:
            return self.confidence
        if self.target == 'laptop' and self.drone_guard:
            return .05
        return THRESHOLDS[self.target]

    def candidates(self, frame, exclude=None):
        if not self.target:
            return []
        h, w = frame.shape[:2]
        recovery = any(t.hits >= 2 and t.weak < 4 and not t.missed
                       for t in self.tracker.tracks.values())
        floor = self.confidence or (.025 if recovery else self.threshold())
        result = self.ov.predict([frame], conf=floor, device=self.device, color_format='bgr', batch=1)[0]
        boxes = []
        for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), strict=True):
            a, b, c, d = map(float, np.clip(box, 0, [w, h, w, h]))
            if not (c-a >= 2 and d-b >= 2 and .025 <= score <= 1):
                continue
            if self.target == 'laptop' and self.drone_guard:
                frac = (c-a)*(d-b)/(w*h)
                if frac > .08 or (min(a, b, w-c, h-d) < 2 and frac > .06):
                    continue
            boxes.append(((a, b, c, d), score))
        candidates = []
        for i in range(0, len(boxes), 16):
            group = boxes[i:i+16]
            features = self.encoder([patch(frame, b) for b, _ in group])
            sim, diff = self.gallery.compare(self.target, features, exclude)
            candidates.extend(Candidate(b, s, float(p), float(m))
                              for (b, s), p, m in zip(group, sim, diff, strict=True))
        return candidates

    def update(self, frame, stamp, candidates):
        if not self.target:
            return []
        return self.tracker.update(frame, stamp, candidates, self.threshold(), self.margin, self.similarity)

    def predict(self, frame, stamp):
        return self.update(frame, stamp, self.candidates(frame))
