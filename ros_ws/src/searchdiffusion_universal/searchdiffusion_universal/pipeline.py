import json
import numpy as np

from .models import DATA, HASHES, LABELS, Encoder, detector, digest, patch
from .profiles import C1, GALLERY_HASH, PHOTO, VIDEO
from .suppression import Box, suppress
from .tracking import Candidate, Tracker, iou


THRESHOLDS = {key: p.threshold for key, p in PHOTO.items()}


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
        if not (digest(archive) == meta['sha256'] == GALLERY_HASH and meta['checkpoints'] == HASHES):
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

        if len(set(C1)) != len(C1) or not all(0 <= i < len(self.labels) for i in C1):
            raise ValueError('Invalid C1 reference indices')
        self.banks = {'full': np.ones(len(self.labels), bool),
                      'C1': np.isin(np.arange(len(self.labels)), C1)}
        for profiles in (PHOTO, VIDEO):
            for key, profile in profiles.items():
                labels = self.labels[self.banks[profile.bank]]
                if key not in labels or not np.any(labels != key):
                    raise ValueError(f'No contrast for {key} in {profile.bank}')

    def compare(self, key, features, exclude=None, *, bank='full'):
        scores = features @ self.visual.T
        active = self.banks[bank]
        if exclude is not None:
            active = active & (self.photo != exclude)
        pos = scores[:, active & (self.labels == key)].max(axis=1)
        neg = scores[:, active & (self.labels != key)].max(axis=1)
        return pos, pos-neg


class Pipeline:
    def __init__(self, weights, device, *, input_mode='video', drone_guard=True,
                 margin=.05, similarity=.35, confidence=None):
        if input_mode not in ('video', 'photo'):
            raise ValueError('input_mode must be video or photo')
        self.input_mode = input_mode
        self.profile = None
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
        self.profile = None
        self.tracker.reset()
        if key:
            prompt = LABELS[key][0]
            self.ov.set_classes([prompt])
            # LibreYOLO 1.8.0 caches normalized MobileCLIP features by vocabulary.
            self.ov._text_feats_cache = ((prompt,), torch.from_numpy(self.gallery.text[key][None]))
            profiles = VIDEO if self.input_mode == 'video' and self.drone_guard else PHOTO
            self.profile = profiles[key]
            self.target = key
        return key

    def threshold(self):
        if self.confidence is not None:
            return self.confidence
        return self.profile.threshold

    def floor(self):
        recovery = any(t.hits >= 2 and t.weak < 4 and not t.missed
                       for t in self.tracker.tracks.values())
        if self.confidence is None and recovery and self.input_mode == 'video':
            return self.profile.recovery_floor
        return self.threshold()

    def candidates(self, frame, exclude=None):
        if not self.target:
            return []
        h, w = frame.shape[:2]
        floor = self.floor()
        result = self.ov.predict([frame], conf=floor, device=self.device, color_format='bgr', batch=1)[0]
        boxes = []
        for box, score in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), strict=True):
            a, b, c, d = map(float, np.clip(box, 0, [w, h, w, h]))
            if not (c-a >= 2 and d-b >= 2 and .025 <= score <= 1):
                continue
            if self.profile.drone_guard:
                frac = (c-a)*(d-b)/(w*h)
                if frac > .08 or (min(a, b, w-c, h-d) < 2 and frac > .06):
                    continue
            boxes.append(((a, b, c, d), score))
        candidates = []
        for i in range(0, len(boxes), 16):
            group = boxes[i:i+16]
            features = self.encoder([patch(frame, b) for b, _ in group])
            sim, diff = self.gallery.compare(self.target, features, exclude, bank=self.profile.bank)
            candidates.extend(Candidate(b, s, float(p), float(m))
                              for (b, s), p, m in zip(group, sim, diff, strict=True))
        return candidates

    def _photo(self, candidates):
        boxes = []
        for uid, c in sorted(enumerate(candidates, 1), key=lambda pair: -pair[1].score):
            if c.score < self.threshold() or c.similarity < self.similarity or c.margin <= self.margin:
                continue
            if all(iou(c.box, b.box) < .5 for b in boxes):
                boxes.append(Box(uid, c.box, c.score, c.similarity, c.margin))
        return boxes

    def update(self, frame, stamp, candidates):
        if not self.target:
            return []
        if self.input_mode == 'photo':
            boxes = self._photo(candidates)
        else:
            tracks = self.tracker.update(frame, stamp, candidates, self.threshold(),
                                         self.margin, self.similarity)
            boxes = []
            for uid, box, score in tracks:
                track = self.tracker.tracks[uid]
                c = track.measurement
                boxes.append(Box(uid, box, score, c.similarity, c.margin, track.hits, track.weak))
        return [(b.uid, b.box, b.score) for b in suppress(boxes, self.profile.method)]

    def predict(self, frame, stamp, *, exclude=None):
        return self.update(frame, stamp, self.candidates(frame, exclude))
