"""One causal state per object. Only publish measurements from the current frame."""
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Candidate:
    box: tuple
    score: float
    similarity: float
    margin: float


@dataclass
class Track:
    uid: int
    box: tuple
    stamp: float
    center: np.ndarray
    velocity: np.ndarray
    hits: int = 0
    weak: int = 0
    missed: int = 0
    measurement: Candidate | None = None


def iou(a, b):
    area = lambda q: (q[2]-q[0]) * (q[3]-q[1])
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return inter / max(1., area(a)+area(b)-inter)


def displaced(prev, gray, box):
    x, y, r, b = map(round, box)
    pts = cv2.goodFeaturesToTrack(prev[y:b, x:r], 40, .01, 4)
    if pts is None or len(pts) < 4:
        return None
    pts += np.float32([x, y])
    nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
    if nxt is None:
        return None
    back, status, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None)
    if back is None:
        return None
    valid = (ok & status).ravel().astype(bool) & (np.linalg.norm(back-pts, axis=2).ravel() < 1.5)
    delta = (nxt-pts)[valid, 0]
    if len(delta) < 4:
        return None
    motion = np.median(delta, axis=0)
    if np.linalg.norm(motion) > 90 or np.median(np.linalg.norm(delta-motion, axis=1)) > 5:
        return None
    return tuple(np.asarray(box) + np.tile(motion, 2))


def center(box):
    return (np.array(box[:2]) + box[2:]) * .5


class Tracker:
    def __init__(self):
        self.serial = 0
        self.reset()

    def reset(self):
        self.tracks = {}
        self.prev = self.stamp = None

    def update(self, frame, stamp, candidates, threshold, margin=.05, similarity=.35):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev is not None and (gray.shape != self.prev.shape or not 0 < stamp-self.stamp <= 1.):
            self.reset()
        strong, weak = [], []
        for c in sorted(candidates, key=lambda a: -a.score):
            if c.similarity < similarity or c.margin <= 0 or c.score < .025:
                continue
            if c.score >= threshold and c.margin > margin:
                if all(iou(c.box, other.box) < .5 for other in strong):
                    strong.append(c)
            else:
                weak.append(c)

        # Only strong measurements can start tracks. Reserve them before weak recovery.
        remaining = set(self.tracks)
        outputs = []
        taken = set()
        for recovery, group in [(False, strong), (True, weak)]:
            if not group:
                continue
            pairs = []
            for uid in sorted(remaining):
                track = self.tracks[uid]
                prior = track.box
                if recovery:
                    if track.hits < 2 or track.weak >= 4 or track.missed:
                        continue
                    prior = displaced(self.prev, gray, prior)
                    if prior is None:
                        continue
                for index, c in enumerate(group):
                    match = iou(prior, c.box)
                    if (match >= .5 if recovery else match > .2):
                        pairs.append((-match, index, uid))
            matches = {}
            for _, index, uid in sorted(pairs):
                if uid in remaining and index not in matches:
                    matches[index] = uid
                    remaining.remove(uid)
            for index, c in enumerate(group):
                uid = matches.get(index)
                if recovery and (uid is None or any(iou(c.box, b) >= .5 for b in taken)):
                    if uid is not None:
                        remaining.add(uid)
                    continue
                point = center(c.box)
                new = uid is None
                if new:
                    self.serial += 1
                    uid = self.serial
                    self.tracks[uid] = Track(uid, c.box, stamp, point, np.zeros(2))
                track = self.tracks[uid]
                publish = recovery or not new or c.score >= .18
                track.hits = track.hits+1 if publish and not track.missed else int(publish)
                track.weak = track.weak+1 if recovery else 0
                dt = max(.001, stamp-track.stamp)
                track.velocity = .5*track.velocity + .5*(point-center(track.box))/dt
                cutoff = .8 + .02*np.linalg.norm(track.velocity)
                alpha = 1/(1+1/(2*math.pi*dt*cutoff))
                smooth = point if track.missed else alpha*point + (1-alpha)*track.center
                half = (np.array(c.box[2:])-c.box[:2])*.5
                smooth = np.clip(smooth, half, np.array(gray.shape[::-1])-half)
                track.box, track.center, track.stamp, track.missed = c.box, smooth, stamp, 0
                track.measurement = c
                taken.add(c.box)
                if publish:
                    box = tuple(map(float, np.r_[smooth-half, smooth+half]))
                    outputs.append((uid, box, c.score))
        for uid in remaining:
            track = self.tracks[uid]
            track.missed += 1
            if track.missed >= 2 or stamp-track.stamp > 1:
                del self.tracks[uid]
        self.prev, self.stamp = gray, stamp
        return sorted(outputs)
