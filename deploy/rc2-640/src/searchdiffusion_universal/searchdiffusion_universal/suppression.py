"""Filter the published measurements without merging tracks or changing history."""
from dataclasses import dataclass
from itertools import combinations
from math import hypot, sqrt

from .tracking import iou


@dataclass(frozen=True)
class Box:
    uid: int
    box: tuple
    score: float
    sim: float
    margin: float
    hits: int = 0
    weak: int = 0

    @property
    def area(self):
        x, y, r, b = self.box
        return (r-x)*(b-y)

    @property
    def diag(self):
        x, y, r, b = self.box
        return hypot(r-x, b-y)

    @property
    def center(self):
        x, y, r, b = self.box
        return ((x+r)*.5, (y+b)*.5)


def ios(a, b):
    """Intersection over the area of the smaller box."""
    x, y, u, v = a.box
    left, top, r, d = b.box
    return max(0, min(r, u)-max(left, x))*max(0, min(d, v)-max(top, y))/min(a.area, b.area)


def distance(a, b):
    x, y = a.center
    u, v = b.center
    return hypot(x-u, y-v)/max(a.diag, b.diag)


def center_inside(a, b):
    x, y = a.center
    left, top, r, d = b.box
    return left <= x <= r and top <= y <= d


def duplicate(a, b):
    small, large = sorted((a, b), key=lambda p: p.area)
    return ((center_inside(small, large) and ios(a, b) >= .50)
            or (iou(a.box, b.box) >= .20 and distance(a, b) <= .30))


def priority(b, local_area):
    history = min(b.hits/4., 1.)/(1.+b.weak)
    return (.35*sqrt(b.score) + .25*sqrt(b.area/local_area)
            + .15*b.sim + .10*b.margin + .15*history, b.score)


def d4(boxes):
    pending = boxes[:]
    accepted = []
    while pending:
        def key(b):
            largest = max([b.area] + [p.area for p in pending if p is not b and duplicate(b, p)])
            return priority(b, largest)
        winner = max(pending, key=key)
        accepted.append(winner)
        pending = [p for p in pending if p is not winner and not duplicate(winner, p)]
    return sorted(accepted, key=lambda q: q.uid)


def suppress(boxes, method):
    if method == 'D1' or len(boxes) < 2:
        return boxes
    winners = d4(boxes)
    if method == 'D4':
        return winners
    if method != 'safe':
        raise ValueError(method)
    # A common outer proposal can contain several distinct battery packs.
    keep = {b.uid for b in winners}
    for b in boxes:
        if b.uid in keep:
            continue
        for parent in winners:
            if b.area >= parent.area or b.score > .65*parent.score:
                continue
            if ios(b, parent) < .80 or distance(b, parent) > .22:
                continue
            children = [c for c in boxes if c.area < parent.area and center_inside(c, parent)
                        and ios(c, parent) >= .6]
            if any(iou(a.box, c.box) < .1 for a, c in combinations(children, 2)):
                continue
            break
        else:
            keep.add(b.uid)
    return [b for b in boxes if b.uid in keep]
