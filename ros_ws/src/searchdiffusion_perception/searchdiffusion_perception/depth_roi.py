"""Find open blue totes using aligned D455 depth in millimetres."""
import cv2
import numpy as np


def patches(depth, points):
    samples = []
    h, w = depth.shape
    for x, y in np.rint(points).astype(int):
        patch = depth[max(y-2, 0):min(y+3, h), max(x-2, 0):min(x+3, w)]
        valid = patch[patch > 0]
        if valid.size >= 10:
            samples.append((x, y, np.median(valid)))
    return np.asarray(samples).reshape(-1, 3)


def tote_candidates(frame, depth, min_recess=80):
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV),
                       (93, 65, 38), (127, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < mask.size * .025:
            break
        hull = cv2.convexHull(contour)
        polygon = cv2.approxPolyDP(hull, .035 * cv2.arcLength(hull, True), True)
        if len(polygon) != 4:
            continue
        quad = polygon[:, 0].astype(float)
        center = quad.mean(axis=0)
        edges = np.roll(quad, -1, axis=0) - quad
        rim = (quad[:, None] + edges[:, None] * np.linspace(.15, .85, 8)[None, :, None]).reshape(-1, 2)
        rim = patches(depth, center + .94 * (rim - center))
        interior = patches(depth, [quad[0] + a*(quad[1]-quad[0]) + b*(quad[3]-quad[0])
                                  + a*b*(quad[2]-quad[1]-quad[3]+quad[0])
                                  for a in (.28,.5,.72) for b in (.28,.5,.72)])
        if len(rim) < 12 or len(interior) < 5:
            continue
        # A plane projects to an affine function of inverse depth.
        xy = np.c_[rim[:, :2], np.ones(len(rim))]
        target = 1 / rim[:, 2]
        rng = np.random.default_rng(42)
        best = np.zeros(len(rim), dtype=bool)
        for indices in rng.integers(len(rim), size=(48, 3)):
            matrix = xy[indices]
            if abs(np.linalg.det(matrix)) < 100:
                continue
            inverse = xy @ np.linalg.solve(matrix, target[indices])
            good = (inverse > 0) & (abs(1 - inverse * rim[:, 2]) < .033)
            if good.sum() > best.sum():
                best = good
        if best.sum() < max(10, len(rim)*.55):
            continue
        plane = np.linalg.lstsq(xy[best], target[best], rcond=None)[0]
        inverse = np.c_[interior[:, :2], np.ones(len(interior))] @ plane
        if np.any(inverse <= 0):
            continue
        recess = interior[:, 2] - 1 / inverse
        crop = center + .94 * (quad-center)
        yield crop.astype(np.int32), float(np.median(recess)), bool(
            np.count_nonzero(recess >= min_recess) >= 4 and np.median(recess) >= min_recess)
