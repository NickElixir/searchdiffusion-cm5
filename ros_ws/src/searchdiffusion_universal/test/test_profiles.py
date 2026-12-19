import unittest
from unittest.mock import patch

import numpy as np

from searchdiffusion_universal.pipeline import Gallery, Pipeline
from searchdiffusion_universal.profiles import PHOTO, VIDEO, Profile
from searchdiffusion_universal.tracking import Candidate


def make_pipe(**kwargs):
    with patch('searchdiffusion_universal.pipeline.detector'), patch('searchdiffusion_universal.pipeline.Encoder'):
        return Pipeline('', 'cpu', **kwargs)


class Profiles(unittest.TestCase):
    frame = np.zeros((360, 640, 3), np.uint8)
    outer = Candidate((20, 20, 120, 120), .8, .7, .2)
    inner = Candidate((40, 40, 100, 100), .35, .7, .2)

    def test_profiles(self):
        pipe = make_pipe()
        for key in PHOTO:
            pipe.select(key)
            self.assertEqual(pipe.profile, VIDEO[key])
            self.assertEqual(pipe.profile.bank, 'C1' if key in ('remote', 'laptop') else 'full')
            method = 'D4' if key in ('laptop', 'bottle', 'charger') else 'D1'
            self.assertEqual(pipe.profile.method, 'safe' if key == 'battery' else method)
            self.assertEqual(pipe.profile.drone_guard, key == 'laptop')
        pipe.select('стоп')
        self.assertIsNone(pipe.profile)

    def test_reference_exclusion_is_local(self):
        g = Gallery()
        self.assertEqual(g.banks['C1'].sum(), 30)
        idx = np.flatnonzero(g.banks['C1'] & (g.labels == 'remote'))
        self.assertEqual(len(idx), 2)
        v = g.visual[idx[:1]]
        held, _ = g.compare('remote', v, g.photo[idx[0]], bank='C1')
        entire, _ = g.compare('remote', v, bank='C1')
        self.assertLess(float(held[0]), .99999)
        self.assertAlmostEqual(float(entire[0]), 1., places=5)

    def test_output_filter_does_not_destroy_tracks(self):
        pipe = make_pipe()
        pipe.select('ноутбук')
        self.assertEqual(pipe.threshold(), .05)
        results = pipe.update(self.frame, 1, [self.outer, self.inner])
        self.assertEqual([r[0] for r in results], [1])
        self.assertEqual(len(pipe.tracker.tracks), 2)
        self.assertEqual(pipe.update(self.frame, 1.2, [self.inner])[0][0], 2)
        pipe.select('пульт')
        self.assertEqual(len(pipe.update(self.frame, 1.4, [self.outer, self.inner])), 2)

    def test_battery_protection(self):
        pipe = make_pipe()
        pipe.select('battery')
        left = Candidate((30, 30, 69, 95), .35, .7, .2)
        right = Candidate((71, 30, 110, 95), .32, .7, .2)
        self.assertEqual(len(pipe.update(self.frame, 1, [self.outer, self.inner])), 1)
        pipe.tracker.reset()
        out = pipe.update(self.frame, 2, [self.outer, left, right])
        self.assertTrue({left.box, right.box}.issubset({r[1] for r in out}))

    def test_photo_history_and_threshold(self):
        pipe = make_pipe(input_mode='photo')
        pipe.select('laptop')
        self.assertEqual(pipe.threshold(), .25)
        self.assertFalse(pipe.profile.drone_guard)
        self.assertEqual(len(pipe.update(self.frame, 1, [self.outer, self.inner])), 2)
        pipe.select('pot')
        low = Candidate(self.inner.box, .11, .7, .2)
        self.assertTrue(pipe.update(self.frame, 2, [low]))
        self.assertFalse(pipe.tracker.tracks)
        self.assertFalse(pipe.update(self.frame, 3, []))

    def test_overrides(self):
        pipe = make_pipe(confidence=.27, drone_guard=False)
        pipe.select('laptop')
        self.assertEqual(pipe.profile, PHOTO['laptop'])
        for stamp in (1, 1.2):
            pipe.update(self.frame, stamp, [self.outer])
        self.assertEqual(pipe.floor(), .27)
        with self.assertRaises(ValueError):
            make_pipe(input_mode='oops')
        with self.assertRaises(ValueError):
            Profile('C1', 'missing', .05)
