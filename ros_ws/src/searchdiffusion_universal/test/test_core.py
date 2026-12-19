import unittest
from unittest.mock import patch, Mock

import numpy as np

from searchdiffusion_universal.pipeline import Gallery, LABELS, THRESHOLDS, Pipeline, resolve
from searchdiffusion_universal.tracking import Candidate, Tracker


def candidate(x=10, score=.4, sim=.7, margin=.2):
    return Candidate((x, 20, x+30, 60), score, sim, margin)


class Core(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker()
        self.frame = np.zeros((90, 160, 3), np.uint8)

    def update(self, time, *boxes):
        return self.tracker.update(self.frame, time, boxes, .10)

    def test_gallery(self):
        gallery = Gallery()
        self.assertEqual(gallery.visual.shape, (124, 384))
        self.assertEqual(set(THRESHOLDS), set(LABELS))
        for key, names in LABELS.items():
            self.assertEqual(gallery.text[key].shape, (512,))
            self.assertAlmostEqual(float(np.linalg.norm(gallery.text[key])), 1, places=4)
            for alias in [key, *names]:
                self.assertEqual(resolve('  ' + alias.upper() + '  '), key)
            score, margin = gallery.compare(key, gallery.visual[gallery.labels == key])
            np.testing.assert_allclose(score, 1, atol=1e-5)
            self.assertTrue(np.all(margin > 0))

    def test_two_instances_and_duplicates(self):
        a = self.update(1, candidate(), candidate(11, .38), candidate(89, .30))
        b = self.update(1.2, candidate(91, .40), candidate(12, .29))
        self.assertEqual([x[0] for x in a], [1, 2])
        self.assertEqual([x[0] for x in b], [1, 2])
        self.assertTrue(10 < b[0][1][0] < 12)
        self.assertTrue(89 < b[1][1][0] < 91)
        self.assertFalse(self.update(1.4))

    def test_independent_confirmation_and_timeout(self):
        self.assertFalse(self.update(1, candidate(score=.12)))
        self.assertEqual(len(self.update(1.2, candidate(score=.12), candidate(80, .13))), 1)
        self.assertFalse(self.update(3, candidate(score=.12)))
        self.assertFalse(self.update(2, candidate(score=.12)))

    def test_similarity(self):
        self.assertFalse(self.update(1, candidate(sim=.2), candidate(90, margin=-.1)))

    def test_recovery_limit(self):
        self.update(1, candidate())
        self.update(1.2, candidate())
        with patch('searchdiffusion_universal.tracking.displaced', side_effect=lambda a, b, box: box):
            for i in range(4):
                outputs = self.update(1.4 + i*.2, candidate(score=.035), candidate(85, .045))
                self.assertEqual([r[0] for r in outputs], [1])
            self.assertFalse(self.update(2.2, candidate(score=.035)))

    def test_switch_and_stop(self):
        with patch('searchdiffusion_universal.pipeline.detector'), patch('searchdiffusion_universal.pipeline.Encoder'):
            pipe = Pipeline('', 'cpu')
        self.assertIsNone(pipe.target)
        self.assertEqual(pipe.select('пульт'), 'remote')
        first = pipe.update(self.frame, 1, [candidate()])
        pipe.select('remote')
        self.assertEqual(first, pipe.update(self.frame, 1.2, [candidate()]))
        pipe.select('mug')
        self.assertFalse(pipe.tracker.tracks)
        self.assertNotEqual(first, pipe.update(self.frame, 1.4, [candidate()]))
        with self.assertRaises(ValueError):
            pipe.select('typo')
        self.assertFalse(pipe.predict(self.frame, 1.6))
        for stop in ['stop', 'off', '', 'стоп']:
            pipe.select('laptop')
            pipe.select(stop)
            self.assertIsNone(pipe.target)

    def test_laptop_guard_is_optional(self):
        with patch('searchdiffusion_universal.pipeline.detector'), patch('searchdiffusion_universal.pipeline.Encoder'):
            pipe = Pipeline('', 'cpu', drone_guard=True)
        pipe.select('laptop')
        self.assertEqual(pipe.threshold(), .05)
        result = Mock()
        result.boxes.xyxy.tolist.return_value = [[0, 0, 150, 88]]
        result.boxes.conf.tolist.return_value = [.8]
        pipe.ov.predict.return_value = [result]
        self.assertFalse(pipe.candidates(self.frame))
        pipe.select('backpack')
        pipe.encoder.return_value = pipe.gallery.visual[pipe.gallery.labels == 'backpack'][:1]
        self.assertEqual(len(pipe.candidates(self.frame)), 1)


if __name__ == '__main__':
    unittest.main()
