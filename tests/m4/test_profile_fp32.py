import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.m4 import profile_fp32 as profile


class FakeSession:
    def __init__(self, *_args, **_kwargs): pass
    def run(self, _names, feed):
        n = feed['text_embeddings'].shape[1]
        return np.zeros((1,36+n,8400), dtype=np.float32), np.zeros((1,32,160,160), dtype=np.float32)


class ProfileTests(unittest.TestCase):
    def test_output_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root/'images'; images.mkdir()
            self.assertTrue(cv2.imwrite(str(images/'test.jpg'), np.zeros((30,40,3),np.uint8)))
            vocab = root/'vocab.npz'; np.savez(vocab, names=np.array(['chair']), embeddings=np.zeros((1,1,512),np.float32))
            model = root/'model'; model.write_bytes(b'unchanged')
            output = root/'output'
            argv = ['profile', '--model', str(model), '--vocab', str(vocab), '--images', str(images), '--output', str(output), '--n', '1']
            with mock.patch.object(profile.ort, 'InferenceSession', FakeSession), mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()):
                profile.main()
                with self.assertRaises(FileExistsError): profile.main()
            data = json.loads((output/'report.json').read_text())
            self.assertEqual(data['config']['vocabulary_size'], 1)
            self.assertEqual(data['images'][0]['mask_shape'], [0,640,640])
            self.assertEqual(model.read_bytes(), b'unchanged')
            with np.load(output/'masks.npz',allow_pickle=False) as packed:
                self.assertEqual(packed['masks_0000'].size, 0)
            self.assertEqual(set(data['stage_summary']), {'preprocess_ms','inference_ms','detection_postprocess_ms','masks_ms','total_ms'})


if __name__ == '__main__': unittest.main()
