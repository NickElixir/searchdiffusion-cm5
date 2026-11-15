import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.m3.runtime_detector import VariableNYOLOEDetector, VocabularyError, read_vocabulary

FAKE = '''
import argparse, json, numpy as np
p=argparse.ArgumentParser(); p.add_argument('--output'); p.add_argument('--classes', nargs='+'); a=p.parse_args()
if 'fail' in a.classes: raise SystemExit(3)
if 'corrupt' in a.classes:
 open(a.output,'wb').write(b'bad'); raise SystemExit(0)
emb=np.zeros((1,len(a.classes),512),dtype=np.float32)
for i,n in enumerate(a.classes): emb[0,i,:]=sum(n.encode())
np.savez(a.output,names=np.asarray(a.classes),embeddings=emb)
print(json.dumps({'cache_hits':len(a.classes),'cache_misses':0}))
'''


class Session:
    def __init__(self):
        self.enter = self.release = None
    def run(self, outputs, feed):
        n = feed['text_embeddings'].shape[1]
        if self.enter:
            self.enter.set()
            if not self.release.wait(10): raise RuntimeError('test timed out')
        result = np.zeros((1, 36+n, 8400), np.float32)
        result[0, :4, 0] = [320, 320, 100, 100]
        result[0, 4+n-1, 0] = 0.9
        return result, np.ones((1, 32, 160, 160), np.float32)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.worker = Path(self.tmp.name)/'worker.py'
        self.worker.write_text(FAKE)
        self.session = Session()
        self.count = 0
        def factory(_):
            self.count += 1
            return self.session
        self.det = VariableNYOLOEDetector('fake.onnx', worker=self.worker, session_factory=factory)
        self.frame = np.zeros((80, 100, 3), np.uint8)

    def test_runtime_updates_and_mapping(self):
        seven = ['chair', 'door', 'fire extinguisher', 'desk', 'dining table', 'laptop', 'backpack']
        for names in (seven, ['desk', 'chair'], ['door'], ['desk', 'chair'], ['chair', 'desk', 'chair']):
            stats = self.det.set_vocabulary(names)
            self.assertEqual(stats['cache_misses'], 0)
            result = self.det.predict(self.frame)
            self.assertEqual(result.names, tuple(names))
            self.assertEqual(result.detections[0]['class_id'], len(names)-1)
            self.assertEqual(result.detections[0]['class_name'], names[-1])
            self.assertEqual(result.masks.shape, (1, 640, 640))
        self.assertEqual(self.count, 1)
        self.assertIsNone(self.det.predict(self.frame, segmentation=False).masks)

    def test_failure_rollback_and_timeout(self):
        self.det.set_vocabulary(['chair'])
        for names in (['fail'], ['corrupt'], []):
            with self.assertRaises(VocabularyError): self.det.set_vocabulary(names)
            self.assertEqual(self.det.predict(self.frame).names, ('chair',))
        with mock.patch('scripts.m3.runtime_detector.subprocess.run', side_effect=__import__('subprocess').TimeoutExpired('worker', 1)):
            with self.assertRaises(VocabularyError): self.det.set_vocabulary(['door'])
        self.assertEqual(self.det.predict(self.frame).names, ('chair',))

    def test_invalid_npz(self):
        path = Path(self.tmp.name)/'bad.npz'
        for names, emb in [(['wrong'], np.zeros((1,1,512), np.float32)),
                           (['chair'], np.zeros((1,1,511), np.float32)),
                           (['chair'], np.zeros((1,1,512), np.float64)),
                           (['chair'], np.full((1,1,512), np.nan, np.float32))]:
            np.savez(path, names=names, embeddings=emb)
            with self.assertRaises(VocabularyError): read_vocabulary(path, ['chair'])

    def test_snapshot_concurrency(self):
        self.det.set_vocabulary(['chair', 'desk'])
        self.session.enter, self.session.release = threading.Event(), threading.Event()
        results = []
        t = threading.Thread(target=lambda: results.append(self.det.predict(self.frame)))
        t.start()
        self.assertTrue(self.session.enter.wait(10))
        try:
            self.det.set_vocabulary(['door'])
        finally:
            self.session.release.set()
            t.join(10)
        self.assertEqual(results[0].names, ('chair', 'desk'))
        self.assertEqual(results[0].detections[0]['class_name'], 'desk')
        self.session.enter = None
        self.assertEqual(self.det.predict(self.frame).names, ('door',))

    def test_runtime_without_forbidden_imports(self):
        blocker = Path(self.tmp.name) / 'sitecustomize.py'
        blocker.write_text('''import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in ('torch', 'ultralytics', 'clip'):
   raise ImportError('forbidden import: ' + fullname)
sys.meta_path.insert(0, Block())
''')
        code = '''
import sys, numpy as np
from scripts.m3.runtime_detector import VariableNYOLOEDetector
class Session:
 def run(self, names, feed):
  n=feed['text_embeddings'].shape[1]
  return np.zeros((1,36+n,8400),np.float32), np.zeros((1,32,160,160),np.float32)
d=VariableNYOLOEDetector('unused',worker=sys.argv[1],session_factory=lambda _: Session())
d.set_vocabulary(['chair'])
assert d.predict(np.zeros((10,10,3),np.uint8)).names == ('chair',)
assert not any(x in sys.modules for x in ('torch','ultralytics','clip'))
'''
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((self.tmp.name, str(ROOT))))
        subprocess.run([sys.executable, '-c', code, str(self.worker)], cwd='/', env=env, check=True)


if __name__ == '__main__': unittest.main()
