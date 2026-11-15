import importlib.util
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/m3/generate_embeddings.py'
spec = importlib.util.spec_from_file_location('worker', SCRIPT)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


class Tokenizer:
    encoder = {'<|startoftext|>': 1, '<|endoftext|>': 2}
    def encode(self, text):
        return [sum(text.encode()) + 3]


class FakeSession:
    def __init__(self, kind):
        self.kind = kind
    def run(self, outputs, inputs):
        if self.kind == 'model':
            return [np.full((1, 512), inputs['tokens'][0, 1], dtype=np.float32)]
        return [inputs['raw_text_embeddings'] * np.float32(2)]


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model, self.head, self.tokenizer, self.bpe = [self.root / x for x in ('model', 'head', 'tokenizer', 'bpe')]
        for p in (self.model, self.head, self.tokenizer, self.bpe):
            p.write_bytes(p.name.encode())
        self.cache = self.root / 'cache'
        self.output = self.root / 'out.npz'
        self.calls = []
        self.names = ['chair', 'door', 'fire extinguisher', 'desk', 'dining table', 'laptop', 'backpack']

    def factory(self, path):
        self.calls.append(path.name)
        return FakeSession(path.name)

    def run_worker(self, names=None, **kwargs):
        return w.generate(self.names if names is None else names, self.output, self.model, self.head,
                          self.tokenizer, self.bpe, self.cache, session_factory=self.factory,
                          tokenizer_factory=lambda *_: Tokenizer(), **kwargs)

    def values(self):
        with np.load(self.output, allow_pickle=False) as z:
            return z['names'].copy(), z['embeddings'].copy()

    def test_cold_warm_partial_order_duplicates(self):
        cold = self.run_worker()
        self.assertEqual((cold['cache_hits'], cold['cache_misses']), (0, 7))
        names, original = self.values()
        self.assertEqual(original.shape, (1, 7, 512))
        self.assertEqual(names.tolist(), self.names)
        self.calls.clear()
        warm = self.run_worker()
        self.assertEqual((warm['cache_hits'], warm['cache_misses']), (7, 0))
        self.assertNotIn('model', self.calls)
        np.testing.assert_array_equal(original, self.values()[1])
        partial = self.run_worker(self.names + ['emergency exit sign'])
        self.assertEqual((partial['cache_hits'], partial['cache_misses']), (7, 1))
        np.testing.assert_array_equal(original, self.values()[1][:, :7])
        self.run_worker(self.names[::-1])
        np.testing.assert_array_equal(original[:, ::-1], self.values()[1])
        self.run_worker(['chair', 'desk', 'chair'])
        result = self.values()[1]
        self.assertEqual(result.shape, (1, 3, 512))
        np.testing.assert_array_equal(result[:, 0], result[:, 2])

    def test_duplicates_cold(self):
        stats = self.run_worker(['chair', 'desk', 'chair'])
        self.assertEqual(stats['computed_embeddings'], 2)

    def test_invalidate_every_artifact(self):
        self.run_worker(['chair'])
        for artifact in (self.model, self.tokenizer, self.bpe):
            artifact.write_bytes(artifact.read_bytes() + b'x')
            self.assertEqual(self.run_worker(['chair'])['cache_misses'], 1)

    def test_corruption_and_invalid_vectors(self):
        self.run_worker(['chair'])
        entry = next(self.cache.glob('*.npy'))
        for data in (b'bad', None):
            if data is not None:
                entry.write_bytes(data)
            else:
                with entry.open('wb') as f:
                    np.save(f, np.full(512, np.nan, dtype=np.float32))
            self.assertEqual(self.run_worker(['chair'])['computed_embeddings'], 1)

    def test_concurrent_writers(self):
        def write_once(_):
            return self.run_worker(['chair'])
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(write_once, range(4)))
        self.assertEqual(self.run_worker(['chair'])['cache_hits'], 1)
        self.assertEqual(self.values()[1].shape, (1, 1, 512))

    def test_empty_and_blank(self):
        for names in ([], [' '], ['chair', '']):
            with self.assertRaises(ValueError):
                self.run_worker(names)

    def test_atomic_output_failure(self):
        self.output.write_bytes(b'previous-valid-output')
        with mock.patch.object(w.np, 'savez', side_effect=OSError('write failed')):
            with self.assertRaises(OSError):
                self.run_worker(['chair'])
        self.assertEqual(self.output.read_bytes(), b'previous-valid-output')
        self.assertEqual(list(self.root.glob('.out.npz.*')), [])

    def test_isolated_forbidden_imports(self):
        code = '''
import importlib.abc, importlib.util, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in ('torch','ultralytics','clip'): raise RuntimeError(fullname)
sys.meta_path.insert(0, Block())
spec=importlib.util.spec_from_file_location('worker', sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
assert not any(x in sys.modules for x in ('torch','ultralytics','clip'))
'''
        subprocess.run([sys.executable, '-c', code, str(SCRIPT)], check=True, cwd='/')


if __name__ == '__main__':
    unittest.main()
