#!/usr/bin/env python3
"""Real-model acceptance test; uses an isolated temporary cache and subprocesses."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

WORKER = Path(__file__).with_name('generate_embeddings.py')
BLOCKER = '''
import importlib.abc, runpy, sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in ('torch', 'ultralytics', 'clip'): raise ImportError('forbidden: '+fullname)
sys.meta_path.insert(0, Block())
sys.argv=sys.argv[1:]
try: runpy.run_path(sys.argv[0], run_name='__main__')
finally:
 assert not any(x in sys.modules for x in ('torch','ultralytics','clip'))
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('model', 'head', 'tokenizer', 'bpe', 'reference'):
        p.add_argument('--' + flag, type=Path, required=True)
    args = p.parse_args()
    with np.load(args.reference, allow_pickle=False) as z:
        names = z['names'].tolist()
        expected = z['embeddings'].astype(np.float32)
    assert len(names) == 7
    with tempfile.TemporaryDirectory(prefix='m311b-validation-') as tmp:
        root = Path(tmp)
        output, cache = root / 'out.npz', root / 'cache'
        def run(request):
            cmd = [sys.executable, '-c', BLOCKER, str(WORKER), '--classes', *request,
                   '--output', str(output), '--cache-dir', str(cache)]
            for flag in ('model', 'head', 'tokenizer', 'bpe'):
                cmd.extend(['--' + flag, str(getattr(args, flag).resolve())])
            r = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd='/')
            with np.load(output, allow_pickle=False) as z:
                assert z['names'].tolist() == request
                return json.loads(r.stdout), z['embeddings'].copy()
        cold, a = run(names)
        assert (cold['cache_hits'], cold['cache_misses']) == (0, 7)
        assert a.shape == (1, 7, 512)
        diff = float(np.max(np.abs(expected - a)))
        cosine = np.sum(expected * a, axis=-1) / (np.linalg.norm(expected, axis=-1) * np.linalg.norm(a, axis=-1))
        assert diff < 1e-4 and cosine.min() > 0.99999, (diff, cosine.min())
        warm, b = run(names)
        assert (warm['cache_hits'], warm['cache_misses'], warm['encoder_init_s']) == (7, 0, 0)
        np.testing.assert_array_equal(a, b)
        partial, c = run(names + ['emergency exit sign'])
        assert (partial['cache_hits'], partial['cache_misses']) == (7, 1)
        assert c.shape == (1, 8, 512)
        np.testing.assert_array_equal(a, c[:, :7])
        _, d = run(names[::-1])
        np.testing.assert_array_equal(a[:, ::-1], d)
        dup, e = run(['chair', 'desk', 'chair'])
        assert dup['cache_misses'] == 0 and e.shape == (1, 3, 512)
        np.testing.assert_array_equal(e[:, 0], e[:, 2])
        print(json.dumps({'max_abs_diff': diff, 'min_cosine': float(cosine.min()),
                          'cold': cold, 'warm': warm, 'partial': partial}, indent=2))


if __name__ == '__main__':
    main()
