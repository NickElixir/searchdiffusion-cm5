#!/usr/bin/env python3
"""Measure cold/warm/partial workers in separate processes with a temporary cache."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'head', 'tokenizer', 'bpe'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    names = ['chair', 'door', 'fire extinguisher', 'desk', 'dining table', 'laptop', 'backpack']
    worker = Path(__file__).with_name('generate_embeddings.py')
    with tempfile.TemporaryDirectory(prefix='m311b-benchmark-') as tmp:
        results = {}
        for label, classes in [('cold', names), ('warm', names), ('partial', names + ['emergency exit sign'])]:
            cmd = [sys.executable, str(worker), '--classes', *classes, '--output', str(Path(tmp)/'out.npz'),
                   '--cache-dir', str(Path(tmp)/'cache')]
            for key in ('model', 'head', 'tokenizer', 'bpe'):
                cmd.extend(['--' + key, str(getattr(args, key).resolve())])
            start = time.perf_counter()
            completed = subprocess.run(cmd, check=True, text=True, capture_output=True)
            elapsed = time.perf_counter() - start
            results[label] = json.loads(completed.stdout)
            results[label]['subprocess_wall_s'] = elapsed
    print(json.dumps({'configuration': {'providers': ['CPUExecutionProvider'], 'intra_threads': 1,
                                         'inter_threads': 1, 'peak_rss_units': 'KiB on Linux'},
                      'results': results}, indent=2))


if __name__ == '__main__':
    main()
