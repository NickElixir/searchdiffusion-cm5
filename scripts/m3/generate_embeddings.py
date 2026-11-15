#!/usr/bin/env python3
"""Short-lived YOLOE text worker. Cache entries contain unprocessed CLIP vectors."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import tempfile
import time
from zipfile import BadZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'models/yoloe26n/text_encoder'
SCHEMA = 'raw-mobileclip-v1'


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def cache_identity(model, tokenizer, bpe):
    return {"schema": SCHEMA, "model_sha256": sha256_file(model),
            "tokenizer_sha256": sha256_file(tokenizer), "bpe_sha256": sha256_file(bpe)}


def cache_path(directory, identity, text):
    payload = json.dumps({**identity, 'text': text}, ensure_ascii=True, sort_keys=True,
                         separators=(',', ':')).encode('utf-8')
    return Path(directory) / (hashlib.sha256(payload).hexdigest() + '.npy')


def valid_vector(value):
    return (isinstance(value, np.ndarray) and value.shape == (512,)
            and value.dtype == np.float32 and np.isfinite(value).all())


def load_cached(path):
    try:
        value = np.load(path, allow_pickle=False)
        if valid_vector(value):
            return value
        if hasattr(value, 'close'):
            value.close()
    except (OSError, ValueError, EOFError, BadZipFile):
        pass
    return None


def atomic_save(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w+b', dir=path.parent,
                                         prefix='.' + path.name + '.', delete=False) as f:
            temp_path = Path(f.name)
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def session(path):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=['CPUExecutionProvider'])


def load_tokenizer(path, bpe):
    spec = importlib.util.spec_from_file_location('searchdiffusion_bpe', path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot load tokenizer: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SimpleTokenizer(bpe_path=str(bpe))


def tokenize(tokenizer, text):
    eot = tokenizer.encoder['<|endoftext|>']
    ids = [tokenizer.encoder['<|startoftext|>'], *tokenizer.encode(text), eot]
    if len(ids) > 77:
        ids = ids[:77]
        ids[-1] = eot
    result = np.zeros((1, 77), dtype=np.int32)
    result[0, :len(ids)] = ids
    return result


def generate(names, output, model, head, tokenizer_path, bpe, cache, *,
             session_factory=session, tokenizer_factory=load_tokenizer):
    if not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError('Vocabulary must contain nonblank class names')
    identity = cache_identity(model, tokenizer_path, bpe)
    vectors = {}
    missing = []
    # Counts are per unique text, so duplicates never inflate misses or hits.
    for name in dict.fromkeys(names):
        value = load_cached(cache_path(cache, identity, name))
        if value is None:
            missing.append(name)
        else:
            vectors[name] = value
    stats = {'cache_hits': len(vectors), 'cache_misses': len(missing),
             'computed_embeddings': 0, 'encoder_init_s': 0.0, 'head_init_s': 0.0}
    if missing:
        tokenizer = tokenizer_factory(tokenizer_path, bpe)
        start = time.perf_counter()
        encoder = session_factory(model)
        stats['encoder_init_s'] = time.perf_counter() - start
        for name in missing:
            value = np.asarray(encoder.run(['raw_text_embeddings'],
                                           {'tokens': tokenize(tokenizer, name)})[0])
            if value.shape != (1, 512) or not valid_vector(value[0]):
                raise ValueError(f'Invalid MobileCLIP output for {name!r}')
            vector = value[0].copy()
            atomic_save(cache_path(cache, identity, name), lambda f: np.save(f, vector, allow_pickle=False))
            vectors[name] = vector
            stats['computed_embeddings'] += 1
    raw = np.stack([vectors[name] for name in names])[None, :, :]
    start = time.perf_counter()
    text_head = session_factory(head)
    stats['head_init_s'] = time.perf_counter() - start
    processed = np.asarray(text_head.run(['text_embeddings'], {'raw_text_embeddings': raw})[0])
    if processed.shape != (1, len(names), 512) or processed.dtype != np.float32 or not np.isfinite(processed).all():
        raise ValueError('Invalid YOLOE text head output')
    atomic_save(output, lambda f: np.savez(f, names=np.asarray(names, dtype=str), embeddings=processed))
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classes', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=BASE / 'mobileclip2_b_ts2ep_n1.onnx')
    parser.add_argument('--head', type=Path, default=BASE / 'yoloe26n_text_head_standalone.onnx')
    parser.add_argument('--tokenizer', type=Path, default=ROOT / 'scripts/m3/vendor_clip/simple_tokenizer.py')
    parser.add_argument('--bpe', type=Path, default=ROOT / 'scripts/m3/vendor_clip/bpe_simple_vocab_16e6.txt.gz')
    parser.add_argument('--cache-dir', type=Path, default=Path.home() / '.cache/searchdiffusion/text_embeddings')
    args = parser.parse_args(argv)
    start = time.perf_counter()
    try:
        stats = generate(args.classes, args.output, args.model, args.head, args.tokenizer, args.bpe, args.cache_dir)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    stats['wall_s'] = time.perf_counter() - start
    stats['peak_rss_kib_linux'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(stats, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
