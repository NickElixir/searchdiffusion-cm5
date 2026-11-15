# M3.11b — standalone text embedding worker

## Architecture and interface

The short-lived `scripts/m3/generate_embeddings.py` subprocess tokenizes exact class strings using a separately supplied CLIP-compatible BPE tokenizer, encodes each cache miss with MobileCLIP2-B, runs the dynamic-N YOLOE text head on the ordered raw vectors, atomically writes the vocabulary, and exits. MobileCLIP is fixed batch N=1; the head supports dynamic N. Repeated strings appear repeatedly in output but are encoded once per invocation. Blank strings and empty vocabularies are rejected. CLIP input longer than 77 tokens is truncated with the end token preserved.

Requires Python 3.12, NumPy, ONNX Runtime with CPUExecutionProvider, and the tokenizer's dependencies (`ftfy`, `regex` for the tested tokenizer). No PyTorch, Ultralytics or `clip` package is imported by the worker. Models and tokenizer must be supplied separately; none is downloaded. Defaults are relative to the repository, not the current directory:

- `--model`: `models/yoloe26n/text_encoder/mobileclip2_b_ts2ep_n1.onnx`
- `--head`: `models/yoloe26n/text_encoder/yoloe26n_text_head_standalone.onnx`
- `--tokenizer`: `scripts/m3/vendor_clip/simple_tokenizer.py`
- `--bpe`: `scripts/m3/vendor_clip/bpe_simple_vocab_16e6.txt.gz`
- `--cache-dir`: `~/.cache/searchdiffusion/text_embeddings`

Default artifacts are not included in this branch. Override all paths as needed. The tokenizer must expose `SimpleTokenizer(bpe_path=...)`, `encoder` start/end tokens and `encode(text)`; its Python code is executed, so use only trusted artifacts. Example from any working directory:

```bash
python /path/to/searchdiffusion-cm5/scripts/m3/generate_embeddings.py \
  --classes chair desk backpack --output /tmp/vocabulary.npz \
  --model /path/to/mobileclip2_b_ts2ep_n1.onnx \
  --head /path/to/yoloe26n_text_head_standalone.onnx \
  --tokenizer /path/to/simple_tokenizer.py --bpe /path/to/bpe_simple_vocab_16e6.txt.gz \
  --cache-dir ~/.cache/searchdiffusion/text_embeddings
```

The `.npz` contains `names` as Unicode `[N]` and FP32 `embeddings` as `[1,N,512]`, readable using `np.load(path, allow_pickle=False)`. It preserves text and order exactly. CLI prints JSON stats (`cache_hits`, `cache_misses`, `computed_embeddings`, model initialization timings, wall time and Linux peak RSS). Hit and miss counts refer to unique exact strings. Inference uses CPUExecutionProvider with one intra-op and one inter-op thread. Errors return a nonzero exit; failed writes do not replace the destination. Parent directories are created as needed.

## Cache and limitations

Each cache filename is SHA-256 of canonical JSON containing schema version, exact class text and SHA-256 digests of the MobileCLIP model, tokenizer Python file and BPE file. Entries are pickle-free `.npy` float32 `[512]` raw vectors; the head always runs for the requested vocabulary. Entries with invalid shape, dtype, nonfinite values or unreadable data are recomputed. Unique temporary files and atomic rename keep readers and concurrent writers from observing partial files. Concurrent misses can duplicate work but cannot expose partial entries. Cache assumes deterministic behavior of the selected model/tokenizer and stable versions of their runtime dependencies; it does not hash installed `ftfy`, `regex`, NumPy or ONNX Runtime. Keep those versions consistent or clear/use a separate cache after changing them. Do not change model/tokenizer files while a worker is running. A full SHA-256 of the ~243 MiB model is calculated on every invocation, including warm cache: metadata-only validation is insufficient for correctness. This adds I/O latency. There is no eviction policy; cache contents are derived data.

## Licensing

The experimentally validated CM5 tokenizer at `models/yoloe26n/text_encoder/vendor_clip/simple_tokenizer.py` bears an **Ultralytics AGPL-3.0** header; it also imports `ftfy` and `regex`. The worker does not vendor this code or the BPE vocabulary. Preserve all upstream headers and applicable license/attribution notices if redistributing either, and independently verify the provenance and license of the exact BPE file before distribution. The license of a separately provided vocabulary is not established by the tokenizer header.

## CM5 deployment and validation

Copy the small scripts and tests to the device or use a checked-out branch. Do not copy or replace models if already present. Example for the existing CM5 layout (adjust paths and environment):

```bash
cd /path/to/searchdiffusion-cm5
PY="$HOME/projects/searchdiffusion-yoloe/.venv-yoloe/bin/python"
BASE="$HOME/projects/searchdiffusion-yoloe/models/yoloe26n"
"$PY" -m unittest discover -s tests/m3 -v
"$PY" scripts/m3/validate_embeddings.py \
  --model "$BASE/text_encoder/mobileclip2_b_ts2ep_n1.onnx" \
  --head "$BASE/text_encoder/yoloe26n_text_head_standalone.onnx" \
  --tokenizer "$BASE/text_encoder/vendor_clip/simple_tokenizer.py" \
  --bpe "$BASE/text_encoder/vendor_clip/bpe_simple_vocab_16e6.txt.gz" \
  --reference "$BASE/seven_classes_26n.npz"
"$PY" scripts/m3/benchmark_embeddings.py \
  --model "$BASE/text_encoder/mobileclip2_b_ts2ep_n1.onnx" \
  --head "$BASE/text_encoder/yoloe26n_text_head_standalone.onnx" \
  --tokenizer "$BASE/text_encoder/vendor_clip/simple_tokenizer.py" \
  --bpe "$BASE/text_encoder/vendor_clip/bpe_simple_vocab_16e6.txt.gz"
```

Validation uses separate subprocesses, blocks forbidden imports, checks reference parity, cold/warm/partial cache, ordering and duplicates. Mock tests cover cache invalidation, malformed entries and atomic output. Benchmark is separate, uses a temporary cache, and reports subprocess wall time, worker wall time, initialization, computed count and per-process peak RSS. Results depend on storage cache, temperature and load; use repeated runs for performance conclusions.

### CM5 sample (single run, 2026-11-14)

Ubuntu ARM64, ONNX Runtime 1.31.0, NumPy 2.2.4, CPUExecutionProvider, 1/1 threads. Numerical validation: max absolute difference `8.94e-7`, minimum cosine `1.0`. Separate benchmark: cold 3.386 s / 7 computed / 429.1 MiB peak, warm 0.521 s / 0 / 68.4 MiB, partial 1.945 s / 1 / 430.1 MiB. Cold encoder/head initialization: 1.023/0.025 s. These are one-shot observations, not statistically representative deployment performance.
