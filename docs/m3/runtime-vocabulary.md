# M3.12 runtime vocabulary integration

## Architecture

`VariableNYOLOEDetector` in `scripts/m3/runtime_detector.py` owns one CPU ONNX Runtime session. `set_vocabulary` starts the M3.11b worker as a short-lived subprocess, using its per-class raw embedding cache; it validates the resulting pickle-free `.npz` for exact ordered names, FP32 `[1,N,512]` shape and finite values before publishing. A timeout, worker error, or invalid output leaves the previous vocabulary intact. Each inference captures a single immutable names/embeddings snapshot before running the detector; concurrent updates are serialized, but do not interrupt predictions. Temporary output is removed on success or failure. Detector weights are never reloaded on update.

The M2 preprocessing, class-aware NMS and chunked mask reconstruction are reused. The only change to M2 is an optional dynamic class count in its NMS function, defaulting to 7 for existing callers. Input frames are OpenCV BGR; returned boxes and boolean masks are in the **640×640 letterboxed image space**, not native-image coordinates. `Prediction.names` is the exact vocabulary snapshot, every detection has both `class_id` and `class_name`, and mask index corresponds to detection index. `segmentation=False` omits masks. Thresholds match M2 (confidence 0.10, IoU 0.70, maximum 300). M2 native-resolution mask caveats still apply.

```python
from scripts.m3.runtime_detector import VariableNYOLOEDetector, VocabularyError

detector = VariableNYOLOEDetector(
    '/path/to/yoloe26n_variable_n_v2.onnx',
    worker_options={
        'model': '/path/to/mobileclip2_b_ts2ep_n1.onnx',
        'head': '/path/to/yoloe26n_text_head_standalone.onnx',
        'tokenizer': '/path/to/simple_tokenizer.py',
        'bpe': '/path/to/bpe_simple_vocab_16e6.txt.gz',
        'cache-dir': '/path/to/cache',
    },
    timeout=120, threads=2,
)
detector.set_vocabulary(['chair', 'desk', 'backpack'])
result = detector.predict(frame_bgr)
detector.set_vocabulary(['door', 'fire extinguisher'])
result2 = detector.predict(frame_bgr, segmentation=False)
```

Run from the repository root or add it to `PYTHONPATH`; configure `python=` if the worker needs a different Python environment. Worker options not supplied use M3.11b defaults. The worker is invoked even for warm vocabularies, but does not initialize MobileCLIP on a full raw-cache hit. As with M3.11b, model hashing incurs warm-update I/O; tokenizer artifacts and their dependencies are external. The current worker CLI cannot represent a class name beginning with `-` via `--classes`; this fails without replacing the prior vocabulary. Concurrent cache misses can duplicate work. The detector session uses two intra-op and one inter-op thread by default.

Dependencies: Python 3.12, NumPy, OpenCV, CPU ONNX Runtime, plus `ftfy` and `regex` for the tested external tokenizer. Neither the runtime integration nor worker requires PyTorch, Ultralytics, or the `clip` Python package. See `text-embedding-worker.md` for cache and licensing details.

## Validation and benchmark on CM5

The model, tokenizer, reference vocabulary and dataset are not committed. On CM5 place or copy this worktree separately without changing existing device repositories. Example using previously observed artifact locations:

```bash
cd /path/to/searchdiffusion-cm5-m311b
PY="$HOME/projects/searchdiffusion-yoloe/.venv-yoloe/bin/python"
BASE="$HOME/projects/searchdiffusion-yoloe/models/yoloe26n"
DET="$HOME/projects/searchdiffusion-yoloe/results/dynamic_vocabulary/e2_12/yoloe26n_variable_n_v2.onnx"
DATA="$HOME/projects/searchdiffusion-cm5/data/benchmark_v1/images"
"$PY" -m unittest discover -s tests/m3 -v
"$PY" scripts/m3/validate_runtime.py \
  --detector "$DET" --model "$BASE/text_encoder/mobileclip2_b_ts2ep_n1.onnx" \
  --head "$BASE/text_encoder/yoloe26n_text_head_standalone.onnx" \
  --tokenizer "$BASE/text_encoder/vendor_clip/simple_tokenizer.py" \
  --bpe "$BASE/text_encoder/vendor_clip/bpe_simple_vocab_16e6.txt.gz" \
  --reference "$BASE/seven_classes_26n.npz" \
  --image "$DATA/openimages__b7640a870db80373.jpg"
"$PY" scripts/m3/benchmark_runtime.py \
  --detector "$DET" --model "$BASE/text_encoder/mobileclip2_b_ts2ep_n1.onnx" \
  --head "$BASE/text_encoder/yoloe26n_text_head_standalone.onnx" \
  --tokenizer "$BASE/text_encoder/vendor_clip/simple_tokenizer.py" \
  --bpe "$BASE/text_encoder/vendor_clip/bpe_simple_vocab_16e6.txt.gz" \
  --reference "$BASE/seven_classes_26n.npz" --image-dir "$DATA" --limit 45
```

`validate_runtime.py` exercises actual worker and model, N=7→2→1, reorder/duplicates, real subprocess failure, rollback and M2 comparison. Unit tests add corrupt output, timeout, consistent concurrent snapshots and mocked session counts. `benchmark_runtime.py` starts with a temporary empty cache, measures cold/warm/partial updates while inference runs, before/after N=7 detector throughput and detection/segmentation latency, CPU temperature/frequency, sampled aggregate detector+worker RSS, worker-reported peak RSS, RSS after worker exit, and session creation count. Sampling can miss short memory peaks. In this environment the worker's `ru_maxrss` may inherit a high-water mark from its parent, so use the sampled `/proc` RSS for worker comparisons. It runs at M2's 640px, 2 threads, 0.10 confidence and 0.70 IoU. JPEG decoding is excluded from both timing series; M2.10 includes JPEG decoding, so segmentation throughput is not directly comparable without accounting for that difference. Inspect image count, thermal conditions and detections separately from timing. Validation covers the reference image, not ground-truth detection quality. Long-term thermal qualification and native-coordinate mask parity remain out of scope.

**Current status:** worker-to-detector validation and concurrency benchmarks passed on CM5. High temperatures and unverified power status limit performance conclusions; see `cm5-runtime-validation.md`. This is a functional FP32 baseline, not long-duration production or thermal qualification.
