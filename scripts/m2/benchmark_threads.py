import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from validate_numpy_nms import MODEL, IMAGE, preprocess

WARMUP = 3
REPEATS = 15

image = cv2.imread(str(IMAGE))
assert image is not None, IMAGE
x = preprocess(image)

profiles = {}
for n, path in (
    (1, "results/dynamic_vocabulary/vocabulary_a.npz"),
    (2, "results/dynamic_vocabulary/vocabulary_a.npz"),
    (7, "models/yoloe26n/seven_classes_26n.npz"),
):
    with np.load(path, allow_pickle=False) as data:
        profiles[n] = np.ascontiguousarray(
            data["embeddings"][:, :n, :], dtype=np.float32
        )

results = []

for threads in (1, 2, 4):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(MODEL),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    assert session.get_providers() == ["CPUExecutionProvider"]

    for n in (1, 2, 7):
        feed = {
            "images": x,
            "text_embeddings": profiles[n],
        }

        for _ in range(WARMUP):
            session.run(None, feed)

        times = []
        for _ in range(REPEATS):
            start = time.perf_counter()
            predictions, prototypes = session.run(None, feed)
            times.append((time.perf_counter() - start) * 1000)

        assert predictions.shape == (1, 36 + n, 8400)
        assert prototypes.shape == (1, 32, 160, 160)
        assert np.isfinite(predictions).all()

        row = {
            "threads": threads,
            "n": n,
            "warmup": WARMUP,
            "repeats": REPEATS,
            "mean_ms": float(np.mean(times)),
            "p50_ms": float(np.percentile(times, 50)),
            "p95_ms": float(np.percentile(times, 95)),
            "fps": float(1000 / np.mean(times)),
            "times_ms": times,
            "peak_process_rss_mib": (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            ),
        }
        results.append(row)

        print(
            f"{threads}T N={n} | "
            f"mean={row['mean_ms']:.1f} ms | "
            f"p95={row['p95_ms']:.1f} ms | "
            f"fps={row['fps']:.2f}",
            flush=True,
        )

    del session

output = Path(
    "results/dynamic_vocabulary/m2_validation/"
    "thread_matrix.json"
)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(results, indent=2) + "\n")

print("\nM2.5 PERFORMANCE MATRIX: PASS")
print("Saved:", output)
