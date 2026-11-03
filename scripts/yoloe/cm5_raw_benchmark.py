
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"
RESULTS = ROOT / "results/yoloe_cm5"

parser = argparse.ArgumentParser()
parser.add_argument("--backend", choices=["onnx", "ncnn"], required=True)
args = parser.parse_args()

x = np.load(RESULTS / "input.npy")
assert x.shape == (1, 3, 640, 640)
assert x.dtype == np.float32

if args.backend == "onnx":
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(ROOT / "models/yoloe-11s-seg.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name

    def infer():
        return session.run(None, {input_name: x})

else:
    import ncnn

    net = ncnn.Net()
    net.opt.num_threads = 4
    net.opt.use_vulkan_compute = False

    model_dir = ROOT / "models/yoloe-11s-seg_ncnn_model"

    assert net.load_param(str(model_dir / "model.ncnn.param")) == 0
    assert net.load_model(str(model_dir / "model.ncnn.bin")) == 0

    input_mat = ncnn.Mat(x[0].copy()).clone()

    def infer():
        with net.create_extractor() as ex:
            ex.input("in0", input_mat)

            ret0, out0 = ex.extract("out0")
            ret1, out1 = ex.extract("out1")

            if ret0 != 0 or ret1 != 0:
                raise RuntimeError(
                    f"NCNN extraction failed: {ret0}, {ret1}"
                )

            return [
                np.array(out0).copy(),
                np.array(out1).copy(),
            ]

print(f"=== {args.backend.upper()} CM5 ===")

# One untimed warmup.
infer()

times = []
outputs = None

for i in range(3):
    start = time.perf_counter()
    outputs = infer()
    elapsed = (time.perf_counter() - start) * 1000

    times.append(elapsed)
    print(f"Run {i + 1}: {elapsed:.2f} ms")

for index, output in enumerate(outputs):
    print(f"Output {index}: shape={output.shape}, dtype={output.dtype}")
    print(
        f"  min={output.min():.6f}, "
        f"max={output.max():.6f}"
    )
    np.save(
        RESULTS / f"{args.backend}_output{index}.npy",
        output,
    )

summary = {
    "backend": args.backend,
    "device": "Raspberry Pi CM5",
    "threads": 4,
    "runs": len(times),
    "mean_inference_ms": statistics.mean(times),
    "min_inference_ms": min(times),
    "max_inference_ms": max(times),
    "raw_outputs": [list(out.shape) for out in outputs],
}

(RESULTS / f"{args.backend}_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

print(json.dumps(summary, indent=2))

if args.backend == "ncnn":
    net.clear()
