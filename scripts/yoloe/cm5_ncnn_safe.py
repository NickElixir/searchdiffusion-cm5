
import json
import statistics
import time
from pathlib import Path

import ncnn
import numpy as np

ROOT = Path.home() / "projects/searchdiffusion-cm5"
RESULTS = ROOT / "results/yoloe_cm5"
MODEL = ROOT / "models/yoloe-11s-seg_ncnn_model"

x = np.load(RESULTS / "input.npy")
assert x.shape == (1, 3, 640, 640)
assert x.dtype == np.float32

def log(message):
    print(message, flush=True)

log("STEP 1: Input loaded")

net = ncnn.Net()
net.opt.num_threads = 4
net.opt.use_vulkan_compute = False
net.opt.use_packing_layout = False
net.opt.use_fp16_packed = False
net.opt.use_fp16_storage = False
net.opt.use_fp16_arithmetic = False

assert net.load_param(str(MODEL / "model.ncnn.param")) == 0
assert net.load_model(str(MODEL / "model.ncnn.bin")) == 0

log("STEP 2: Model loaded")

def inference(run_id):
    log(f"RUN {run_id}: Creating input")

    # Match the working diagnostic: do not call clone().
    input_mat = ncnn.Mat(x[0].copy())

    extractor = net.create_extractor()

    ret = extractor.input("in0", input_mat)
    assert ret == 0, f"Input failed: {ret}"

    log(f"RUN {run_id}: Extracting out0")

    start = time.perf_counter()

    ret0, out0 = extractor.extract("out0")
    if ret0 != 0:
        raise RuntimeError(f"out0 failed: {ret0}")

    # Copy before native NCNN objects are released.
    output0 = np.array(out0).copy()

    log(f"RUN {run_id}: out0 shape={output0.shape}")
    log(f"RUN {run_id}: Extracting out1")

    ret1, out1 = extractor.extract("out1")
    if ret1 != 0:
        raise RuntimeError(f"out1 failed: {ret1}")

    output1 = np.array(out1).copy()

    elapsed = (time.perf_counter() - start) * 1000

    log(f"RUN {run_id}: out1 shape={output1.shape}")
    log(f"RUN {run_id}: {elapsed:.2f} ms")

    return elapsed, output0, output1

log("STEP 3: Warmup")

inference("warmup")

times = []
last_outputs = None

for i in range(3):
    elapsed, out0, out1 = inference(i + 1)
    times.append(elapsed)
    last_outputs = (out0, out1)

for index, output in enumerate(last_outputs):
    np.save(RESULTS / f"ncnn_output{index}.npy", output)

summary = {
    "backend": "ncnn",
    "device": "Raspberry Pi CM5",
    "threads": 4,
    "runs": 3,
    "mean_inference_ms": statistics.mean(times),
    "min_inference_ms": min(times),
    "max_inference_ms": max(times),
    "raw_outputs": [
        list(output.shape) for output in last_outputs
    ],
}

(RESULTS / "ncnn_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

log("=== NCNN CM5 RESULT ===")
log(json.dumps(summary, indent=2))
