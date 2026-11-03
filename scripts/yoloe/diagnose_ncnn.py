
from pathlib import Path
import faulthandler
import numpy as np
import ncnn

faulthandler.enable()

root = Path.home() / "projects/searchdiffusion-cm5"
model = root / "models/yoloe-11s-seg_ncnn_model"

def log(message):
    print(message, flush=True)

log("STEP 1: NCNN imported")

net = ncnn.Net()
log("STEP 2: ncnn.Net created")

net.opt.num_threads = 4
net.opt.use_vulkan_compute = False
log("STEP 3: Options configured")

ret = net.load_param(str(model / "model.ncnn.param"))
log(f"STEP 4: load_param returned {ret}")
if ret != 0:
    raise RuntimeError("load_param failed")

ret = net.load_model(str(model / "model.ncnn.bin"))
log(f"STEP 5: load_model returned {ret}")
if ret != 0:
    raise RuntimeError("load_model failed")

array = np.zeros((3, 640, 640), dtype=np.float32)
log("STEP 6: NumPy tensor created")

mat = ncnn.Mat(array)
log("STEP 7: NCNN Mat created")

extractor = net.create_extractor()
log("STEP 8: Extractor created")

ret = extractor.input("in0", mat)
log(f"STEP 9: Input assigned: {ret}")
if ret != 0:
    raise RuntimeError("NCNN input failed")

log("STEP 10: Starting inference")

ret, output = extractor.extract("out0")
log(f"STEP 11: Extraction returned {ret}")

if ret == 0:
    log(f"Output shape: {np.array(output).shape}")

log("DIAGNOSTIC COMPLETE")
