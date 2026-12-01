# OV5647 / CM5: 30 FPS follow-up

Same previously validated CM5 and software stack: Ubuntu 24.04.5 ARM64,
ROS 2 Jazzy, libcamera 0.7.1, libpisp 1.5.0, rpicam-apps 1.12.0. Tests ran
at 640×480 with a local subscriber on the CM5 (DDS discovery restricted
to localhost). No system packages, kernel, firmware, boot or network settings
were changed.

## Short A/B profile

Each timing window was 8 seconds after a 2-second warm-up. The separate ROS
subscriber measured for at least 6 seconds, so its counts cover a different
window. The A/B entries share the same Python node and ROS executor; the
second set adds only `--flush` to the capture command.

| Requested | stdout flush | Raw pipe rate | Raw read p95 | Pillow median / p95 | `publish(Image)` median / p95 | Local ROS subscriber |
|---|---|---:|---:|---:|---:|---:|
| 15 FPS | off | 15.00 FPS | 132.87 ms | 4.82 / 8.89 ms | 1.36 / 1.79 ms | 15.09 FPS |
| 15 FPS | on | 15.00 FPS | 67.14 ms | 4.79 / 4.87 ms | 1.39 / 1.49 ms | 15.00 FPS |
| 30 FPS | off | 30.00 FPS | 66.60 ms | 4.81 / 9.15 ms | 1.33 / 1.73 ms | 27.60 FPS |
| 30 FPS | on | 30.00 FPS | 34.07 ms | 4.55 / 4.83 ms | 1.34 / 1.43 ms | 30.09 FPS |

Without explicit flushing, [rpicam-apps' `fwrite()` to stdout][file-output] can leave the
tail of a 460,800-byte I420 frame buffered. Two frames can then finish in a
burst, and the newer one may overwrite the pending frame in the one-slot
buffer. At 30 FPS, switching to a persistent executor without flushing still
showed drops (25.78 FPS at the subscriber). Flushing reduced the raw-read p95
from about two frame periods to one. The final short run had no publisher
drops. Pillow and ROS serialization were fast enough; neither was replaced.

Raw measurement output: [baseline](baseline.txt), [with flush](flush.txt).

[file-output]: https://github.com/raspberrypi/rpicam-apps/blob/ea1bbcbea049d4e914c6dff5897c714cb791dc6f/output/file_output.cpp#L34-L39

## Hardware acceptance: passed

- **29.98 FPS** at the subscriber: 1,800 images over 60.02 seconds,
  1,798 matched `CameraInfo`, 0.120 s longest subscriber gap.
- Last publisher diagnostic: **30.00 FPS**, zero latest-frame drops,
  zero capture errors and zero reconnects.
- After SIGINT, the camera could be reopened. The restart delivered
  30.01 FPS at the subscriber. SIGTERM also released the camera.
- 20 unit tests and both launch test cases passed.

[Hardware smoke log](hardware-smoke.txt) · [ROS frame](frame.png) ·
[First launch](launch-first.txt) · [Restart](launch-restart.txt) ·
[Unit and launch tests](unit-integration-flush.txt)

## Latency and headroom

Per-stage wall-clock timings at requested 30 FPS, with `--flush`, from the
short profile above:

| Stage | Median | p95 |
|---|---:|---:|
| Read a complete raw frame, including waiting for the camera/pipe (raw-only run) | 33.29 ms | 34.07 ms |
| Pillow I420 → BGR | 4.55 ms | 4.83 ms |
| Construct ROS `Image` | 0.62 ms | 0.68 ms |
| `publish(Image)` | 1.34 ms | 1.43 ms |
| `publish(CameraInfo)` | 0.15 ms | 0.23 ms |

These are not additive end-to-end latency measurements. Raw reads include
waiting for the next frame, capture and ROS publication overlap, and
`publish(Image)` measures the call, not delivery to the subscriber. The header
timestamp is taken after reading the complete frame; sensor exposure, ISP,
and pipe delay before that point are not measured. The 120 ms maximum gap in
the 60-second run is an interval between received images, not frame latency.

The tested OV5647 advertises up to **62.5 FPS at 640×480**. That is a sensor-mode
limit, not a ROS throughput guarantee. A 60 FPS target leaves 16.7 ms per frame
and sends about 55.3 MB/s of `bgr8` payload before DDS overhead. Exposure and
lighting, CPU and memory load, and the subscriber's processing can affect
the result. **Neither 60 FPS locally nor 30 FPS over Wi-Fi has been validated.**

The next step is to measure the flushed raw pipe and the local ROS subscriber
at `fps: 60.0`, then run the same 60-second smoke test with `CAMERA_SMOKE_MIN_FPS=59`.
If raw capture keeps up but ROS delivery does not, measure conversion and
publication again at that rate. Consider a SIMD converter that preserves the
full-range sYCC color contract only if conversion is the bottleneck, or
`rclcpp` only if ROS publication and data copies dominate. Neither
optimization is necessary for the tested 30 FPS mode.

## Reproduce the hardware acceptance test

On the stationary CM5 with the package already built and the camera idle:

```bash
CAMERA_SMOKE_CONFIG="$PWD/searchdiffusion_camera/config/camera_30fps.yaml" \
CAMERA_SMOKE_MIN_FPS=29.5 \
  ./searchdiffusion_camera/test/hardware_smoke.sh results/camera-30fps
```

The test checks at least 60 seconds of received images, their timestamps and
matching `CameraInfo`, writes a PNG from the ROS topic, then checks shutdown,
restart and physical device release. This test does not measure Wi-Fi.
