# CM5 acceptance artifacts

This is the original 15 FPS test, before the stdout flush fix. See the
[follow-up performance test](../camera-30fps/README.md) for updated results.

These are from the physical OV5647 test after the operator reconnected the
sensor. `frame.png` is the first frame accepted by the ROS Image subscriber,
not a direct libcamera still. The scene was visually inspected for gross
framing/decoding issues; no calibrated color target was present.

| Check | Result |
|---|---|
| Current CM5, Ubuntu 24.04.5 / Jazzy, existing camera stack | Passed smoke and repeated setup |
| ROS stream, 640×480 `bgr8` | 450 images in 60.14 s; 449 matched CameraInfo; longest gap 0.268 s |
| Requested vs. received rate | 15.0 vs. 7.47 FPS; capture errors/reconnects: 0; publisher reported 465 pending-frame drops in its last diagnostic sample |
| SIGINT, SIGTERM, restart | Both shutdowns released the camera; direct capture succeeded again |
| Unit / fake-sensor launch tests | 20 unit cases and 2 launch test cases passed |
| Fresh install / second device | Not validated |

This is a continuity and correctness result, not a claim of 15 FPS delivered.

- `hardware-smoke.txt`: enumeration, short capture, ROS stream statistics,
  timestamp/pairing validation, and verification of shutdown/restart.
- `launch-first.txt` and `launch-restart.txt`: libcamera and ROS launch logs.
- `setup-repeat.txt` and `versions.txt`: repeat setup on the existing CM5
  and dependency/source inventory.
- `unit-integration.txt`: unit and fake-sensor launch tests on Jazzy.

User-specific filesystem prefixes in text logs are redacted; the device
versions, test measurements, messages and timestamps are unchanged.
Fresh installation and a second device were not tested.
