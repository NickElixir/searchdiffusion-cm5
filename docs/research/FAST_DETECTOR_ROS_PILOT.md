# Y5 — live OV5647 and B0 joint pilot

This pilot measures pipeline behavior, not accuracy or exposure latency. It runs the existing Jazzy camera publisher on the physical CM5 without changing the camera package. Installed `node.py`, `capture.py`, and `config.py` matched camera commit `3198995` by SHA-256. `rpicam-hello --list-cameras` detected OV5647. Uses localhost-only DDS discovery with isolated domain 81.

- B0 ONNX Runtime FP32, 320×320; 2 and 4 intra-op threads, one inter-op thread. The model's ONNX SHA-256 is `d47ff0c63a137d4f87d9476f9212e1d69bb866b5b1d87832e6214c5343a417c4`.
- Separate camera node uses the versioned 15 or 30 FPS profile. Relative `camera/image_raw`, `bgr8`, Best Effort, Volatile, depth 1. Detector uses one in-flight and at most one pending image, replacing pending frames with fresher arrivals. No physical camera is opened by the inference worker.
- Measure 20 seconds per cell after three seconds of live warm-up; fixed order 15/2, 30/4, 30/2, 15/4. Use monotonic time for stages and throughput. Frame age is camera publisher host receipt to detection completion, not exposure to inference. Report application-slot replacements separately from camera capture drops; DDS loss is not directly observed. CPU statistic is detector process CPU time per wall time on a one-core scale, not total system load.
- Internal detections are saved in native camera coordinates with source timestamp, frame ID and model class IDs. Canonical IDs remain unavailable until the mapping is resolved. No new external ROS message schema.
- Existing `safety_v5.py` protects the run. The ownership wrapper handles adopted child cleanup if a watchdog abort interrupts the camera shutdown; device ownership is checked between consecutive cells. The first attempt (`results/fast-detector-ros-b0-20261201-01/`) stopped before camera start because the inference venv lacked `yaml`. Camera idle and imports were checked before the second attempt; it links the existing system PyYAML into a new run-local dependency path without installing software. Reference device and model files were not edited.

The second attempt (`-02`) stopped because the launcher held the same lock that the publisher needs. In `-03`, the launcher releases its probe lock before starting the unmodified publisher, which acquires its own lock. All four cells completed, and the device was released after each.

| Camera profile / threads | Subscriber FPS | Processed FPS | Slot drops | Pipeline p95 | Frame age p95 | Detector CPU |
|---|---:|---:|---:|---:|---:|---:|
| 15 / 2 | 12.45 | 10.35 | 42 | 96.64 ms | 181.54 ms | 202% |
| 15 / 4 | 10.40 | 9.70 | 14 | 89.49 ms | 168.33 ms | 315% |
| 30 / 2 | 24.15 | 10.60 | 270 | 98.22 ms | 174.71 ms | 214% |
| 30 / 4 | 16.60 | 8.60 | 159 | 120.90 ms | 230.11 ms | 336% |

Watchdog peak was 67.75 °C over 2,060 samples. Camera capture reported one drop in the 30/4 cell and zero in the others; known slot replacements are not all upstream/DDS losses. Two threads delivered more processed frames on both profiles in this pilot, unlike the standalone tests. There was one short cell per setting, no sustained claim and no container-recall claim.

Verification: `python3 scripts/fast_detector/verify_ros_b0_pilot.py results/fast-detector-ros-b0-20261201-03`. Raw records are in each `*-result/` and `*-guard/` directory; aggregated evidence in `verified.json`.

## Y5 source header and coordinate follow-up (§§24, 26)

One 20-second cell after the existing live warm-up, 30 FPS profile / 2 threads, same B0 ONNX graph and unmodified OV5647 publisher. This is a contract check, not a repeat of the performance matrix. Only `frame_id` was added to subscriber records; the worker still reads the source message's `frame_id` as before.

Acceptance for this check: every subscriber record contains the configured `camera_optical_frame`; every processed record, including those outside the timed window, joins a unique source record on the local sequence ID and preserves both the exact timestamp and `frame_id`. Unprocessed receipts are allowed. The host coordinate oracle uses fixed model-space boxes with independently specified source-space boxes and centers for 640×480 → 320×320; expected values are exact, including clipped boxes and rejection of a box entirely in padding. This checks transformation geometry, not model localization or recall. The unchanged §26 watchdog governs start and abort; camera-device release must be clean.

Evidence directory: `results/fast-detector-ros-b0-y5-identity-20261201-01/`. Launch from the staged CM5 directory with `bash run_ros_b0_cm5.sh 30:2`. To recompute the strict check from the downloaded evidence:

```bash
python3 scripts/fast_detector/verify_ros_b0_pilot.py \
  results/fast-detector-ros-b0-y5-identity-20261201-01 \
  --cell 30:2 --expected-frame-id camera_optical_frame
```

**Result: PASS for this contract check; Y5 overall remains PARTIAL.** All **586** subscriber records had `camera_optical_frame`; **245/245** processed records across the entire run preserved both source header fields exactly. In the timed 20-second window there were 495 arrivals and 211 processing completions (10.55 processed FPS); frame age p95 was 171.46 ms. Watchdog completed without cleanup errors; peak 61.70 °C, no throttle bits reported in 519 samples, and the camera device was released. The archived verifier output matches a fresh recomputation and the staged inputs and raw evidence passed SHA-256 checks.

All 17 host Fast Detector tests passed, including four added test methods covering exact inverse-letterbox geometry, padding-only rejection and positive/negative identity cases. The live check did not validate canonical mapping, sustained joint operation, localization against ground truth, or target-domain recall. The earlier independent review pertains to the `-03` matrix, not this follow-up.
