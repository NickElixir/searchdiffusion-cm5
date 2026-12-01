# Independent review — CM5 and live ROS evidence

Reviewed against specification §§18, 19, 24–27, 33 and D003. `research-reviewer` inspected archived summaries, selected raw frame and watchdog records, and code. No independent rerun or byte-level rehash was performed. Overall disposition: **REVISE**.

| Scope | Verdict | Supported conclusion |
|---|---|---|
| File benchmark | **PASS, bounded pilot only** | At 320×320 FP32 and two threads, the measured ORT export/runtime pair improved mean-derived file-pipeline FPS by about 27% for both models over the saved NCNN pair. ORT 4 threads reduced p95 in every short repeat versus two threads, while CPU rose from ~200% to ~395% on the one-core scale. |
| Live B0 + OV5647 | **PARTIAL** | The exact B0 artifact ran with the existing camera on both profiles; one 20-second window per cell. Two threads delivered the highest processed FPS in this pilot: 10.35 (15 FPS profile) and 10.60 (30 FPS profile). |
| Final detector selection | **BLOCKED** | No independent target-domain overhead labels; B0 cannot be selected or rejected for the target task. The independent but off-domain PACO-LVIS result (0/19 at the declared operating point) is diagnostic only. ARMBench acquisition was skipped at the user's request. |

Measurement boundaries: file-pipeline FPS is reciprocal mean latency (excludes JSONL writes), not actual wall FPS or ROS throughput. The ORT/NCNN test compares export/runtime pairs, not isolated kernels, and was not counterbalanced across backends. ROS frame age starts at camera publisher host receipt, not exposure. ROS pipeline excludes slot waiting and output publication. Slot replacement counts concern received frames only; cumulative capture drops are not the window delta, and upstream/DDS losses were not localized. Detector CPU excludes the camera process. Watchdogs and device release completed; zero observed flags and peak 67.75 °C do not establish stable power or sustained thermals.

Evidence and gaps:

- File evidence: `results/fast-detector-cm5-{ncnn,ort}320-20261201-01/verified-pair.json` and `results/fast-detector-cm5-ort320-repeat-20261201-01/verified-repeats.json`. The verifiers do not independently bind all blocks to code/model hashes or recompute wall FPS/CPU. Future sustained trials should record a complete run manifest and matched counters.
- ROS evidence: `results/fast-detector-ros-b0-20261201-03/verified.json`, `*-result/{received,processed,camera-diagnostics}.jsonl`, `*-guard/{status.json,telemetry.jsonl}`. Raw evidence supports stamp preservation and native-image coordinate bounds. The verifier checks bounds and center arithmetic, not inverse-letterbox correctness against independent geometry; input `frame_id` was not logged for direct comparison, and canonical IDs are null. Y5 remains partial.
- Quality evidence: [declared recall protocol and PACO diagnostic](FAST_DETECTOR_CONTAINER_RECALL.md). Do not use the low-confidence diagnostic overlaps as recall at the declared operating point, change the label or threshold based on this holdout, or infer precision from positive-only annotations.

Carry forward ORT FP32 as the preferred **file-pilot backend** and B0 320×320 / two threads as the **live integration baseline**, not a final detector. Full selection requires independently annotated overhead images with predeclared acceptance criteria; full Y5 also needs the coordinate and identity-contract checks above. No new experiments were run for this review.
