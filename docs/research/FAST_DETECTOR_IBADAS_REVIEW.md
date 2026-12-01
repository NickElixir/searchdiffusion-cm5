# I-BADAS / KLT — §25 evidence review

Scope: [specification](FAST_DETECTOR_OPTIMIZATION_SPEC.md) §§2, 11, 25, 27 and [frozen recall protocol](FAST_DETECTOR_CONTAINER_RECALL.md). This is an audit of saved evidence, not a new inference run. The 640×640 capture predated the 320×320 and 416×416 follow-up and was reused.

## Byte-level and frame-by-frame cross-check by the primary session

The primary session recomputed SHA-256 from the saved manifest, GT and each predictions file and checked the links in capture configs/summaries and metrics. It then used a separate calculation (there is exactly one labelled foreground tote per frame), not the production recall scorer, to cross-check each of the **96** prediction/metric records against the frozen manifest identity, dimensions, order and score/IoU requirements.

| Input | Matched / labelled | Class-24 detections at confidence ≥0.25 | Frames with class-24 IoU ≥0.50 at capture floor 0.001 | Predictions SHA-256 |
|---|---:|---:|---:|---|
| 320 | 0/32 | 0 | 4/32 | `d39f2df9d4cbce8e841e62253ea9d38db34acbc85bd73ab12b55fe8d068e886c` |
| 416 | 0/32 | 0 | 0/32 | `38e1d157bc936858fe61ebc2439d5be412401153aadcc7a13368adf4b41584a4` |
| 640 | 0/32 | 0 | 0/32 | `b627c64164a203c176b785005689b0659c8a1d4785021663b2d292c7f84ee697` |

Manifest SHA-256: `dd0d463ace4a51531a502122550fe7f53c59455d76f7095457d22c1b6becc05f`. GT SHA-256: `6509d9e59a9748f7e42c4a308539427281c1a2474e0b794e1c6e049513d94917`. Runtime versions, vocabulary, checksum of the checkpoint, head mode, and prediction arguments agree in the capture configs (apart from `imgsz`).

At 320, the four IoU-qualified class-24 frames are `000001-00183`, `000002-00093`, `000002-00104`, and `000004-00055`. The highest class-24 score among these geometrically valid predictions is **0.0844** (IoU 0.9436); they are not hits. This distinguishes localization from a usable `storage box` score without proposing a new threshold.

The 32 image hashes have zero exact overlap with the archived 240-frame Dataset A and 19-frame PACO diagnostic. This does not establish absence of visually similar images or independence from B0's pretraining inventory.

Evidence roots: `results/y02-ibadas-klt-20261201-01/` (frozen manifest, original COCO and 640 capture), `results/y02-ibadas-klt-section25-20261201-01/` (320 and 416 captures, all three metric records and error diagnostics).

## Independent read-only verdict

| Scope | Verdict | Reviewer finding |
|---|---|---|
| §25 bounded I-BADAS comparison | **PASS** | All three metric tables agree with the frozen 32-image order and denominator; recorded hashes and capture settings agree, apart from resolution. The 640 capture was reused. No new test, inference, or byte-level rehash by the reviewer. |
| §11 provenance and coverage | **PARTIAL** | Four spot-checked publisher annotations match IDs, sizes, crowd flags and the XYWH→XYXY conversion. Example: `000001-00317`, annotation 1876, `[195,57,445,357] → [195,57,640,414]`. Four setups are not 32 independent scenes. The dataset card specifies CC BY-NC 4.0, while COCO metadata specifies CC BY 4.0: apply the stricter noncommercial terms with attribution; publication rights are not verified. |
| OV5647 target-domain acceptance | **BLOCKED** | The pilot does not cover transparent boxes, fully labelled multi-tote scenes or negative-only scenes. It neither qualifies nor rules out B0 for the intended setup and does not establish system-wide precision or CM5 performance. |

The reviewer confirmed the written diagnostic shows geometric overlap from other classes at the operating thresholds (27/28/21 frames), predominantly `tv` and `cell phone`. The diagnostic JSON reports maximum class-24 IoU, not the number of frames it qualified on; the primary session's full raw-record cross-check above separately verifies **4/32** at the capture floor for 320. Do not equate any of these diagnostic counts with recall at the operating point.

## Engineering disposition

The saved evidence supports a negative result for B0 at the fixed point **on these two opaque KLT designs**, not a negative result for OV5647. Keep the 0/32 result in the comparative report; do not broaden the `storage box` label, tune the threshold on these results, or claim a final detector choice. The capture was host CPU FP32; it adds no CM5 or ROS timing evidence.
