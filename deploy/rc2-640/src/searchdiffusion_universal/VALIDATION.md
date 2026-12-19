# Universal perception 0.2.0 RC2 verification

## Still images

MacBook, PyTorch MPS, OV-DEIM-M and DINOv2 Small. Fresh inference on all 440 target/image pairs, excluding gallery references from the query photo. The 44 images guided profile selection. These numbers measure development set performance. One match per annotation at IoU ≥0.5. Unmatched outputs count as extras, including duplicate boxes.

| Target | RC2 matched / labeled | RC1 extras | RC2 extras |
|---|---:|---:|---:|
| laptop | 9 / 10 | 1 | 1 |
| mug | 8 / 8 | 0 | 0 |
| pot | 7 / 8 | 0 | 0 |
| spoon | 2 / 8 | 1 | 1 |
| bottle | 20 / 25 | 6 | 2 |
| remote | 13 / 15 | 6 | 5 |
| battery | 23 / 29 | 14 | 13 |
| backpack | 6 / 6 | 0 | 0 |
| charger | 3 / 5 | 2 | 0 |
| cup | 6 / 6 | 1 | 1 |
| Total | 97 / 120 | 31 | 23 |

RC1 counts come from its recorded evaluation with stored detector proposals. RC2 matched the same number per class. Its 23 extras occurred on 12 distinct images across all queries. Batteries still account for 13 extra boxes. Spoon recall is low. Only the laptop has drone recordings.

## Drone RGB recordings

The RC2 replay checked image hashes and timestamps, then reused the saved OV-DEIM-M candidates and DINO features. It recomputed C1 similarities, tracking, recovery and D4 for all 1,371 frames. IDs, boxes and scores matched the experimental C1 + D4 output on every frame. Video numbers are frame counts. The earlier RC1 runs used the same recordings and reviewed annotations.

| Pipeline | Inside / 57 | On top / 251 | Frames with extras | Extras on absent frames / 1,063 |
|---|---:|---:|---:|---:|
| RC1 defaults | 7 | 133 | 24 | 1 |
| RC1 with drone guard | 33 | 188 | 30 | 0 |
| RC2 defaults | 33 | 215 | 17 | 0 |

All 17 RC2 errors were overlapping boxes below the localization criterion on visible laptops. Across eight previously identified neighboring-box failures, RC2 returned five correct detections and three misses. No neighboring box was returned on those eight frames.

An additional fresh MPS check ran both networks on three independent 40-frame segments. Zero-based starts were 171 inside, 48 on top and 180 empty. With fresh history per segment, RC2 found 33 of 51 visible laptops and produced two mislocalized boxes. This subset overlaps the replay.

## Build and message checks

- Local macOS arm64 colcon build of the ament_python package. Verified the installed detector entry point, profiles and gallery.
- 13 offline tests passed. One native ROS message test requires rclpy and vision_msgs and was skipped.
- Offline Humble CDR round trip via rosbags and vision_msgs 4.1.1 definitions passed for RGB padding, annotated BGR, multiple detections, centers, headers and empty output.
- Verified all ten text embeddings against the encoder, target switching and stop with local model weights.

Live ROS 2 transport, Jetson CUDA compatibility, memory use and FPS remain unverified. No automatic startup or drone configuration changes.
