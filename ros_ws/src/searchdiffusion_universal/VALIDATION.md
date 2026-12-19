# Universal perception 0.2.0 RC1 verification

## Mac photo development set

The table uses stored OV-DEIM-M proposals, the new DINO gallery and the per-label defaults on all 44 photos per query. All references from the photo being evaluated are excluded. Values count individual boxes matched at IoU ≥0.5 and extra boxes, including duplicates or objects missing from the annotations. Several photos contain more than one object. No temporal filter is used on this table. Defaults were selected using this set, so this is a calibration result.

| Target | Threshold | Matched / annotated | Extra boxes |
|---|---:|---:|---:|
| laptop | .25 | 9 / 10 | 1 |
| mug | .18 | 8 / 8 | 0 |
| pot | .10 | 7 / 8 | 0 |
| spoon | .15 | 2 / 8 | 1 |
| bottle | .30 | 20 / 25 | 6 |
| remote | .15 | 13 / 15 | 6 |
| battery | .18 | 23 / 29 | 14 |
| backpack | .15 | 6 / 6 | 0 |
| charger | .18 | 3 / 5 | 2 |
| cup | .18 | 6 / 6 | 1 |

## End-to-end model smoke check on Mac MPS

Ran both checkpoints with cached OV embeddings verified against fresh text encoding. Switched all ten classes by alias, excluded the current photo from the DINO gallery and submitted the same measurements twice to exercise initial confirmation. These results cover a single selected photo per query and cannot evaluate video stability.

| Target | Photo | Matched / annotated | Extra | Scores in track order |
|---|---:|---:|---:|---|
| laptop | 32 | 1 / 1 | 0 | .440 |
| mug | 5 | 1 / 1 | 0 | .226 |
| pot | 5 | 1 / 1 | 0 | .224 |
| spoon | 5 | 0 / 1 | 0 | — |
| bottle | 5 | 1 / 1 | 0 | .660 |
| remote | 13 | 3 / 3 | 1 | .319, .294, .262, .187 |
| battery | 18 | 5 / 5 | 0 | .471, .389, .279, .255, .247 |
| backpack | 23 | 1 / 1 | 0 | .372 |
| charger | 27 | 1 / 1 | 2 | .461, .262, .217 |
| cup | 38 | 2 / 2 | 0 | .574, .518 |

## Release checks

- Passed seven offline tests covering the gallery, target switching, duplicate suppression, multiple independent IDs, recovery limits, time discontinuities, optional geometry gate and stop.
- Passed offline CDR serialization using rosbags with Humble and vision_msgs 4.1.1 definitions. Verified header, identities, box centers, empty array, RGB stride and annotated output.
- Built a Python wheel and loaded its packaged gallery. No ROS runtime was available on the Mac. Native rclpy serialization test was skipped.
- Pending before stable release: colcon build in the Jetson environment, CUDA check, real DDS exchange, label switches under load, independent validation on drone footage, adjacent-tote false positives, end-to-end FPS, memory and latency.
