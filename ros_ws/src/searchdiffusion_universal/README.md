# SearchDiffusion Universal 0.2.0 RC1

ROS 2 Humble, RGB, one active target, multiple instances. The node stays idle until a target arrives. No automatic startup, camera launch, depth, MAVROS, domain changes or cloud inference. This is a research candidate awaiting Jetson validation.

## Data flow

1. Read the newest RGB8 or BGR8 frame with its original timestamp. Run OV-DEIM-M on the whole image at its 640 input size.
2. Encode each candidate with DINOv2 Small. The 224×224 patch uses cubic resizing, RGB, ImageNet normalization and L2-normalized CLS. Compare maximum cosine similarity to target references against the closest reference from every other class, including empty totes and a lid. Require similarity ≥0.35 and a lead >0.05 for regular detections.
3. Suppress overlapping duplicates at IoU ≥0.5. Match remaining observations one-to-one by descending IoU >0.2. Each instance has its own ID, confirmation history and One Euro center smoothing. An initial score below 0.18 needs support in the last two frames. Tracks expire after two misses and reset on time reversal, a gap over one second or a resolution change. IDs can change when objects cross.
4. After two published observations, optical flow can recover a measured candidate at ≥0.025 for up to four frames with IoU ≥0.5, similarity ≥0.35 and a positive lead. No prediction-only boxes. The detector score stays separate from DINO similarity.

## Contract

Use `ros_ws/run_universal.sh` for the topic names below. The bare node uses relative names `image_raw`, `target`, `detections`, `image_annotated`. Input RGB is best effort, depth 1. Target and outputs are reliable, volatile, depth 1. Publish the command after the node logs Ready.

| Direction | Topic | ROS type | Payload |
|---|---|---|---|
| Input | /nti3/d455/color/image_raw | sensor_msgs/msg/Image | RGB8 or BGR8 |
| Input | /searchdiffusion/target | std_msgs/msg/String | One catalog key, exact prompt or alias |
| Output | /searchdiffusion/detections | vision_msgs/msg/Detection2DArray | All accepted instances, empty on a miss |
| Output | /searchdiffusion/image_annotated | sensor_msgs/msg/Image | BGR8, per-track colors, center, class, ID, score |

Each detection carries a string track ID, canonical class_id, detector confidence and a full-resolution pixel box. Read center coordinates from `bbox.center.position.x` and `.y` in Humble. The array and image preserve the input header. One accepted command persists until changed. An alias for the current target preserves tracks. A changed target clears tracks and publishes an empty array with the last input header if available. Empty text, `stop`, `off`, `стоп` or an unknown command disables inference. Unknown commands log a warning. A stop command leaves the process ready for a new target. Ctrl+C terminates the node and frees model memory.

## Gallery and regular detector thresholds

| Key | Example alias | OV prompt | DINO references | Score |
|---|---|---|---:|---:|
| laptop | ноутбук | closed laptop | 10 | .25 |
| mug | кружка | mug | 8 | .18 |
| pot | ковш | small metal pot with a wooden handle | 8 | .10 |
| spoon | ложка | spoon | 8 | .15 |
| bottle | бутылка | clear plastic bottle with a white cap | 25 | .30 |
| remote | пульт | RC transmitter with two joysticks | 15 | .15 |
| battery | аккумулятор | battery pack | 29 | .18 |
| backpack | рюкзак | black backpack | 6 | .15 |
| charger | зарядка | white wall charger with a red cable | 5 | .18 |
| cup | стаканчик | disposable plastic cup | 6 | .18 |

The packaged gallery has 120 positive vectors, three empty tote vectors, one lid vector and ten cached OV text embeddings. Check `searchdiffusion_universal/data/manifest.json` for hashes. To add a class, add annotations, a key, prompt and aliases in labels.json, and a starting threshold in pipeline.py. Rebuild the gallery and reinstall. The runtime accepts the catalog only. This avoids applying an unrelated gallery to a free-form query.

## Install inside a separate ROS 2 Humble environment

Use the host's ROS domain and CycloneDDS configuration. Confirm that the RGB topic is visible there. Keep the previous node stopped when sharing its output topics. The original YOLO package and historical launch scripts remain in the baseline branch.

Install the Humble sensor_msgs, std_msgs and vision_msgs packages, colcon and a compatible PyTorch ≥2.4 and torchvision ≥0.19 pair for your JetPack in the same Python environment. Check the pip dry run for attempted replacement of Jetson CUDA packages. Use the Python interpreter matching rclpy. From the repository root run:

```bash
source /opt/ros/humble/setup.bash
cd ros_ws
export SD_WEIGHTS=/opt/searchdiffusion/weights
pkg=src/searchdiffusion_universal
python3 -m pip install --dry-run -r "$pkg/requirements.txt"
python3 -m pip install -r "$pkg/requirements.txt"
python3 -c 'import torch, torchvision, rclpy, vision_msgs.msg; assert torch.cuda.is_available()'
PYTHONPATH="$pkg:${PYTHONPATH:-}" python3 "$pkg/tools/fetch_weights.py" "$SD_WEIGHTS"
colcon build --packages-select searchdiffusion_universal
source install/setup.bash
python3 -m unittest discover -s "$pkg/test" -v
bash run_universal.sh
```

The weight directory must contain `LibreOVDEIMm/model.safetensors` and `dinov2-small/{config.json,model.safetensors}`. Downloads are only needed once. The node checks both weight hashes, reads local weights and never downloads a model. SD_RGB changes the camera topic, SD_DEVICE defaults to cuda. This implementation uses PyTorch. Jetson CUDA package compatibility, throughput and live ROS operation still need hardware testing.

In a second terminal in the same ROS environment:

```bash
ros2 topic pub --once /searchdiffusion/target std_msgs/msg/String "{data: 'пульт'}"
ros2 topic echo --once /searchdiffusion/detections
ros2 topic hz /searchdiffusion/image_annotated
# After Ctrl+C exits the rate monitor
ros2 topic pub --once /searchdiffusion/target std_msgs/msg/String "{data: 'laptop'}"
ros2 topic pub --once /searchdiffusion/target std_msgs/msg/String "{data: 'stop'}"
```

Optional startup parameters follow the runner, for example `bash run_universal.sh -p drone_guard:=true`. This restores the older laptop size gate and 0.05 regular threshold. It rejects boxes above 8% of the frame or above 6% within two pixels of an edge. It is off by default because it can reject real close-ups. The options `-p confidence:=0.20`, `-p similarity:=0.35` and `-p margin:=0.05` override defaults. Explicit confidence also sets the recovery floor. Use decimal values.

## Local development and validation

The original 44-photo dataset and baselines remain private. From this package directory use `PYTHONPATH=.` with the original project root as DATA and a prepared weight directory as SD_WEIGHTS.

```bash
export PYTHONPATH=.:${PYTHONPATH:-}
python3 tools/build_gallery.py "$DATA" "$SD_WEIGHTS"
python3 tools/evaluate_photos.py "$DATA" "$SD_WEIGHTS" --device mps
python3 tools/smoke.py "$DATA" "$SD_WEIGHTS" --device mps
python3 -m unittest discover -s test -v
```

The builder uses dataset/annotations-44.json, results/photo-transfer-pilot/annotations-objects-44.json and the lid reference in results/rosbag-full-frame. The evaluator uses cached proposals for the specified prompts at scores ≥0.10. Each test excludes every reference from that photo, uses one-to-one IoU ≥0.5 and treats additional unmatched predictions as extra. The same 44 photos guided threshold choices. Transfer to new objects, lighting and drone footage is unverified. For an offline serialization check install rosbags and run `python3 tools/check_cdr.py /path/to/vision_msgs/msg` with the [4.1.1 definitions](https://github.com/ros-perception/vision_msgs/tree/4.1.1/vision_msgs/msg).

## Model provenance

The code follows the existing package license. Checkpoint terms remain separate. [LibreYOLO's OV-DEIM-M conversion and notices](https://huggingface.co/LibreYOLO/LibreOVDEIMm/blob/main/NOTICE) credit [OV-DEIM](https://github.com/wleilei/OV-DEIM), [MobileCLIP-B(LT)](https://huggingface.co/apple/MobileCLIP-B-LT-OpenCLIP) and DINOv3. Review the [detector weight terms](https://huggingface.co/LibreYOLO/LibreOVDEIMm/blob/main/LICENSE) and [research text encoder terms](https://huggingface.co/LibreYOLO/LibreOVDEIMm/blob/main/LICENSE_MOBILECLIP_WEIGHTS) before deployment. The visual verifier uses [DINOv2 Small](https://huggingface.co/facebook/dinov2-small). Third-party checkpoints are downloaded separately.
