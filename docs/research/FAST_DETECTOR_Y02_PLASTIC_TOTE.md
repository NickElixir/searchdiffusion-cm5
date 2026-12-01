# Y0.2 — Plastic tote evaluation subset

## VERIFIED — I-BADAS / KLT test subset

[I-BADAS, Araya-Martinez et al.](https://huggingface.co/datasets/moiaraya/i-badas), revision `b763bcbff9296e801d408ebade23ae0cee023373`. The pinned card declares 2,799 RGB-D images (1,360 train / 1,439 test) and also documents task-specific metadata and validation/test CSVs. The four selected official `test` scenes have 1,030 source frames combined. The benchmark uses 32 visually checked images (eight per scene), 32 annotated foreground totes, 12 clean empty, 11 dirty empty and 9 with residual contents. Two cameras (RealSense D435 and Zivid 2+ M60), two blue opaque open KLT types (`KLT_4314`, `KLT_4315`); downward and oblique downward views, varied framing, light and orientation. Set_Box scenes were not included: the two KLT types are a clearer match.

- **Access:** [individual files](https://huggingface.co/datasets/moiaraya/i-badas/tree/b763bcbff9296e801d408ebade23ae0cee023373/test), no account or API key. The frozen download is **37,841,837 bytes** (32 RGB PNGs plus 4 untouched COCO JSONs, of which the JSONs are 6,693,755 bytes). No full archive, depth, or point clouds downloaded. The screening pass additionally fetched 90 RGB candidates in total and two COCO files for the excluded scenes.
- **License conflict:** the dataset card declares **CC BY-NC 4.0**, while the original COCO files declare **CC BY 4.0** in their metadata. Use the stricter noncommercial terms for images and annotations, with attribution; clarify with authors before commercial use or relying on CC BY 4.0 alone. Dataset access and annotations are verified; consistent licensing is not.
- **GT:** original `box` (category ID `1`) is the foreground container itself, with an author bbox and COCO RLE instance mask. The mapping `box → plastic_tote` is restricted to the verified KLT scenes and specified images. Used provided boxes unchanged except for conversion from XYWH to XYXY. Other original classes denote anomalies or contents and remain in the publisher JSON, not in evaluation GT.
- **Deduplication:** sampled five candidates per condition per scene for visual inspection with GT overlays; retained frames based on visible tote rims/interior, pose, crop, illumination and context rather than detector outputs. Removed repeated compositions and unsuitable views such as visible undersides. All SHA-256 values differ; minimum all-pairs grayscale dHash64 distance is 11 bits (threshold >10). Frames still share setups and hardware; this is not 32 independent scenes.
- **Verified examples:** [empty KLT_4314](https://huggingface.co/datasets/moiaraya/i-badas/resolve/b763bcbff9296e801d408ebade23ae0cee023373/test/000001/good/rgb/00317.png), [filled KLT_4314](https://huggingface.co/datasets/moiaraya/i-badas/resolve/b763bcbff9296e801d408ebade23ae0cee023373/test/000002/anomaly/rgb/00069.png), [filled KLT_4315](https://huggingface.co/datasets/moiaraya/i-badas/resolve/b763bcbff9296e801d408ebade23ae0cee023373/test/000003/anomaly/rgb/00217.png).
- **Scope:** practical pilot for foreground tote recall, not an exhaustive detection benchmark. Some frames show unlabelled background containers; precision, FP counts, and AP are against the annotated target, not ground truth for all visible totes. No negative-only scenes, transparent totes, or verified multi-tote GT. Objects365 pretraining overlap was not independently audited.

## PARTIAL

| Candidate | Verified evidence | Unresolved |
|---|---|---|
| [A. Crate Detection Top View](https://universe.roboflow.com/akash-6geon/crate-detection-top-view), [v1 page](https://universe.roboflow.com/akash-6geon/crate-detection-top-view/dataset/1) | Three [first](https://source.roboflow.com/3dVGJwVaSYRLNZcHdZF8qblT5ox2/018BkdT7ReKhn0UVkweU/thumb.jpg), [second](https://source.roboflow.com/3dVGJwVaSYRLNZcHdZF8qblT5ox2/09RveukNAnfngnjYzdzO/thumb.jpg), [third](https://source.roboflow.com/3dVGJwVaSYRLNZcHdZF8qblT5ox2/0EAHBgw0YYX84X2j7Kfg/thumb.jpg) thumbnails show multiple blue crates from directly above. Same camera/background; high correlation. Containers sit mostly over a floor scene rather than a tabletop. | Universe v1 blocked by HTTP 403/browser challenge. `931`, `crate`, bbox, CC BY 4.0, splits, unique count, export URL/bytes and dataset-specific access requirements not independently verified. |
| [B. Robot Plastic Crate Detection](https://universe.roboflow.com/matteo-zorzetto/robot-plastic-crate-detection) | Indexed project/workspace reports 64 images, Object Detection, `plastic-crate`, CC BY 4.0 project license. | No direct export verified. [Fork documentation](https://docs.roboflow.com/datasets/universe/universe/fork-a-universe-dataset) confirms copying images **and** annotations generally; requires logged-in workspace or `project:create` API key. Not tested on this project. If Fork is unavailable, ask the author for the original export. Actual annotation records, views, examples, splits, unique count and bytes unverified. |
| [C. Collapsible Plastic Crate](https://universe.roboflow.com/ittiwat/collapsible-plastic-crate), [v1 page](https://universe.roboflow.com/ittiwat/collapsible-plastic-crate/dataset/1) | Indexed project/workspace reports 27 images, Object Detection, `collapsible-plastic-crate`, `plastic-crate`, CC BY 4.0 project license. | v1 returned 403; actual annotaton records, separate image rights, side-view predominance, examples, splits, unique count, ZIP URL/bytes and access not verified. Too small for the main benchmark even if all 27 qualify. |
| [IFCO Crate](https://universe.roboflow.com/peter-lings/ifco-crate) | Indexed listing advertises instance segmentation and CC BY 4.0. | No verified export, exact class list, counts, splits, RGB/GT examples, access, size, unique count, viewpoint or annotation provenance. |
| [crate-segmentation-sam](https://universe.roboflow.com/roboflow-dccl3/crate-segmentation-sam/dataset/1) | Indexed v1 advertises instance segmentation, CC BY 4.0 project license, train/valid/test 232/67/33. | Exact classes, examples, actual export/access/bytes, material, viewpoint, uniqueness and mask provenance unverified; do not assume masks are independent human-verified annotations. |

## UNVERIFIED or not eligible

[Plastic containers (GDP27)](https://universe.roboflow.com/gdp27/plastic-containers) was found by name (indexed Object Detection / CC BY 4.0); class list, usable count, splits, export, size, access, viewpoints and GT examples not verified. [Zzm26qzj 2000](https://platform.ultralytics.com/gilberto-brittani/datasets/zzm26qzj-2000) is an index-only warehouse lead; its original labels, rights and download not verified. [STAER warehouses](https://huggingface.co/datasets/staerrobotics/warehouses) is gated and synthetic, not a substitute for real overhead RGB. [zeredata/bin-picking](https://huggingface.co/datasets/zeredata/bin-picking) is synthetic; it does not establish suitable real tote ground truth. Previously excluded sources were not rerun or downloaded.

## Reproducibility

From the repository root, with Python and Pillow:

```bash
d=results/y02-ibadas-klt-20261201-01
python3 scripts/datasets/prepare_y02_ibadas.py --lock "$d/manifest.json" --out /tmp/opencode/y02-rebuild
```

The script checks file hashes against the manifest and recreates annotations and metadata. No predictions are used to make GT or select frames. The checkpoint verified by SHA-256 is `fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3`. Use the actual 0-based model vocabulary, not external IDs: `24 storage box`, `41 basket`, `44 barrel/bucket`. For the union, match predictions in descending confidence to the best unmatched GT at each IoU threshold. A second detection of an already matched tote does not count towards recall. Operating point: confidence ≥0.25, IoU ≥0.50; AP uses 101-point interpolation over captures with confidence ≥0.001, using IoU 0.50 and 0.50:0.05:0.95. All rates are target-only.

The network rebuild was run and its manifest matched byte-for-byte (`dd0d463ace4a51531a502122550fe7f53c59455d76f7095457d22c1b6becc05f`). The manifest links every original file and records its SHA-256, source image ID, split, license, original class and canonical class.

## Result — B0 at 640, host CPU FP32

| Policy | TP / FP / FN | Recall | Precision | Mean matched IoU | AP50 / AP50–95 |
|---|---:|---:|---:|---:|---:|
| Storage box | 0 / 0 / 32 | 0% | undefined | undefined | 0 / 0 |
| Basket | 0 / 0 / 32 | 0% | undefined | undefined | 0 / 0 |
| Barrel/bucket | 0 / 0 / 32 | 0% | undefined | undefined | 0 / 0 |
| Union | 0 / 0 / 32 | **0%** | undefined | undefined | 0 / 0 |

No allowed class reached confidence 0.25. At the capture floor, there were 90 Storage box detections (maximum confidence 0.0363, maximum IoU with the target 0.0665), zero Basket and zero Barrel/bucket. Thus simply lowering the threshold within the captured predictions cannot recover recall at IoU 0.50. The 1,688 captured detections include other classes: 24 such predictions at confidence ≥0.25 overlap a target at IoU ≥0.50 (not a one-to-one metric and not counted as hits). The proposed indices 20, 52 and 48 actually name `potted plant`, `microphone` and `tie`.

The run used the existing `capture_reference.py` B0 path with class-aware NMS (IoU 0.70, max_det 300). The config stores exact command, runtime, vocabulary and hashes. The `b0-640/predictions.jsonl` dump contains post-NMS predictions for all classes, not raw network tensors. `scored-640/metrics.json` contains the target-only metrics and `scored-640/overlays` contains all 32 labelled views (lime GT, yellow matched prediction, red unmatched candidate at the operating point). To re-score the existing capture:

```bash
python3 scripts/fast_detector/score_y02_ibadas.py "$d" "$d/b0-640" /tmp/opencode/y02-rescore
```

Decision: the three-class B0 policy is not suitable as a foreground tote proposal stage in this pilot. This is not a CM5 performance result or a conclusion about transparent, multi-tote, or other unseen scenes.

## §25 follow-up — the same 32 foreground totes at all three sizes

The existing frozen publisher annotations and image order were reused without selection changes. All **36/36** frozen source files match manifest hashes and byte counts; **32/32** converted boxes were checked directly against the matching original annotation IDs and COCO XYWH values. The dataset card's CC BY-NC 4.0 terms govern this noncommercial research comparison; no source files were republished.

CPU FP32, same B0 checkpoint, class `24 storage box` only, confidence ≥0.25, IoU ≥0.50, one-to-one matching. The existing 640 capture was scored with `evaluate_container_recall.py` without rerunning inference. Only 320 and 416 are new captures. Captured library versions, input hashes, class names and prediction settings agree across all three except input size.

| Input | Matched / GT | Recall | Diagnostic: valid-IoU class 24 at capture floor 0.001 | Diagnostic: frames with any class meeting both operating-point thresholds |
|---|---:|---:|---:|---:|
| 320×320 | 0/32 | 0% | 4/32 | 27/32 |
| 416×416 | 0/32 | 0% | 0/32 | 28/32 |
| 640×640 | 0/32 | 0% | 0/32 | 21/32 |

No class-24 prediction reached confidence 0.25 at any size. Geometrically overlapping outputs at the operating point were mostly `tv` and `cell phone`; they were not counted as hits. The diagnostics neither change thresholds nor validate threshold tuning. The test shows that increasing resolution did not recover B0 `storage box` recall on these two opaque industrial tote types. It does not estimate recall in the target OV5647 scene or establish a precision measure for unlabelled/background objects.

Evidence: `results/y02-ibadas-klt-section25-20261201-01/metrics-{320,416,640}.json` (per-image results and hashes), `error-diagnostic.json`, and `b0-{320,416}/config.json` (exact commands). The 640 source capture is `results/y02-ibadas-klt-20261201-01/b0-640/`.

[§25 evidence audit](FAST_DETECTOR_IBADAS_REVIEW.md) documents an additional check of the raw outputs and the limits of this comparison.
