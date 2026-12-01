# Y0.2 — Plastic storage container recall protocol

**Status: PARTIAL.** A narrow PACO-LVIS plastic-crate diagnostic is complete; target-domain recall remains blocked on suitable independently annotated camera views. No detector predictions were examined or used to select the protocol.

## Frozen §25 operating point

- Valid target: an independently annotated rigid, reusable plastic storage tote/container with a visible body; empty or filled, open or closed. Exclude cardboard, wood, disposable food packaging, trash cans and uncertain-material generic boxes. The reference rectangle is the supplied visible tote bounding box, or the tight rectangle of a publisher-identified tote mask, in original image pixels. Exclude crowd annotations and ambiguous target identity before freezing the manifest. Do not construct labels from pixels, assign unlabeled mask IDs by guesswork, or use B0 predictions as labels.
- Source preference: a deterministic, prediction-blind sample of up to 100 images from the official **Zoomed-Out-Tote-Transfer-Set** test partition; keep other official subsets separate. Preserve annotation IDs and archive member paths, source split, image SHA-256, license and attribution. Screen exact duplicates and log scene/near-duplicate limitations. Document that warehouses and opaque totes are not the drone/office domain. A small or single-container-design subset is diagnostic; do not infer acceptance for transparent household boxes or all camera geometries.
- B0: pinned official checkpoint, CPU FP32 host, one-to-many with external class-aware NMS (IoU 0.70, initial confidence 0.001, cap 300), native-image coordinates. Report 320, 416 and 640 separately with the same data and thresholds. Only native `storage box` (**index 24**) is a hit; do not pool `basket`, `barrel/bucket`, generic `Box`, or the V2 index.
- Match predictions scoring **≥0.25** to still-unmatched targets at **IoU ≥0.50**, descending score then stable input order, greatest IoU then lowest ground-truth index; one-to-one per image. Report matched targets / all valid targets and per-image counts. Do not infer false-positive rate from a positive-only sample or tune on the held-out data.

## Source audit

| Candidate | Verified evidence | Disposition |
|---|---|---|
| [Amazon ARMBench Segmentation](https://huggingface.co/datasets/amazon/armbench-segmentation/tree/4444a1cc2c592afc3eea2b7da63aff11328e9aea), [paper](https://arxiv.org/abs/2303.16382) | Amazon's repository lists CC BY 4.0 and three segmentation subsets; the paper describes expert `object`/`container` boxes and masks. At this revision the tiny archive is 1,564,893 bytes and contains five JPEGs, no labels. The annotated `.tar.gz` is 19,814,367,023 bytes and not random-access; Amazon's card also describes a ZIP that is not mirrored. | Best fit. Do not fetch the full archive without approval. Use an authorized ZIP URL supporting HTTP Range, or obtain a small export of matching images and original `container` annotations. |
| [Correll ARMBench repack](https://huggingface.co/datasets/correll/armbench-segmentation-mix-object-tote/tree/9f8e98c9a8bf92707484c0855c833290a1525f33) | CC BY 4.0 card; the rows API returned accessible `train` RGB/mask pairs. Five inspected viewer mask assets decoded as grayscale JPEG with varying pixel values. Card and schema expose no category mapping, original annotation IDs or source test split. | Cannot verify tote identity and original test membership from these assets; no scored frames. |
| [Roboflow Universe Box search](https://universe.roboflow.com/search?q=class%3Abox) | Search index lists a 32-image “Moving Storage Bins” project, but direct lookup returned HTTP 403. No verified export, per-project license or labels. | Do not use based only on title. |
| [TACO annotation release](https://github.com/pedropro/TACO/blob/master/data/annotations.json) | Six `Other plastic container` instances, but litter taxonomy is not reusable storage totes; release JSON has an empty licenses list, so individual image terms were not verified. | Do not replace target task with litter detection. |
| [Dataset B proxy](FAST_DETECTOR_DATASETS.md) | Open Images label `Box` is mostly packaging and cannot identify material or storage use. | Not target-container ground truth. |

When a matching annotated subset is available, make a frozen manifest and `container_annotations.json`, capture unfiltered B0 with `scripts/fast_detector/capture_reference.py` at the three declared sizes, then score each capture with `scripts/fast_detector/evaluate_container_recall.py --manifest <manifest.json> --capture <capture-dir> --out <new-metrics.json>`. The scorer verifies source and prediction hashes, annotation identity, actual B0 class and sample order. Synthetic tests validate threshold boundaries, one-to-one matching, and non-equivalence of classes 41 and 44. They are not accuracy measurements.

## PACO-LVIS independent plastic-crate diagnostic

[PACO publisher documentation](https://github.com/facebookresearch/paco/blob/main/docs/PACO_DATASET.md) describes the independently annotated object and material attributes. `prepare_paco_plastic_crates.py` reads only the official `paco_lvis_v1_test.json` member via Range (25,751,004 bytes including ZIP metadata) and downloads 22 selected individual COCO images. Selection uses source object `crate` (id 324) **and** known material `plastic` (id 51), not generic `box`. COCO per-image Creative Commons 2.0 terms and source URLs are recorded; no image redistribution. No exact ID/byte overlap with Dataset A. No training was performed; overlap with the proprietary checkpoint's pretraining image inventory is unknown.

Before any B0 prediction, visual QA excluded source image IDs `313562`, `533686`, `576549` as ambiguous (e.g. apparent pet carrier or indistinct clipped target). Original bounding boxes and annotation IDs were left unchanged. This left **19 source boxes over 19 images**. Many are small crates in market, street or cluttered views; this is not a representative overhead CM5 camera sample. Only the publisher's explicitly material-annotated positives are scored; unscored instances are not negatives.

| Input | Matched `storage box` at conf ≥0.25, IoU ≥0.50 | `storage box` with IoU ≥0.50 at the native capture floor of 0.001 (diagnostic only) |
|---|---:|---:|
| 320 | 0/19 | 10/19 |
| 416 | 0/19 | 14/19 |
| 640 | 0/19 | 14/19 |

At 640, four GT boxes overlap a prediction at the declared operating point if the class is ignored, all top-scoring as `basket`; these are **not** hits. The low-confidence overlaps suggest many misses have a score/class component, not solely localization or input size. No operating threshold was changed, and precision cannot be estimated from these positive-only labels.

Frozen manifest SHA-256 `b7a1bebe8c509ebe08340c0e13eb34ae2a3f2fb012bc666c2fefbeaa67fe9284`. Evidence: `results/fast-detector-paco-crates-b0-20261201-01/` (`metrics-{320,416,640}.json`, raw `B0-*/predictions.jsonl`, `error-diagnostic.json`). Thirteen unit tests passed. Do not select B0 or authorize training based on this narrow test. The next quality gate is an independently annotated overhead sample of reusable storage containers, preferably ARMBench transfer or real target-camera views.

## Roboflow browser follow-up

[Moving Storage Bins v1](https://universe.roboflow.com/mohamed-traore-2ekkp/moving-storage-bins/dataset/1) is accessible in the browser. Confirmed CC BY 4.0, 32 original unaugmented images, split 22/6/4 (train/validation/test), preview annotation `box`. Twelve preview images show similar high-altitude outdoor views of a site with distant red bins; this is not a suitable proxy for the target near-field indoor OV5647 view. No export was downloaded. Amazon's annotated ZIP with authorized byte-range access is still unverified; its public Hugging Face `.tar.gz` cannot be randomly accessed by ZIP member. The unannotated five-image sample is useful only for visual inspection.

## ARMBench transfer subset access check

The [official segmentation page](https://www.armbench.com/segmentation.html) describes Zoomed-Out-Tote-Transfer-Set as about 1.5 GB, 5,837 images and 43,401 annotations, with LabelMe and COCO-format split labels. The 1.5 GB figure describes the subset, not a separately verified download. The [official download page](https://www.armbench.com/data.html) points to the pinned Amazon Hub repository and offers a Data Request Form (name, email, affiliation, intended use).

| Read-only check | Result |
|---|---|
| Pinned Amazon Hub file inventory | Full 19,814,367,023-byte `.tar.gz`, 1,564,893-byte unannotated sample, license, checkpoint and documentation. No standalone annotated transfer set or ZIP. |
| Hugging Face dataset search for `zoomed-out-tote` | No results; not evidence that no other mirror exists. |
| HEAD on the documented ZIP filename at the Hub revision | HTTP 404. |
| HEAD on a candidate ZIP path in the publisher's documented S3 bucket | HTTP 403; response does not establish whether the object exists or whether an authorized URL supports Range. |

No dataset archive was downloaded or request submitted. Obtain a small publisher export (up to 100 official test JPEGs plus their original `container` annotations) or a legitimate publisher ZIP URL. For a ZIP, first verify HTTP 206 and `Content-Range` on a bounded tail request before fetching the needed members. Archive source and official test membership must be verifiable; do not score unannotated images. The §25 operating point remains unchanged.

**User decision: skip ARMBench for this research cycle.** Do not submit a request to Amazon, wait for a reply or download its full archive. Target-domain recall remains unknown; the PACO diagnostic is not a substitute. Continue independent evidence review and the final handoff without treating the missing recall as a pass or as grounds for rejecting B0 outright.

## Public alternatives to ARMBench (§§2, 11, 25)

**Status: BLOCKED on target-domain ground truth.** Screened for a real indoor downward view of reusable plastic storage boxes on a work surface and independent labels of the boxes themselves. No confirmed qualifying holdout was frozen.

| Candidate | What was verified | Disposition |
|---|---|---|
| [Trans10K-v2](https://arxiv.org/html/2101.08461v3) | The paper describes expert-traced semantic masks, including `Storage Box`. The [author loader](https://github.com/xieenze/Trans2Seg/blob/master/segmentron/data/dataloader/transparent11.py) and [palette](https://github.com/xieenze/Trans2Seg/blob/master/segmentron/utils/visualize.py) identify original class **11**, RGB **(4, 250, 7)**; the mirror table's row index `1` is not the author class ID. The [HF mirror](https://huggingface.co/datasets/rdyzakya/Trans10K-v2) serves individual test RGB/mask pairs. | The label is semantic, not instance-level or material-specific. Of 20 labelled previews, none verified both the target plastic storage object and target indoor downward view. Several masks mark product packaging, showcases or other transparent items; some potential boxes are seen obliquely. The mirror notes that its Apache-2.0 tag comes from the code repository; individual photo rights and original asset IDs were not established. |
| [ClearPose](https://github.com/opipari/ClearPose#frequently-asked-question) | Real indoor tabletop RGB; author `metadata.mat` provides instance IDs and boxes generated by the author's pose/CAD annotation workflow. | The author's material table explicitly identifies **all five** `container_1`–`container_5` objects as **glass**, not plastic. |
| [MIT–Princeton Shelf & Tote](https://3dvision.princeton.edu/projects/2016/apc), [paper](https://arxiv.org/html/1609.09475v3) | Real viewpoints around a tote; the benchmark describes manually labelled pose and segmentation for APC items placed in the tote. | The tote is scene context, not a confirmed labelled target instance. The documented bundle is 5.8 GB; no bundle fetched. |
| [TransCG](https://graspnet.net/transcg) | Real tabletop scenes and independently generated transparent-object masks, CC BY-NC-SA per the authors. Listed scene ZIPs are 13.0–15.9 GB. | A 512-byte range probe against the first Google download returned `200 text/html` without `Content-Range`. No small RGB/mask export with confirmed target material and angle was established; no archive fetched. |

### Trans10K-v2 selective-access check

The mirror's [rows endpoint](https://datasets-server.huggingface.co/rows?dataset=rdyzakya%2FTrans10K-v2&config=default&split=test&offset=0&length=1) reported 4,428 test rows. A bounded scout decoded **256** test masks (16 rows per offset, offsets `0, 275, …, 4125`, zero errors), then fetched RGB only for the **20** masks with the author palette colour above. All 20 RGB/mask pairs matched dimensions, SHA-256 and mask bounds; their retained bytes totalled **2,215,928**. Mirror revision in the asset paths: `3445e93f1e507ea6c2dd36f06badfd5e818b699f`. No archive was needed.

Visually inspected test row indices: `13, 276, 277, 284, 551, 831, 1101, 1662, 1663, 1930, 1933, 1939, 2214, 2480, 2481, 2486, 2487, 3028, 3304, 4132`. The review used the RGB images and bounds of matching mask pixels, not detector predictions. This limited scout does **not** establish that the remaining split contains no suitable images. The inspected rows were not used for scoring, and no photo or overlay was added to the repository.

The [author's V1 download page](https://xieenze.github.io/projects/TransLAB/TransLAB.html) documents public distribution but does not state photo-level usage terms. The [pinned mirror README](https://huggingface.co/datasets/rdyzakya/Trans10K-v2/blob/3445e93f1e507ea6c2dd36f06badfd5e818b699f/README.md#license-info) explicitly derives its Apache-2.0 tag from the code repository. Do not assign that tag to the photographs as verified rights for a frozen §11 manifest.

**Second bounded scout (2026-12-01).** Same pinned test split, 16 masks per offset at `125, 400, …, 4250`. Decoded 256/256 new masks (no overlap in row IDs with the first scout); fetched and visually checked 11 RGB pairs for exact opaque class colour `(4, 250, 7, 255)`. All 11 pairs passed SHA-256, source-dimension and mask-bounds checks. Total bytes of masks plus selected RGB: 3,730,302; no full archive. Reviewed test rows: `410, 690, 965, 1234, 1506, 1787, 2050, 2056, 3979, 4255, 4261`. None qualified: examples include side-view toy displays (`965`, `1787`), a pot lid (`3979`), and retail packaging (`4255`). Across the two scouts: **512 distinct mask rows, 31 reviewed RGB candidates, 0 verified qualifying frames**, and zero exact RGB collisions between the candidate batches. This is not a census of the 4,428-row split. No photo rights or target ground truth were newly established. Metadata only: `results/fast-detector-trans10k-scout-20261201-02/audit.json` (SHA-256 `a08e418c08b79f0938d8f9c367541b1f3efd1b1ee3970e266758b32efa1256e3`); photos and contact sheet were not added to the repository.

Next route: collect a small independent holdout from OV5647 or user-provided photos of the target setup. Capture distinct scenes (empty/filled, clear/opaque, multiple boxes and no-box controls); draw and check the boxes without looking at B0 outputs, then freeze order, scene IDs, annotations and hashes. The existing §25 protocol at 320/416/640 is unchanged. No B0 inference or recall estimate was produced here.
