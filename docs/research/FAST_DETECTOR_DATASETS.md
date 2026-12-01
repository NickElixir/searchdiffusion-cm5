# Fast Detector — evaluation data handoff (2026-12-01)

Applies to [specification §11](FAST_DETECTOR_OPTIMIZATION_SPEC.md#11-подготовка-новых-evaluation-datasets). Data preparation only; no model, accuracy, CM5, or ROS claim.

| Set | State | Repository-local manifest | SHA-256 |
|---|---|---|---|
| A | Prepared: 240 COCO val2017 images, 2,933 original box annotations | `results/fast-detector-dataset-a-coco-val2017-20261201-01/manifest.json` | `23f6c9934997cad65bdf8b3d273607618adc4e333a64f2b8d6b77dd8f4393a22` |
| B | PARTIAL: 131 Open Images validation images; 68 with a generic `Box` annotation, 63 selected for office-object labels | `results/fast-detector-dataset-b-curated-20261201-01/manifest.json` | `8e1a31e67c73bf9d36b8d5a0d47721218fafbf645ea61b5afc94a0e70161e991` |
| C | Frozen: 100 images, fixed order; 60 A, 25 B box, 15 B office | `results/fast-detector-dataset-c-20261201-01/manifest.json` | `e7429d1e84265e8aea45e79f99dae593c5907e481ffa0abeb05807c6c9fb7919` |
| D | PENDING: separate calibration set when configuration is selected | — | — |

## What is verified

- **A:** The official annotation archive was read via HTTP Range. Exactly 6,529,779 archive bytes were transferred to obtain `annotations/instances_val2017.json`; only 240 image objects were fetched. Per-image license and attribution are in the manifest. Each of the 25 approved COCO classes has at least eight selected images with non-crowd instances and at least eight with small non-crowd instances (official annotation area `<1024` pixels²). Selection used only source annotations, not predictions. This stratified subset is neither an estimate of full-COCO performance nor an independent development holdout for model selection.
- **B:** Official Open Images validation bounding-box annotations from the existing local FiftyOne metadata and individual images from the public Open Images bucket. Seven overlaps with historical artifacts were excluded by exact byte hash and/or Open Images source ID. The complete acquisition `-01` and subsequent incomplete acquisition directories remain untouched; final B was derived offline from `-01` after `-02` encountered an MPO image and `-03` a TLS EOF.
- **A/B/C:** Recomputed every image SHA-256, decoded and checked A/B dimensions, verified A/B annotation hashes, and verified C copy hashes. A and B have no equal image SHA-256 values with each other or the specified fixed 45-image, proposed holdout-64, and historical calibration-selection manifests. A similarity screen using 64-bit dHash (EXIF-transposed, grayscale, 9×8 Lanczos; Hamming distance ≤4) flagged no pairs within A, within B, or between A and B. This is not proof of scene independence. C intentionally overlaps A and B and must never be used for calibration.
- Four dataset-preparation unit tests passed (`PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests/fast_detector -v`).

## B is not valid ground truth for target-domain container recall

A thumbnail screen of the 68 `Box`-positive images showed many cardboard packages, retail packaging, and wooden boxes or chests. The upstream `Box` label does not specify material, whether contents can be observed, or overhead view. It is not equivalent to `Storage box`, `Basket`, `Barrel/bucket`, or the mission's plastic-container definition. For this proxy, report those three model categories separately against generic positives if useful, with explicit mismatch caveats. Use Open Images annotation flags in any positive-only analysis and do not infer negatives from missing labels. Do not mix B with COCO metrics or report it as evidence of acceptable plastic-container recall. A suitable externally annotated real-world plastic-container subset remains outstanding.

## Reproduction

Run from the research worktree. Outputs must be fresh directories; replace `repro-01` with a unique run ID. Public image bytes may disappear upstream; compare all hashes rather than silently accepting changed bytes. Do not publish images without checking their individual terms.

```bash
set -e
prior=(
  --historical results/m4/yolo11n-local45-prep-20261116-luna-02/evaluation45-manifest.json
  --historical results/m4/yolo11n-selective-prep-20261118-luna-01/proposed-holdout64-manifest.json
  --historical results/m4/yolo11n-local45-int8-prep-20261118-luna-07/calibration-selection.json
)
python3 scripts/datasets/prepare_fast_detector_coco.py --count 240 --seed 20261201 \
  --out results/fast-detector-dataset-a-repro-01
python3 scripts/datasets/prepare_fast_detector_openimages.py \
  --source "$HOME/fiftyone/open-images-v7/validation" --seed 20261201 \
  --out results/fast-detector-dataset-b-acquisition-repro-01
python3 scripts/datasets/curate_fast_detector_openimages.py \
  --source results/fast-detector-dataset-b-acquisition-repro-01 \
  --out results/fast-detector-dataset-b-curated-repro-01 "${prior[@]}"
python3 scripts/datasets/freeze_fast_detector_performance.py \
  --a results/fast-detector-dataset-a-repro-01/manifest.json \
  --b results/fast-detector-dataset-b-curated-repro-01/manifest.json \
  --out results/fast-detector-dataset-c-repro-01 "${prior[@]}"
```

Different output path strings in metadata can change manifest hashes. Match source IDs, ordered image hashes and annotation hashes for substance. B tooling requires Pillow; the successful runs used Python 3.14 and Pillow 12.1.1.
