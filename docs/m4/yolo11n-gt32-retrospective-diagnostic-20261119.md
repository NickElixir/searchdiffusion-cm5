# YOLO11n retrospective GT32 saved-raw diagnostic — 2026-11-19

## Status

One authorized bounded offline job measured COCO bbox metrics from saved
FP32 and selective-INT8 raw outputs. No model inference, ONNX Runtime session,
or CM5 run occurred. This is a retrospective 32-image COCO train2017
diagnostic—not official val2017, an unbiased/independent validation, or a
deployment result.

Actual metric review: **PASS**. Architect disposition: metrics **ACCEPTED as
valid for this diagnostic**; selective-INT8 promotion **REJECTED**. Retain the
FP32 baseline; do not retune this candidate. The earlier preservation FAIL is
not automatically reversed. The reviewer-gate JSON is an engineer-materialized
machine-readable approval record, not a cryptographic signature. Its original
artifact and hash are preserved.

## Metrics

Values are fractions. Delta is selective INT8 minus FP32; pp means percentage
points.

| Metric | FP32 | Selective INT8 | Delta (fraction) | Delta (pp) |
|---|---:|---:|---:|---:|
| AP@[.50:.95] | 0.3671032197471169 | 0.3142029212853451 | -0.0529002984617718 | -5.2900298462 |
| AP@.50 | 0.5161945285287985 | 0.4533687578885245 | -0.06282577064027406 | -6.2825770640 |
| AP@.75 | 0.3909675111008248 | 0.3055912326815082 | -0.08537627841931661 | -8.5376278419 |
| AR@100 | 0.5463405215344899 | 0.49509154881159106 | -0.0512489727228988 | -5.1248972723 |

Proposed diagnostic limit: absolute AP@[.50:.95] loss <=1 pp. Observed loss
5.2900298462 pp: **FAIL**. No confidence interval was computed; n=32.

## Ground truth and class contract

- GT SHA-256:
  `c964a623aed320d65c85e7e65df79d5d0cf15cfa63ef13baf52acb79540dce01`
- 32 images, 393 annotations, 5 crowd annotations, all 80 COCO categories
  retained; model class count/order unchanged.
- 28 categories have nonzero annotation support; 52 have zero support and AP
  is undefined (`null`), not zero. Full per-category support and AP:
  `../../results/m4/yolo11n-gt32-ap32-postreview-20261119-luna-02/per-category-support.json`.
- The other 32 OpenImages images in the mixed 64-image holdout remain without
  GT. The separate mixed 45-image set also has no GT; manual QA is blocked.
  No CLIP-derived GT, category squeezing/remapping, or new inference.
- Local image bytes were not attested against original COCO/Flickr bytes.

## Protocol, hashes, and provenance

Both stages scored saved float32 raw tensors `[1,84,8400]`: confidence
strictly `>0.001`, multilabel, classwise NMS IoU 0.7, max 30,000 candidates
and max 300 detections/image. Saved native transforms were checked; boxes
were inverse-letterboxed and clipped in native coordinates. COCO bbox
protocol: IoU 0.50:0.05:0.95, 101 recall thresholds, maxDets `[1,10,100]`,
no threshold tuning. Calibration and evaluation identities are disjoint.

| Artifact | SHA-256 |
|---|---|
| Raw chain | `4a3e268037093ee0889fb355a6e34e156a0affe357df6f44876fdc6d95d1951e` |
| FP32 model | `baf1c4449926d9e63a59ba441fd6c6727f4e8574ef89f794529a6f045aae555d` |
| Selective-INT8 model | `084859c1a91e1a06a8b0496dc80fb786999738cb3c097712e490ecc6038fc88c` |
| FP32 predictions (8,085) | `23c0ba218bb404334a973d90c9328f30a5214f3bd84e1a27512a6620e765b0df` |
| Selective-INT8 predictions (8,445) | `2453d832317d31911f6c0a27a806804dec958244deab464a809a0aaa2f8e3a44` |
| FP32 metrics JSON | `1240939b7b2a7f962f0cc17329962f3b76fb3ee59a02e4d65f5f9cd71ad297ac` |
| Selective-INT8 metrics JSON | `0fd19d1ce8ed53ed8807176eb7813743a62e735796c90b55bab4fa9486402d71` |

The full outputs, lineage, bounded-run record, per-image results and checked
SHA ledger are under
`../../results/m4/yolo11n-gt32-ap32-postreview-20261119-luna-02/`.
Exact command, UTC timestamps, stdout/stderr/exit and preflight checks:
`../../results/m4/yolo11n-gt32-ap32-preflight-20261119-luna-a12c/`.
Pre/postrun checks confirmed all 27 canonical inputs, nine dependency files,
32 selected source images and 64 paired raw files unchanged.

Runtime: Python 3.12.15, NumPy 2.2.4, Pillow 13.0.0, pycocotools 2.0.10;
ONNX Runtime 1.31.0 metadata only, no session. Offline CPU saved-output
processing only. No installation, network, model generation, quantization,
inference or CM5 activity. Supervised worker: 9.2717 s, peak sampled tree RSS
106,401,792 bytes, output 3,495,194 bytes. Limits passed: 600 s, 2 GiB RSS,
0.1 s sampling, 64 MiB output, 2 GiB free-space reserve.

## Remaining blockers

CM5 metrics remain pending. The engineer is preparing one new diagnostic CM5
benchmark; it has not run. M4 remains incomplete. Defer publication-final
report refresh until relevant metric/review streams are complete. Publication
of models, weights, annotations and dataset contents remains blocked pending
license and permission checks.

Next planning only: define preserved-baseline goals and acceptance criteria
for YOLOE, then MobileCLIP/TextHead. YOLO11s remains excluded. This report
does not authorize experiments.
