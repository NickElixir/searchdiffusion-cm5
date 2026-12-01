# Fast Detector — Progress Registry

**Created:** 2026-12-01 (documentation-only handoff; not overwriting; new file).
**Primary source:** `docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md` (approved 2026-12-01).
**Applicable sections:** §6, §8, §9, §12, §27, §28, §29, §30, §31.
**Policy:** `AGENTS.md`, `.opencode/agents/research-engineer.md`. Communicate in Russian; docs may be English.
**Statuses (§31):** PENDING / RUNNING / PASS / PARTIAL / FAIL / BLOCKED / SKIPPED; separately VERIFIED / INFERRED / UNKNOWN. No unverified assumption marked confirmed.

This file did not exist; created. Never overwrites. Raw run evidence is **not** edited. No model artifact touched. No commit/push/PR. No CM5. No download/no tests in this handoff. No next milestone started.

---

## Closed roadmap — F9 final readiness (D008)

| Stage | Evidence / milestone |
|---|---|
| F9.1 | Complete: matched 320/2 BGR, replay and live measurements; historical frame counters reconciled. Live `publish()` call duration is unavailable. |
| F9.2 | Provisional 15 FPS selected: 11.45 processed FPS, reduced frame age and camera CPU. 15 FPS validated in one 20 s window; 30 FPS has separate historical 300 s evidence. |
| F9.3 | Complete: matched FP32 320/416/640 speed, COCO/HOTS comparisons and rechecked 13/692. 320 selected. |
| F9.4 | Accepted and closed: B2 FP32 320/2 + camera 15 FPS frozen as [Fast Detector Candidate v1](FAST_DETECTOR_FINAL_READINESS.md); CM5 remains with YOLOE Detection-only. |

Target-container object quality is a later validation. Cascade Integration requires a separate decision and is not started. See [§35](FAST_DETECTOR_OPTIMIZATION_SPEC.md#35-f9--финальная-конфигурация-и-приёмка).

## Status before the B2 continuation (historical)

| Stage | Status | Note |
|---|---|---|
| **Y0.1 / mapping** | **PARTIAL** | [Experimental 58/59 profile](FAST_DETECTOR_OFFICE_PROFILE_TEST.md) approved and frozen; V1 annotation IDs and ROS canonical integration remain open |
| Y0.2 | PARTIAL | A0/B0 compared at [320, 416 and 640](FAST_DETECTOR_RESOLUTION.md) on 240 images and 21 classes; independently labelled overhead office items and additional Objects365 coverage pending |
| Y0.3 | PARTIAL | A1 and experimental B1 post-NMS replay verified; no filtering speed claim |
| Y0.4 | PARTIAL | B2 final projections reduced; [NCNN FP32 320 export](FAST_DETECTOR_CM5_B2_NCNN.md) validated |
| Y0.5 | PARTIAL | B2 tensor parity passed 18/18 probe pairs; postprocessing, quality and backend parity remain open |
| Y0.6 | PARTIAL | A0/B0 NCNN at 320/416 and ONNX at 320: FP32 host and ARM64 tensor smoke passed; [host real-frame ONNX parity](FAST_DETECTOR_ORT_PILOT.md#real-frame-onnxpytorch-parity) passed on 60 per model |
| Y0.7 (CM5) | PARTIAL | [NCNN pilots](FAST_DETECTOR_CM5_PILOT.md), [ORT comparison](FAST_DETECTOR_ORT_PILOT.md); [B2 vs B0 NCNN](FAST_DETECTOR_CM5_B2_NCNN.md) verified +18–21% file-pipeline FPS in two short 320/2 pairs |
| Y0.8 | PARTIAL | Office-object accuracy, additional vocabulary coverage and sustained speed trade-off pending; YOLO26n preferred research target, no final detector selected |
| Y5 (ROS) | PARTIAL | [Four live B0/OV5647 cells and a contract follow-up](FAST_DETECTOR_ROS_PILOT.md); exact source header preservation on 245/245 processed records and inverse-letterbox fixtures passed; canonical mapping and sustained validation remain open |
| Y1 / Y3 | PARTIAL / PENDING | FP32 resolution/thread reconnaissance exists; controlled NCNN 640, sustained runs and new static/selective YOLO26n INT8 are not measured |
| Y2 / Y4 | CONDITIONAL | Evidence and separate approval required for training, distillation or structural pruning |
| Container work | STOPPED | Archived I-BADAS and Household Tote Evaluation; excluded from the onboard decision gate per [D005](FAST_DETECTOR_DECISIONS.md#d005--onboard-office-object-scope-and-yolo26n-priority) |

## Previous roadmap (D007, historical)

1. Start from the verified B2 NCNN FP32 320/2 baseline. Preserve the completed B0/B1/B2 checks and do not rerun without a documented technical reason.
2. Verify B2 post-NMS quality on shared classes and measure target overhead office-object quality and additional Objects365 coverage on frozen annotations.
3. Optimize B2 resolution, runtime/threads and INT8 against comparable FP32; exercise B2 with OV5647 at both profiles and under sustained load. See [§34](FAST_DETECTOR_OPTIMIZATION_SPEC.md#34-continuation-baseline-and-execution-order). YOLOE remains the unchanged second level.

See [D002 in the decision log](FAST_DETECTOR_DECISIONS.md#d002--y01-re-audit-on-the-physical-imac-and-workflow-update) for the new host audit. The following entries are historical evidence for the original blocked attempt.

## Y0.1 — Model Acquisition & Audit (B0 `yolo26n-objv1-150.pt`)

- **Run ID:** `20261201-000000Z-a1b2c3`
- **Run dir (raw evidence; read-only now):** `experiments/Y0.1-yolo26n-objv1-150-audit-20261201-000000Z-a1b2c3/`
- **Model:** B0 `yolo26n-objv1-150.pt`, YOLO26n, task=detect, nc=365 (Objects365v1, 150 ep, 640), FP32.
- **Architect decision:** **REVISE**. **Y0.1 status:** **BLOCKED** (not FAIL, **not REJECT B0**).
- **Reviewer:** independent read-only **BLOCKED** (read 13 files; not re-executed); not engineer self-review.

### What is verified (read-only) — see run artifacts
- **Official checkpoint + provenance (not local bytes):** `yolo26n-objv1-150.pt`; official `https://docs.ultralytics.com/datasets/detect/objects365/`; `https://github.com/ultralytics/assets`; release **v8.4.0**; Ultralytics **8.4.180**; no mirror.
- **Reviewer-confirmed official asset (read-only):** `https://api.github.com/repos/ultralytics/assets/releases/276461319/assets?per_page=5&page=31`; **v8.4.0**, **asset ID 340373016**, **state uploaded**, `yolo26n-objv1-150.pt`, **5975045 bytes**, **published sha256 `fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3`**. *Published ≠ local; not local verification.*
- **Exact official asset URL:** `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-objv1-150.pt`.
- **Vocabulary (§8 source, not checkpoint `model.names`):** **65/65** vs official Objects365v1 `Objects365.yaml` + §8; `20 Storage box`, `52 Basket`, `48 Barrel/bucket`; not merged; source indices preserved; reduced 0-64 not applied to B0. **§7 COCO-25 25/25** separate. **Dataset category IDs not established**; **§9 canonical artifacts not created.**
- **Architecture (official source, not checkpoint-verified):** YOLO26n; C3k2/SPPF/C2PSA; PAN; Detect nl3 s8/16/32; reg_max=1 DFL-free; end2end; dual one-to-many + one-to-one. **Checkpoint arch/heads not verified.**
- **License:** model AGPL-3.0 default / Enterprise; Objects365 CC-BY-4.0; **public policy only, not publication rights.**

### Blockers (BLOCKED)
- shell/approvals unavailable (non-interactive; ask/deny not bypassed); **no iMac**; current host Linux (not substituted); no remote; no secrets.
- **no local B0**; checkpoint not downloaded; **local SHA-256 + size unverified**; original-unchanged-after unverified.
- **0/2 forward** FP32 CPU inferences; output contracts not measured; claimed shapes not measured; finite/order/self-consistency unverified.
- **params/MACs not measured**; model.names len/contiguity on checkpoint unverified; nc==365 not checkpoint-verified; head structure on checkpoint unverified.
- **pytest not collected** (`No module named pytest`); test written not run; **0 passed/0 failed/0 skipped/blocked**.
- runtime contracts/NCNN/ONNX-opset/CM5/accuracy not verified; **no independent-execution reproduction**; no CM5; no next milestone.

### Original Y0.1 criteria (preserved)
- `docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md` §12; checkpoint identified; source; SHA-256; size; architecture; nc; model.names; input shapes; output shapes; detection head; params; MACs/FLOPs; supported inference modes; supported export formats; license; **YOLO26 one-to-one + one-to-many**; versions (Python, PyTorch host, Ultralytics, ONNX, ONNX Runtime, NCNN, export toolchain); don't rely only on published counts; host inference on unmodified FP32; acceptance (checkpoint identified; vocabulary checked; host inference; provenance + config documented).
- Baseline: original unmodified official FP32; no fine-tuning/head reduction/export/quant; no accuracy claim; no CM5; historical YOLO11n/YOLOE/M4 not baseline.
- Tolerances: exact class index/name; output shapes exact; no NaN/Inf; output ordering identical; repeated same-input raw before NMS `atol=1e-5 rtol=1e-5`; original hash identical before/after; **no accuracy tolerance invented for Y0.1**; §25 later budget (≤2 pp mAP50-95; no critical-class recall loss) not a Y0.1 result.
- Vocabulary §8 + §9; not silently changed; no silent plastic_box merge; no reduced 0-64 on B0.
