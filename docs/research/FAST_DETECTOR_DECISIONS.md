# Fast Detector — Decision Log

**Created:** 2026-12-01 (documentation-only; not overwriting; new file).
**Primary source:** `docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md`. **Applicable sections:** §27, §28, §29, §30, §31, §12, §6, §8, §9.
No commit/push/PR; no raw evidence edit; no code fix; no download/no tests/no CM5 in this handoff. Not final model selection.

---

## D001 — Y0.1 outcome: architect **REVISE**, Y0.1 **BLOCKED** (not REJECT B0)

- **Date:** 2026-12-01. **Stage:** Y0.1. **Architect:** research-architect.
- **Decision:** **REVISE**. **Status:** **BLOCKED**. **Not** FAIL; **not** REJECT B0; **not** PASS.
- **Run:** `experiments/Y0.1-yolo26n-objv1-150-audit-20261201-000000Z-a1b2c3/`, RUN_ID `20261201-000000Z-a1b2c3`.
- **Independent reviewer:** read-only **BLOCKED** (read 13 files; did not re-execute); not engineer self-review; not independent reproduction.
- **Original criteria retained** (`docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md` §12 + task hypothesis H1 + tolerances + preservation); nothing silently changed; no new requirement invented.

### Evidence basis (VERIFIED read-only vs UNKNOWN/BLOCKED)
- **VERIFIED official provenance (not local bytes):** checkpoint `yolo26n-objv1-150.pt`; official source `https://docs.ultralytics.com/datasets/detect/objects365/`; repo `https://github.com/ultralytics/assets`; release v8.4.0; Ultralytics 8.4.180; **exact asset** `https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-objv1-150.pt`; no mirror; Objects365v1/150/640; license AGPL-3.0/Enterprise + CC-BY-4.0 (public policy, **not publication rights**).
- **Reviewer-confirmed asset (read-only):** `https://api.github.com/repos/ultralytics/assets/releases/276461319/assets?per_page=5&page=31`; v8.4.0; **ID 340373016**; **state uploaded**; `yolo26n-objv1-150.pt`; **5975045 bytes**; **published sha256 `fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3`**; **published ≠ local**; not local verification; not original-unchanged-after.
- **Vocabulary:** §8 65/65 vs public Objects365v1 `Objects365.yaml` + §8 (not actual `model.names`); `20 Storage box`,`52 Basket`,`48 Barrel/bucket`; not merged; source indices; reduced 0-64 not applied to B0; §7 COCO-25 25/25 separate; **dataset category IDs not established**; §9 artifacts not created.
- **Architecture (official, not checkpoint-verified):** YOLO26n; detect; C3k2/SPPF/C2PSA; PAN; Detect nl3 s8/16/32; reg_max=1 DFL-free; end2end; dual one-to-many + one-to-one; class-dependent convs. **Checkpoint arch/heads not verified.**
- **NOT verified:** local B0; local SHA-256 + size; original-unchanged-after; checkpoint `model.names`==365; nc==365 on checkpoint; loaded task/scale; exact IO; one-to-one/one-to-many in checkpoint; params; MACs; **0/2 FP32 CPU forward**; shapes/order/finite/self-consistency; runtime contracts; NCNN; ONNX opset; CM5; accuracy; independent reproduction.

### Why REVISE + BLOCKED
- shell/approvals unavailable; **no iMac**; current host Linux (not substituted); no remote; no secrets; **no local B0**; no download; **pytest not collected** (`No module named pytest`); cannot satisfy §12 host inference + repeat self-consistency + hash + test; cannot produce reliable reviewable evidence.
- Blocker technique + evidence + impact + alternatives + user decision (§29). **Not** invent results. **Not** convert to PASS. **Not** REJECT B0 on this basis.
- **No** infrastructure repair beyond bounded; no second/fix loop here; documentation-only.

### Required before next Y0.1 attempt (separate package; NOT done here; NOT fixing code in this handoff)
1. **iMac verification, not Linux substitute:** identified **iMac macOS CPU FP32**; normal tool approvals (**not** bypass shell/external_directory ask/deny); shell-capable session; python3 + torch FP32 CPU + **Ultralytics 8.4.180** + **pytest 8.4.2**; no CM5; no hardware change; host id recorded.
2. **Environment record:** Python, torch, Ultralytics, ONNX, ONNX Runtime, NCNN, export toolchain; OS/arch; **CPU-only FP32**; **thread settings** (e.g. torch intra/inter + cv2); execution provider; seed; no quant/calibration.
3. **Acquire exact official checkpoint** to a **checked non-existing run-specific** path; **verify bytes + digest BEFORE deserialization** (published digest if available + independently computed; match); **local SHA-256 + size AFTER**; re-hash + prove **original unchanged**; **local recorded separately from published**; no mirror; no substitution.
4. **Checkpoint verification (not invented):** actual **model task=detect**, **model scale=n (YOLO26n)**, **head.nc==365**, **`model.names` len==365 contiguous 0-364 unique no remap**, **independent full §8 65** vs loaded `model.names`, class-dependent layers, one-to-one + one-to-many presence, strides, params + MACs measured.
5. **Protocol/test fix (separate package; not now):** in test, **CPU + FP32 + threads pinned**; verify actual model task/scale/head.nc; **independent full §8**; **compare named raw outputs before top-k** AND **separate decoded post-top-k**; **snapshot first output BEFORE second** inference (don't require both after; not self-compare); expected **shapes/order/finiteness**; **save hashes + raw results**; checkpoint preservation; **don't require `BLOCKED` for a successful package** (status reflects outcome; failure paths separate); **test preservation doesn't prove external guarantees**; no fabricated pass; can't-run → BLOCKED not skip.
6. **Two actual FP32 CPU forwards on the same fixed input** (deterministic synthetic seed recorded + SHA-256; preprocessing recorded); raw before top-k + decoded post-top-k; output ordering identical; shapes exact; finite; **`atol=1e-5 rtol=1e-5`**; not value-vs-self; no accuracy claim; no timing acceptance.
7. **Then repeated read-only review** by research-reviewer; **original criteria**; no CM5/no next milestone; **Y0.2/CM5 remain blocked until blockers removed**; not substitute iMac/Linux.

### Preservation / scope
No model modification; no derived; no export; no quant; no training; no CM5; no hardware; no dataset; no vocab change; no raw evidence edit; no code fix (this handoff); no commit/push/PR; no independent-review claim; no CM5/accuracy claim; not final architect model selection (REVISE only); Y0.1 remains BLOCKED; original FP32 + artifacts preserved.

## D002 — Y0.1 re-audit on the physical iMac and workflow update

- **2026-12-01; Y0.1 PARTIAL.** The previous `BLOCKED` run remains unchanged. The user approved combining architecture and implementation in one interactive primary session; §27 and `AGENTS.md` now reflect this, with separate read-only review and no permission changes.
- **Evidence:** `experiments/Y0.1-b0-cpu-audit-20261201T161643Z-imac/` (`SHA256SUMS`, `runtime.json`, `provenance.json`, `names.json`, `architecture.json`, `smoke.json`, input and output arrays). Linux x86_64 was the OS on the actual Apple iMac14,1 (DMI), not a different machine. The exact official 5,975,045-byte checkpoint matched the published SHA-256 `fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3` before and after the audit. All artifact checksums verified.
- **Runtime:** checkpoint has 365 classes, two head branches, 2,795,910 parameters; hook-based THOP estimate 7.4434 GFLOPs (not a timing metric). Loaded default was one-to-many, `[1,369,8400]`, despite `yaml.end2end=true`. Explicit one-to-one mode emitted `[1,300,6]`. Both raw branches and decoded top-k were saved independently for two CPU FP32 forwards; corresponding arrays had maximum absolute difference zero. Default mode was checked once, not repeated. The two older attempts remain evidence of assumption failures; they did not perform a full smoke test.
- **Vocabulary:** zero exact index/name matches across the 65 approved entries (one if case-folded); 57 labels have unique case-folded matches somewhere in the checkpoint. Eight require provenance-backed resolution: Handbag/Satchel, Bowl/Basin, Monitor/TV, Stuffed Toy, Orange/Tangerine, Other Balls, Wallet/Purse, Flask. Actual checkpoint indices include Storage box 24, Basket 41 and Barrel/bucket 44. Do not silently substitute, remove, or merge categories. `names.json` is diagnostic evidence, not the canonical mapping. Do not build B1/B2 from the specification's published indices. B0 raw evaluation can be planned independently using actual checkpoint labels and only verified mappings.
- No ONNX/NCNN export, CM5 run, or quality/throughput claim in this audit.
- **Cause of the index mismatch:** Compared the loaded order against [MMDetection v3.3.0's separate taxonomies](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/evaluation/functional/class_names.py). The checkpoint matched V1 in 363/365 positions exactly and all 365 after trimming whitespace and case-folding (`tissue `, `CD`). The approved indices describe the V2 order, with upstream spelling variants at four positions. V1/V2 order agreement does not establish semantic equivalence for the eight unresolved names.
- **Independent re-review: PARTIAL; decision REVISE, not REJECT.** Read-only inspection accepted the exact official B0 as an unfiltered FP32 baseline with native labels and an explicit head mode; B1/B2 remain blocked on the vocabulary. The reviewer did not reproduce inference or rehash artifacts. Default mode was exercised only once; ONNX/NCNN output contracts remain unverified. The working copy was hashed before and after the audit, but no separate contemporaneous post-run hash was recorded for the original `--source` file. Linux on a physical iMac meets §12's host requirement, but is not macOS as specified in the earlier D001 plan.

## D003 — Prioritize target-container recall before further speed work

The user prioritized establishing that B0 reliably recognizes `storage box` on target plastic containers before further optimization. The unfiltered B0 at 320×320 in ORT FP32 already reached about 15.0–15.5 FPS in short 4-thread CM5 file-pipeline repeats, but this is not integrated ROS throughput or the 25–30 FPS objective. Do not select or reject B0 based only on common COCO classes or FPS.

Use the [frozen Y0.2 / §25 container recall protocol](FAST_DETECTOR_CONTAINER_RECALL.md) once independently annotated target images are available, with no silent class substitutions. Consider whether observed misses come from resolution, localization, class confusion, or domain mismatch before choosing how to improve them. Additional speed optimization and camera benchmarking are deferred in priority, not removed from scope. This decision does not authorize full dataset acquisition, training, or vocabulary changes.

## D004 — Objects365 cross-version audit does not unblock B1/B2

The [eight-row audit](FAST_DETECTOR_OBJECTS365_MAPPING_AUDIT.md) confirms source indices, three literal component matches and one lexical 2→1 citrus grouping, but no verified semantic 1:1 crosswalk for the eight rows. Preserve the §8 vocabulary; do not activate an approximate mapping or launch B1/B2 pending resolution. D003 and the native B0 class 24 are unchanged.

## D005 — Onboard office-object scope and YOLO26n priority

The team lead assigned container detection and routing to the external global-camera/OpenCLIP planner. This supersedes D003 and the previous selection gate. Stop container dataset search and Household Tote Evaluation; retain all I-BADAS and household evidence. Container recall is not a selection criterion; no box detector or container fine-tuning. Keep the ROS → Fast Detector → future cascade → YOLOE Variable-N architecture, with no change to YOLOE or work on OpenCLIP.

YOLO26n Objects365 is the preferred architecture to investigate; YOLO11n remains the reference for shared office classes and performance. Choose based on overhead-object accuracy, vocabulary coverage and sustained CPU-only throughput, targeting 25–30 FPS and preferably ≥90% of similarly measured YOLO11n FPS (80–90% may be justified by quality and coverage). P0 is the [mapping proposal](FAST_DETECTOR_OBJECTS365_MAPPING_PROPOSAL.md); the infrastructure exclusions and handling of partial/unsupported categories are proposals only. No vocabulary or checkpoint was changed. Fine-tuning, distillation and structural pruning still require evidence and separate user approval.

## D006 — Approved experimental office profile

The user approved trying the proposed 58-semantic-category / 59-channel profile and completing the test. The 65-row §8 list remains the cross-version reference; the experimental profile omits the three infrastructure categories and four unsupported rows, keeps the three partial matches marked partial, and maps the two citrus channels to one canonical category. This approves the bounded B1 replay and initial B2 classification-projection parity experiment. Production mapping and use are outside this approval. No training, intermediate-layer pruning or model deployment was requested.

## D007 — B2 Fast Detector Optimization Continuation

The user replaced the initial Goal. Continue from the verified [B2 NCNN FP32 320/2 export and CM5 pair](FAST_DETECTOR_CM5_B2_NCNN.md) as the primary candidate. B0 and A0 remain references. Preserve earlier evidence; do not rerun completed checks without a documented technical reason. [§34](FAST_DETECTOR_OPTIMIZATION_SPEC.md#34-continuation-baseline-and-execution-order) defines remaining work. This is candidate prioritization, not deployment acceptance or permission to train. D005 onboard/planner responsibilities remain in force.

## D008 — Fast Detector final readiness and resource handoff

The user accepted the [B2 continuation evidence](FAST_DETECTOR_B2_CONTINUATION.md) and selected B2 NCNN FP32 as the primary Fast Detector. Approximately 10 processed ROS FPS is sufficient for provisional readiness; 25–30 FPS is a research target. The low recall of some small classes is recorded but is not a gate. Reject full/selective INT8 and stop INT8 exploration; exclude 256 px and preserve the vocabulary and reference artifacts. Follow [§35](FAST_DETECTOR_OPTIMIZATION_SPEC.md#35-f9--финальная-конфигурация-и-приёмка). Evaluate remaining target scenes later; pass CM5 to YOLOE after F9, with Cascade Integration subject to separate approval.

**F9 outcome:** adopt 320×320 / 2 threads / OV5647 `camera.yaml` 15 FPS provisionally. The matched short live pair gave 11.45 vs 9.75 processed FPS, lower p95 frame age and about 0.54 core less camera/capture CPU. Longer validation exists only for 30 FPS. Keep the 416 FP32 export as a research comparison rather than a second deployment profile. [Readiness and evidence](FAST_DETECTOR_FINAL_READINESS.md); CM5 released for YOLOE, standalone Fast Detector work closed.

**F9 acceptance:** the user fixed this configuration as **Fast Detector Candidate v1**. The independent reviewer passed candidate selection and CM5 release, with partial evidence for 15 FPS endurance. No blocking findings for F9 closure. Long-run 15 FPS stability, acceptance on real objects inside containers, and concurrent B2/YOLOE load remain unverified.
