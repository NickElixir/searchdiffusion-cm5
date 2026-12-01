# Fast Detector — Experiment Registry

**Created:** 2026-12-01 (documentation-only; not overwriting; new file). **Not raw evidence; raw evidence inside run dir is not edited.**
**Primary source:** `docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md`. **Applicable sections:** §27, §28, §29, §30, §31, §32, §12, §8, §9.
**Statuses (§31):** PENDING/RUNNING/PASS/PARTIAL/FAIL/BLOCKED/SKIPPED; VERIFIED/INFERRED/UNKNOWN.

No download / no tests / no CM5 / no model change / no commit-push-PR in this handoff. Raw run-specific results preserved.

---

## Experiment record

```json
{
  "experiment_id": "Y0.1-yolo26n-objv1-150-audit",
  "run_id": "20261201-000000Z-a1b2c3",
  "milestone": "Y0.1",
  "name": "Model Acquisition & Audit",
  "spec_path": "docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md",
  "applicable_sections": ["§4","§6","§7","§8","§9","§10","§12","§25","§27","§28","§29","§30","§31","§32","§34"],
  "hypothesis": "H1 (see run Y0.1_AUDIT_REPORT.md §0; original criteria preserved)",
  "model": "yolo26n-objv1-150.pt (B0 YOLO26n Objects365-365, detect, FP32, unmodified)",
  "model_hashes": {
    "local_sha256_before": "BLOCKED",
    "local_sha256_after": "BLOCKED",
    "published_official_sha256": "fab6114e4c91cac560c849ac732c0756e0575c9195e2a7fedfa4a8d92c6253b3 (published != local; reviewer-confirmed; not local verification)",
    "published_size_bytes": 5975045,
    "official_asset": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-objv1-150.pt",
    "official_asset_api": "https://api.github.com/repos/ultralytics/assets/releases/276461319/assets?per_page=5&page=31",
    "official_asset_id": 340373016,
    "official_asset_state": "uploaded",
    "official_release_tag": "v8.4.0",
    "official_code_pin": "ultralytics==8.4.180"
  },
  "dataset_manifest": "synthetic smoke + no dataset; no evaluation split; no calibration; no dataset downloaded; official Objects365v1 only as model training provenance (not evaluated)",
  "seed": "synthetic seed 0 (planned; not executed); no training",
  "preprocessing": "letterbox 640 square rect=False / BGR->RGB /255 / no EXIF; raw NCHW FP32 path; not executed",
  "postprocessing": "record raw before top-k AND separate decoded post-top-k; one-to-many+NMS vs one-to-one NMS-free not assumed equal; not executed",
  "runtime_versions": "run runtime_versions.json (Linux x86_64; Py3.12.15; torch2.9.1+cpu; Ultralytics8.4.180; ONNX1.23.2; ORT1.31.0; NCNN not installed/UNKNOWN; not CM5; not iMac; not executed)",
  "onnx_opset": "UNKNOWN/not applicable (no ONNX/export)",
  "execution_provider": "n/a; would be torch CPU / CPUExecutionProvider; no GPU; no CM5",
  "thread_settings": "not fixed smoke; not acceptance timing; not measured",
  "quantization": "none", "calibration": "none/not applicable", "precision": "FP32 preserved",
  "numerical_tolerances": {"atol": 1e-5, "rtol": 1e-5, "shapes": "exact", "ordering": "identical", "finite": true, "original_hash_unchanged": true, "accuracy_tolerance_invented": false},
  "config": "no model config change; no derived model; no export; no NCNN; FP32; host; not CM5",
  "test_results": "test_results.json; pytest NOT collected (No module named pytest); 0 passed/0 failed/0 skipped/blocked; written not run",
  "raw_metrics_locations": "raw/ (BLOCKED.md); no raw outputs; no timing; no accuracy",
  "raw_results_path": "experiments/Y0.1-yolo26n-objv1-150-audit-20261201-000000Z-a1b2c3/raw/",
  "evidence_paths": "experiments/Y0.1-yolo26n-objv1-150-audit-20261201-000000Z-a1b2c3/ (13 reviewed + registry docs + this handoff)",
  "predictions": "none; no inference; no accuracy",
  "conclusions": "official provenance VERIFIED read-only; §8/§7 source vocab VERIFIED; checkpoint-byte + inference + runtime + params/MACs UNKNOWN/BLOCKED; not PASS",
  "status": "BLOCKED",
  "architect_decision": "REVISE",
  "reviewer_verdict": "BLOCKED (independent read-only; not re-executed; not REJECT B0)",
  "no_claims": ["CM5", "hardware", "accuracy", "speedup", "model.names checkpoint match", "params", "MACs", "runtime contract", "independent review", "publication rights"]
}
```

## Per-artifact evidence (inside run dir)
`Y0.1_AUDIT_REPORT.md`, `checkpoint_inventory.json`, `runtime_versions.json`, `model_architecture.json`, `objects365_65_mapping_check.json`, `coco25_mapping_check.json`, `inference_smoke.json`, `provenance_official_source.json`, `SHA256SUMS`, `git_state.txt`, `commands.txt`, `test_results.json`, `tests/test_y01_checkpoint_audit.py`, `raw/BLOCKED.md`. Git revision `788cc170faaffb7ca4efa0bab8360245bbdf5ebc`, dirty, branch `feature/ros2-yolo11n-perception`. Exact commands in `commands.txt`. No protected artifact touched.

## Preserved historical (not baselines for B0)
A0 `results/fast-detector-a0-a-pytorch-20261201-01/`, `docs/research/FAST_DETECTOR_A0_BASELINE.md`, `scripts/fast_detector/*`, `tests/fast_detector/*`, M4 registry/reports; YOLO11n/YOLOE artifacts; not re-run; not evidence for YOLO26.
