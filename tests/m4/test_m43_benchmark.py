"""Synthetic M4.3 contracts; no model, runtime session, remote access or benchmark."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.m4.m43_benchmark import (
    POSTPROCESS_CONTRACT,
    compare_detections,
    ordered_image_manifest,
    paired_block_summary,
    create_cpu_session,
    run_dataset_pass,
    run_quality_capture_pass,
    save_raw_archive,
    tensor_error,
    validate_benchmark_config,
    validate_detector_tensors,
    vocabulary_snapshot,
    write_json_exclusive,
)


class M43BenchmarkTests(unittest.TestCase):
    def test_immutable_ordered_vocabulary_and_detector_shapes(self):
        original = np.zeros((1, 2, 512), dtype=np.float32)
        names, frozen = vocabulary_snapshot(("chair", "desk"), original)
        original[0, 0, 0] = 3
        self.assertEqual(names, ("chair", "desk"))
        self.assertEqual(float(frozen[0, 0, 0]), 0.0)
        with self.assertRaises(ValueError):
            frozen.setflags(write=True)
        self.assertEqual(validate_detector_tensors(
            np.zeros((1, 38, 8400), np.float32),
            np.zeros((1, 32, 160, 160), np.float32), 2,
        )[0].shape, (1, 38, 8400))
        with self.assertRaises(ValueError):
            vocabulary_snapshot(("chair", "chair"), np.zeros((1, 2, 512), np.float32))
        with self.assertRaises(ValueError):
            validate_detector_tensors(np.zeros((1, 38, 8400), np.float64),
                                      np.zeros((1, 32, 160, 160), np.float32), 2)

    def test_strict_parity_and_descriptive_added_lost_matching(self):
        ref = [{"class_id": 1, "confidence": .7, "bbox_xyxy": [0, 0, 10, 10]}]
        same = [{"class_id": 1, "confidence": .7, "bbox_xyxy": [0, 0, 10, 10]}]
        mask = np.ones((1, 4, 4), dtype=bool)
        passed = compare_detections(ref, same, mask, mask.copy(), class_count=3)
        self.assertTrue(passed["strict_screen_pass"])
        changed = [{"class_id": 1, "confidence": .7, "bbox_xyxy": [0, 0, 10, 10]},
                   {"class_id": 2, "confidence": .5, "bbox_xyxy": [20, 20, 30, 30]}]
        report = compare_detections(ref, changed, mask, np.concatenate(
            (mask, np.zeros_like(mask)), axis=0), class_count=3)
        self.assertFalse(report["strict_screen_pass"])
        self.assertEqual(report["added_count"], 1)
        self.assertEqual(report["lost_count"], 0)
        self.assertEqual(report["candidate_count"], 2)

    def test_strict_comparator_shape_class_range_and_finiteness(self):
        ref = [{"class_id": 0, "confidence": .5, "bbox_xyxy": [1000., 1., 1010., 11.]}]
        mask = np.ones((1, 2, 2), dtype=bool)
        def compare(candidate):
            return compare_detections(ref, candidate, mask, mask.copy(), class_count=2)

        # np.isclose(candidate, reference) uses the declared reference-relative tolerance.
        close = [{"class_id": 0, "confidence": .5, "bbox_xyxy": [1000.10, 1., 1010.10, 11.]}]
        self.assertTrue(compare(close)["boxes_scores_within_fp32_tolerance"])
        outside = [{"class_id": 0, "confidence": .5, "bbox_xyxy": [1000.12, 1., 1010.12, 11.]}]
        self.assertFalse(compare(outside)["boxes_scores_within_fp32_tolerance"])
        for bad in (
            [{"class_id": 0, "confidence": .5, "bbox_xyxy": [0., 1., 2.]}],
            [{"class_id": 0.5, "confidence": .5, "bbox_xyxy": [0., 1., 2., 3.]}],
            [{"class_id": -1, "confidence": .5, "bbox_xyxy": [0., 1., 2., 3.]}],
            [{"class_id": 2, "confidence": .5, "bbox_xyxy": [0., 1., 2., 3.]}],
            [{"class_id": 0, "confidence": np.nan, "bbox_xyxy": [0., 1., 2., 3.]}],
            [{"class_id": 0, "confidence": .5, "bbox_xyxy": [0., 1., np.inf, 3.]}],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare(bad)
        empty = compare_detections([], [], np.empty((0, 2, 2), bool),
                                   np.empty((0, 2, 2), bool), class_count=2)
        self.assertTrue(empty["strict_screen_pass"])
        self.assertEqual(empty["added_count"], 0)
        self.assertEqual(empty["lost_count"], 0)
        with self.assertRaises(ValueError):
            compare_detections([], [], np.empty((0, 2, 2), bool),
                               np.empty((0, 2, 2), bool), class_count=0)

    def test_tensor_error_descriptive_only(self):
        report = tensor_error(np.array([0., 2.]), np.array([1., 2.]))
        self.assertEqual(report["max_absolute_error"], 1.)
        self.assertEqual(report["mean_absolute_error"], .5)
        self.assertEqual(report["max_relative_error"], .5)
        self.assertIsNone(tensor_error(np.zeros(1), np.ones(1))["max_relative_error"])
        self.assertTrue(report["descriptive_only"])
        with self.assertRaises(ValueError):
            tensor_error(np.zeros(2), np.zeros(3))

    def test_raw_artifacts_and_manifest_are_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "a.jpg"
            image.write_bytes(b"synthetic")
            self.assertEqual(ordered_image_manifest([image])[0]["filename"], "a.jpg")
            target = root / "raw.npz"
            digest = save_raw_archive(target, predictions={"pred_0": np.zeros((1, 2))},
                                      prototypes={"proto_0": np.ones((1, 2))})
            self.assertEqual(len(digest), 64)
            with np.load(target, allow_pickle=False) as archive:
                self.assertEqual(set(archive.files), {"pred_0", "proto_0"})
            with self.assertRaises(FileExistsError):
                save_raw_archive(target, predictions={}, prototypes={})
            collision = root / "collision.npz"
            with self.assertRaisesRegex(ValueError, "Duplicate tensor keys"):
                save_raw_archive(collision, predictions={"x": np.zeros(1)},
                                 prototypes={"x": np.ones(1)})
            self.assertFalse(collision.exists())
            report = root / "report.json"
            write_json_exclusive(report, {"ok": True})
            with self.assertRaises(FileExistsError):
                write_json_exclusive(report, {"ok": False})

    def test_config_and_single_session_n_sequence_warmups_and_feeds(self):
        for key in ("input_size", "confidence_threshold", "nms_iou_threshold",
                    "max_detections", "provider", "optimization",
                    "intra_op_threads", "inter_op_threads"):
            config = {**POSTPROCESS_CONTRACT, "profiling": False}
            config[key] = None
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_benchmark_config(config)
        validate_benchmark_config({**POSTPROCESS_CONTRACT, "profiling": False})
        with self.assertRaisesRegex(ValueError, "profiling"):
            validate_benchmark_config({**POSTPROCESS_CONTRACT, "profiling": True})

    def test_session_factory_sets_actual_cpu_options_and_rejects_fallback(self):
        import onnxruntime as ort
        class Options:
            def __init__(self):
                self.intra_op_num_threads = None
                self.inter_op_num_threads = None
                self.graph_optimization_level = None
        class Session:
            def __init__(self, providers):
                self.providers = providers
            def get_providers(self):
                return self.providers
        with mock.patch.object(ort, "SessionOptions", Options), \
             mock.patch.object(ort, "InferenceSession", return_value=Session(["CPUExecutionProvider"])) as factory:
            session, init_ms = create_cpu_session("fp32.onnx")
        self.assertEqual(session.get_providers(), ["CPUExecutionProvider"])
        self.assertGreaterEqual(init_ms, 0.)
        options = factory.call_args.kwargs["sess_options"]
        self.assertEqual(options.intra_op_num_threads, 2)
        self.assertEqual(options.inter_op_num_threads, 1)
        self.assertEqual(options.graph_optimization_level, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        with mock.patch.object(ort, "SessionOptions", Options), \
             mock.patch.object(ort, "InferenceSession", return_value=Session(["AzureExecutionProvider"])):
            with self.assertRaisesRegex(RuntimeError, "Unexpected execution providers"):
                create_cpu_session("fp32.onnx")

        class FakeSession:
            def __init__(self):
                self.feeds = []
            def run(self, _outputs, feed):
                self.feeds.append(feed)
                n = feed["text_embeddings"].shape[1]
                return (np.zeros((1, 36 + n, 8400), np.float32),
                        np.zeros((1, 32, 160, 160), np.float32))

        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "one.jpg"
            image_path.write_bytes(b"fake-image")
            session = FakeSession()
            names = tuple(f"class-{i}" for i in range(7))
            embeddings = np.arange(7 * 512, dtype=np.float32).reshape(1, 7, 512)
            preprocess_calls, mask_calls = [], []
            def nms(_pred, n):
                self.assertIn(n, (1, 2, 7))
                return (np.empty((0, 4), np.float32), np.empty((0, 32), np.float32),
                        np.empty((0,), np.int64), np.empty((0,), np.float32))
            def masks(_coeff, _proto, _boxes):
                mask_calls.append(1)
                return np.empty((0, 640, 640), bool)
            for n in (7, 2, 1, 2):
                result = run_dataset_pass(
                    session, [image_path], names, embeddings, n,
                    image_reader=lambda _path: np.zeros((8, 8, 3), np.uint8),
                    preprocess_fn=lambda frame: preprocess_calls.append(frame) or
                    np.zeros((1, 3, 640, 640), np.float32),
                    nms_fn=nms, masks_fn=masks,
                )
                self.assertNotIn("raw_predictions", result)
                self.assertNotIn("packed_masks", result)
                self.assertEqual(len(result["rows"]), 1)
                self.assertIn("elapsed_pipeline_ms", result["rows"][0])
                self.assertIn("not a sampled peak RSS", result["rss_note"])
            self.assertEqual(len(session.feeds), 24)  # 5 warmups + 1 timed input for each N.
            self.assertEqual([feed["text_embeddings"].shape[1] for feed in session.feeds],
                             [7] * 6 + [2] * 6 + [1] * 6 + [2] * 6)
            self.assertEqual(len(mask_calls), 4)
            class FailedSession:
                def run(self, *_args, **_kwargs):
                    raise RuntimeError("synthetic session failure")
            with self.assertRaisesRegex(RuntimeError, "synthetic session failure"):
                run_dataset_pass(
                    FailedSession(), [image_path], names, embeddings, 1,
                    image_reader=lambda _path: np.zeros((8, 8, 3), np.uint8),
                    preprocess_fn=lambda _frame: np.zeros((1, 3, 640, 640), np.float32),
                )

    def test_quality_capture_is_separate_and_not_timed(self):
        class FakeSession:
            def __init__(self):
                self.feeds = []
            def run(self, _outputs, feed):
                self.feeds.append(feed)
                n = feed["text_embeddings"].shape[1]
                return (np.zeros((1, 36 + n, 8400), np.float32),
                        np.zeros((1, 32, 160, 160), np.float32))

        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "one.jpg"
            image_path.write_bytes(b"fake-image")
            session = FakeSession()
            result = run_quality_capture_pass(
                session, [image_path], ["chair"], np.zeros((1, 1, 512), np.float32), 1,
                image_reader=lambda _path: np.zeros((8, 8, 3), np.uint8),
                preprocess_fn=lambda _frame: np.zeros((1, 3, 640, 640), np.float32),
                nms_fn=lambda _pred, n: (
                    np.empty((0, 4), np.float32), np.empty((0, 32), np.float32),
                    np.empty((0,), np.int64), np.empty((0,), np.float32)),
                masks_fn=lambda _coeff, _proto, _boxes: np.empty((0, 640, 640), bool),
            )
            self.assertIn("pred_0000", result["raw_predictions"])
            self.assertIn("proto_0000", result["raw_prototypes"])
            self.assertIn("mask_0000", result["packed_masks"])
            self.assertNotIn("model_only_ms", result["rows"][0])
            self.assertIn("untimed", result["timing_note"])
            self.assertEqual(len(session.feeds), 1)

    def test_paired_block_screen_is_bounded(self):
        fp = np.full((3, 45), 100., dtype=np.float64)
        candidate = np.full((3, 45), 89., dtype=np.float64)
        result = paired_block_summary(fp, candidate)
        self.assertTrue(result["provisional_advance_screen"])
        self.assertEqual(result["block_median_candidate_to_fp32_ratios"], [.89] * 3)
        self.assertIn("not a confidence interval", result["caveat"])
        with self.assertRaises(ValueError):
            paired_block_summary(np.ones((2, 45)), np.ones((2, 45)))


if __name__ == "__main__":
    unittest.main()
