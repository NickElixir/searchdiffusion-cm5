"""Synthetic host-mock tests: stdlib only; never imports or requires NCNN."""
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.yolo11n.controlled_ncnn_baseline import (
    BlockedConfiguration,
    OPTION_CONTRACT,
    configure_and_read_options,
    latency_summary,
    process_one_image,
    read_and_validate_options,
    run_baseline,
    validate_detections,
    validate_expected_image_manifest,
    validate_output_matrix,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FakeArray:
    shape = (84, 1)
    dtype = "float32"
    nbytes = 336

    @property
    def flat(self):
        return iter([0.0] * 84)


class FakeFinite:
    def all(self):
        return True


class FakeOption:
    def __init__(self):
        for name, value in OPTION_CONTRACT.items():
            setattr(self, name, not value if type(value) is bool else 1)


class FakeExtractor:
    def __init__(self, net):
        self.net = net

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def input(self, name, mat):
        self.net.inputs.append((name, mat.value))
        return self.net.input_code

    def extract(self, name):
        self.net.outputs.append(name)
        self.net.extract_calls += 1
        return self.net.extract_code, FakeArray()


class FakeMat:
    def __init__(self, value):
        self.value = value

    def clone(self):
        return self


class FakeNet:
    def __init__(self, *, load_param_code=0, load_model_code=0,
                 mutate_options=False, input_code=0, extract_code=0):
        self.opt = FakeOption()
        self.load_param_code = load_param_code
        self.load_model_code = load_model_code
        self.mutate_options = mutate_options
        self.param_calls = []
        self.model_calls = []
        self.inputs = []
        self.outputs = []
        self.extract_calls = 0
        self.input_code = input_code
        self.extract_code = extract_code

    def load_param(self, path):
        self.param_calls.append(path)
        if self.mutate_options:
            self.opt.use_fp16_storage = not OPTION_CONTRACT["use_fp16_storage"]
        return self.load_param_code

    def load_model(self, path):
        self.model_calls.append(path)
        return self.load_model_code

    def create_extractor(self):
        return FakeExtractor(self)


class FakeNCNN:
    __version__ = "mock-ncnn"
    NetClass = FakeNet

    def __init__(self, **net_kwargs):
        self.net_kwargs = net_kwargs
        self.nets = []

    def Net(self):
        net = self.NetClass(**self.net_kwargs)
        self.nets.append(net)
        return net

    Mat = FakeMat


class FakeNumpy:
    __version__ = "mock-numpy"
    float32 = "float32"

    def __init__(self):
        self.zero_calls = []
        self.archive_calls = 0

    def zeros(self, shape, dtype):
        self.zero_calls.append((shape, dtype))
        return {"shape": shape, "dtype": dtype, "values": "all-zero"}

    @staticmethod
    def asarray(value):
        return value

    @staticmethod
    def isfinite(_value):
        return FakeFinite()

    def savez_compressed(self, stream, **arrays):
        self.archive_calls += 1
        stream.write(b"mock-npz")


class FakeImage:
    __version__ = "mock-pillow"
    size = (100, 80)

    def __init__(self, path=None, *, fail=False):
        self.path = path
        self.fail = fail
        self.loaded = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def load(self):
        if self.fail:
            raise OSError("corrupt image")
        self.loaded = True

    def convert(self, mode):
        if mode != "RGB":
            raise AssertionError(mode)
        return self

    @classmethod
    def open(cls, path):
        return cls(path, fail=Path(path).name.startswith("corrupt"))


class StepClock:
    def __init__(self, step=0.001):
        self.value = 0.0
        self.step = step

    def __call__(self):
        self.value += self.step
        return self.value


class MockTests(unittest.TestCase):
    def test_options_are_explicit_and_unsupported_option_blocks(self):
        net = FakeNet()
        actual = configure_and_read_options(net)
        self.assertEqual(actual, OPTION_CONTRACT)
        self.assertEqual(read_and_validate_options(net), OPTION_CONTRACT)

        class Unsupported:
            __slots__ = ("num_threads",)
            def __init__(self):
                self.num_threads = 4

        broken = type("Net", (), {"opt": Unsupported()})()
        with self.assertRaises(BlockedConfiguration):
            configure_and_read_options(broken)

    def test_option_drift_after_load_is_blocked(self):
        net = FakeNet(mutate_options=True)
        configure_and_read_options(net)
        net.load_param("ignored")
        with self.assertRaises(BlockedConfiguration):
            read_and_validate_options(net)

    def test_output_matrix_rejects_wrong_shape_dtype_and_nonfinite(self):
        self.assertEqual(validate_output_matrix(FakeArray())["shape"], [84, 1])

        class WrongShape(FakeArray):
            shape = (1, 84)
        with self.assertRaisesRegex(ValueError, "shape"):
            validate_output_matrix(WrongShape())

        class WrongDtype(FakeArray):
            dtype = "float16"
        with self.assertRaisesRegex(ValueError, "float32"):
            validate_output_matrix(WrongDtype())

        class HasNonfinite(FakeArray):
            @property
            def flat(self):
                return iter([math.nan])
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            validate_output_matrix(HasNonfinite())

        with self.assertRaisesRegex(ValueError, "nonfinite"):
            validate_output_matrix(FakeArray(), finite_check=lambda _: False)

    def test_detection_contract_and_failure_paths(self):
        good = validate_detections([([0, 1, 50, 79], 0.75, 56)], (100, 80))
        self.assertEqual(good[0]["class_id"], 56)
        bad_rows = [
            [([0, 0, math.inf, 1], 0.2, 0)],
            [([0, 0, 1, 1], math.nan, 0)],
            [([0, 0, 1, 1], 0.2, 80)],
            [([2, 0, 1, 1], 0.2, 0)],
            [([0, 0, 1, 1], 1.1, 0)],
        ]
        for detections in bad_rows:
            with self.subTest(detections=detections):
                with self.assertRaises(ValueError):
                    validate_detections(detections, (100, 80))
        self.assertEqual(validate_detections([], (100, 80)), [])

    def test_percentiles_linear_and_nearest_rank_are_distinguished(self):
        stats = latency_summary([1, 2, 3, 4, 5])
        self.assertEqual(stats["count"], 5)
        self.assertEqual(stats["p95_linear"], 4.8)
        self.assertEqual(stats["p95_nearest_rank"], 5)
        self.assertAlmostEqual(stats["population_stddev"], math.sqrt(2))
        self.assertEqual(stats["minimum"], 1)
        self.assertEqual(stats["maximum"], 5)
        with self.assertRaises(ValueError):
            latency_summary([])
        with self.assertRaises(ValueError):
            latency_summary([math.inf])

    def test_image_manifest_orders_hashes_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b = root / "b.jpg"
            a = root / "a.jpg"
            b.write_bytes(b"b")
            a.write_bytes(b"a")
            expected = [
                {"filename": "a.jpg", "sha256": digest(a)},
                {"filename": "b.jpg", "sha256": digest(b)},
            ]
            rows = validate_expected_image_manifest(
                [b, a], expected, expected_count=2,
            )
            self.assertEqual([row["filename"] for row in rows], ["a.jpg", "b.jpg"])
            with self.assertRaisesRegex(ValueError, "mismatch"):
                validate_expected_image_manifest(
                    [a, b], [{**expected[0], "sha256": "0" * 64}, expected[1]],
                    expected_count=2,
                )
            with self.assertRaisesRegex(ValueError, "Expected 2"):
                validate_expected_image_manifest([a], expected, expected_count=2)

    def test_timer_boundaries_and_validation_inside_pipeline_interval(self):
        events = []
        clock = StepClock()
        def preprocess(_path):
            events.append("preprocess")
            return FakeImage(), "tensor", 1.0, 0, 0
        def infer(_tensor):
            events.append("infer")
            return FakeArray()
        def convert(output):
            events.append("convert")
            return output
        def decode(*_args):
            events.append("decode")
            return [([0, 0, 10, 10], 0.5, 0)]
        row = process_one_image(
            Path("image.jpg"), preprocess=preprocess, infer=infer,
            output_to_array=convert, decode=decode, clock=clock,
        )
        self.assertEqual(events, ["preprocess", "infer", "convert", "decode"])
        self.assertAlmostEqual(row["inference_ms"], 1.0)
        self.assertAlmostEqual(row["processing_ms"], 3.0)
        self.assertIs(row["raw_output"], row["inference_result"])

    def _fixture(self, root, count=45):
        model = root / "model"
        images = root / "images"
        output_parent = root / "runs"
        model.mkdir()
        images.mkdir()
        output_parent.mkdir()
        model_files = {
            "param": model / "model.ncnn.param",
            "bin": model / "model.ncnn.bin",
            "metadata": model / "metadata.yaml",
        }
        for name, path in model_files.items():
            path.write_bytes(("fixture-" + name).encode())
        paths = []
        for index in reversed(range(count)):
            path = images / f"img-{index:02d}.jpg"
            path.write_bytes(f"image-{index}".encode())
            paths.append(path)
        ordered = sorted(paths, key=lambda path: path.name)
        expected = {"images": [
            {"filename": path.name, "sha256": digest(path)} for path in ordered
        ]}
        manifest = root / "expected-images.json"
        manifest.write_text(json.dumps(expected))
        model_hashes = {name: digest(path) for name, path in model_files.items()}
        return model, images, manifest, output_parent, model_hashes, ordered

    @staticmethod
    def _fake_letterbox(image, size):
        if size != 640:
            raise AssertionError(size)
        return {"shape": (3, size, size)}, 1.0, 0, 0

    @staticmethod
    def _fake_decode(_array, _scale, _left, _top, _image_size):
        return [([0, 0, 10, 10], 0.5, 56)]

    def test_full_mock_pass_zero_warmup_45_sorted_images_48_calls_raw_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, images, manifest, out_parent, hashes, ordered = self._fixture(root)
            ncnn = FakeNCNN()
            numpy = FakeNumpy()
            out = out_parent / "new-run"
            rc = run_baseline(
                model_dir=model, images_dir=images, expected_images_path=manifest,
                output_dir=out, repo_root=root, ncnn_module=ncnn,
                numpy_module=numpy, pil_image_module=FakeImage,
                letterbox=self._fake_letterbox, decode=self._fake_decode,
                clock=StepClock(), min_free_bytes=0, expected_model_hashes=hashes,
                expected_image_helper_sha256=digest(Path(__file__)),
            )
            self.assertEqual(rc, 0)
            result = json.loads((out / "run.json").read_text())
            self.assertEqual(result["status"], "completed_unreviewed")
            self.assertEqual(result["forward_calls_expected"], 48)
            self.assertEqual(result["warmup_model_ms"], [1.0, 1.0, 1.0])
            self.assertEqual(numpy.zero_calls, [((3, 640, 640), "float32")])
            self.assertEqual(ncnn.nets[0].extract_calls, 48)
            input_records = ncnn.nets[0].inputs
            self.assertEqual(len(input_records), 48)
            self.assertTrue(all(name == "in0" for name, _ in input_records))
            self.assertIs(input_records[0][1], input_records[1][1])
            self.assertIs(input_records[1][1], input_records[2][1])
            self.assertEqual(ncnn.nets[0].outputs, ["out0"] * 48)
            self.assertEqual(len(result["measurement"]["inference_ms"]), 45)
            self.assertEqual(len(result["raw_output_files"]), 45)
            rows = [json.loads(line) for line in (out / "detections.jsonl").read_text().splitlines()]
            self.assertEqual([row["filename"] for row in rows],
                             [path.name for path in ordered])
            self.assertTrue(all(row["ncnn_return_codes"] == {"input": 0, "extract": 0}
                                for row in rows))
            self.assertEqual(len(list((out / "raw_outputs").glob("*.npz"))), 45)
            self.assertEqual(numpy.archive_calls, 45)
            self.assertTrue(result["input_preflight"]["full_decode_verified_before_model_work"])
            self.assertEqual(result["options_before_load"], OPTION_CONTRACT)
            self.assertEqual(result["options_after_load"], OPTION_CONTRACT)
            self.assertEqual(result["rss"]["unit"], "KiB")
            self.assertIn("not model-only", result["rss"]["measurement_process"])
            with self.assertRaises(FileExistsError):
                run_baseline(
                    model_dir=model, images_dir=images, expected_images_path=manifest,
                    output_dir=out, repo_root=root, ncnn_module=ncnn,
                    numpy_module=numpy, pil_image_module=FakeImage,
                    letterbox=self._fake_letterbox, decode=self._fake_decode,
                    min_free_bytes=0, expected_model_hashes=hashes,
                    expected_image_helper_sha256=digest(Path(__file__)),
                )

    def test_missing_input_and_missing_model_block_before_model_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, images, manifest, out_parent, hashes, _ = self._fixture(root)
            (images / "img-00.jpg").unlink()
            ncnn = FakeNCNN()
            out = out_parent / "missing-image"
            rc = run_baseline(
                model_dir=model, images_dir=images, expected_images_path=manifest,
                output_dir=out, repo_root=root, ncnn_module=ncnn,
                numpy_module=FakeNumpy(), pil_image_module=FakeImage,
                letterbox=self._fake_letterbox, decode=self._fake_decode,
                min_free_bytes=0, expected_model_hashes=hashes,
                expected_image_helper_sha256=digest(Path(__file__)),
            )
            self.assertEqual(rc, 2)
            self.assertEqual(ncnn.nets, [])
            failure = json.loads((out / "run.json").read_text())
            self.assertIn("Expected 45 images, found 44", failure["exception"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, images, manifest, out_parent, hashes, _ = self._fixture(root)
            (model / "model.ncnn.bin").unlink()
            ncnn = FakeNCNN()
            out = out_parent / "missing-model"
            rc = run_baseline(
                model_dir=model, images_dir=images, expected_images_path=manifest,
                output_dir=out, repo_root=root, ncnn_module=ncnn,
                numpy_module=FakeNumpy(), pil_image_module=FakeImage,
                letterbox=self._fake_letterbox, decode=self._fake_decode,
                min_free_bytes=0, expected_model_hashes=hashes,
                expected_image_helper_sha256=digest(Path(__file__)),
            )
            self.assertEqual(rc, 2)
            self.assertEqual(ncnn.nets, [])
            failure = json.loads((out / "run.json").read_text())
            self.assertIn("Missing regular model artifact bin", failure["exception"])

    def test_bad_hash_or_corrupt_image_blocks_before_net_construction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, images, manifest, out_parent, hashes, ordered = self._fixture(root)
            ncnn = FakeNCNN()
            payload = json.loads(manifest.read_text())
            payload["images"][0]["sha256"] = "0" * 64
            manifest.write_text(json.dumps(payload))
            out = out_parent / "hash-failure"
            rc = run_baseline(
                model_dir=model, images_dir=images, expected_images_path=manifest,
                output_dir=out, repo_root=root, ncnn_module=ncnn,
                numpy_module=FakeNumpy(), pil_image_module=FakeImage,
                letterbox=self._fake_letterbox, decode=self._fake_decode,
                min_free_bytes=0, expected_model_hashes=hashes,
                expected_image_helper_sha256=digest(Path(__file__)),
            )
            self.assertEqual(rc, 2)
            self.assertEqual(ncnn.nets, [])
            failure = json.loads((out / "run.json").read_text())
            self.assertEqual(failure["status"], "blocked_or_failed")
            self.assertIn("manifest mismatch", failure["exception"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, images, manifest, out_parent, hashes, _ = self._fixture(root)
            old_image = images / "img-00.jpg"
            old_image.unlink()
            corrupt = images / "corrupt.jpg"
            corrupt.write_bytes(b"corrupt bytes")
            payload = json.loads(manifest.read_text())
            payload["images"] = [
                row for row in payload["images"] if row["filename"] != old_image.name
            ]
            payload["images"].append({"filename": corrupt.name, "sha256": digest(corrupt)})
            payload["images"] = sorted(payload["images"], key=lambda row: row["filename"])
            manifest.write_text(json.dumps(payload))
            ncnn = FakeNCNN()
            out = out_parent / "corrupt-failure"
            rc = run_baseline(
                model_dir=model, images_dir=images, expected_images_path=manifest,
                output_dir=out, repo_root=root, ncnn_module=ncnn,
                numpy_module=FakeNumpy(), pil_image_module=FakeImage,
                letterbox=self._fake_letterbox, decode=self._fake_decode,
                min_free_bytes=0, expected_model_hashes=hashes,
                expected_image_helper_sha256=digest(Path(__file__)),
            )
            self.assertEqual(rc, 2)
            self.assertEqual(ncnn.nets, [])
            failure = json.loads((out / "run.json").read_text())
            self.assertIn("corrupt image", failure["exception"])

    def test_image_helper_hash_mismatch_blocks_before_net_construction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, images, manifest, out_parent, hashes, _ = self._fixture(root)
            ncnn = FakeNCNN()
            out = out_parent / "helper-hash-failure"
            rc = run_baseline(
                model_dir=model, images_dir=images, expected_images_path=manifest,
                output_dir=out, repo_root=root, ncnn_module=ncnn,
                numpy_module=FakeNumpy(), pil_image_module=FakeImage,
                letterbox=self._fake_letterbox, decode=self._fake_decode,
                min_free_bytes=0, expected_model_hashes=hashes,
                expected_image_helper_sha256="0" * 64,
            )
            self.assertEqual(rc, 2)
            self.assertEqual(ncnn.nets, [])
            failure = json.loads((out / "run.json").read_text())
            self.assertIn("before model work", failure["exception"])

    def test_model_hash_and_load_failure_are_recorded_without_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, images, manifest, out_parent, hashes, _ = self._fixture(root)
            ncnn = FakeNCNN(load_param_code=7)
            out = out_parent / "load-failure"
            rc = run_baseline(
                model_dir=model, images_dir=images, expected_images_path=manifest,
                output_dir=out, repo_root=root, ncnn_module=ncnn,
                numpy_module=FakeNumpy(), pil_image_module=FakeImage,
                letterbox=self._fake_letterbox, decode=self._fake_decode,
                clock=StepClock(), min_free_bytes=0, expected_model_hashes=hashes,
                expected_image_helper_sha256=digest(Path(__file__)),
            )
            self.assertEqual(rc, 2)
            self.assertEqual(ncnn.nets[0].extract_calls, 0)
            self.assertIn("load_param failed", json.loads((out / "run.json").read_text())["exception"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, images, manifest, out_parent, hashes, _ = self._fixture(root)
            ncnn = FakeNCNN(load_model_code=8)
            out = out_parent / "load-model-failure"
            rc = run_baseline(
                model_dir=model, images_dir=images, expected_images_path=manifest,
                output_dir=out, repo_root=root, ncnn_module=ncnn,
                numpy_module=FakeNumpy(), pil_image_module=FakeImage,
                letterbox=self._fake_letterbox, decode=self._fake_decode,
                clock=StepClock(), min_free_bytes=0, expected_model_hashes=hashes,
                expected_image_helper_sha256=digest(Path(__file__)),
            )
            self.assertEqual(rc, 2)
            self.assertEqual(ncnn.nets[0].extract_calls, 0)
            self.assertIn("load_model failed", json.loads((out / "run.json").read_text())["exception"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, images, manifest, out_parent, hashes, _ = self._fixture(root)
            hashes["bin"] = "0" * 64
            ncnn = FakeNCNN()
            out = out_parent / "model-hash-failure"
            rc = run_baseline(
                model_dir=model, images_dir=images, expected_images_path=manifest,
                output_dir=out, repo_root=root, ncnn_module=ncnn,
                numpy_module=FakeNumpy(), pil_image_module=FakeImage,
                letterbox=self._fake_letterbox, decode=self._fake_decode,
                min_free_bytes=0, expected_model_hashes=hashes,
                expected_image_helper_sha256=digest(Path(__file__)),
            )
            self.assertEqual(rc, 2)
            self.assertEqual(ncnn.nets, [])
            self.assertIn("Model artifact hash mismatch",
                          json.loads((out / "run.json").read_text())["exception"])

    def test_extractor_input_and_output_return_codes_fail_explicitly(self):
        for net_kwargs, expected_text in (
            ({"input_code": 5}, "ex.input failed with code 5"),
            ({"extract_code": 6}, "ex.extract failed with code 6"),
        ):
            with self.subTest(net_kwargs=net_kwargs), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                model, images, manifest, out_parent, hashes, _ = self._fixture(root)
                ncnn = FakeNCNN(**net_kwargs)
                out = out_parent / "extractor-failure"
                rc = run_baseline(
                    model_dir=model, images_dir=images, expected_images_path=manifest,
                    output_dir=out, repo_root=root, ncnn_module=ncnn,
                    numpy_module=FakeNumpy(), pil_image_module=FakeImage,
                    letterbox=self._fake_letterbox, decode=self._fake_decode,
                    clock=StepClock(), min_free_bytes=0, expected_model_hashes=hashes,
                    expected_image_helper_sha256=digest(Path(__file__)),
                )
                self.assertEqual(rc, 2)
                self.assertIn(expected_text,
                              json.loads((out / "run.json").read_text())["exception"])


if __name__ == "__main__":
    unittest.main()
