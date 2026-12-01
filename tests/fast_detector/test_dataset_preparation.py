import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.request import Request
import zipfile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/datasets"))
import prepare_fast_detector_coco as coco


class RemoteArchiveTests(unittest.TestCase):
    def test_zip_reader_uses_bounded_partial_requests(self):
        memory = io.BytesIO()
        with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("unrelated", bytes(range(256)) * 100)
            archive.writestr(coco.MEMBER, b'{"ok": true}')
        raw = memory.getvalue()
        requests = []

        class Response(io.BytesIO):
            def __init__(self, data, status, headers):
                super().__init__(data)
                self.status, self.headers = status, headers

        def fake_open(request, timeout):
            self.assertIsInstance(request, Request)
            if request.get_method() == "HEAD":
                return Response(b"", 200, {"ETag": '"stable"', "Content-Length": str(len(raw))})
            self.assertEqual(request.get_header("If-match"), '"stable"')
            start, end = map(int, request.get_header("Range").split("=")[1].split("-"))
            requests.append((start, end))
            return Response(raw[start:end + 1], 206, {
                "ETag": '"stable"', "Content-Range": f"bytes {start}-{end}/{len(raw)}",
            })

        with patch.object(coco.urllib.request, "urlopen", fake_open):
            with coco.RemoteZip(coco.ARCHIVE) as remote, zipfile.ZipFile(remote) as archive:
                self.assertEqual(archive.read(coco.MEMBER), b'{"ok": true}')
                self.assertLess(remote.transferred, len(raw))
        self.assertTrue(requests)

    def test_reader_refuses_non_partial_response(self):
        response = io.BytesIO(b"")
        response.headers = {"ETag": '"stable"', "Content-Length": "50"}
        wrong = io.BytesIO(b"x" * 50)
        wrong.status, wrong.headers = 200, {}
        with patch.object(coco.urllib.request, "urlopen", side_effect=[response, wrong]):
            with coco.RemoteZip(coco.ARCHIVE) as remote, self.assertRaisesRegex(ValueError, "range"):
                remote.read(10)


class SelectionTests(unittest.TestCase):
    def test_coco_selection_prioritizes_small_targets_not_crowd_regions(self):
        source = {
            "categories": [{"id": 5, "name": "a"}, {"id": 7, "name": "b"}],
            "images": [{"id": i} for i in [3, 1, 2]],
            "annotations": [
                {"image_id": i, "category_id": cls, "area": area, "iscrowd": crowd}
                for i, cls, area, crowd in [(1, 5, 5, 0), (1, 7, 5, 0),
                                             (2, 5, 4096, 0), (3, 7, 9, 1)]
            ],
        }
        ids, coverage = coco.choose_images(source, ["a", "b"], 2, 22, quota=1)
        self.assertEqual(ids, [1, 2])
        self.assertEqual(coverage, {"5:any": 1, "7:any": 1, "5:small": 1, "7:small": 1})
        with self.assertRaises(ValueError):
            coco.choose_images(source, ["a", "b"], 3, 22)

    def test_approved_vocabulary_present(self):
        names = coco.read_vocabulary(ROOT / "docs/research/FAST_DETECTOR_OPTIMIZATION_SPEC.md")
        self.assertEqual(len(names), 25)
        self.assertIn("cell phone", names)


if __name__ == "__main__":
    unittest.main()
