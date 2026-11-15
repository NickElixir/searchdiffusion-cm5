#!/usr/bin/env python3
"""CPU-only real-model runtime integration and M2 postprocessing parity."""
import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from scripts.m2.validate_numpy_nms import preprocess, decode
from scripts.m2.benchmark_masks_45 import nms_with_coefficients, masks_batched
from scripts.m3.runtime_detector import VariableNYOLOEDetector, VocabularyError


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('detector', 'model', 'head', 'tokenizer', 'bpe', 'reference', 'image'):
        p.add_argument('--' + flag, required=True, type=Path)
    a = p.parse_args()
    with np.load(a.reference, allow_pickle=False) as z:
        names = z['names'].tolist()
        reference = z['embeddings'].copy()
    if len(names) != 7 or reference.shape != (1, 7, 512):
        raise ValueError('Expected seven-class reference')
    frame = cv2.imread(str(a.image))
    if frame is None: raise ValueError('Cannot load image')
    with tempfile.TemporaryDirectory(prefix='m312-validate-') as tmp:
        opts = {k: getattr(a, k) for k in ('model', 'head', 'tokenizer', 'bpe')}
        opts['cache-dir'] = tmp
        det = VariableNYOLOEDetector(a.detector, worker_options=opts)
        stats = det.set_vocabulary(names)
        assert stats['cache_misses'] == 7
        actual = det.predict(frame)
        assert actual.names == tuple(names)
        assert actual.masks.shape == (len(actual.detections), 640, 640)
        # Compare against M2 code with the pre-existing reference vocabulary.
        raw, proto = det._session.run(['predictions', 'prototypes'],
            {'images': preprocess(frame), 'text_embeddings': reference})
        baseline = decode(raw, 7)
        boxes, coeff, classes, scores = nms_with_coefficients(raw, n=7)
        reference_masks = masks_batched(coeff, proto[0], boxes)
        assert len(baseline) == len(actual.detections)
        for expected, observed in zip(baseline, actual.detections):
            assert expected['class_id'] == observed['class_id']
            assert observed['class_name'] == names[observed['class_id']]
            np.testing.assert_allclose(expected['bbox_xyxy'], observed['bbox_xyxy'], atol=1e-2, rtol=1e-4)
            np.testing.assert_allclose(expected['confidence'], observed['confidence'], atol=1e-4)
        # Threshold boundaries may change a few pixels under tiny encoder numerical differences.
        intersection = np.count_nonzero(actual.masks & reference_masks)
        union = np.count_nonzero(actual.masks | reference_masks)
        mask_iou = intersection / union if union else 1.0
        assert mask_iou > 0.999
        for selected in (names[:2], names[:1], names[:2], [names[1], names[0], names[1]]):
            stats = det.set_vocabulary(selected)
            assert stats['cache_misses'] == 0
            result = det.predict(frame)
            assert result.names == tuple(selected)
            assert result.masks.shape == (len(result.detections), 640, 640)
            assert all(d['class_name'] == selected[d['class_id']] for d in result.detections)
        partial = names + ['emergency exit sign']
        stats = det.set_vocabulary(partial)
        assert (stats['cache_hits'], stats['cache_misses']) == (7, 1)
        assert det.predict(frame).names == tuple(partial)
        # Exercise a real subprocess failure, not just argument validation.
        original_worker = det.worker
        det.worker = Path(tmp) / 'missing_worker.py'
        try:
            try:
                det.set_vocabulary(['failure test'])
                raise AssertionError('missing worker succeeded')
            except VocabularyError:
                pass
        finally:
            det.worker = original_worker
        assert det.predict(frame, segmentation=False).names == tuple(partial)
        try:
            det.set_vocabulary([''])
            raise AssertionError('blank vocabulary accepted')
        except VocabularyError:
            pass
        assert det.predict(frame, segmentation=False).names == tuple(partial)
        assert det.session_initializations == 1
        print(f'PASS: N=7/2/1, rollback, session reuse; M2 detections={len(baseline)}, mask IoU={mask_iou:.8f}')


if __name__ == '__main__': main()
