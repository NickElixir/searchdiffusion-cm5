"""Runtime vocabulary integration for the M2 YOLOE Variable-N pipeline.

Frames are OpenCV BGR arrays; boxes and masks use the 640x640 letterbox space.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from zipfile import BadZipFile

import numpy as np

from scripts.m2.validate_numpy_nms import preprocess
from scripts.m2.benchmark_masks_45 import nms_with_coefficients, masks_batched

WORKER = Path(__file__).resolve().with_name('generate_embeddings.py')


class VocabularyError(RuntimeError):
    """The previous vocabulary is unchanged after an update failure."""


@dataclass(frozen=True)
class Vocabulary:
    names: tuple[str, ...]
    embeddings: np.ndarray


@dataclass(frozen=True)
class Prediction:
    names: tuple[str, ...]
    detections: tuple[dict, ...]
    masks: np.ndarray | None


def read_vocabulary(path, expected):
    try:
        with np.load(path, allow_pickle=False) as data:
            names, embeddings = data['names'], data['embeddings']
            if names.ndim != 1 or names.dtype.kind != 'U' or names.tolist() != list(expected):
                raise ValueError('names do not exactly match requested vocabulary')
            if (embeddings.shape != (1, len(expected), 512) or embeddings.dtype != np.float32
                    or not np.isfinite(embeddings).all()):
                raise ValueError('invalid embedding shape, dtype or values')
            # bytes-backed storage is genuinely read-only, even via setflags(write=True).
            safe = np.frombuffer(embeddings.tobytes(), dtype=np.float32).reshape(embeddings.shape)
            return Vocabulary(tuple(expected), safe)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
        raise VocabularyError(f'Invalid vocabulary output: {exc}') from exc


class VariableNYOLOEDetector:
    def __init__(self, model_path, *, worker=WORKER, python=sys.executable,
                 worker_options=None, timeout=120, threads=2, session_factory=None):
        if timeout <= 0:
            raise ValueError('timeout must be positive')
        self.worker = Path(worker).resolve()
        self.python = str(python)
        self.worker_options = dict(worker_options or {})
        allowed = {'model', 'head', 'tokenizer', 'bpe', 'cache-dir'}
        if set(self.worker_options) - allowed:
            raise ValueError('unknown worker option')
        self.timeout = timeout
        self._snapshot = None
        self._snapshot_lock = threading.Lock()
        self._update_lock = threading.Lock()
        if session_factory is None:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(str(model_path), sess_options=options,
                                                  providers=['CPUExecutionProvider'])
        else:
            self._session = session_factory(model_path)
        self.session_initializations = 1
        self.last_worker_stats = None

    def set_vocabulary(self, names):
        if isinstance(names, (str, bytes)):
            raise VocabularyError('Expected a sequence of class names')
        names = tuple(names)
        if not names or any(not isinstance(n, str) or not n.strip() for n in names):
            raise VocabularyError('Vocabulary must contain nonblank strings')
        with self._update_lock:
            with tempfile.TemporaryDirectory(prefix='searchdiffusion-vocab-') as tmp:
                output = Path(tmp) / 'vocabulary.npz'
                cmd = [self.python, str(self.worker), '--output', str(output)]
                for name, value in self.worker_options.items():
                    cmd.extend(['--' + name, str(Path(value).resolve())])
                cmd.extend(['--classes', *names])
                try:
                    completed = subprocess.run(cmd, capture_output=True, text=True,
                                               timeout=self.timeout, check=True)
                except subprocess.TimeoutExpired as exc:
                    raise VocabularyError(f'Text worker timed out after {self.timeout}s') from exc
                except (OSError, subprocess.CalledProcessError) as exc:
                    detail = getattr(exc, 'stderr', '') or str(exc)
                    raise VocabularyError(f'Text worker failed: {detail.strip()}') from exc
                snapshot = read_vocabulary(output, names)
                try:
                    stats = json.loads(completed.stdout)
                except (ValueError, TypeError):
                    stats = None
            with self._snapshot_lock:
                self._snapshot = snapshot
                self.last_worker_stats = stats
        return stats

    def predict(self, frame, *, segmentation=True):
        with self._snapshot_lock:
            snapshot = self._snapshot
        if snapshot is None:
            raise VocabularyError('Set a vocabulary before inference')
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError('Expected a nonempty BGR image with three channels')
        image = preprocess(frame)
        predictions, prototypes = self._session.run(['predictions', 'prototypes'],
            {'images': image, 'text_embeddings': snapshot.embeddings})
        n = len(snapshot.names)
        if (predictions.shape != (1, 36 + n, 8400) or prototypes.shape != (1, 32, 160, 160)
                or not np.isfinite(predictions).all() or not np.isfinite(prototypes).all()):
            raise ValueError('Unexpected or nonfinite detector output')
        boxes, coefficients, classes, scores = nms_with_coefficients(predictions, n=n)
        detections = tuple({'class_id': int(c), 'class_name': snapshot.names[int(c)],
                            'confidence': float(s), 'bbox_xyxy': box.tolist()}
                           for box, c, s in zip(boxes, classes, scores))
        masks = masks_batched(coefficients, prototypes[0], boxes) if segmentation else None
        return Prediction(snapshot.names, detections, masks)
