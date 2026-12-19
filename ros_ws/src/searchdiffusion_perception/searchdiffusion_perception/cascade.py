"""Model routing and postprocessing for SearchDiffusion."""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('OMP_NUM_THREADS', '2')

import cv2
import ncnn
import numpy as np


class Cascade:
    def __init__(self, models, backend='cascade', prompt='laptop', engine='', e1_engine='', second_prompt=''):
        cv2.setNumThreads(1)
        self.label = prompt.strip()
        if not self.label:
            raise ValueError('prompt must contain a target label')
        self.labels = [self.label]
        if second_prompt.strip():
            if backend != 'e1':
                raise ValueError('Two prompts require backend=e1')
            if second_prompt.strip().casefold() == self.label.casefold():
                raise ValueError('The two prompts must differ')
            self.labels.append(second_prompt.strip())
        root = Path(models).resolve()
        b2 = root / 'fast-detector-cm5-b0-b2-ncnn320-20261201-01'
        mapping = json.loads((b2 / 'class_mapping.json').read_text())
        self.classes = [row['reduced_model_class_index'] for row in mapping['channels']
                        if self.label.casefold() in {
                            row['original_class_name'].casefold(),
                            row['canonical_class_name'].casefold(),
                        }]
        self.trt = None
        self.e1_trt = None
        self.b2_size = 640 if engine else 320
        self.e1_size = 640 if e1_engine else 320
        if backend == 'b2' and not self.classes:
            raise ValueError(f'{self.label!r} is outside the B2 vocabulary')
        if backend != 'e1' and self.classes:
            if engine:
                from .trt import TensorRTSession
                self.trt = TensorRTSession(
                    engine, {'images': (1, 3, 640, 640)}, 'output0', (1, 63, 8400),
                )
            else:
                self.net = ncnn.Net()
                self.net.opt.num_threads = 2
                for option in ('use_vulkan_compute', 'use_fp16_storage',
                               'use_fp16_packed', 'use_fp16_arithmetic'):
                    setattr(self.net.opt, option, False)
                if (self.net.load_param(str(b2 / 'B2/model.ncnn.param'))
                        or self.net.load_model(str(b2 / 'B2/model.ncnn.bin'))):
                    raise RuntimeError('Could not load B2')

        if backend == 'b2':
            return
        e1 = root / 'cm5_e17.Y5UV8Z'
        sys.path.insert(0, str(e1))
        from scripts.m3.runtime_detector import VariableNYOLOEDetector

        encoder = root / 'searchdiffusion-yoloe/models/yoloe26n/text_encoder'
        if e1_engine:
            from .trt import TensorRTSession
            n = len(self.labels)
            self.e1_trt = TensorRTSession(
                e1_engine, {'images': (1, 3, 640, 640), 'text_embeddings': (1, n, 512)},
                'predictions', (1, 4 + n, 8400),
            )
        self.yoloe = VariableNYOLOEDetector(
            e1 / f'e1_{self.e1_size}.onnx', detection_only=True, size=self.e1_size,
            session_factory=(lambda _: self.e1_trt) if self.e1_trt is not None else None,
            worker_options={
                'model': encoder / 'mobileclip2_b_ts2ep_n1.onnx',
                'head': encoder / 'yoloe26n_text_head_standalone.onnx',
                'tokenizer': encoder / 'vendor_clip/simple_tokenizer.py',
                'bpe': encoder / 'vendor_clip/bpe_simple_vocab_16e6.txt.gz',
            },
        )
        self.yoloe.set_vocabulary(self.labels)

    def close(self):
        if self.trt is not None:
            self.trt.close()
        if self.e1_trt is not None:
            self.e1_trt.close()

    @staticmethod
    def letterbox(frame, size):
        height, width = frame.shape[:2]
        scale = min(size / width, size / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (size - w) // 2, (size - h) // 2
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[top:top+h, left:left+w] = cv2.resize(frame, (w, h))
        return canvas, (w, h, left, top)

    def predict(self, frame, backend='cascade'):
        height, width = frame.shape[:2]
        hits = []
        if backend != 'e1' and self.classes:
            canvas, geometry = self.letterbox(frame, self.b2_size)
            hits = [(box, score, self.label) for box, score in self.predict_b2(canvas)]
        if not hits and backend != 'b2':
            canvas, geometry = self.letterbox(frame, self.e1_size)
            hits = [(d['bbox_xyxy'], d['confidence'], d['class_name'])
                    for d in self.yoloe.predict(canvas).detections]
        if not hits:
            return []
        w, h, left, top = geometry
        result = []
        for box, score, label in hits:
            x1, y1, x2, y2 = box
            x1, x2 = np.clip((np.array([x1, x2]) - left) * width / w, 0, width - 1)
            y1, y2 = np.clip((np.array([y1, y2]) - top) * height / h, 0, height - 1)
            if x2 > x1 and y2 > y1:
                result.append(((float(x1), float(y1), float(x2), float(y2)), float(score), label))
        return result

    def predict_b2(self, canvas):
        tensor = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1),
                                      dtype=np.float32) / 255.0
        if self.trt is not None:
            raw = self.trt.run(['output0'], {'images': tensor[None]})[0][0]
        else:
            with self.net.create_extractor() as extractor:
                if extractor.input('in0', ncnn.Mat(tensor)):
                    raise RuntimeError('B2 input failed')
                status, result = extractor.extract('out0')
                if status:
                    raise RuntimeError('B2 output failed')
                raw = np.array(result)
        if raw.shape != (63, 8400 if self.trt else 2100) or not np.isfinite(raw).all():
            raise RuntimeError(f'Invalid B2 output shape: {raw.shape}')
        classes = raw[4:].argmax(axis=0)
        scores = raw[4 + classes, np.arange(classes.size)]
        selected = np.isin(classes, self.classes) & (scores >= 0.25)
        boxes = raw[:4, selected].T.copy()
        scores = scores[selected].tolist()
        boxes[:, :2] -= boxes[:, 2:] / 2
        kept = cv2.dnn.NMSBoxes(boxes.tolist(), scores, 0.25, 0.70, top_k=300)
        return [((x, y, x + w, y + h), scores[i])
                for i in np.asarray(kept, dtype=int).ravel()
                for x, y, w, h in [boxes[i]]]
