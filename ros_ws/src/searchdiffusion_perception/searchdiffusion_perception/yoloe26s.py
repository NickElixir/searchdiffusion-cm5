"""YOLOE-26s ROS detector for a fixed test prompt."""
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLOE
from ultralytics.engine.model import Model
from ultralytics.models.yolo.detect import DetectionPredictor

from .node import main

LABELS = ('closed laptop',)


class BoxPredictor(DetectionPredictor):
    def postprocess(self, preds, img, orig_imgs):
        return super().postprocess(preds[0], img, orig_imgs)


class YoloeSmall:
    def __init__(self, models, backend, prompt, engine, e1_engine, second_prompt):
        self.labels = [label for label in (prompt, second_prompt) if label]
        if backend != 'e1' or tuple(self.labels) != LABELS:
            raise ValueError(f'Expected e1 with the embedded prompts {LABELS}')
        folder = Path(models)
        self.model = YOLOE(str(folder / 'yoloe-26s-seg.pt'))
        embeddings = torch.from_numpy(np.load(folder / 'embeddings-laptop.npy'))
        self.model.set_classes(self.labels, embeddings)

    def predict(self, frame, backend):
        result = Model.predict(self.model, frame, predictor=BoxPredictor, imgsz=640, rect=False, conf=0.1, iou=0.7,
                                    device=0, half=True, verbose=False)[0]
        boxes = result.boxes.data.cpu().tolist()
        return [((x1, y1, x2, y2), score, self.labels[int(label)])
                for x1, y1, x2, y2, score, label in boxes]

    def close(self):
        pass


if __name__ == '__main__':
    main(YoloeSmall)
