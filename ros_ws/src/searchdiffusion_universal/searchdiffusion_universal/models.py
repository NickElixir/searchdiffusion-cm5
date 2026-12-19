"""Offline-only model adapters for the pinned LibreYOLO and Transformers versions."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).with_name('data')
LABELS = json.loads((DATA / 'labels.json').read_text(encoding='utf8'))
HASHES = {
    'LibreOVDEIMm': 'c6b2e03e4253ba81b7c29c8043d5f5ab30f5e561a8b33f9080de9545bd3619fb',
    'dinov2-small': 'ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1',
}


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1048576), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def weights(root, name):
    folder = Path(root).expanduser().resolve() / name
    if digest(folder / 'model.safetensors') != HASHES[name]:
        raise ValueError(f'Unexpected checkpoint in {folder}')
    return folder


def detector(root, device):
    from libreyolo.models.openvocab.ov_deim import LibreOVDEIM
    folder = weights(root, 'LibreOVDEIMm')

    class OfflineOV(LibreOVDEIM):
        def _ensure_weights(self):
            return str(folder)

    return OfflineOV('m', device=device)


def patch(frame, box):
    x, y, r, b = [max(0, round(v)) for v in box]
    crop = frame[y:max(y+1, b), x:max(x+1, r)]
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]


class Encoder:
    def __init__(self, root, device):
        from transformers import Dinov2Model
        self.device = device
        self.model = Dinov2Model.from_pretrained(
            weights(root, 'dinov2-small'), local_files_only=True
        ).eval().to(device)

    def __call__(self, crops):
        import torch
        with torch.inference_mode():
            batch = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float()/255
            batch = (batch - torch.tensor([.485, .456, .406])[None, :, None, None]) / (
                torch.tensor([.229, .224, .225])[None, :, None, None])
            cls = self.model(batch.to(self.device)).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(cls, dim=1).cpu().numpy()
