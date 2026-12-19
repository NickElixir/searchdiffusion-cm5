"""Opt-in CUDA acceleration for single-target RC2, LibreYOLO 1.8.0 and fixed-size input."""
import numpy as np
import torch


class Replay:
    """One CUDA graph for a fixed tensor signature. The ROS executor is single threaded."""

    @torch.inference_mode()
    def __init__(self, func, *inputs):
        self.buffers = [x.clone() for x in inputs]
        previous = torch.cuda.current_stream()
        warm = torch.cuda.Stream()
        warm.wait_stream(previous)
        with torch.cuda.stream(warm):
            for _ in range(3):
                func(*self.buffers)
        previous.wait_stream(warm)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = func(*self.buffers)

    @torch.inference_mode()
    def __call__(self, *values):
        for buf, value in zip(self.buffers, values, strict=True):
            if buf.shape != value.shape:
                raise ValueError(f'Unexpected shape {value.shape}, expected {buf.shape}')
            buf.copy_(value)
        self.graph.replay()
        return self.output


class FastEncoder:
    """Keep the original patches and each candidate, cache small per-batch CUDA graphs."""

    def __init__(self, encoder):
        self.model = encoder.model.half()
        self.graphs = {}
        self.mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]

    def encode(self, pixels):
        batch = pixels.permute(0, 3, 1, 2).contiguous().float() / 255.
        cls = self.model(((batch-self.mean)/self.std).half()).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls, dim=1).float()

    @torch.inference_mode()
    def __call__(self, crops):
        pixels = torch.from_numpy(np.stack(crops)).cuda()
        n = len(crops)
        if n > 4:
            return self.encode(pixels).cpu().numpy()
        if n not in self.graphs:
            self.graphs[n] = Replay(self.encode, pixels)
        return self.graphs[n](pixels).cpu().numpy()


def enable(pipe):
    if not torch.cuda.is_available() or str(pipe.device) != 'cuda':
        raise ValueError('This profile requires device=cuda')
    ov = pipe.ov
    model = ov.model
    decoder = model.decoder
    if decoder.eval_spatial_size is None:
        # Avoid generating CPU anchors during CUDA capture.
        decoder.eval_spatial_size = (640, 640)
        decoder.anchors, decoder.valid_mask = decoder._generate_anchors(device=torch.device('cuda'))
    pipe.encoder = FastEncoder(pipe.encoder)

    def detect(images, text):
        with torch.autocast('cuda', dtype=torch.float16):
            raw = model(images, text)
            return {k: raw[k].float() for k in ('pred_logits', 'pred_boxes')}

    graph = None

    @torch.inference_mode()
    def forward(x):
        nonlocal graph
        # Always copy the current text embedding, including after ROS target changes.
        text = ov._class_text_feats().unsqueeze(0)
        if graph is None:
            graph = Replay(detect, x.cuda(), text)
        return graph(x, text)

    ov._forward = forward
