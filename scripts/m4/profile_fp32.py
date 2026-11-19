#!/usr/bin/env python3
"""Reproducible M2-equivalent FP32 stage profile; weights are never modified."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import onnxruntime as ort
from scripts.m2.validate_numpy_nms import preprocess
from scripts.m2.benchmark_masks_45 import nms_with_coefficients, masks_batched


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''): h.update(data)
    return h.hexdigest()


def read_number(path, divisor=1):
    try: return int(Path(path).read_text().strip(), 0) / divisor
    except (OSError, ValueError): return None


def telemetry():
    return {'temperature_c': read_number('/sys/class/thermal/thermal_zone0/temp', 1000),
            'cpu0_mhz': read_number('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq', 1000),
            'throttled_raw': read_number('/sys/devices/platform/soc/soc:firmware/get_throttled')}


class Sampler:
    def __init__(self, interval):
        self.interval = interval
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run)
    def run(self):
        while not self.stop_event.is_set():
            self.samples.append({'elapsed_s': time.monotonic() - self.started, **telemetry()})
            self.stop_event.wait(self.interval)
    def __enter__(self):
        self.started = time.monotonic()
        self.thread.start()
        return self
    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()
        self.samples.append({'elapsed_s': time.monotonic() - self.started, **telemetry()})


def summarize(rows, key):
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    return {'mean_ms': float(values.mean()), 'p50_ms': float(np.percentile(values, 50)),
            'p95_ms': float(np.percentile(values, 95))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path(__file__).with_name('fp32_profile.json'))
    for name in ('model', 'vocab', 'images', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--n', type=int, choices=(1, 2, 7), default=None)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    n = args.n if args.n is not None else cfg['vocabulary_size']
    # These constants are part of the M2 functions, not user-tunable here.
    if (cfg['input_size'], cfg['confidence_threshold'], cfg['nms_iou_threshold'], cfg['max_detections'],
            cfg['include_jpeg_decode_in_total']) != (640, 0.1, 0.7, 300, False):
        raise ValueError('Config must match the existing fixed M2 postprocessing')
    if cfg['warmup_iterations'] < 1 or cfg['telemetry_sample_seconds'] <= 0:
        raise ValueError('Invalid warmup or telemetry interval')
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not paths: raise ValueError('No images in dataset')
    with np.load(args.vocab, allow_pickle=False) as z:
        all_names, all_embeddings = z['names'], z['embeddings']
        if all_names.dtype.kind != 'U' or len(all_names) < n or all_embeddings.shape != (1, len(all_names), 512) or all_embeddings.dtype != np.float32 or not np.isfinite(all_embeddings).all():
            raise ValueError('Invalid vocabulary')
        names = all_names[:n].tolist()
        embeddings = np.ascontiguousarray(all_embeddings[:, :n])
    args.output.mkdir(parents=True, exist_ok=False)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = cfg['intra_op_threads']
    opt.inter_op_num_threads = cfg['inter_op_threads']
    init = time.perf_counter()
    session = ort.InferenceSession(str(args.model), sess_options=opt, providers=['CPUExecutionProvider'])
    init_ms = (time.perf_counter() - init) * 1000
    first = cv2.imread(str(paths[0]))
    if first is None: raise ValueError(f'Cannot decode {paths[0]}')
    warmup = preprocess(first)
    for _ in range(cfg['warmup_iterations']):
        session.run(['predictions', 'prototypes'], {'images': warmup, 'text_embeddings': embeddings})
    rows, packed = [], {}
    with Sampler(cfg['telemetry_sample_seconds']) as sampler:
        for index, path in enumerate(paths):
            image = cv2.imread(str(path))  # excluded from the timed pipeline
            if image is None: raise ValueError(f'Cannot decode {path}')
            total_start = time.perf_counter()
            start = time.perf_counter(); tensor = preprocess(image); pre_ms = (time.perf_counter()-start)*1000
            start = time.perf_counter()
            prediction, proto = session.run(['predictions', 'prototypes'], {'images': tensor, 'text_embeddings': embeddings})
            infer_ms = (time.perf_counter()-start)*1000
            if prediction.shape != (1, 36+n, 8400) or proto.shape != (1,32,160,160) or not np.isfinite(prediction).all() or not np.isfinite(proto).all():
                raise ValueError('Invalid detector output')
            start = time.perf_counter(); boxes, coeff, classes, scores = nms_with_coefficients(prediction, n=n); det_ms = (time.perf_counter()-start)*1000
            start = time.perf_counter(); masks = masks_batched(coeff, proto[0], boxes); masks_ms = (time.perf_counter()-start)*1000
            total_ms = (time.perf_counter()-total_start)*1000
            key = f'masks_{index:04d}'
            bits = np.packbits(masks.reshape(-1), bitorder='little')
            packed[key] = bits
            rows.append({'filename': path.name, 'sha256': digest(path), 'original_shape': list(image.shape),
                         'preprocess_ms': pre_ms, 'inference_ms': infer_ms, 'detection_postprocess_ms': det_ms,
                         'masks_ms': masks_ms, 'total_ms': total_ms, 'mask_key': key,
                         'mask_shape': list(masks.shape),
                         'detections': [{'class_id': int(c), 'class_name': names[int(c)], 'confidence': float(s),
                                         'bbox_xyxy': box.tolist()}
                                        for box,c,s in zip(boxes,classes,scores)]})
    mask_path = args.output/'masks.npz'
    np.savez_compressed(mask_path, **packed)
    summaries = {k: summarize(rows, k) for k in ('preprocess_ms', 'inference_ms', 'detection_postprocess_ms', 'masks_ms', 'total_ms')}
    temps = [s['temperature_c'] for s in sampler.samples if s['temperature_c'] is not None]
    report = {'config': {**cfg, 'vocabulary_size': n, 'names': names, 'image_count': len(paths),
                         'provider': 'CPUExecutionProvider'},
              'artifacts': {'model_sha256': digest(args.model), 'vocabulary_sha256': digest(args.vocab),
                            'masks_sha256': digest(mask_path), 'mask_bitorder': 'little'},
              'environment': {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
                              'opencv': cv2.__version__, 'onnxruntime': ort.__version__},
              'session_initialization_ms': init_ms, 'stage_summary': summaries,
              'fps': 1000.0/summaries['total_ms']['mean_ms'],
              'peak_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'peak_sampled_temperature_c': max(temps) if temps else None,
              'thermally_constrained': max(temps) >= cfg['thermal_threshold_c'] if temps else None,
              'power_status': 'unverified: sysfs samples are not independently validated',
              'telemetry_samples': sampler.samples, 'images': rows}
    (args.output/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({k: report[k] for k in ('config','stage_summary','fps','peak_rss_kib_linux','peak_sampled_temperature_c','thermally_constrained')}, indent=2))


if __name__ == '__main__': main()
