#!/usr/bin/env python3
"""CM5 runtime update and inference benchmark; separate from functional tests."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
from scripts.m3.runtime_detector import VariableNYOLOEDetector


def rss(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'): return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return 0


def thermal():
    def read(path, divisor):
        try: return int(Path(path).read_text().strip()) / divisor
        except (OSError, ValueError): return None
    return {'temperature_c': read('/sys/class/thermal/thermal_zone0/temp', 1000),
            'cpu0_mhz': read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq', 1000)}


def measured_update(det, names):
    stop = threading.Event()
    peaks = {'combined_kib': 0, 'worker_kib': 0}
    def monitor():
        children = Path(f'/proc/{os.getpid()}/task/{threading.main_thread().native_id}/children')
        while not stop.is_set():
            try: pids = [int(p) for p in children.read_text().split()]
            except (OSError, ValueError): pids = []
            worker = sum(rss(p) for p in pids)
            peaks['worker_kib'] = max(peaks['worker_kib'], worker)
            peaks['combined_kib'] = max(peaks['combined_kib'], rss('self') + worker)
            stop.wait(0.01)
    thread = threading.Thread(target=monitor)
    thread.start()
    start = time.perf_counter()
    try: stats = det.set_vocabulary(names)
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        thread.join()
    return {'wall_s': elapsed, 'worker_stats': stats, 'sampled_peak_rss': peaks,
            'detector_rss_kib_after_exit': rss('self'), 'thermal_after': thermal()}


def measured_inference(det, paths, segmentation):
    times, counts = [], []
    for path in paths:
        frame = cv2.imread(str(path))  # JPEG decode excluded
        if frame is None: raise ValueError(f'Cannot read {path}')
        start = time.perf_counter()
        result = det.predict(frame, segmentation=segmentation)
        times.append((time.perf_counter() - start) * 1000)
        counts.append(len(result.detections))
    return {'images': len(paths), 'mean_ms': float(np.mean(times)),
            'p50_ms': float(np.percentile(times, 50)),
            'p95_ms': float(np.percentile(times, 95)), 'fps': float(1000/np.mean(times)),
            'detections_total': sum(counts), 'rss_kib_after': rss('self'),
            'thermal_after': thermal()}


def concurrent_update(det, names, frame):
    """Continuously predict across an update; timing is for overlapping calls."""
    old_names = det.predict(frame, segmentation=False).names
    started = threading.Event()
    done = threading.Event()
    timings, failures, snapshots = [], [], []

    def inference():
        while not done.is_set():
            t = time.perf_counter()
            started.set()
            try:
                result = det.predict(frame, segmentation=False)
                if any(d['class_name'] != result.names[d['class_id']] for d in result.detections):
                    raise ValueError('class mapping mismatch')
                snapshots.append(list(result.names))
            except Exception as exc:
                failures.append(str(exc))
            timings.append((time.perf_counter() - t) * 1000)

    thread = threading.Thread(target=inference)
    thread.start()
    if not started.wait(10):
        done.set()
        thread.join()
        raise RuntimeError('inference did not start')
    try:
        update = measured_update(det, names)
    finally:
        done.set()
        thread.join()
    if failures or not timings:
        raise RuntimeError(f'concurrent inference failed: {failures}')
    if any(tuple(snapshot) not in (old_names, tuple(names)) for snapshot in snapshots):
        raise RuntimeError('unexpected vocabulary snapshot')
    after = det.predict(frame, segmentation=False)
    if after.names != tuple(names) or any(
            d['class_name'] != after.names[d['class_id']] for d in after.detections):
        raise RuntimeError('updated vocabulary was not published correctly')
    return {'update': update, 'prediction_calls': len(timings), 'failed_calls': len(failures),
            'mean_ms': float(np.mean(timings)), 'p50_ms': float(np.percentile(timings, 50)),
            'p95_ms': float(np.percentile(timings, 95)),
            'fps': float(1000 / np.mean(timings)), 'snapshots': snapshots}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('detector', 'model', 'head', 'tokenizer', 'bpe', 'reference', 'image-dir'):
        p.add_argument('--' + flag, required=True, type=Path)
    p.add_argument('--limit', type=int, default=45)
    a = p.parse_args()
    if a.limit < 1: p.error('--limit must be positive')
    paths = sorted(x for x in a.image_dir.iterdir() if x.suffix.lower() in ('.jpg', '.jpeg', '.png'))[:a.limit]
    if not paths: p.error('no images found')
    with np.load(a.reference, allow_pickle=False) as data:
        names = data['names'].tolist()
    if len(names) != 7: p.error('reference must contain seven classes')
    with tempfile.TemporaryDirectory(prefix='m312-benchmark-') as cache:
        opts = {k: getattr(a, k) for k in ('model', 'head', 'tokenizer', 'bpe')}
        opts['cache-dir'] = cache
        detector = VariableNYOLOEDetector(a.detector, worker_options=opts, threads=2)
        report = {'config': {'threads': 2, 'inter_threads': 1, 'provider': 'CPUExecutionProvider',
                             'size': 640, 'confidence': 0.1, 'nms_iou': 0.7,
                             'jpeg_decode_included': False, 'images': len(paths),
                             'warmup_runs_per_phase': 5},
                  'thermal_before': thermal(), 'updates': {}, 'inference': {}}
        report['updates']['cold_n7'] = measured_update(detector, names)
        warmup = cv2.imread(str(paths[0]))
        for _ in range(5): detector.predict(warmup, segmentation=False)
        for mask in (False, True):
            report['inference']['before_' + ('segmentation' if mask else 'detection')] = measured_inference(detector, paths, mask)
        report['concurrent'] = {}
        report['concurrent']['warm'] = concurrent_update(detector, names, warmup)
        report['concurrent']['partial'] = concurrent_update(detector, names + ['emergency exit sign'], warmup)
        cold_names = ['m312 cold class ' + str(i) for i in range(7)]
        report['concurrent']['cold'] = concurrent_update(detector, cold_names, warmup)
        report['updates']['warm_n2'] = measured_update(detector, names[:2])
        report['updates']['warm_n1'] = measured_update(detector, names[:1])
        report['updates']['restore_n7'] = measured_update(detector, names)
        for _ in range(5): detector.predict(warmup, segmentation=False)
        for mask in (False, True):
            report['inference']['after_' + ('segmentation' if mask else 'detection')] = measured_inference(detector, paths, mask)
        report['detector_session_initializations'] = detector.session_initializations
        print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
