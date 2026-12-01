import os
import signal
import subprocess
import sys
import threading
from dataclasses import replace

import pytest
import yaml

from searchdiffusion_camera.capture import Capture, CaptureError, Rpicam, Stopped, command, to_bgr
from searchdiffusion_camera.config import Config, load_calibration


def test_default_config():
    from pathlib import Path
    directory = Path(__file__).parents[1] / "config"
    data = yaml.safe_load((directory / "camera.yaml").read_text())
    assert Config(**data["/**"]["ros__parameters"]) == Config()
    profile = yaml.safe_load((directory / "camera_30fps.yaml").read_text())
    assert Config(**profile["/**"]["ros__parameters"]) == Config(fps=30.0)
    assert command(Config(), "rpicam-vid") == [
        "rpicam-vid", "--nopreview", "--camera", "0", "--width", "640", "--height", "480",
        "--framerate", "15.0", "--codec", "yuv420", "--timeout", "0", "--flush", "--output", "-",
    ]


@pytest.mark.parametrize("override", [
    {"width": 642}, {"height": 479}, {"fps": float("nan")}, {"queue_size": 0},
    {"camera_id": True}, {"encoding": "rgb8"}, {"image_topic": "/absolute"},
    {"camera_info_topic": "diagnostics"}, {"max_reconnect_attempts": -1},
    {"publish_diagnostics": 1}, {"reconnect_delay_sec": -1},
])
def test_invalid_config(override):
    with pytest.raises(ValueError):
        Config(**override)


def test_calibration(tmp_path):
    path = tmp_path / "lens calibration.yaml"
    assert load_calibration("", 640, 480) == {}
    matrix = lambda rows, cols, data: dict(rows=rows, cols=cols, data=data)
    doc = dict(image_width=640, image_height=480, distortion_model="plumb_bob",
               distortion_coefficients=matrix(1, 5, [0.1, 0, 0, 0, 0]),
               camera_matrix=matrix(3, 3, [300, 0, 320, 0, 300, 240, 0, 0, 1]),
               rectification_matrix=matrix(3, 3, [1, 0, 0, 0, 1, 0, 0, 0, 1]),
               projection_matrix=matrix(3, 4, [300, 0, 320, 0, 0, 300, 240, 0, 0, 0, 1, 0]))
    path.write_text(yaml.safe_dump(doc))
    result = load_calibration(path.as_uri(), 640, 480)
    assert result["k"][0] == 300 and result["d"][0] == 0.1
    with pytest.raises(ValueError, match="dimensions"):
        load_calibration(str(path), 640, 720)
    doc["camera_matrix"]["data"][0] = 0
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="focal"):
        load_calibration(str(path), 640, 480)


def test_sYCC_i420_color_and_size():
    # Two independent 2x2 chroma blocks: red (76, 85, 255), blue (29, 255, 107).
    raw = bytearray([76, 76, 29, 29] * 2 + [85, 255, 255, 107])
    bgr = to_bgr(raw, 4, 2)
    assert len(bgr) == 4 * 2 * 3
    assert bgr[:6] == bgr[12:18]
    assert bgr[6:12] == bgr[18:24]
    assert bgr[0] <= 2 and bgr[1] <= 2 and bgr[2] >= 253
    assert bgr[6] >= 253 and bgr[7] <= 2 and bgr[8] <= 2
    assert to_bgr(bytearray([16] * 4 + [128, 128]), 2, 2) == bytes([16] * 12)
    with pytest.raises(ValueError, match="size"):
        to_bgr(raw[:-1], 4, 2)


class Fake:
    def __init__(self, cfg, stop):
        self.cfg, self.stop = cfg, stop
        self.raw = bytes([128]) * (cfg.width * cfg.height * 3 // 2)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass


def test_latest_frame_and_timestamp():
    timestamps = iter((101, 202, 303))
    submitted = threading.Event()

    class Burst(Fake):
        def read(self):
            if not hasattr(self, "i"):
                self.i = 0
            self.i += 1
            if self.i <= 3:
                return self.raw
            submitted.set()
            self.stop.wait(2)
            raise Stopped()

    capture = Capture(Config(width=128, height=64), lambda: next(timestamps), Burst)
    capture.start()
    try:
        assert submitted.wait(2)
        frame = capture.take()
        assert frame.stamp_ns == 303
        assert len(frame.data) == 128 * 64 * 3
        assert capture.take() is None
        assert capture.status() == ("streaming", "", 2, 0, 0, 303)
    finally:
        capture.close()


@pytest.mark.parametrize("enabled,retries", [(True, 3), (False, 0), (True, 0)])
def test_failure_clears_slot_and_reconnect_is_bounded(enabled, retries):
    calls = []

    class Fails(Fake):
        def __enter__(self):
            calls.append(1)
            if len(calls) != 1:
                raise CaptureError("device unavailable")
            return self

        def read(self):
            if not hasattr(self, "sent"):
                self.sent = True
                return self.raw
            raise CaptureError("partial frame")

    cfg = replace(Config(width=128, height=64), auto_reconnect=enabled,
                  max_reconnect_attempts=retries if enabled else 3, reconnect_delay_sec=0)
    capture = Capture(cfg, lambda: 1, Fails)
    capture.start()
    capture.worker.join(2)
    try:
        assert not capture.worker.is_alive()
        state, _, dropped, errors, attempts, last = capture.status()
        assert state == "failed"
        assert (dropped, errors, attempts, last) == (1, retries + 1, retries, 1)
        assert len(calls) == retries + 1
        assert capture.take() is None
    finally:
        capture.close()


@pytest.mark.parametrize("mode", ["partial", "hang"])
def test_child_cleanup(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr("searchdiffusion_camera.capture.shutil.which", lambda _: "fake")
    stop = threading.Event()
    fake = {
        "partial": "import os; os.write(1, b'partial')",
        "hang": "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "os.write(1, b'!'); time.sleep(20)",
    }

    def popen(_, **kwargs):
        return subprocess.Popen([sys.executable, "-c", fake[mode]], **kwargs)

    with Rpicam(Config(width=128, height=64), stop, popen=popen) as backend:
        if mode == "partial":
            with pytest.raises(CaptureError, match="7/12288 bytes"):
                backend.read()
        else:
            assert os.read(backend.process.stdout.fileno(), 1) == b"!"
            with pytest.raises(CaptureError, match="capture lock"):
                with Rpicam(Config(), stop, popen=popen):
                    pytest.fail("Second owner acquired capture lock")
            stop.set()
            with pytest.raises(Stopped):
                backend.read()
    if mode == "partial":
        assert backend.process.poll() in (0, -signal.SIGTERM)
    else:
        assert backend.process.poll() == -signal.SIGKILL
    assert backend.process.stdout.closed
