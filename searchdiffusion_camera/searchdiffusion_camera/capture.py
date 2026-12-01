"""Packed I420 input from the Raspberry Pi rpicam-apps PiSP stack."""

import fcntl
import os
import select
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


class CaptureError(RuntimeError):
    pass


class Stopped(Exception):
    pass


def to_bgr(raw, width, height):
    # rpicam-vid --codec yuv420 requests sYCC: full-range, BT.601 YCbCr coefficients.
    plane = width * height
    chroma = plane // 4
    if len(raw) != plane + 2 * chroma:
        raise ValueError("Wrong packed I420 frame size")
    size = (width, height)
    half = (width // 2, height // 2)
    y = Image.frombuffer("L", size, raw, "raw", "L", 0, 1)
    cb = Image.frombuffer("L", half, raw[plane:plane + chroma], "raw", "L", 0, 1)
    cr = Image.frombuffer("L", half, raw[plane + chroma:], "raw", "L", 0, 1)
    ycbcr = Image.merge("YCbCr", (y, cb.resize(size, Image.Resampling.NEAREST),
                                 cr.resize(size, Image.Resampling.NEAREST)))
    return ycbcr.convert("RGB").tobytes("raw", "BGR")


def command(config, executable, timeout_ms=0, output="-"):
    return [
        executable, "--nopreview", "--camera", str(config.camera_id),
        "--width", str(config.width), "--height", str(config.height),
        "--framerate", str(config.fps), "--codec", "yuv420",
        # A packed frame can end mid-buffer in rpicam's stdio stream. Flush each
        # frame so the reader does not receive two completed frames in a burst.
        "--timeout", str(timeout_ms), "--flush", "--output", output,
    ]


class Rpicam:
    def __init__(self, config, stop, popen=subprocess.Popen):
        self.size = config.width * config.height * 3 // 2
        self.stop = stop
        self.popen = popen
        self.config = config
        self.process = None
        self.lock = None

    def __enter__(self):
        lock_path = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        lock_path /= "searchdiffusion_camera/camera.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = lock_path.open("a")
        try:
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CaptureError("Another local camera publisher or probe holds the capture lock") from exc
            executable = shutil.which("rpicam-vid")
            if not executable:
                raise CaptureError("rpicam-vid not found; configure the audited camera stack")
            # ROS launch signals the node; the worker owns and reaps this child.
            self.process = self.popen(command(self.config, executable), stdin=subprocess.DEVNULL,
                                      stdout=subprocess.PIPE, bufsize=0, start_new_session=True)
            return self
        except BaseException:
            self.lock.close()
            raise

    def read(self):
        raw = bytearray(self.size)
        view = memoryview(raw)
        deadline = time.monotonic() + 5.0
        offset = 0
        while offset < self.size:
            if self.stop.is_set():
                raise Stopped()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CaptureError("Timed out receiving a complete frame from rpicam-vid")
            if not select.select([self.process.stdout], [], [], min(0.1, remaining))[0]:
                continue
            count = self.process.stdout.readinto(view[offset:])
            if not count:
                raise CaptureError(f"rpicam-vid closed stdout ({offset}/{self.size} bytes in frame)")
            offset += count
        return raw

    def __exit__(self, *_):
        try:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=1.5)
        finally:
            self.process.stdout.close()
            self.lock.close()


@dataclass(frozen=True)
class Frame:
    data: bytes
    stamp_ns: int


class Capture:
    """Capture/conversion worker with a single consuming slot and a finite retry budget."""

    def __init__(self, config, clock, backend=Rpicam):
        self.config, self.clock, self.backend = config, clock, backend
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.frame = None
        self.state = "starting"
        self.error = ""
        self.dropped = self.errors = self.attempts = self.last_stamp = 0
        self.worker = threading.Thread(target=self._run, name="camera-capture")

    def start(self):
        self.worker.start()

    def close(self):
        self.stop.set()
        self.worker.join()

    def take(self):
        with self.lock:
            frame, self.frame = self.frame, None
            return frame

    def status(self):
        with self.lock:
            return (self.state, self.error, self.dropped, self.errors, self.attempts, self.last_stamp)

    def _run(self):
        cfg = self.config
        while not self.stop.is_set():
            try:
                with self.backend(cfg, self.stop) as source:
                    while not self.stop.is_set():
                        raw = source.read()
                        stamp = self.clock()
                        data = to_bgr(raw, cfg.width, cfg.height)
                        with self.lock:
                            self.dropped += self.frame is not None
                            self.frame = Frame(data, stamp)
                            self.last_stamp = stamp
                            self.state, self.error = "streaming", ""
                return
            except Stopped:
                return
            except (OSError, ValueError, CaptureError, subprocess.SubprocessError) as exc:
                with self.lock:
                    self.dropped += self.frame is not None
                    self.frame = None
                    self.errors += 1
                    self.error = str(exc)
                    if not cfg.auto_reconnect or self.attempts >= cfg.max_reconnect_attempts:
                        self.state = "failed"
                        return
                    self.state = "reconnecting"
                if self.stop.wait(cfg.reconnect_delay_sec):
                    return
                with self.lock:
                    self.attempts += 1
