import math
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml


@dataclass(frozen=True)
class Config:
    camera_id: int = 0
    width: int = 640
    height: int = 480
    fps: float = 15.0
    encoding: str = "bgr8"
    frame_id: str = "camera_optical_frame"
    image_topic: str = "camera/image_raw"
    camera_info_topic: str = "camera/camera_info"
    camera_info_url: str = ""
    queue_size: int = 1
    publish_diagnostics: bool = True
    diagnostics_rate: float = 1.0
    auto_reconnect: bool = True
    reconnect_delay_sec: float = 2.0
    max_reconnect_attempts: int = 5

    def __post_init__(self):
        for key in ("camera_id", "width", "height", "queue_size", "max_reconnect_attempts"):
            if type(getattr(self, key)) is not int:
                raise ValueError(f"{key} must be an integer")
        for key in ("publish_diagnostics", "auto_reconnect"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if self.camera_id < 0 or not 1 <= self.queue_size <= 16:
            raise ValueError("camera_id must be nonnegative and queue_size must be 1..16")
        if not (128 <= self.width <= 1920 and self.width % 128 == 0
                and 64 <= self.height <= 1080 and self.height % 2 == 0):
            raise ValueError("Packed PiSP YUV420 requires aligned geometry (see README)")
        for name, low, high in (("fps", 1, 60), ("diagnostics_rate", 0.1, 10),
                                ("reconnect_delay_sec", 0, 60)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be finite and in [{low}, {high}]")
        if not 0 <= self.max_reconnect_attempts <= 100:
            raise ValueError("max_reconnect_attempts must be 0..100")
        if self.encoding != "bgr8" or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_/]*", self.frame_id):
            raise ValueError("Only bgr8 and a nonempty relative optical frame ID are supported")
        if len({self.image_topic, self.camera_info_topic, "diagnostics"}) != 3:
            raise ValueError("Topic names must be distinct")
        for topic in (self.image_topic, self.camera_info_topic):
            if not re.fullmatch(r"[A-Za-z_]\w*(/[A-Za-z_]\w*)*", topic, flags=re.ASCII):
                raise ValueError("Use relative ROS topic names")


def load_calibration(url, width, height):
    """Return CameraInfo fields; an empty dict leaves ROS K[0] == 0 (uncalibrated)."""
    if not url:
        return {}
    if url.startswith("file://"):
        uri = urlsplit(url)
        if uri.netloc or uri.query or uri.fragment or not uri.path.startswith("/"):
            raise ValueError("Expected a local file:///absolute/path calibration URL")
        url = unquote(uri.path)
    elif "://" in url:
        raise ValueError("Only local calibration YAML files are supported")
    doc = yaml.safe_load(Path(url).expanduser().read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or (doc.get("image_width"), doc.get("image_height")) != (width, height):
        raise ValueError("Calibration image dimensions must match the capture")

    model = doc.get("distortion_model")
    counts = {"plumb_bob": 5, "rational_polynomial": 8, "equidistant": 4}
    if model not in counts:
        raise ValueError("Unsupported distortion_model")

    def matrix(name, rows, cols):
        entry = doc.get(name)
        if not isinstance(entry, dict) or (entry.get("rows"), entry.get("cols")) != (rows, cols):
            raise ValueError(f"Invalid calibration matrix: {name}")
        data = entry.get("data")
        if not isinstance(data, list) or len(data) != rows * cols or any(
            type(x) not in (int, float) or not math.isfinite(x) for x in data
        ):
            raise ValueError(f"Invalid calibration values: {name}")
        return [float(x) for x in data]

    fields = dict(
        distortion_model=model, d=matrix("distortion_coefficients", 1, counts[model]),
        k=matrix("camera_matrix", 3, 3), r=matrix("rectification_matrix", 3, 3),
        p=matrix("projection_matrix", 3, 4),
    )
    if min(fields["k"][0], fields["k"][4], fields["p"][0], fields["p"][5]) <= 0:
        raise ValueError("Invalid focal lengths in calibration")
    return fields
