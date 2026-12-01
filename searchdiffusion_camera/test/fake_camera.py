from searchdiffusion_camera.capture import Stopped
from searchdiffusion_camera.node import main


class FakeCamera:
    def __init__(self, cfg, stop):
        self.cfg, self.stop = cfg, stop
        size = cfg.width * cfg.height
        self.raw = bytes([76]) * size + bytes([85]) * (size // 4) + bytes([255]) * (size // 4)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self):
        if self.stop.wait(1 / self.cfg.fps):
            raise Stopped()
        return self.raw


if __name__ == "__main__":
    raise SystemExit(main(backend=FakeCamera))
