"""Versioned API shim retaining the reviewed watchdog_v3 cleanup primitives."""
from watchdog_v3 import Abort, done, stop_owned

__all__ = ["Abort", "done", "stop_owned"]
