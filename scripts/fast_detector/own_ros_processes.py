#!/usr/bin/env python3
"""Wrap the existing watchdog; clean up only adopted descendants on abort."""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main(argv):
    # Camera capture starts a new session. Become its adopter if the watchdog
    # kills the camera node before the camera's own cleanup can run.
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
    pending = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda signum, frame: pending.append(signum))
    guard = subprocess.Popen(argv)
    if pending:
        guard.terminate()
    deadline = time.monotonic() + 125
    while guard.poll() is None:
        if pending or time.monotonic() >= deadline:
            guard.terminate()
            try:
                guard.wait(timeout=10)
            except subprocess.TimeoutExpired:
                guard.kill()
                guard.wait(timeout=2)
            break
        time.sleep(.05)
    children_path = Path(f"/proc/{os.getpid()}/task/{os.getpid()}/children")
    leaked = set()
    for signo in (signal.SIGTERM, signal.SIGKILL):
        children = [int(pid) for pid in children_path.read_text().split()]
        leaked.update(children)
        for pid in children:
            try:
                os.kill(pid, signo)  # unreaped children cannot have their PID reused
            except ProcessLookupError:
                pass
        until = time.monotonic() + 1
        while time.monotonic() < until:
            try:
                os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            time.sleep(.03)
    if leaked or pending:
        print(f"STOP: adopted descendants={sorted(leaked)}, signals={pending}", file=sys.stderr)
        return 2
    return guard.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
