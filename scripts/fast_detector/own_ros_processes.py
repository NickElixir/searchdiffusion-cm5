#!/usr/bin/env python3
"""Wrap the existing watchdog; clean up only adopted descendants on abort."""
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def main(argv, deadline_seconds=125):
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
    deadline = time.monotonic() + deadline_seconds
    timed_out = False
    while guard.poll() is None:
        timed_out = time.monotonic() >= deadline
        if pending or timed_out:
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
        until = time.monotonic() + 1
        signalled = set()
        while time.monotonic() < until:
            children = {int(pid) for pid in children_path.read_text().split()}
            if not children:
                break
            leaked.update(children)
            for pid in children - signalled:
                try:
                    os.kill(pid, signo)  # unreaped children cannot have their PID reused
                except ProcessLookupError:
                    pass
            signalled.update(children)
            try:
                while (reaped := os.waitpid(-1, os.WNOHANG)[0]) != 0:
                    signalled.discard(reaped)
            except ChildProcessError:
                break
            time.sleep(.03)
    remaining = children_path.read_text().split()
    if leaked or remaining or pending or timed_out:
        print(f"STOP: adopted descendants={sorted(leaked)}, remaining={remaining}, "
              f"signals={pending}, timeout={timed_out}", file=sys.stderr)
        return 2
    return guard.returncode


if __name__ == "__main__":
    args = sys.argv[1:]
    long_window = args[:1] == ["--sustained"]
    raise SystemExit(main(args[1:] if long_window else args, 365 if long_window else 125))
