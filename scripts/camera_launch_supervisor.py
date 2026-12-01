"""Translate TERM to Jazzy launch's clean INT shutdown path."""
import signal
import subprocess
import sys


def main(argv):
    child = None
    requested = False

    def interrupt(*_):
        nonlocal requested
        if requested:
            return
        requested = True
        if child is not None:
            child.send_signal(signal.SIGINT)

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    child = subprocess.Popen(argv, start_new_session=True)
    if requested:
        child.send_signal(signal.SIGINT)
    code = child.wait()
    if requested and code == -signal.SIGINT:
        return 0
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
