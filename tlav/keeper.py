"""Keeps the picture engine running.

The picture page talks straight to sd-server, so when the engine dies in the middle of a picture
(most often the computer ran out of memory and the system stopped it) nothing would bring it back,
and every later prompt would fail. Tlav starts it through this small keeper instead: it waits on the
engine and starts it again when it stops on its own (a few times at most), while the page tries again
at a smaller size. `tlav stop` ends the keeper first, so a stop is never undone.

Run as: python -m tlav.keeper <log file> <engine> [engine options...]
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import config

LIMIT = 3            # restarts...
WINDOW = 600         # ...within this many seconds; more means something is broken: give up
PAUSE = 2.0          # let the memory and the port free up before starting again

PID_FILE = "engine.pid"
EXIT_FILE = "engine.exit"


def pid_file() -> Path:
    return config.home() / PID_FILE


def _out_of_memory(code: int, log: Path) -> bool:
    if code in (-9, 137, -1073741571, 3221225725):   # killed by the system / Windows stack overflow
        return True
    try:
        from . import server
        return server.ran_out_of_memory(log.read_text(errors="ignore")[-20000:])
    except OSError:
        return False


def run(cmd, log: Path, sleep=time.sleep, now=time.time) -> int:
    """Start the engine and keep it running. Returns when it was stopped, or gave up."""
    state = {"proc": None, "stopping": False}

    def stop(*_):
        state["stopping"] = True
        p = state["proc"]
        if p and p.poll() is None:
            p.terminate()

    for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), stop)
            except (OSError, ValueError):
                pass
    kw = {"creationflags": 0x08000000} if os.name == "nt" else {}     # CREATE_NO_WINDOW
    crashes = []
    first = True
    while True:
        with open(log, "w" if first else "a") as out:
            if not first:
                out.write("\n--- The engine stopped; Tlav started it again ---\n")
                out.flush()
            state["proc"] = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out,
                                             stderr=subprocess.STDOUT, **kw)
        pid_file().write_text(str(state["proc"].pid))
        if not first:
            config.save_state(server_pid=state["proc"].pid)
        first = False
        code = state["proc"].wait()
        if state["stopping"]:
            return 0
        if config.load_state().get("keeper_pid") != os.getpid():
            # it stopped while starting (Tlav hadn't taken it on yet): Tlav says why, no restart
            (config.home() / EXIT_FILE).write_text(str(code))
            return 1
        t = now()
        crashes = [c for c in crashes if t - c < WINDOW] + [t]
        config.save_state(studio_crash={"time": int(t), "code": code, "memory": _out_of_memory(code, log)})
        if len(crashes) > LIMIT:
            with open(log, "a") as out:
                out.write(f"\n--- The engine stopped {len(crashes)} times in a few minutes; Tlav gave up ---\n")
            config.save_state(server_pid=None)
            return code or 1
        sleep(PAUSE)
        if state["stopping"]:
            return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("usage: python -m tlav.keeper <log file> <engine> [options...]", file=sys.stderr)
        return 2
    return run(argv[1:], Path(argv[0]))


if __name__ == "__main__":
    sys.exit(main())
