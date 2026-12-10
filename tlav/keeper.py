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


def why(code: int, log: Path) -> dict:
    """Why the engine stopped: {"memory": bool, "text": plain words} (see server.crash_reason)."""
    from . import server
    try:
        text = log.read_text(errors="ignore")[-20000:]
    except OSError:
        text = ""
    # only what this run of the engine wrote (the log keeps the earlier runs)
    text = text.rsplit("--- The engine stopped; Tlav started it again ---", 1)[-1]
    return server.crash_reason(text, code)


def tell_page(cmd, note: dict) -> None:
    """Write the reason into the page the engine serves (it reads it again when it starts), so the
    page can tell a crash from running out of memory."""
    if "--serve-html-path" in cmd[:-1]:
        from . import web
        web.note_crash(Path(cmd[cmd.index("--serve-html-path") + 1]), note)


def _address(cmd):
    """The engine's address from its options (sd-server's names, or llama-server's)."""
    host, port = "127.0.0.1", None
    for i, a in enumerate(cmd[:-1]):
        if a in ("--listen-port", "--port"):
            port = int(cmd[i + 1]) if cmd[i + 1].isdigit() else None
        elif a in ("--listen-ip", "--host"):
            host = cmd[i + 1].split(",")[0]
    return ("127.0.0.1" if host == "0.0.0.0" else host), port


def port_free(host: str, port: int) -> bool:
    import socket
    s = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET)
    if os.name != "nt":
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # as the engines do: only a listener blocks it
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def wait_for_port(cmd, sleep=time.sleep, seconds: float = 90) -> None:
    """After a crash some systems (macOS, Windows) keep the port closed for up to a minute; an engine
    started before then can't listen and stops at once. Wait for it (the page waits longer)."""
    host, port = _address(cmd)
    if not port:
        return
    t0 = time.time()
    while time.time() - t0 < seconds and not port_free(host, port):
        sleep(1)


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
        reason = why(code, log)
        note = {"time": int(t * 1000), "code": code, "memory": reason["memory"], "text": reason["text"]}
        config.save_state(studio_crash=note)
        tell_page(cmd, note)
        if len(crashes) > LIMIT:
            with open(log, "a") as out:
                out.write(f"\n--- The engine stopped {len(crashes)} times in a few minutes; Tlav gave up ---\n")
            config.save_state(server_pid=None)
            return code or 1
        sleep(PAUSE)
        wait_for_port(cmd, sleep)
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
