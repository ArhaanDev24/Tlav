"""Run llama-server (OpenAI-compatible API + built-in web chat) and a terminal chat client."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from typing import List, Optional

from . import config, keeper, runtime


def reach_host(host: str) -> str:
    """The address to talk to an engine listening on `host`: one listening on every address
    (0.0.0.0, or :: for IPv6) answers on this computer's own."""
    host = (host or "").strip()
    if host in ("", "0.0.0.0"):
        return "127.0.0.1"
    if host in ("::", "[::]"):
        return "::1"
    return host.strip("[]")


def url_host(host: str) -> str:
    """For an address in a link: IPv6 goes in brackets (http://[::1]:8080)."""
    h = reach_host(host)
    return f"[{h}]" if ":" in h else h


def port_free(host: str, port: int, strict: bool = False) -> bool:
    """Can a server listen here? (Binding is the honest test: another program may be listening.)
    strict: test the way the picture engine binds (without SO_REUSEADDR), so a port still resting
    after another engine stopped a moment ago counts as busy: that engine would fail to start there."""
    import socket
    host = (host or "").strip("[]")
    s = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "nt":
            # On Windows SO_REUSEADDR lets two programs share a port; ask for it exclusively instead.
            s.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", -5), 1)
        elif not strict:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host or "127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def pick_port(host: str, port: int, tries: int = 20, strict: bool = False) -> int:
    if ":" in (host or ""):
        import socket
        try:
            socket.socket(socket.AF_INET6, socket.SOCK_STREAM).close()
        except OSError:
            raise RuntimeError(f"This computer can't use IPv6 addresses ({host}). For every address "
                               "on your network use --host 0.0.0.0 instead.") from None
    for p in range(port, port + tries):
        if port_free(host, p, strict):
            return p
    raise RuntimeError(f"Ports {port}-{port + tries - 1} are all in use; pass --port with a free one.")


def log_path():
    """The model server's log (its own error messages end up here)."""
    return config.home() / "server.log"


class SlowLoad(RuntimeError):
    """The engine was still loading when Tlav stopped waiting (a cluster's layers over a slow network)."""


def _io_bytes(pid: int) -> Optional[int]:
    """A number that grows while a load is still going (Linux): what the engine has read and written,
    plus what this computer has sent over the network (layers going to the other computers' engines
    don't always show up in the first). None where it can't be seen."""
    total, seen = 0, False
    try:
        with open(f"/proc/{pid}/io") as f:
            vals = dict(ln.split(":", 1) for ln in f.read().splitlines() if ":" in ln)
        total += int(vals.get("rchar", 0)) + int(vals.get("wchar", 0))
        seen = True
    except (OSError, ValueError):
        pass
    try:
        with open("/proc/net/dev") as f:
            for ln in f.read().splitlines()[2:]:
                cols = ln.split(":", 1)[1].split()
                total += int(cols[8])                # bytes sent
        seen = True
    except (OSError, ValueError, IndexError):
        pass
    return total if seen else None


STALL = 240   # seconds without any reading or sending before a still-loading engine counts as stuck


def start(args: List[str], wait: bool = True, timeout: int = 900, detach: bool = False,
          exe: Optional[str] = None, keep: bool = False, longest: int = 0) -> subprocess.Popen:
    """longest: for a slow load (a cluster sends its layers over the network), keep waiting past
    `timeout` up to this many seconds while the engine is still reading or sending; where that can't be
    seen (not Linux), simply wait that long."""
    """Start an engine (llama-server, or sd-server for pictures and videos) and wait until it answers.
    keep: run it through Tlav's keeper (tlav/keeper.py), which starts it again if it dies later on."""
    exe = exe or runtime.require("llama-server")
    args = list(args)
    # sd-server spells its address options differently; Tlav uses llama-server's names throughout
    port_opt, host_opt = ("--listen-port", "--listen-ip") if "--listen-port" in args else ("--port", "--host")
    if port_opt in args:
        i = args.index(port_opt) + 1
        host = (args[args.index(host_opt) + 1] if host_opt in args else "127.0.0.1").split(",")[0]
        want = int(args[i])
        got = pick_port(host, want, strict=True)
        if got != want and _listening(host, want):
            # Something else (another AI app, an old Tlav) already uses the port. Never talk to it
            # by mistake: start on the next free port instead. (When nothing listens there, the port
            # is only resting after an engine stopped a moment ago: no need to mention it.)
            print(f"  Port {want} is busy (another program uses it); Tlav will use {got}. "
                  "To pick your own: tlav port NUMBER")
            args[i] = str(got)
    kw = {}
    if detach:
        if os.name == "nt":
            kw["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True
    # several addresses ("127.0.0.1,100.x.y.z": this PC and the private network): Tlav talks to the first
    host = (args[args.index(host_opt) + 1] if host_opt in args else "127.0.0.1").split(",")[0]
    keyed = "--api-key-file" in args or "--api-key" in args
    for attempt in range(6):
        cmd, env = [exe] + args, None
        if keep:
            for name in (keeper.PID_FILE, keeper.EXIT_FILE):
                try:
                    (config.home() / name).unlink()
                except OSError:
                    pass
            # the keeper writes the engine's log itself; its own few words go to keeper.log
            cmd = [sys.executable, "-m", "tlav.keeper", str(log_path())] + cmd
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(
                [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))] +
                ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])))
        log = open(config.home() / ("keeper.log" if keep else "server.log"), "w")
        t_start = time.time()
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, **kw)
        except OSError as e:
            log.close()
            runtime.check_not_blocked(e, exe)
            raise
        log.close()                          # the engine has its own copy of the file
        port = args[args.index(port_opt) + 1] if port_opt in args else str(config.default_port())
        url = f"http://{url_host(host)}:{port}"
        # server_starting: an engine (or the keeper starting one) that is still loading counts as running, so
        # the model menu's helper doesn't leave while a big picture model loads for a minute or more
        config.save_state(server_url=url, server_pid=None if keep else proc.pid, keeper_pid=None, server_keyed=keyed,
                          server_host=args[args.index(host_opt) + 1] if host_opt in args else "127.0.0.1",
                          server_starting=proc.pid,
                          # moved to another port for once (its own is still closed after an engine stopped): the
                          # next start goes back, because the browser keeps saved chats by address
                          **({"home_port": want} if port_opt in args else {}))
        if not wait:
            return proc
        t0 = time.time()
        moved_at, last_io = t0, None

        def waiting() -> bool:
            nonlocal moved_at, last_io
            now = time.time()
            if now - t0 < timeout:
                return True
            if now - t0 >= max(timeout, longest):
                return False
            io = _io_bytes(proc.pid)
            if io is None:
                return True                  # can't see its progress here: wait the longer time
            if io != last_io:
                moved_at, last_io = now, io
            return now - moved_at < STALL    # still loading: wait on; quiet for minutes: stuck
        try:
            while waiting():
                if proc.poll() is not None:
                    if _port_taken(time.time() - t_start) and port_opt in args and attempt < 5:
                        break                    # the port is still resting after an engine stopped: next one
                    config.save_state(server_starting=None)
                    raise EngineStopped(why_failed(config.home() / "server.log", _engine_code(proc, keep)))
                if healthy(url) and proc.poll() is None:
                    if keep:
                        # the keeper takes it on from here: from now on it starts the engine again if it dies
                        config.save_state(server_pid=_kept_pid(), keeper_pid=proc.pid)
                    config.save_state(server_starting=None)
                    return proc
                time.sleep(0.5 if time.time() - t0 < 10 else 1)
            else:
                _give_up(proc.pid, keep)         # don't leave it loading in the background, holding memory
                raise SlowLoad(f"The AI engine did not become ready in time. Details: {config.home() / 'server.log'}")
        except KeyboardInterrupt:            # Ctrl+C while it loads: it would go on loading in the background
            _give_up(proc.pid, keep)
            raise
        i = args.index(port_opt) + 1
        args[i] = str(pick_port(host, int(args[i]) + 1, strict=True))
    return proc


def _give_up(pid: int, keep: bool) -> None:
    """End an engine that is still loading, and forget it."""
    _end(pid)
    if keep and _kept_pid():
        _end(_kept_pid())                    # (Windows ends the keeper at once, without its engine)
    config.save_state(server_pid=None, server_starting=None)


def _kept_pid() -> Optional[int]:
    """The engine the keeper started (its number changes each time the keeper starts it again)."""
    try:
        return int((config.home() / keeper.PID_FILE).read_text().strip())
    except (OSError, ValueError):
        return None


def _engine_code(proc, keep: bool) -> Optional[int]:
    """How the engine ended (through the keeper: the code it passed on)."""
    if not keep:
        return proc.returncode
    try:
        return int((config.home() / keeper.EXIT_FILE).read_text().strip())
    except (OSError, ValueError):
        return proc.returncode


def _port_taken(seconds: float) -> bool:
    """Did the engine stop at once because it couldn't take its port? (After another engine stopped,
    the system keeps the port closed for up to a minute; neither engine can listen there meanwhile.)"""
    try:
        text = open(config.home() / "server.log", errors="ignore").read()[-4000:].lower()
    except OSError:
        return False
    if "bind" in text and ("couldn't" in text or "failed" in text or "address already in use" in text):
        return True
    lines = [line for line in text.splitlines() if line.strip()]
    # the picture engine says "listening" before it really binds, then exits without a word
    return seconds < 15 and bool(lines) and "listening on" in lines[-1]


class EngineStopped(RuntimeError):
    """The engine exited while starting (as opposed to never becoming ready in time)."""


# what a crash signal means, in plain words (macOS and Linux)
_SIGNALS = {4: "the processor met an instruction it doesn't have (an engine made for a newer processor)",
            9: "the system stopped it, most often because the computer ran out of memory",
            10: "it crashed (bus error)", 11: "it crashed (segmentation fault)", 6: "it stopped itself (abort)"}


_NO_MEMORY = ("failed to allocate", "out of memory", "cannot allocate", "unable to allocate", "outofdevicememory",
              "out of device memory", "allocatememory", "cudamalloc failed")


def ran_out_of_memory(text: str) -> bool:
    low = text.lower()
    return any(w in low for w in _NO_MEMORY) or bool(re.search(r"allocation of size \d+ failed", low))


def crash_reason(text: str, code=None) -> dict:
    """Why a running engine stopped, from its log and how it ended: {"memory": ran out of memory?,
    "text": in plain words}. Only memory gets better with a smaller picture; the rest doesn't."""
    if ran_out_of_memory(text):
        return {"memory": True, "text": "the computer or its graphics card ran out of memory"}
    line = next((ln.strip() for ln in reversed(text.splitlines()) if "GGML_ASSERT" in ln or "unassert(" in ln
                 or re.search(r"assert(ion)?\b.*failed", ln, re.I)), "")
    if line:
        line = re.sub(r"^.*[\\/](src[\\/])", r"\1", line)     # the build machine's folders mean nothing here
        return {"memory": False, "text": "it hit one of its own checks (" + line[:200] + ")"}
    if code in (-9, 137, 9):
        return {"memory": True, "text": _SIGNALS[9]}
    if code is not None and code < 0 and -code in _SIGNALS:
        return {"memory": False, "text": _SIGNALS[-code]}
    return {"memory": False, "text": f"the engine stopped unexpectedly (exit code {code})"}


def why_failed(log_path, code=None) -> str:
    """Turn the engine's log (and how it ended) into a plain reason for a failed start."""
    try:
        text = open(log_path, errors="ignore").read()[-20000:]
    except OSError:
        text = ""
    low = text.lower()
    # "failed to load model" alone says nothing: the engine writes it after any reason (memory, a
    # graphics card problem...). Only these mean the file itself is bad.
    if "invalid magic" in low or "tensor data is not within" in low or "failed to read" in low \
            or "unexpectedly reached end of file" in low or "file is truncated" in low:
        reason = ("the model file looks damaged or incomplete. Delete it and run `tlav` (or `tlav setup`) "
                  "again to download a fresh copy")
    elif "unknown model architecture" in low:
        reason = "this AI engine is too old for this model. Run `tlav install-runtime` to update it"
    elif ran_out_of_memory(text):
        reason = "there wasn't enough free memory. Close other programs, or run `tlav setup` to pick a smaller model"
    elif "invalid argument: --rpc" in low or "unknown argument: --rpc" in low:
        reason = ("this computer's AI engine was made without cluster support, so it can't spread the model "
                  "over other computers. Run `tlav doctor` to see how to get one that can")
    elif "rpc" in low and ("failed" in low or "error" in low):
        reason = ("a cluster worker didn't accept the model. Check `tlav worker` runs on each computer and that they "
                  "all run the same AI engine build (`tlav install-runtime` on each)")
    elif "unassert(" in text or "assertion" in low and "failed" in low:
        # the engine stopped on one of its own checks: its words are the real reason (a crash signal
        # here only says how it stopped)
        line = next((ln.strip() for ln in reversed(text.splitlines()) if "unassert(" in ln or "ssert" in ln), "")
        reason = "the AI engine stopped on an internal check: " + line[:220]
    elif code is not None and code < 0 and -code in _SIGNALS:
        reason = _SIGNALS[-code]
    else:
        generic = ("failed to load model", "exiting due to model loading error", "error loading model\n")
        errors = [ln.split(" E ", 1)[-1].strip() for ln in text.splitlines() if " E " in ln]
        errors += [ln.strip() for ln in text.splitlines() if re.search(r"\berror\b|failed|abort|exception", ln, re.I)
                   and " W " not in ln and ln.strip() not in errors]
        errors = [e for e in errors if not any(g.strip() in e.lower() for g in generic)] or errors
        last = [ln.strip() for ln in text.splitlines() if ln.strip()][-2:]
        reason = ("the engine said: " + errors[-1] if errors else "it stopped while starting" +
                  (f" (last words: {' / '.join(last)})" if last else ""))[:400]
    return f"The model couldn't start: {reason}.\n  Details: {log_path}"


def healthy(url: str) -> bool:
    """The engine answers: llama-server's /health, or the picture engine's model status."""
    for path in ("/health", "/sdcpp/v1/models/status"):
        try:
            with config.local_open(url + path, timeout=3) as r:
                if r.status == 200:
                    return True
        except urllib.error.HTTPError as e:
            if e.code == 503 and path == "/health":
                return False                     # llama-server still loading the model
        except (urllib.error.URLError, OSError):
            return False                         # nothing listens there
    return False


def has_screen() -> bool:
    """Can a browser open where the person is? Not on a Linux computer without a desktop (a headless
    server), and not when they came in over SSH (it would open on the far computer's screen, if any)."""
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


NO_SCREEN = ("No screen here, so no browser opened. To use the chat from another computer on your network: "
             "`tlav stop`, then `tlav run --host 0.0.0.0`. Tlav prints a link with the chat's key to open there.")


def _menu_port() -> Optional[int]:
    """The model menu helper's port, when it runs on this computer only (the page calls it from the
    browser, so a tunnel has to bring it along too)."""
    try:
        from . import switcher
        i = switcher.info() or switcher.ensure()
        return int(i["port"]) if i and not i.get("key") else None
    except Exception:  # noqa: BLE001 - the tunnel works without the menu
        return None


def ssh_tunnel(port: int, menu: Optional[int] = None) -> Optional[str]:
    """Over SSH: the command that brings this computer's page to the one the person sits at, filled in
    (its user and address), or None when not over SSH. Nothing is opened to the network this way.
    `menu`: the model menu's port, forwarded too so models can be switched from the page."""
    conn = (os.environ.get("SSH_CONNECTION") or "").split()
    if len(conn) < 3:
        return None
    try:
        import getpass
        user = getpass.getuser()
    except Exception:  # noqa: BLE001
        user = os.environ.get("USER") or "you"
    here = conn[2] if ":" not in conn[2] else f"[{conn[2]}]"
    # SSH_CONNECTION is "client-ip client-port server-ip server-port": a server on another port needs -p
    sshport = f" -p {conn[3]}" if len(conn) > 3 and conn[3].isdigit() and conn[3] != "22" else ""
    extra = f" -L {menu}:127.0.0.1:{menu}" if menu and menu != port else ""
    return f"ssh{sshport} -L {port}:127.0.0.1:{port}{extra} {user}@{here}"


def no_screen_help(port: int, chat: bool = True) -> str:
    """What to do on a computer with no screen: over SSH, a tunnel (works for every Tlav page);
    otherwise, for the chat, opening it to the home network with its key."""
    tunnel = ssh_tunnel(port, _menu_port() if os.environ.get("SSH_CONNECTION") else None)
    if tunnel:
        return (f"No screen here, so no browser opened. On the computer you're using, open a new terminal and run:\n"
                f"      {tunnel}\n"
                f"    then open http://127.0.0.1:{port} in its browser. It stays private: nothing is opened to the network.")
    if chat:
        return NO_SCREEN
    return ("No screen here, so no browser opened. From another computer, connect with "
            f"`ssh -L {port}:127.0.0.1:{port}` followed by your user@address for this one, then open "
            f"http://127.0.0.1:{port} there.")


def open_browser(url: str) -> None:
    """Open the page in the person's browser. On Linux the browser's own messages are kept out of Tlav's
    terminal: Chromium prints log lines there ("Check failed: ... zygote"), which look like Tlav's errors."""
    try:
        if sys.platform.startswith("linux") and shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            return
        webbrowser.open(url)
    except Exception:
        pass


def headers(extra: Optional[dict] = None) -> dict:
    """What Tlav sends with each request to its engine: the chat's key, when it asks for one."""
    h = dict(extra or {})
    if config.load_state().get("server_keyed"):
        from . import remote
        h["Authorization"] = "Bearer " + remote.key()
    return h


def browser_url(url: str) -> str:
    """The address to open in a browser: with the key, when the chat asks for one."""
    if config.load_state().get("server_keyed"):
        from . import remote
        return url.rstrip("/") + "/#key=" + remote.key()
    return url


def stream_chat(url: str, messages: list, max_tokens: int = 1024) -> str:
    body = json.dumps({"messages": messages, "stream": True, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body,
                                 headers=headers({"Content-Type": "application/json"}))
    text = []
    with config.local_open(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content") or ""
            except (ValueError, KeyError, IndexError):
                continue
            sys.stdout.write(delta)
            sys.stdout.flush()
            text.append(delta)
    print()
    return "".join(text)


def chat_loop(url: str, system: Optional[str] = None) -> None:
    messages = [{"role": "system", "content": system}] if system else []
    print("Chatting with your local model. Type /exit to quit, /reset to clear history.\n")
    while True:
        try:
            user = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not user:
            continue
        if user in ("/exit", "/quit"):
            return
        if user == "/reset":
            messages = messages[:1] if system else []
            continue
        messages.append({"role": "user", "content": user})
        sys.stdout.write("ai  > ")
        reply = stream_chat(url, messages)
        messages.append({"role": "assistant", "content": reply})


# ------------------------------------------------------------------ status / stop

def pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, errors="replace").stdout
        return f'"{pid}"' in out
    try:
        # reap it if we started it ourselves (a finished child stays a "zombie" until reaped)
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except (ChildProcessError, OSError):
        pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def memory_gb(pid: int) -> dict:
    """{'used': private memory, 'cache': reclaimable file-mapped pages} in GB, best effort.

    Plain RSS double-counts on CPUs where llama.cpp repacks weights into a
    faster layout: the original file stays mapped but the OS can drop it.
    """
    path = f"/proc/{pid}/status"
    if os.path.exists(path):
        text = open(path).read()
        def kb(key):
            m = re.search(key + r":\s+(\d+) kB", text)
            return int(m.group(1)) / 1024 ** 2 if m else 0.0
        return {"used": kb("RssAnon") + kb("RssShmem"), "cache": kb("RssFile")}
    if os.name == "nt":
        got = _windows_memory(pid)
        if got:
            return windows_split(*got)
    rss = rss_gb(pid)
    return {"used": rss, "cache": None}


def windows_split(working_set: int, private: int) -> dict:
    """Windows counts the model's file, mapped into memory, in the working set: that part is a cache it can drop."""
    used = min(working_set, private)
    return {"used": used / 1024 ** 3, "cache": (working_set - used) / 1024 ** 3}


def _windows_memory(pid: int):
    """(working set, private bytes) of a process on Windows, or None."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                           "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)      # type: ignore[attr-defined]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.OpenProcess(0x1000, False, int(pid))              # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            c = Counters()
            c.cb = ctypes.sizeof(Counters)
            ok = k32.K32GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
            return (c.WorkingSetSize, c.PrivateUsage) if ok else None
        finally:
            k32.CloseHandle(h)
    except (OSError, AttributeError, ValueError):
        return None


def rss_gb(pid: int) -> Optional[float]:
    """Resident memory of a process in GB (best effort, no dependencies)."""
    try:
        if os.path.exists(f"/proc/{pid}/status"):
            m = re.search(r"VmRSS:\s+(\d+) kB", open(f"/proc/{pid}/status").read())
            return int(m.group(1)) / 1024 ** 2 if m else None
        if os.name != "nt":
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, errors="replace").stdout
            return int(out.strip()) / 1024 ** 2 if out.strip() else None
    except (OSError, ValueError):
        pass
    return None


def get_json(url: str) -> Optional[dict]:
    try:
        with config.local_open(urllib.request.Request(url, headers=headers()), timeout=3) as r:
            return json.load(r)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def status() -> dict:
    st = config.load_state()
    pid, url = st.get("server_pid"), st.get("server_url")
    alive = pid_alive(pid) and is_engine(pid)
    info = {"running": bool(alive and url and healthy(url)), "pid": pid if alive else None, "url": url,
            "active": st.get("active")}
    if alive:
        info["memory"] = memory_gb(pid)
        props = get_json(url + "/props") if url else None
        if props:
            info["model_path"] = props.get("model_path")
            info["ctx"] = props.get("default_generation_settings", {}).get("n_ctx")
    return info


ENGINE_EXES = ("llama-server", "sd-server", "ace-server", "mm-server")   # chat; pictures/video; music


def is_engine(pid: Optional[int]) -> bool:
    """Is this process really one of Tlav's engines? (A saved PID can be reused by another program.)"""
    if not pid:
        return False
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                                 capture_output=True, text=True, errors="replace").stdout.lower()
            return any(k in out for k in ENGINE_EXES)
        cmdline = f"/proc/{pid}/cmdline"
        if os.path.exists(cmdline):
            data = open(cmdline, "rb").read()
            return any(k.encode() in data for k in ENGINE_EXES + ("llamafile",))
        out = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, errors="replace").stdout
        # llamafile (the engine on older Macs) runs under its loader, with its own path as an argument
        return any(k in out for k in ENGINE_EXES + ("llamafile",))
    except OSError:
        return True   # can't tell: fall back to trusting the saved PID


def _is_keeper(pid: int) -> bool:
    """Is this process really Tlav's keeper? (A saved number can belong to another program later.)"""
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                                 capture_output=True, text=True, errors="replace").stdout.lower()
            return f'"{pid}"' in out and "python" in out
        if os.path.exists(f"/proc/{pid}/cmdline"):
            return b"tlav.keeper" in open(f"/proc/{pid}/cmdline", "rb").read()
        out = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                             errors="replace").stdout
        return "tlav.keeper" in out
    except OSError:
        return False


def _listening(host: str, port: int) -> bool:
    import socket
    try:
        with socket.create_connection((reach_host(host), port), timeout=1):
            return True
    except OSError:
        return False


def _strays_windows(home: str, skip: Optional[int] = None) -> List[int]:
    """Windows: Tlav's own engines (and keepers) still running that Tlav lost track of. Each can hold
    several GB of RAM and of the graphics card's memory, so the next model runs out of memory."""
    names = " or ".join(f"Name='{n}.exe'" for n in ENGINE_EXES) + " or Name='python.exe' or Name='pythonw.exe'"
    script = (f'Get-CimInstance Win32_Process -Filter "{names}" | '
              'ForEach-Object { "$($_.ProcessId)`t$($_.ExecutablePath)`t$($_.CommandLine)" }')
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                             capture_output=True, text=True, errors="replace", timeout=30,
                             creationflags=0x08000000).stdout                 # CREATE_NO_WINDOW
    except (OSError, subprocess.TimeoutExpired):
        return []
    return _windows_strays_in(out, home, skip)


def _windows_strays_in(out: str, home: str, skip: Optional[int] = None) -> List[int]:
    """The PowerShell listing (pid, program, command line per line): keepers first, then engines."""
    keepers, engines = [], []
    low_home = home.lower().rstrip("\\/") + "\\"
    for line in out.splitlines():
        pid, _, rest = line.strip().partition("\t")
        exe, _, cmd = rest.partition("\t")
        if not pid.isdigit() or int(pid) == skip or int(pid) == os.getpid():
            continue
        if "tlav.keeper" in cmd and home.lower() in cmd.lower():
            keepers.append(int(pid))
        elif exe.lower().startswith(low_home) and os.path.basename(exe.replace("\\", "/")).lower()[:-4] in ENGINE_EXES:
            engines.append(int(pid))
    return keepers + engines


def _strays(skip: Optional[int] = None) -> List[int]:
    """Engines started from Tlav's own folder that Tlav lost track of (after a crash or a failed
    start): they would keep holding memory. Only Tlav's own engines (and their keepers) count."""
    home = str(config.home())
    if os.name == "nt":
        return _strays_windows(home, skip)
    try:
        out = subprocess.run(["ps", "-axwwo", "pid=,command="], capture_output=True, text=True, errors="replace", timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        cmd = cmd.strip()
        # the program's path may have spaces in Tlav's own part ("/Users/John Smith/.tlav/...")
        exe = home + cmd[len(home):].split(" ", 1)[0] if cmd.startswith(home + os.sep) else cmd.split(" ", 1)[0]
        if pid.isdigit() and int(pid) != skip and exe.startswith(home) and \
                os.path.basename(exe) in ENGINE_EXES:
            found.append(int(pid))
        elif pid.isdigit() and int(pid) not in (skip, os.getpid()) and " -m tlav.keeper " in f" {cmd} " \
                and f" {home}{os.sep}" in cmd:
            found.insert(0, int(pid))             # a keeper: first, so it doesn't start its engine again
        elif pid.isdigit() and int(pid) != skip and os.path.basename(exe).startswith(".ape") and \
                f"{home}/runtime/llamafile/" in cmd and " --server" in cmd:
            found.append(int(pid))              # llamafile, started by Tlav, running under its loader
    return found


def _end(pid: int) -> None:
    if os.name == "nt":
        # /T: the whole tree. Python in a virtual environment is a small launcher with the real Python as
        # its child: ending only the launcher would leave the program running
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        for _ in range(100):                 # until it has really gone and given its memory back
            if not pid_alive(pid):
                return
            time.sleep(0.1)
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    # wait until it has really exited and freed its memory and port
    for _ in range(100):
        if not pid_alive(pid):
            return
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def stop() -> bool:
    """Stop Tlav's engine (and any it lost track of). True when one was running."""
    st = config.load_state()
    kept = st.get("keeper_pid")
    kept = bool(kept and pid_alive(kept) and _is_keeper(kept)) and kept
    if kept:
        _end(kept)                           # first, so it doesn't start the engine again (it ends it too)
        config.save_state(keeper_pid=None)
    st = config.load_state()
    pid = st.get("server_pid")
    mine = pid_alive(pid) and is_engine(pid)
    if mine:
        _end(pid)
    strays = _strays(pid if mine else None)
    try:
        from . import apps
        for_apps = apps.pids()              # models your own apps started (tlav api): theirs to stop
    except Exception:  # noqa: BLE001 - an unreadable record must not stop `tlav stop`
        for_apps = set()
    checking = st.get("llib_check") or [None, None]      # [engine, LLIB]: LLIB's quiz has an engine of its own
    if pid_alive(checking[1]):
        for_apps = set(for_apps) | {checking[0]}       # (starting a chat meanwhile ended it, and the quiz with it)
    strays = [p for p in strays if p not in for_apps]
    for other in strays:
        _end(other)
    if pid or st.get("server_starting"):
        config.save_state(server_pid=None, server_starting=None)   # gone now (or the number belongs to another program)
    return bool(kept or mine or strays)
