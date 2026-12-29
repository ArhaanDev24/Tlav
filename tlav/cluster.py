"""Combine several computers into one AI machine.

How it works
------------
* Each helper computer runs `tlav worker`. That starts llama.cpp's
  `rpc-server`, which offers this machine's RAM and CPU to a main computer,
  plus a tiny UDP responder so the main computer can find it automatically.
* The main computer runs `tlav cluster scan` (or `tlav cluster add IP`) and
  then `tlav setup --cluster` / `tlav run --cluster`. llama-server loads the
  model and sends each worker its share of the layers over the network.

Far apart: computers in different places join through a private network app
(Tailscale, see remote.py). `tlav worker --remote` listens on that network, and
the main computer finds it there by asking each of the network's computers.

Security: rpc-server has no authentication. Anyone who can reach its port can
run computations on it and read the tensors it holds. Only use it on a home
network you trust or your own private network, never on public Wi-Fi, and never
forward the port on your router (Tlav refuses internet addresses). The optional
discovery token only prevents accidental joins.
"""

import hmac
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional

from . import __version__, benchmark, config, hardware, remote, runtime
from .planner import RPC_FIXED_MS_PER_TOKEN, RPC_ROUNDTRIPS_PER_TOKEN, Node

RPC_PORT = 50052
DISCOVERY_PORT = 50053
MAGIC = "tlav-cluster-v1"


def lan_ip() -> str:
    """IP of the interface used to reach the local network (no packets are sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def _token_ok(expected: Optional[str], given: Optional[str]) -> bool:
    if not expected:
        return True
    return bool(given) and hmac.compare_digest(expected.encode(), str(given).encode())


# ------------------------------------------------------------------ messages

def make_query(token: Optional[str] = None) -> bytes:
    return json.dumps({"magic": MAGIC, "type": "query", "token": token}).encode()


def make_reply(info: dict) -> bytes:
    return json.dumps(dict(info, magic=MAGIC, type="worker")).encode()


def parse(data: bytes) -> Optional[dict]:
    try:
        msg = json.loads(data.decode())
    except (ValueError, RecursionError):            # (RecursionError: brackets in brackets in brackets...)
        return None
    return msg if isinstance(msg, dict) and msg.get("magic") == MAGIC else None


def worker_info(rpc_host: str, rpc_port: int, hw: hardware.Hardware, gbps: float) -> dict:
    return {"hostname": socket.gethostname(), "rpc_host": rpc_host, "rpc_port": rpc_port,
            "version": __version__, "engine": runtime.engine_version(), "hardware": hw.to_dict(),
            "gbps": round(gbps, 2)}


def engine_mismatch(worker: dict) -> Optional[str]:
    """A warning if the worker runs a different llama.cpp build (they can't work together)."""
    theirs, ours = worker.get("engine"), runtime.engine_version()
    # the same commit can be printed shorter or longer (46ba8b7 / 46ba8b700): one starts the other
    if theirs and ours and not (theirs.startswith(ours) or ours.startswith(theirs)):
        return (f"{worker.get('hostname', worker['endpoint'])} runs AI engine build {theirs}, this PC runs {ours}. "
                "Different builds can't share a model: run `tlav update` on both computers so they match.")
    return None


# ------------------------------------------------------------------ plain-words help

def firewall_help(os_name: Optional[str], rpc_port: int = RPC_PORT, discovery_port: int = DISCOVERY_PORT) -> str:
    """How to let the main computer in, for the helper's operating system."""
    o = (os_name or "").lower()
    if o.startswith("win"):
        return ("On that Windows PC, click \"Allow access\" when Windows asks about the firewall, or run this once\n"
                "    in PowerShell opened as administrator:\n"
                f"      New-NetFirewallRule -DisplayName 'Tlav worker' -Direction Inbound -Protocol TCP -LocalPort {rpc_port} "
                "-Action Allow\n"
                f"      New-NetFirewallRule -DisplayName 'Tlav discovery' -Direction Inbound -Protocol UDP -LocalPort "
                f"{discovery_port} -Action Allow")
    if o.startswith(("darwin", "mac")):
        return ("On that Mac, click \"Allow\" when macOS asks about incoming connections, or open System Settings >\n"
                "    Network > Firewall > Options and allow rpc-server.")
    return ("On that Linux PC, if a firewall is on, run:\n"
            f"      sudo ufw allow {rpc_port}/tcp && sudo ufw allow {discovery_port}/udp")


NOT_FOUND_HELP = """No helper computers answered. Check that:
  1. Each helper has Tlav installed and is showing the `tlav worker` screen.
  2. They're on the same network as this computer (same Wi-Fi or router).
  3. Their firewall lets Tlav in (Windows asks the first time: click "Allow access").
Still nothing? Add a helper by the address shown on its screen:  tlav cluster add 192.168.1.23"""


class Activity:
    """Reads rpc-server's output to tell whether a main computer is using this PC right now.

    rpc-server prints one line per connection. Quick checks from Tlav (is it reachable?) open
    and close at once; a main computer running a model keeps its connection open.
    """

    BUSY_AFTER = 2.0   # seconds a connection must stay open to count as "in use"

    def __init__(self):
        self.starts: List[float] = []
        self.helped = 0          # how many times a main computer used this PC
        self.lock = threading.Lock()

    def feed(self, line: str, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        with self.lock:
            if "Accepted client connection" in line:
                self.starts.append(now)
            elif "Client connection closed" in line and self.starts:
                began = self.starts.pop()          # quick checks come and go on top of a long session
                if now - began >= self.BUSY_AFTER and not self.starts:
                    self.helped += 1

    def busy_for(self, now: Optional[float] = None) -> float:
        """Seconds the main computer has been using this PC (0 if it isn't)."""
        now = time.time() if now is None else now
        with self.lock:
            if not self.starts:
                return 0.0
            age = now - self.starts[0]
            return age if age >= self.BUSY_AFTER else 0.0


def _ago(secs: float) -> str:
    secs = int(secs)
    return f"{secs}s" if secs < 60 else f"{secs // 60}m" if secs < 3600 else f"{secs // 3600}h {secs % 3600 // 60}m"


# ------------------------------------------------------------------ worker side

def _no_udp_reset(sock: socket.socket) -> None:
    """Windows: a UDP message to a computer with nothing listening makes the next receive fail with
    "connection reset" (it reports the other side's refusal). Discovery has no use for that."""
    if hasattr(socket, "SIO_UDP_CONNRESET"):
        try:
            sock.ioctl(socket.SIO_UDP_CONNRESET, False)
        except (OSError, ValueError):
            pass


class DiscoveryResponder(threading.Thread):
    def __init__(self, info: dict, token: Optional[str] = None, port: int = DISCOVERY_PORT,
                 bind: str = "0.0.0.0"):
        super().__init__(daemon=True)
        self.info, self.token = info, token
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((bind, port))
        _no_udp_reset(self.sock)
        self.sock.settimeout(0.5)
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                data, addr = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                if self._halt.is_set():
                    break                     # closed by stop()
                # Windows: "connection reset" after a reply reached a search that had already ended;
                # the worker must keep answering the next searches
                time.sleep(0.05)
                continue
            msg = parse(data)
            if msg and msg.get("type") == "query" and _token_ok(self.token, msg.get("token")):
                try:
                    self.sock.sendto(make_reply(self.info), addr)
                except OSError:
                    pass

    def stop(self):
        self._halt.set()
        self.sock.close()


def cache_dir():
    """Where a helper keeps the model parts it received, so the next start is quick."""
    return config.home() / "worker_cache"


def worker_host(host: Optional[str], far: bool = False) -> str:
    """Where the worker listens: the private network's address (--remote), the one asked for, or
    this PC's address on the home network. Never an internet address."""
    if far:
        ip = remote.private_ip()
        if not ip:
            raise RuntimeError(remote.INSTALL_HELP)
        return ip
    if host and remote.is_public(host):
        raise RuntimeError(remote.PUBLIC_HELP.format(host=host))
    return host or lan_ip()


def _mine(ip: str) -> bool:
    """Does this computer (still) have this address?"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind((ip, 0))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _new_address(host: str) -> Optional[str]:
    """Where a helper should listen from now on: another address when its own is gone (the router gave a new one,
    the Wi-Fi came up only now), else None. A second network that appears (a VPN) changes nothing."""
    ip = lan_ip()
    if ip.startswith("127.") or ip == host or (not host.startswith("127.") and _mine(host)):
        return None
    return ip


def _wait_for_network(host: Optional[str], far: bool) -> str:
    """Where to listen. Started by itself at login, Tlav is often quicker than the Wi-Fi: wait for it, or the helper
    would listen where nobody can reach it."""
    said = False
    while True:
        try:
            ip = worker_host(host, far)
            if host or not ip.startswith("127."):
                return ip
        except RuntimeError:
            if not far:
                raise
            ip = None
        if sys.stdin and sys.stdin.isatty():
            return ip or worker_host(host, far)          # someone is there to read what is wrong
        if not said:
            print("  Waiting for the " + ("private network" if far else "network") + "...", flush=True)
            said = True
        time.sleep(5)


def run_worker(host: Optional[str] = None, port: int = RPC_PORT, token: Optional[str] = None,
               discovery_port: int = DISCOVERY_PORT, cache: bool = True, threads: Optional[int] = None,
               mem_mb: Optional[int] = None, far: bool = False) -> None:
    """Share this computer until it is stopped; when its address changes, on the new one."""
    while _share(host, port, token, discovery_port, cache, threads, mem_mb, far):
        print("  This computer has a new address on the network: sharing it there.")


def _share(host: Optional[str] = None, port: int = RPC_PORT, token: Optional[str] = None,
               discovery_port: int = DISCOVERY_PORT, cache: bool = True, threads: Optional[int] = None,
               mem_mb: Optional[int] = None, far: bool = False) -> bool:
    """One helper at one address. True: that address is gone, begin again at the new one."""
    from . import ui
    chosen = host or far
    host = _wait_for_network(host, far)
    exe = runtime.require("rpc-server")
    hw = hardware.detect()
    gbps = benchmark.cached_or_run()["effective_gbps"]
    cmd = [exe, "-H", host, "-p", str(port), "-t", str(threads or hw.physical_cores)]
    if cache:
        cmd.append("-c")  # keep received weights on disk so the next load is fast
    if mem_mb:
        if "--mem" in runtime.help_text("rpc-server") or " -m," in runtime.help_text("rpc-server"):
            cmd += ["-m", str(mem_mb)]
        else:
            print("  (this AI engine build can't limit shared memory; --mem is ignored)")
    info = worker_info(host, port, hw, gbps)
    try:
        responder = DiscoveryResponder(info, token, discovery_port)
    except OSError:
        raise RuntimeError(f"Port {discovery_port} is already in use: is another `tlav worker` running on this "
                           f"computer? Stop it, or start this one with `tlav worker --port {port + 10} "
                           f"--discovery-port {discovery_port + 10}`.") from None
    responder.start()

    addr = host + ("" if port == RPC_PORT else f":{port}")
    if far:
        addr = info["hostname"] + ("" if port == RPC_PORT else f":{port}")    # its name works on the private network
    ui.banner("This computer is ready to help" + (" from far away." if far else "."), [
        f"{info['hostname']} · {hw.ram_total_gb:.0f} GB RAM · {hw.physical_cores} cores · address {addr}",
        "",
        "On your main computer, type:   " + ui.c(ui.BOLD, "tlav cluster"),
        ui.c(ui.DIM, "Not found by itself? Use:  tlav cluster add " + addr),
    ] if ui.ON else [
        f"{info['hostname']} · {hw.ram_total_gb:.0f} GB RAM · {hw.physical_cores} cores · address {addr}",
        "On your main computer, type:   tlav cluster",
        "If it isn't found:   tlav cluster add " + addr])
    if not chosen and host.startswith("127."):
        print(ui.c(ui.ORANGE, "  ! This computer isn't connected to a network, so no other computer can reach it.")
              + "\n    Connect it to Wi-Fi or Ethernet: it goes on by itself.\n")
    if far:
        print(ui.c(ui.DIM, f"  On your private network ({host}): only your own computers can reach it. Ctrl+C stops sharing."))
    else:
        print(ui.c(ui.DIM, "  Home networks you trust only. Ctrl+C stops sharing."))
    print(ui.c(ui.DIM, "  Share at every start:  tlav service install --worker"))
    print()

    # the model parts it receives are kept in Tlav's own folder (not ~/.cache), so `tlav uninstall`
    # removes them too: they can be many GB
    env = dict(os.environ, LLAMA_CACHE=str(cache_dir()))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                            bufsize=1, env=env)
    act, tail = Activity(), []

    def _read():
        for line in proc.stdout:
            act.feed(line)
            tail.append(line.rstrip())
            del tail[:-20]
    reader = threading.Thread(target=_read, daemon=True)
    reader.start()

    # Stop the engine however the worker is stopped (Ctrl+C, closing the window, `kill`), so it
    # never keeps sharing this computer in the background on its own.
    def _quit(signum, frame):
        raise KeyboardInterrupt
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _quit)
    last, frame, stopping, moved, looked = None, 0, False, False, time.time()
    try:
        while proc.poll() is None:
            busy = act.busy_for()
            if not chosen and not busy and time.time() - looked > 10:
                looked = time.time()
                if _new_address(host):
                    moved = stopping = True
                    break
            if busy:
                text = f"helping your main computer · holding its share of the model · {_ago(busy)}"
            else:
                text = "waiting for your main computer" + (f" · helped {act.helped}x so far" if act.helped else "")
            if ui.ON:
                sq = ui.c(ui.ORANGE, ui.FRAMES[frame % 4]) if not busy else ui.c(ui.GREEN, "■")
                line = ui.fit(text + ("" if busy else "…"), ui.width() - 5)   # never wrap: \r redraws one row
                sys.stdout.write(f"\r\033[K  {sq} {line}")
                sys.stdout.flush()
                frame += 1
            elif (bool(busy), act.helped) != last:      # in a log: once per change, not every second
                print("  " + text)
            last = (bool(busy), act.helped)
            time.sleep(0.25)
    except KeyboardInterrupt:
        stopping = True
    finally:
        if ui.ON:
            sys.stdout.write("\r\033[K")
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        responder.stop()
    code = proc.returncode
    reader.join(timeout=1)
    if moved:
        return True
    text = "\n".join(tail)
    if not stopping or ("bind" in text.lower() and "fail" in text.lower()):
        if "address already in use" in text.lower() or "bind" in text.lower():
            raise RuntimeError(f"Port {port} is already in use: is another `tlav worker` running on this computer? "
                               f"Stop it, or start this one with `tlav worker --port {port + 10}`.")
        from .server import _SIGNALS, ran_out_of_memory
        why = ("it ran out of memory" if ran_out_of_memory(text) else _SIGNALS.get(-code) if code and code < 0
               else None)
        words = [ln for ln in tail if not re.search(r"client connection|recv returned|peer closed", ln, re.I)]
        raise RuntimeError("The AI engine stopped unexpectedly" + (f": {why}" if why else "") + "."
                           + ("\n  " + "\n  ".join(words[-6:]) if words else "")
                           + "\n  Type `tlav worker` to share this computer again.")
    print("  Stopped sharing this computer.")
    return False


# ------------------------------------------------------------------ main side

_NUMBERS = {"ram_total_gb": float, "ram_available_gb": float, "disk_free_gb": float, "gpu_vram_gb": float,
            "physical_cores": int, "logical_cores": int}


def clean_reply(msg: dict) -> dict:
    """A worker's reply arrives from anyone on the network: keep only well-formed fields, so an odd
    or older reply can't crash the scan or the planner (a text RAM size, a list for the hardware)."""
    out = {k: v for k, v in msg.items() if k not in ("hardware", "gbps", "hostname", "version", "engine")}
    for k in ("hostname", "version", "engine"):
        if isinstance(msg.get(k), str):
            out[k] = msg[k][:80]
    g = msg.get("gbps")
    out["gbps"] = float(g) if isinstance(g, (int, float)) and not isinstance(g, bool) and 0 < g < 5000 else None
    hw = msg.get("hardware")
    if isinstance(hw, dict):
        clean = {}
        for k, v in hw.items():
            want = _NUMBERS.get(k)
            if want:
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 1e6:
                    clean[k] = want(v)
            elif isinstance(v, (str, bool)) or (k == "cpu_flags" and isinstance(v, list)
                                                and all(isinstance(x, str) for x in v)):
                clean[k] = v
        out["hardware"] = clean
    else:
        out["hardware"] = None
    return out



def scan(timeout: float = 2.0, token: Optional[str] = None, port: int = DISCOVERY_PORT,
         targets: Optional[List[str]] = None) -> List[dict]:
    """Broadcast (or unicast to `targets`) and collect worker replies."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    _no_udp_reset(sock)
    sock.settimeout(0.3)
    query = make_query(token)
    # broadcast reaches the home network; a private network (Tailscale) carries no broadcast, so
    # each of its computers is asked directly
    dests = targets or ["255.255.255.255", "<broadcast>"] + [p["ip"] for p in remote.peers()]
    for d in dests:
        try:
            sock.sendto(query, (d, port))
        except OSError:
            pass
    found: Dict[str, dict] = {}
    end = time.time() + timeout
    while time.time() < end:
        try:
            data, addr = sock.recvfrom(65536)
        except socket.timeout:
            continue
        except OSError:
            # Windows reports "connection reset" on UDP when a computer asked has no worker running
            continue
        msg = parse(data)
        if msg and msg.get("type") == "worker":
            port_ = msg.get("rpc_port", RPC_PORT)
            if not isinstance(port_, int) or isinstance(port_, bool) or not 0 < port_ < 65536 \
                    or not isinstance(msg.get("rpc_host") or "", str):
                continue                           # not a reply Tlav sent: ignore it
            # The address the reply came from and the one the worker advertises can differ
            # (several network cards, VPNs, a worker bound to localhost). Keep both; the
            # caller uses whichever one actually answers.
            # never an internet address: the engine's link isn't encrypted (as `tlav cluster add` refuses)
            hosts = [h for h in dict.fromkeys([msg.get("rpc_host"), addr[0]])
                     if h and h != "0.0.0.0" and not remote.is_public(h)]
            if not hosts:
                continue
            msg = clean_reply(msg)
            msg["candidates"] = [f"{h}:{port_}" for h in hosts]
            msg["endpoint"] = msg["candidates"][0] if msg["candidates"] else f"{addr[0]}:{port_}"
            if not any(e in found for e in msg["candidates"]):
                found[msg["endpoint"]] = msg
    sock.close()
    return list(found.values())


def reachable(worker: dict) -> Optional[float]:
    """Ping the worker's candidate addresses; keep the first that answers as its endpoint."""
    for e in worker.get("candidates") or [worker["endpoint"]]:
        lat = ping(e)
        if lat is not None:
            worker["endpoint"] = e
            return lat
    return None


def ping(endpoint: str, tries: int = 3, timeout: float = 2.0) -> Optional[float]:
    """TCP connect round-trip to a worker's rpc-server, in ms (None if unreachable)."""
    host, _, port = endpoint.rpartition(":")
    best = None
    for _ in range(tries):
        t0 = time.perf_counter()
        try:
            with socket.create_connection((host, int(port)), timeout=timeout):
                pass
        except OSError:
            continue
        ms = (time.perf_counter() - t0) * 1000
        best = ms if best is None else min(best, ms)
    return best


def saved_workers() -> List[dict]:
    return config.load_state().get("cluster", [])


def save_workers(workers: List[dict]) -> None:
    config.save_state(cluster=workers)


def add_worker(address: str, token: Optional[str] = None, port: int = DISCOVERY_PORT) -> dict:
    """Add a worker by IP (asks it for its info) or by explicit ip:rpcport."""
    host, _, rpc_port = address.strip().partition(":")
    if not host or not re.fullmatch(r"[\w.-]+", host) or (rpc_port and not (
            rpc_port.isdecimal() and 1 <= int(rpc_port) <= 65535)):
        raise ValueError(f"'{address}' isn't an address. Use the one on the helper's screen, like 192.168.1.20 "
                         "or 192.168.1.20:50052.")
    if remote.is_public(host):
        # the engine's connection isn't encrypted: never across the open internet
        raise ValueError(f"{host} is on the open internet, and Tlav doesn't send work there. For a computer "
                         "in another place, use Tailscale:  tlav worker --remote  on it.")
    replies = scan(timeout=2.0, token=token, port=port, targets=[host])
    if replies:
        w = replies[0]
        w["candidates"] = [f"{host}:{rpc_port or w.get('rpc_port', RPC_PORT)}"] + w.get("candidates", [])
    else:
        # discovery blocked by a firewall: accept a bare rpc endpoint with unknown hardware
        w = {"hostname": host, "endpoint": f"{host}:{rpc_port or RPC_PORT}", "hardware": None, "gbps": None}
    lat = reachable(w)
    w.pop("candidates", None)
    if lat is None:
        if replies:   # it answered the search, so it's the firewall blocking the engine port
            raise ConnectionError(f"Found {w.get('hostname', host)}, but its firewall blocks Tlav.\n  "
                                  + firewall_help((w.get("hardware") or {}).get("os_name"),
                                                  int(w["endpoint"].rsplit(":", 1)[1]), port))
        raise ConnectionError(f"Nothing answered at {w['endpoint']}. Check that `tlav worker` is running on that "
                              "computer and that the address matches the one on its screen.\n  If it is, its "
                              "firewall may be blocking Tlav (Windows asks the first time: click \"Allow access\").")
    w["latency_ms"] = round(lat, 2)
    workers = [x for x in saved_workers() if x["endpoint"] != w["endpoint"]] + [w]
    save_workers(workers)
    return w


def relocate(workers: List[dict], timeout: float = 2.5, port: Optional[int] = None) -> Dict[str, str]:
    """Find saved workers whose address changed (routers reassign them) by their computer name.
    Returns {old endpoint: new endpoint} and updates the saved list."""
    found = [w for w in scan(timeout=timeout, port=port or config.load_state().get("discovery_port") or DISCOVERY_PORT)
             if reachable(w) is not None]
    moved = {}
    saved = saved_workers()
    # Two helpers can share a computer name (two Raspberry Pis are both "raspberrypi", or two helpers on
    # one PC): a helper never moves onto an address another saved helper already has, a name with
    # several free matches keeps the one on the same engine port, and if that's still unclear it stays put.
    taken = {w["endpoint"] for w in list(workers) + list(saved)}
    port_of = lambda ep: ep.rsplit(":", 1)[-1]
    for w in workers:
        cands = [n for n in found if n.get("hostname") == w.get("hostname") and n["endpoint"] != w["endpoint"]
                 and n["endpoint"] not in taken and n["endpoint"] not in moved.values()]
        if len(cands) > 1:
            cands = [n for n in cands if port_of(n["endpoint"]) == port_of(w["endpoint"])]
        if len(cands) == 1:
            moved[w["endpoint"]] = cands[0]["endpoint"]
    if moved:
        for w in saved:
            if w["endpoint"] in moved:
                w["endpoint"] = moved[w["endpoint"]]
        save_workers(saved)
    return moved


def display_name(worker: dict, workers: List[dict]) -> str:
    """The computer's name; with its port added when two share a name (two workers on one PC)."""
    name = worker.get("hostname") or worker["endpoint"]
    if sum(1 for w in workers if (w.get("hostname") or w["endpoint"]) == name) > 1:
        return f"{name} :{worker['endpoint'].rsplit(':', 1)[-1]}"
    return name


def remove_worker(endpoint: str) -> bool:
    before = saved_workers()
    after = [w for w in before if w["endpoint"] != endpoint and w.get("hostname") != endpoint]
    save_workers(after)
    return len(after) != len(before)


def to_nodes(workers: List[dict], refresh_latency: bool = True) -> List[Node]:
    nodes = []
    for w in workers:
        hw = hardware.from_dict(w.get("hardware")) or hardware.simulated(8, os_name="Linux")
        lat = ping(w["endpoint"], tries=2) if refresh_latency else w.get("latency_ms")
        if refresh_latency and lat is None:
            print(f"  warning: worker {w['endpoint']} is not reachable; leaving it out")
            continue
        nodes.append(Node(hw, w.get("gbps") or 10.0, endpoint=w["endpoint"],
                          latency_ms=lat or w.get("latency_ms") or 1.0, name=w.get("hostname", w["endpoint"])))
    return nodes


def ceiling_tps(latency_ms: float) -> float:
    """The most tokens per second a helper this far away allows, however fast the computers are:
    each word waits for a few trips over the network to every helper."""
    return 1000.0 / (RPC_ROUNDTRIPS_PER_TOKEN * max(latency_ms, 0.5) + RPC_FIXED_MS_PER_TOKEN)


def network_advice(latency_ms: float, far: bool = False) -> str:
    """How good the link is, in plain words (far: the helper is on the private network)."""
    if latency_ms < 1.0 and not far:
        return "excellent (wired)"
    if latency_ms < 3.0 and not far:
        return "good"
    if latency_ms < 8.0 and not far:
        return "ok (Wi-Fi?) - Ethernet will be noticeably faster"
    cap = ceiling_tps(latency_ms)
    if not far:
        return f"slow (at most ~{cap:.0f} tokens/s with this helper) - use an Ethernet cable between the computers"
    if latency_ms < 30.0:
        return f"far (at most ~{cap:.0f} tokens/s with this helper)"
    return f"far away (at most ~{cap:.1f} tokens/s with this helper): worth it only for a model this PC can't run alone"


def is_far(endpoint: Optional[str]) -> bool:
    """Is this helper on the private network (far away), rather than the home network?"""
    return remote.in_tailnet((endpoint or "").rpartition(":")[0])
