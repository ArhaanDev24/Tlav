"""Use your computers from far away, safely: over a private network app (Tailscale).

The cluster's engine link (llama.cpp rpc-server) has no password: whoever reaches its port can run
work on that computer and read what it holds. So Tlav never offers it on the open internet. A
private network app such as Tailscale joins your own computers (and phone) into one encrypted
network wherever they are, through home routers, with no ports to open; Tlav then treats those
computers like ones in the same house, only farther away.

The web chat, when it is opened to other devices, needs a key: the link Tlav prints carries it.
"""
import ipaddress
import json
import os
import secrets
import shutil
import socket
import subprocess
import time
from typing import List, Optional

from . import config

# Tailscale gives every device an address in this range (the "shared address space" of RFC 6598)
TAILNET = ipaddress.ip_network("100.64.0.0/10")
QUAD100 = "100.100.100.100"          # Tailscale's own helper address, on every device that runs it

INSTALL_HELP = """This computer isn't on a private network yet. To use computers that are far apart
(at work and at home, or at a friend's), join them into your own private network first:
  1. Install Tailscale (free for personal use) on each computer: https://tailscale.com/download
  2. Sign in to the same account on each one.
  3. Run this again.
Tailscale encrypts everything between your computers and works through home routers, with no
ports to open. Tlav never shares a computer on the open internet: its engine link has no password."""


def in_tailnet(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip) in TAILNET
    except ValueError:
        return False


def _cli() -> Optional[str]:
    for exe in (shutil.which("tailscale"), r"C:\Program Files\Tailscale\tailscale.exe",
                "/Applications/Tailscale.app/Contents/MacOS/Tailscale"):
        if exe and os.path.isfile(exe):
            return exe
    return None


def _cli_json(*args: str) -> Optional[dict]:
    exe = _cli()
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *args], capture_output=True, text=True, errors="replace", timeout=5)
        return json.loads(out.stdout) if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def status() -> Optional[dict]:
    """`tailscale status --json`, when the app is installed and running."""
    return _cli_json("status", "--json")


def _route_ip() -> Optional[str]:
    """The address this computer uses to reach Tailscale's helper (no packets are sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((QUAD100, 53))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def private_ip(st: Optional[dict] = None) -> Optional[str]:
    """This computer's address on the private network, or None when it isn't on one."""
    st = st if st is not None else status()
    if st:
        own = (st.get("Self") or {}).get("TailscaleIPs") or st.get("TailscaleIPs") or []
        v4 = [ip for ip in own if in_tailnet(ip)]
        if v4 and st.get("BackendState", "Running") == "Running":
            return v4[0]
    ip = _route_ip()
    if not ip or not in_tailnet(ip):
        return None
    # some mobile internet providers also hand out 100.64.x.x addresses: make sure it's Tailscale
    try:
        with socket.create_connection((QUAD100, 53), timeout=1.0):
            return ip
    except OSError:
        return None


_peers_cache = {"at": 0.0, "peers": []}


def peers(max_age: float = 30.0) -> List[dict]:
    """The other computers on the private network that are online: [{hostname, ip}]."""
    now = time.time()
    if now - _peers_cache["at"] < max_age:
        return list(_peers_cache["peers"])
    st = status() or {}
    out = []
    for p in (st.get("Peer") or {}).values():
        if not isinstance(p, dict) or not p.get("Online"):
            continue
        ip = next((a for a in p.get("TailscaleIPs") or [] if in_tailnet(a)), None)
        if ip:
            out.append({"hostname": p.get("HostName") or ip, "ip": ip})
    _peers_cache.update(at=now, peers=out)
    return list(out)


def is_public(host: str) -> bool:
    """Would listening here put the computer on the open internet? (Names are looked up.)"""
    if not host or host in ("0.0.0.0", "localhost", "::"):
        return False                    # all of this PC's networks: the router keeps the internet out
    try:
        ips = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            ips = [ipaddress.ip_address(a[4][0]) for a in socket.getaddrinfo(host, None)]
        except (OSError, ValueError):
            return False                # can't tell: listening there will fail by itself
    return any(not (ip.is_private or ip.is_loopback or ip.is_link_local or
                    (ip.version == 4 and ip in TAILNET)) for ip in ips)


CHAT_HELP = """This computer isn't on a private network yet. To use your chat from anywhere:
  1. Install Tailscale (free for personal use) on this computer and on your phone or laptop:
     https://tailscale.com/download
  2. Sign in to the same account on both.
  3. Run this again: Tlav prints the link to open.
Tailscale encrypts everything between your devices and works through home routers, with no ports to
open. Tlav never puts the chat on the open internet."""

CHAT_PUBLIC_HELP = ("{host} is an internet address: anyone on the internet could reach your chat there, and it "
                    "would travel unencrypted. Tlav doesn't allow that.\n"
                    "  To use your chat from anywhere: `tlav run --remote`, over your private network (Tailscale).")

PUBLIC_HELP = ("{host} is an internet address: anyone on the internet could use this computer through it, "
               "because the AI engine's link has no password. Tlav doesn't allow that.\n"
               "  To use computers that are far apart, join them into a private network (Tailscale) and add "
               "--remote: Tlav uses that network's address by itself.")


# ------------------------------------------------------------------ the web chat's key

def key_file():
    return config.home() / "chat_key"


def key(new: bool = False) -> str:
    """The key the web chat asks for when other devices can open it (made once, kept)."""
    path = key_file()
    if not new:
        try:
            k = path.read_text().strip()
            if len(k) >= 16:
                return k
        except OSError:
            pass
    k = secrets.token_urlsafe(18)
    tmp = path.with_name(f".chat_key.{os.getpid()}.tmp")
    try:
        tmp.unlink()
    except OSError:
        pass
    # readable by this user only from the very start (not made first and locked a moment later)
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(k + "\n")
    os.replace(tmp, path)
    return k


def chat_link(host: str, port: int, k: str) -> str:
    return f"http://{host}:{port}/#key={k}"
