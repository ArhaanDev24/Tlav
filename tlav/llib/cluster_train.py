"""LLIB training across your PCs.

On each helper:  tlav worker --train   (LLIB's tools are set up there once). The helper answers
Tlav's usual cluster search and runs a small service, only for the home network (or a private
network such as Tailscale), protected by the cluster's shared word (--token) when one is set:
  GET  /probe   who it is, its cores and memory, its LLIB tools version
  POST /bench   how fast it does the math training needs (a short PyTorch test)
  GET  /blob    a few MB of zeros, to measure the network
  POST /join    take part in a training run: it downloads the model and the examples from the
                computer that asked (and only from that one), then runs LLIB's training script
  GET  /status  how it's going;  POST /stop  stop it

The main computer measures every PC and the network first, and says plainly which finishes sooner:
this PC alone or the cluster. Each step, the PCs exchange only the small LoRA gradients (a few MB
for small models), so a wired home network usually helps and slow Wi-Fi often doesn't.
"""
import hashlib
import http.server
import json
import math
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from .. import cluster, config, remote
from . import env

TRAIN_PORT = 50054
BLOB_MB = 8
# share of a PC's measured matrix-multiply speed that LoRA training reaches (measured: Qwen2.5 0.5B,
# 4 cores, 13 s a step of 4 GSM8K examples, against this PC's bench); used for the estimates only
EFFICIENCY = 0.55

BENCH = r"""
import sys, time, torch
torch.set_num_threads(int(sys.argv[1]))
a, b = torch.randn(1024, 1024), torch.randn(1024, 1024)
for _ in range(3): a @ b
t = time.time(); n = 0
while time.time() - t < 1.5:
    a @ b; n += 1
print(n * 2 * 1024 ** 3 / (time.time() - t) / 1e9)
"""


def bench(threads: Optional[int] = None) -> float:
    """GFLOPS this PC reaches in LLIB's environment (32-bit matrix multiply, all its cores)."""
    py = env.ensure(say=lambda t: None)
    out = subprocess.run([str(py), "-c", BENCH, str(threads or os.cpu_count() or 1)], capture_output=True, text=True,
                         errors="replace", timeout=120)
    return round(float(out.stdout.strip().splitlines()[-1]), 1)


def tools_tag() -> str:
    m = env.folder() / "venv" / ".tlav-ready"
    return m.read_text().strip() if m.exists() else ""


def sample_id(path: Path, samples: int = 64, piece: int = 1 << 16) -> str:
    """A file's identity from its size and pieces spread all through it: quick for many GB, and different for
    two fine-tunes of one model, whose files have exactly the same size."""
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        if size <= samples * piece:
            h.update(f.read())
        else:
            for i in range(samples):
                f.seek((size - piece) * i // (samples - 1))
                h.update(f.read(piece))
    return h.hexdigest()[:32]


# ---------------------------------------------------------------- estimates

def lora_params(cfg: dict, rank: int = 16) -> int:
    """How many numbers the LoRA weights hold (what the PCs exchange every step)."""
    c = cfg.get("text_config") or cfg
    h, i, layers = int(c["hidden_size"]), int(c.get("intermediate_size") or 4 * c["hidden_size"]), int(c["num_hidden_layers"])
    heads = int(c.get("num_attention_heads") or 1)
    hd = int(c.get("head_dim") or h // heads)
    q, kv = heads * hd, int(c.get("num_key_value_heads") or heads) * hd
    per_layer = (h + q) + 2 * (h + kv) + (q + h) + 2 * (h + i) + (i + h)
    return rank * per_layer * layers


def step_seconds(params_b: float, tokens: float, examples: int, gflops: float) -> float:
    """Training math for `examples` examples of `tokens` tokens: forward, backward and the recomputed
    forward (gradient checkpointing), about 8 operations per parameter per token."""
    return 8 * params_b * 1e9 * tokens * examples / (gflops * 1e9 * EFFICIENCY)


def estimate(params_b: float, tokens: float, accum: int, steps: int, local_gflops: float, helpers: List[dict],
             grad_numbers: int, model_gb: float) -> dict:
    """Seconds for this PC alone and for the cluster. helpers: [{gflops, mb_s, ms}]."""
    alone = steps * step_seconds(params_b, tokens, accum, local_gflops)
    world = 1 + len(helpers)
    share = math.ceil(accum / world)
    slowest = min([local_gflops] + [h["gflops"] for h in helpers])
    compute = step_seconds(params_b, tokens, share, slowest)
    mb_s = min(h["mb_s"] for h in helpers) if helpers else 1e9
    ms = max(h["ms"] for h in helpers) if helpers else 0
    # ring all-reduce: each PC sends and receives about twice the gradients' size, plus a few round trips
    exchange = 2 * (world - 1) / world * grad_numbers * 4 / (mb_s * 1e6) + 2 * (world - 1) * ms / 1000
    setup = model_gb * 1024 / mb_s + 30            # sending the model to the helpers, and their start
    together = steps * (compute + exchange) + setup
    return {"alone": alone, "together": together, "exchange": exchange, "compute": compute, "setup": setup,
            "faster": together < alone * 0.9}


# ---------------------------------------------------------------- the helper's side

class _Halted(Exception):
    pass


class _Helper:
    def __init__(self, host: str, token: Optional[str]):
        self.host, self.token = host, token
        self.state, self.line, self.proc, self.gflops = "idle", "", None, None
        self.lock = threading.Lock()
        self.halt = threading.Event()            # asked to stop (also while it is still downloading)

    def work_dir(self) -> Path:
        p = env.folder() / "helper"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def join(self, req: dict, peer: str) -> Optional[str]:
        with self.lock:
            if self.state in ("fetching", "training"):
                return "busy with another training run"
            self.state, self.line = "fetching", "getting the model and the examples"
            self.halt.clear()
        threading.Thread(target=self._run, args=(req, peer), daemon=True).start()
        return None

    def _get(self, url: str, dest: Path) -> None:
        r = urllib.request.Request(url, headers={"X-Tlav-Token": self.token or ""})
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(r, timeout=60) as resp, open(tmp, "wb") as f:
            while True:
                if self.halt.is_set():
                    raise _Halted()
                b = resp.read(1 << 20)
                if not b:
                    break
                f.write(b)
        want = resp.headers.get("Content-Length")
        if want and tmp.stat().st_size != int(want):        # (a connection that breaks off ends like a whole file)
            raise OSError(f"only part of {dest.name} arrived")
        os.replace(tmp, dest)

    def _run(self, req: dict, peer: str) -> None:
        try:
            base = f"http://{peer}:{int(req['files_port'])}/f/"
            work = self.work_dir()
            model = work / "model"
            for name in req["model_files"]:
                if not isinstance(name, str) or re.search(r'[/\\:\x00-\x1f]', name) or name.startswith("."):
                    raise ValueError("bad file name")
                want = model / name
                size, fid = int(req.get("sizes", {}).get(name, -1)), (req.get("ids") or {}).get(name)
                # kept from a run before: not again, when it's the same file (not only the same size: two
                # fine-tunes of one model have files of equal size, and this PC then trained the wrong one)
                if not (fid and want.exists() and want.stat().st_size == size and sample_id(want) == fid):
                    self._get(base + "model/" + urllib.parse.quote(name), want)
            for left in list(model.iterdir()) if model.is_dir() else []:       # from another model: they'd be loaded too
                if left.is_file() and left.name not in req["model_files"]:
                    left.unlink()
            shutil.rmtree(work / "run", ignore_errors=True)
            self._get(base + "examples.jsonl", work / "examples.jsonl")
            job = dict(req["job"], model=str(model), data=str(work / "examples.jsonl"), work=str(work / "run"),
                       out=str(work / "out"))
            (work / "job.json").write_text(json.dumps(job))
            py = env.ensure(say=lambda t: None)
            e = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", RANK=str(int(req["rank"])), WORLD_SIZE=str(int(req["world"])),
                     MASTER_ADDR=peer, MASTER_PORT=str(int(req["master_port"])), TLAV_TRAIN_IP=self.host)
            with self.lock:
                if self.halt.is_set():
                    raise _Halted()
                self.state, self.line = "training", "joining the other computers"
                self.proc = subprocess.Popen([str(py), str(Path(__file__).parent / "train_worker.py"), str(work / "job.json")],
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                             errors="replace", env=e)
            for ln in self.proc.stdout:
                if ln.strip():
                    self.line = ln.strip()[-200:]
            code = self.proc.wait()
            self.state = "done" if code == 0 else "stopped" if code == 130 else "failed"
        except _Halted:
            self.state, self.line = "stopped", ""
        except Exception as ex:  # noqa: BLE001 - reported through /status
            self.state, self.line = "failed", str(ex)[:200]

    def stop(self) -> None:
        with self.lock:
            self.halt.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


def _handler(helper: _Helper):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/octet-stream" if isinstance(body, bytes) else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _ok(self) -> bool:
            if remote.is_public(self.client_address[0]):
                self._send(403, {"error": "home and private networks only"})
                return False
            if not cluster._token_ok(helper.token, self.headers.get("X-Tlav-Token")):
                self._send(403, {"error": "wrong shared word (--token)"})
                return False
            return True

        def do_GET(self):
            if not self._ok():
                return
            u = urllib.parse.urlparse(self.path)
            if u.path == "/probe":
                return self._send(200, {"hostname": socket.gethostname(), "cores": os.cpu_count(), "tools": tools_tag(),
                                        "state": helper.state})
            if u.path == "/blob":
                return self._send(200, bytes(BLOB_MB << 20))
            if u.path == "/status":
                return self._send(200, {"state": helper.state, "line": helper.line})
            self._send(404, {"error": "no such thing"})

        def do_POST(self):
            if not self._ok():
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n < 0:
                return self._send(400, {"error": "odd length"})
            if n > 1 << 20:
                return self._send(413, {"error": "too big"})
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, {"error": "not JSON"})
            if self.path == "/bench":
                if helper.gflops is None:
                    helper.gflops = bench()
                return self._send(200, {"gflops": helper.gflops})
            if self.path == "/join":
                why = helper.join(req, self.client_address[0])       # files only from the computer that asked
                return self._send(409 if why else 202, {"error": why} if why else {"ok": True})
            if self.path == "/stop":
                helper.stop()
                return self._send(200, {"ok": True})
            self._send(404, {"error": "no such thing"})
    return H


def serve_helper(host: Optional[str] = None, port: int = TRAIN_PORT, token: Optional[str] = None,
                 discovery_port: int = cluster.DISCOVERY_PORT, far: bool = False, say=print) -> None:
    """`tlav worker --train`: help other computers train (blocks until Ctrl+C)."""
    host = cluster.worker_host(host, far)
    env.ensure(say=lambda t: say("  " + t))
    helper = _Helper(host, token)
    srv = http.server.ThreadingHTTPServer((host, port), _handler(helper))
    info = {"hostname": socket.gethostname(), "rpc_host": host, "rpc_port": port, "train_port": port, "llib": tools_tag()}
    try:
        responder = cluster.DiscoveryResponder(info, token, discovery_port)
    except OSError:
        srv.server_close()
        raise RuntimeError(f"Port {discovery_port} is in use: is `tlav worker` already running here? Stop it first.") from None
    responder.start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    say(f"  This computer is ready to help train models: {info['hostname']} · {os.cpu_count()} threads · {host}:{port}")
    say("  On your main computer:  tlav llib train --cluster" + (" --token YOUR-WORD" if token else ""))
    say("  Home networks you trust only. Ctrl+C stops helping.")
    last = None
    try:
        while True:
            now = (helper.state, helper.line)
            if now != last:
                say(f"  {helper.state}: {helper.line}" if helper.line else f"  {helper.state}")
                last = now
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        helper.stop()
        responder.stop()
        srv.shutdown()
        srv.server_close()
    say("  Stopped helping.")


# ---------------------------------------------------------------- the main computer's side

def _call(endpoint: str, path: str, token: Optional[str], body: Optional[dict] = None, timeout: float = 30):
    r = urllib.request.Request(f"http://{endpoint}{path}", data=json.dumps(body).encode() if body is not None else None,
                               headers={"X-Tlav-Token": token or "", "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        raw = resp.read()
    return raw if path.startswith("/blob") else json.loads(raw or b"{}")


def find_helpers(token: Optional[str], given: Optional[List[str]] = None, port: int = cluster.DISCOVERY_PORT) -> List[dict]:
    """Helpers that run `tlav worker --train`: those named, or found on the network."""
    if given:
        out = []
        for g in given:
            host, _, p = g.partition(":")
            if p and not (p.isdigit() and 0 < int(p) < 65536):
                raise RuntimeError(f"'{g}' isn't an address. Use the one on the helper's screen, like 192.168.1.20:{TRAIN_PORT}.")
            if remote.is_public(host):
                raise RuntimeError(f"{host} is an internet address; training helpers must be on your home or private network.")
            out.append({"endpoint": f"{host}:{int(p or TRAIN_PORT)}", "hostname": host})
        return out
    out = []
    for w in cluster.scan(timeout=1.5, token=token, port=port):
        tp = w.get("train_port")
        if isinstance(tp, int) and not isinstance(tp, bool) and 0 < tp < 65536:
            host = w["endpoint"].rsplit(":", 1)[0]
            out.append({"endpoint": f"{host}:{tp}", "hostname": w.get("hostname") or host})
    return out


def measure(h: dict, token: Optional[str]) -> dict:
    """The helper's speed, tools version and the network to it."""
    t = time.time()
    p = _call(h["endpoint"], "/probe", token, timeout=10)
    ms = (time.time() - t) * 1000
    t = time.time()
    n = len(_call(h["endpoint"], "/blob", token, timeout=120))
    mb_s = n / 1e6 / max(1e-3, time.time() - t)
    g = _call(h["endpoint"], "/bench", token, body={}, timeout=180)["gflops"]
    return dict(h, hostname=p.get("hostname") or h["hostname"], tools=p.get("tools"), state=p.get("state"),
                ms=round(ms, 1), mb_s=round(mb_s, 1), gflops=float(g))


class FileServer:
    """Serves the model and the examples to the helpers, for one run, to them only."""

    def __init__(self, host: str, files: Dict[str, Path], token: Optional[str], allowed: List[str]):
        self.files, self.token, self.allowed = files, token, set(allowed)
        me = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                name = urllib.parse.unquote(self.path[3:]) if self.path.startswith("/f/") else ""
                f = me.files.get(name)
                if self.client_address[0] not in me.allowed or not cluster._token_ok(me.token, self.headers.get("X-Tlav-Token")) or not f:
                    self.send_response(403 if f else 404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(f.stat().st_size))
                self.end_headers()
                with open(f, "rb") as fh:
                    while True:
                        b = fh.read(1 << 20)
                        if not b:
                            break
                        self.wfile.write(b)
        self.srv = http.server.ThreadingHTTPServer((host, 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def free_port(host: str) -> int:
    s = socket.socket()
    s.bind((host, 0))
    p = s.getsockname()[1]
    s.close()
    return p


def launch(helpers: List[dict], token: Optional[str], job: dict, model_dir: Path, examples: Path, host: str) -> dict:
    """Start the helpers' part of a run. Returns {master_port, server, env} for this PC's own part."""
    files = {"examples.jsonl": examples}
    names, sizes = [], {}
    for f in sorted(model_dir.iterdir()):
        if f.is_file() and not f.name.startswith("."):
            files["model/" + f.name] = f
            names.append(f.name)
            sizes[f.name] = f.stat().st_size
    ids = {n: sample_id(model_dir / n) for n in names}
    allowed = [h["endpoint"].rsplit(":", 1)[0] for h in helpers]
    server = FileServer(host, files, token, allowed)
    master_port = free_port(host)
    world = 1 + len(helpers)
    shared = {k: v for k, v in job.items() if k not in ("model", "data", "work", "out")}
    try:
        for rank, h in enumerate(helpers, 1):
            _call(h["endpoint"], "/join", token, body={"job": shared, "rank": rank, "world": world, "master_port": master_port,
                                                     "files_port": server.port, "model_files": names, "sizes": sizes, "ids": ids})
    except Exception:
        server.close()
        stop_all(helpers, token)
        raise
    return {"server": server, "env": {"RANK": "0", "WORLD_SIZE": str(world), "MASTER_ADDR": host,
                                      "MASTER_PORT": str(master_port), "TLAV_TRAIN_IP": host}}


def stop_all(helpers: List[dict], token: Optional[str]) -> None:
    for h in helpers:
        try:
            _call(h["endpoint"], "/stop", token, body={}, timeout=5)
        except Exception:  # noqa: BLE001 - a helper that's gone needs no stopping
            pass


def statuses(helpers: List[dict], token: Optional[str]) -> List[str]:
    out = []
    for h in helpers:
        try:
            s = _call(h["endpoint"], "/status", token, timeout=5)
            out.append(f"{h['hostname']}: {s.get('state')} {s.get('line', '')}".strip())
        except Exception:  # noqa: BLE001
            out.append(f"{h['hostname']}: not answering")
    return out


def avg_tokens(examples: List[dict], max_len: int = 512) -> float:
    """Tokens per example, roughly (about 3.6 characters a token), as training sees them."""
    if not examples:
        return 0.0
    n = [min(max_len, (len(json.dumps(e, ensure_ascii=False)) + 40) / 3.6) for e in examples[:2000]]
    return sum(n) / len(n)


def lan_host() -> str:
    return cluster.lan_ip()


def saved_token() -> Optional[str]:
    return config.load_state().get("cluster_token")
