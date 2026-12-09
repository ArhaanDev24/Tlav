"""Regression tests for the fourth whole-codebase bug hunt (0.12.11)."""

import json

import pytest  # noqa: F401

from tlav import cli


def test_status_json_is_only_json(capsys):
    # `tlav status --json` printed "Tlav is not running..." before the JSON, so `| jq` failed
    cli.main(["status", "--json"])
    out = capsys.readouterr().out
    assert "running" in json.loads(out)


def test_pack_offline_says_it_in_plain_words(tmp_path, monkeypatch, capsys):
    # `tlav pack` with no internet printed "<urlopen error [Errno 111] Connection refused>"
    import urllib.error
    from tlav import pack

    def boom(*a, **k):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
    monkeypatch.setattr(pack, "pack", boom)
    with pytest.raises(SystemExit) as e:
        cli.main(["pack", str(tmp_path / "p"), "--no-model", "--for", "linux"])
    assert "urlopen" not in str(e.value) and "internet" in str(e.value)


def test_models_update_offline_has_no_raw_error(monkeypatch, capsys):
    import urllib.error
    from tlav import catalog, discover

    def boom(*a, **k):
        raise urllib.error.URLError("refused")
    monkeypatch.setattr(catalog, "update", boom)
    monkeypatch.setattr(discover, "update", lambda: (_ for _ in ()).throw(ConnectionError("Hugging Face can't be reached right now")))
    with pytest.raises(SystemExit) as e:
        cli.main(["models", "--update"])
    out = capsys.readouterr().out
    assert "urlopen" not in out and "no internet" in out
    assert str(e.value) == "Hugging Face can't be reached right now"


@pytest.mark.skipif(__import__("os").name == "nt", reason="install.py changes the Windows user's PATH")
def test_a_pack_made_again_installs_the_new_tlav_not_an_older_one(tmp_path, monkeypatch):
    # install.py took the last wheel by name: tlav-0.12.9 sorts after tlav-0.12.11, so packing a newer
    # Tlav into the same folder installed the old one
    import os
    import subprocess
    import sys
    from tlav import __version__, pack
    from tests.test_pack import _online
    _online(tmp_path, monkeypatch)
    usb = tmp_path / "usb"
    usb.mkdir()
    (usb / "tlav-0.12.9-py3-none-any.whl").write_bytes(b"an older pack's Tlav")
    man = pack.pack(usb, with_model=False, say=lambda t: None)
    assert sorted(p.name for p in usb.glob("tlav-*.whl")) == [man["wheel"]]
    (usb / "tlav-0.9.9-py3-none-any.whl").write_bytes(b"not a wheel")    # sorts last: must not be picked
    home = tmp_path / "offline-home"
    env = {**os.environ, "HOME": str(home), "TLAV_HOME": str(home / ".tlav"),
           "PIP_INDEX_URL": "http://127.0.0.1:9/simple"}
    subprocess.run([sys.executable, str(usb / "install.py")], env=env, capture_output=True, timeout=300)
    py = home / ".tlav" / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    out = subprocess.run([str(py), "-c", "import tlav; print(tlav.__version__)"], capture_output=True, text=True,
                         cwd=str(tmp_path))
    assert out.stdout.strip() == __version__


# ------------------------------------------------------------------ SHA-256 check of model downloads

def _hub_server(body: bytes, sha: str):
    """A server that answers like Hugging Face: a redirect carrying the SHA-256, then the bytes (with ranges)."""
    import http.server
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/a/b/resolve/"):
                self.send_response(302)
                self.send_header("Location", "/cdn/file")
                self.send_header("X-Linked-Etag", f'"{sha}"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start = 0
            rng = self.headers.get("Range")
            if rng:
                start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            self.wfile.write(body[start:])

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


MODEL = b"GGUF" + bytes(range(256)) * 9000          # > 1 MB, looks like a model


@pytest.mark.parametrize("partial", [0, 700_000])
def test_a_download_matching_the_checksum_is_kept(tmp_path, monkeypatch, partial):
    import hashlib
    from tlav import hub
    srv = _hub_server(MODEL, hashlib.sha256(MODEL).hexdigest())
    monkeypatch.setattr(hub, "HF", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    if partial:                                     # a download that stopped half way continues
        (tmp_path / "m.gguf.part").write_bytes(MODEL[:partial])
    try:
        got = hub.download("a/b", "m.gguf", dest_dir=tmp_path, quiet=True)
    finally:
        srv.shutdown()
    assert got.read_bytes() == MODEL


def test_a_download_that_arrives_changed_is_deleted_not_kept(tmp_path, monkeypatch):
    import hashlib
    from tlav import hub
    srv = _hub_server(MODEL, hashlib.sha256(b"what Hugging Face really has").hexdigest())
    monkeypatch.setattr(hub, "HF", f"http://127.0.0.1:{srv.server_port}")
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    try:
        with pytest.raises(hub.Damaged, match="didn't arrive intact"):
            hub.download("a/b", "m.gguf", dest_dir=tmp_path, quiet=True)
    finally:
        srv.shutdown()
    assert not list(tmp_path.iterdir())             # nothing damaged left behind
    assert "intact" in cli.friendly_error(hub.Damaged("m.gguf didn't arrive intact"))


# ------------------------------------------------------------------ SHA-256 check of engine downloads

class _Resp:
    def __init__(self, body):
        import io
        self.data, self.headers = io.BytesIO(body), {"Content-Length": str(len(body))}

    def read(self, n=-1):
        return self.data.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _github(monkeypatch, files: dict, digests):
    import json as _json
    from tlav import runtime
    runtime._DIGESTS.clear()
    calls = []

    def urlopen(req, timeout=0):
        url = req.full_url
        calls.append(url)
        if url.startswith("https://api.github.com/"):
            if digests is None:
                raise OSError("rate limited")
            return _Resp(_json.dumps({"assets": [{"name": n, "digest": d} for n, d in digests.items()]}).encode())
        return _Resp(files[url.rsplit("/", 1)[1]])
    monkeypatch.setattr(runtime.urllib.request, "urlopen", urlopen)
    return calls


URL = "https://github.com/ggml-org/llama.cpp/releases/download/b1/llama-b1-bin-ubuntu-x64.tar.gz"


def test_an_engine_matching_githubs_checksum_is_kept(tmp_path, monkeypatch):
    import hashlib
    from tlav import runtime
    body = b"engine" * 1000
    _github(monkeypatch, {"llama-b1-bin-ubuntu-x64.tar.gz": body},
            {"llama-b1-bin-ubuntu-x64.tar.gz": "sha256:" + hashlib.sha256(body).hexdigest()})
    runtime._fetch(URL, tmp_path / "e.tar.gz", "AI engine")
    assert (tmp_path / "e.tar.gz").read_bytes() == body


def test_an_engine_that_arrives_changed_is_deleted(tmp_path, monkeypatch):
    from tlav import runtime
    _github(monkeypatch, {"llama-b1-bin-ubuntu-x64.tar.gz": b"tampered"},
            {"llama-b1-bin-ubuntu-x64.tar.gz": "sha256:" + "0" * 64})
    with pytest.raises(ConnectionError, match="didn't arrive intact"):
        runtime._fetch(URL, tmp_path / "e.tar.gz", "AI engine")
    assert not (tmp_path / "e.tar.gz").exists()


@pytest.mark.parametrize("digests", [None, {}, {"llama-b1-bin-ubuntu-x64.tar.gz": ""}])
def test_no_checksum_to_compare_keeps_todays_behaviour(tmp_path, monkeypatch, digests):
    # GitHub unreachable or rate-limited, or an older release without digests: the download is used as before
    from tlav import runtime
    calls = _github(monkeypatch, {"llama-b1-bin-ubuntu-x64.tar.gz": b"engine"}, digests)
    runtime._fetch(URL, tmp_path / "e.tar.gz", "AI engine")
    runtime._fetch(URL, tmp_path / "f.tar.gz", "AI engine")
    assert (tmp_path / "e.tar.gz").read_bytes() == b"engine"
    assert sum(u.startswith("https://api.github.com/") for u in calls) == 1     # asked once per release


# ------------------------------------------------------------------ slow first answer with a long prompt

def _plan(ram, **hw_kw):
    from tlav import catalog, hardware, planner
    hw = hardware.simulated(ram, **hw_kw)
    m = next(m for m in catalog.load() if m.head_dim and m.head_dim % 32 == 0 and 3 < m.params_b < 5)
    plan = planner.evaluate_nodes(m, catalog.QUANT_BY_NAME["Q4_K_M"], [planner.Node(hw, 16.0)])
    return plan, hw


def test_a_processor_with_room_keeps_the_chat_memory_uncompressed():
    # q8_0 chat memory made the engine read a long prompt 2-4x slower on a processor (35 vs 127 tok/s
    # measured), so a big system prompt took minutes before the first word
    from tlav import tuner
    plan, hw = _plan(32)
    q8_mem = plan.memory_gb
    assert plan.kv == "q8_0"
    s = tuner.settings(plan, hw)
    assert s["kv"] == "f16" and plan.kv == "f16" and plan.memory_gb > q8_mem
    assert plan.memory_gb <= plan.nodes[0].budget - 1.0


def test_tight_memory_a_graphics_card_or_an_explicit_kv_keep_q8_0():
    from tlav import tuner
    plan, hw = _plan(32)
    assert tuner.settings(plan, hw, fast_kv=False)["kv"] == "q8_0"           # tlav setup --kv q8_0
    plan, hw = _plan(32, gpu="metal")
    assert tuner.settings(plan, hw)["kv"] == "q8_0"
    plan, hw = _plan(32)
    extra = plan.model.kv_cache_gb(plan.ctx, 2) - plan.model.kv_cache_gb(plan.ctx, 1.0625)
    plan.memory_gb = plan.nodes[0].budget - 1.0 - extra / 2       # room for only half of what f16 needs more
    assert tuner.settings(plan, hw)["kv"] == "q8_0"


def test_kv_on_the_command_line_is_noted():
    args = cli.build_parser().parse_args(["setup", "--kv", "q8_0"])
    assert args.kv == "q8_0" and args.kv_chosen
    args = cli.build_parser().parse_args(["setup"])
    assert args.kv == "q8_0" and not getattr(args, "kv_chosen", False)


def test_the_chat_key_is_private_from_the_start(tmp_path, monkeypatch):
    import os
    import stat
    from tlav import remote
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    modes = []
    real = os.replace
    monkeypatch.setattr(remote.os, "replace", lambda a, b: modes.append(stat.S_IMODE(os.stat(a).st_mode)) or real(a, b))
    k = remote.key(new=True)
    assert len(k) >= 16 and remote.key() == k
    if os.name != "nt":
        assert modes == [0o600] and stat.S_IMODE(os.stat(remote.key_file()).st_mode) == 0o600
    (tmp_path / ".chat_key.tmp").write_text("left by a crash")
    assert remote.key(new=True) != k                       # a stale temporary file doesn't block a new key
