"""Download checksums (0.18.5): every model file is checked against what Hugging Face publishes, the
check is recorded, `tlav verify` checks again later, and the install scripts have published checksums."""

import hashlib
import http.server
import json
import re
import subprocess
import threading
from pathlib import Path

import pytest

from tlav import hub

ROOT = Path(__file__).resolve().parents[1]
MODEL = b"GGUF" + bytes(range(256)) * 9000          # > 1 MB, looks like a model
CONFIG = b'{"architectures": ["Qwen2ForCausalLM"]}\n'


def git_oid(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _server(files: dict, mode: dict, tree: list = None):
    """Answers like Hugging Face. mode[name]: "lfs" (redirect with X-Linked-Etag), "git" (straight answer with
    the git checksum as ETag), "bare" (no checksum header at all). `tree`: the file list the API gives."""

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/api/models/a/b/tree/main"):
                if tree is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(tree).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            m = re.match(r"/a/b/resolve/main/(.+)$", self.path)
            name = m.group(1) if m else self.path.rsplit("/", 1)[-1]
            body = files[name]
            how = mode.get(name, "bare")
            if m and how == "lfs":
                self.send_response(302)
                self.send_header("Location", f"/cdn/{name}")
                self.send_header("X-Linked-Etag", f'"{hashlib.sha256(files[name + "#published"] if name + "#published" in files else body).hexdigest()}"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            if m and how == "git":
                self.send_header("X-Repo-Commit", "0" * 40)
                self.send_header("ETag", f'"{git_oid(files.get(name + "#published", body))}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def hubsrv(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("http_proxy", raising=False)
    started = []

    def start(files, mode, tree=None):
        srv = _server(files, mode, tree)
        started.append(srv)
        monkeypatch.setattr(hub, "HF", f"http://127.0.0.1:{srv.server_port}")
        return srv
    yield start
    for s in started:
        s.shutdown()


def test_a_large_file_is_checked_and_recorded(hubsrv, tmp_path):
    hubsrv({"m.gguf": MODEL}, {"m.gguf": "lfs"})
    got = hub.download("a/b", "m.gguf", dest_dir=tmp_path / "home" / "models", quiet=True)
    rec = hub.checksum_records()["models/m.gguf"]
    assert got.read_bytes() == MODEL
    assert rec["kind"] == "sha256" and rec["checksum"] == hashlib.sha256(MODEL).hexdigest()
    assert rec["repo"] == "a/b" and rec["file"] == "m.gguf"


def test_a_small_file_is_checked_with_its_git_checksum(hubsrv, tmp_path):
    hubsrv({"config.json": CONFIG}, {"config.json": "git"})
    got = hub.download("a/b", "config.json", dest_dir=tmp_path / "d", quiet=True)
    assert got.read_bytes() == CONFIG
    assert hub.checksum_records()[str((tmp_path / "d" / "config.json").resolve())]["kind"] == "git-sha1"


def test_a_small_file_that_arrives_changed_is_refused(hubsrv, tmp_path):
    hubsrv({"config.json": CONFIG, "config.json#published": b"{}\n"}, {"config.json": "git"})
    with pytest.raises(hub.Damaged, match="checksum Hugging Face publishes"):
        hub.download("a/b", "config.json", dest_dir=tmp_path / "d", quiet=True)
    assert not list((tmp_path / "d").iterdir())


def test_without_the_header_the_file_list_gives_the_checksum(hubsrv, tmp_path):
    tree = [{"type": "file", "path": "m.gguf", "oid": "1" * 40,
             "lfs": {"oid": hashlib.sha256(b"not what arrives").hexdigest(), "size": 5}}]
    hubsrv({"m.gguf": MODEL}, {}, tree)
    with pytest.raises(hub.Damaged):
        hub.download("a/b", "m.gguf", dest_dir=tmp_path / "d", quiet=True, retries=1)
    tree[0]["lfs"]["oid"] = hashlib.sha256(MODEL).hexdigest()
    assert hub.download("a/b", "m.gguf", dest_dir=tmp_path / "d", quiet=True).read_bytes() == MODEL


def test_a_file_in_a_folder_is_looked_up_in_that_folder(hubsrv, tmp_path, monkeypatch):
    asked = []
    real = hub.urllib.request.urlopen

    def spy(req, timeout=None):
        asked.append(getattr(req, "full_url", req))
        return real(req, timeout=timeout)
    monkeypatch.setattr(hub.urllib.request, "urlopen", spy)
    hubsrv({"q/m.gguf": MODEL}, {}, [])
    hub.download("a/b", "q/m.gguf", dest_dir=tmp_path / "d", quiet=True)
    assert any(u.endswith("/api/models/a/b/tree/main/q") for u in asked)


def test_with_no_checksum_anywhere_the_download_is_kept_and_marked_unchecked(hubsrv, tmp_path):
    hubsrv({"m.gguf": MODEL}, {})                 # a mirror with no file list: as before, never blocked
    got = hub.download("a/b", "m.gguf", dest_dir=tmp_path / "home" / "models", quiet=True)
    assert got.read_bytes() == MODEL
    assert "checksum" not in hub.checksum_records()["models/m.gguf"]


def test_a_download_servers_own_etag_is_not_taken_for_a_git_checksum(hubsrv, tmp_path):
    # no X-Repo-Commit: an ETag that happens to be 40 hex digits proves nothing
    class Fake:
        def __init__(self, h):
            self.h = h

        def get(self, k, d=None):
            return self.h.get(k, d)
    c = hub._Checksum()
    c.note(Fake({"ETag": '"' + "a" * 40 + '"'}), final=True)
    assert c.expected() is None
    c.note(Fake({"ETag": '"' + "a" * 40 + '"', "X-Repo-Commit": "x"}), final=True)
    assert c.expected() == ("git-sha1", "a" * 40)


# ------------------------------------------------------------------ tlav verify

def test_verify_finds_a_model_that_changed_after_download(hubsrv, tmp_path, capsys):
    from tlav import verify
    hubsrv({"m.gguf": MODEL, "n.gguf": b"GGUF" + MODEL[::-1]}, {"m.gguf": "lfs", "n.gguf": "lfs"})
    models = tmp_path / "home" / "models"
    hub.download("a/b", "m.gguf", dest_dir=models, quiet=True)
    hub.download("a/b", "n.gguf", dest_dir=models, quiet=True)
    (models / "old.gguf").write_bytes(MODEL)       # from before records were kept
    assert verify.main() == 0
    out = capsys.readouterr().out
    assert "All 2 checked files match" in out and "1 older download came before" in out

    data = bytearray((models / "n.gguf").read_bytes())
    data[5000] ^= 1
    (models / "n.gguf").write_bytes(bytes(data))
    assert verify.main() == 1
    out = capsys.readouterr().out
    assert "changed since it was downloaded" in out and "tlav remove n.gguf" in out
    res = json.loads(subprocess.run(
        [__import__("sys").executable, "-m", "tlav", "verify", "--json"], capture_output=True, text=True,
        env={**__import__("os").environ, "TLAV_HOME": str(tmp_path / "home")}).stdout)
    assert res["changed"] == 1 and {Path(f["path"]).name: f["status"] for f in res["files"]} == {
        "m.gguf": "matches", "n.gguf": "changed"}


def test_verify_forgets_deleted_files(hubsrv, tmp_path):
    from tlav import verify
    hubsrv({"m.gguf": MODEL}, {"m.gguf": "lfs"})
    models = tmp_path / "home" / "models"
    hub.download("a/b", "m.gguf", dest_dir=models, quiet=True)
    (models / "m.gguf").unlink()
    assert verify.check() == [] and hub.checksum_records() == {}


def test_verify_with_nothing_downloaded(monkeypatch, tmp_path, capsys):
    from tlav import verify
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    assert verify.main() == 0 and "No downloaded models" in capsys.readouterr().out


def test_the_record_never_breaks_a_download(hubsrv, tmp_path, monkeypatch):
    hubsrv({"m.gguf": MODEL}, {"m.gguf": "lfs"})
    monkeypatch.setattr(hub, "_record_file", lambda: tmp_path / "no" / "such" / "dir" / "c.json")
    assert hub.download("a/b", "m.gguf", dest_dir=tmp_path / "d", quiet=True).exists()


# ------------------------------------------------------------------ the install scripts

def test_the_published_installer_checksums_are_current():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    sums = dict(reversed(line.split("  ", 1)) for line in lines if line.strip())
    assert set(sums) == {"install.sh", "install.ps1"}
    for name, want in sums.items():
        # what raw.githubusercontent.com serves: the file as committed
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == want, (
            f"SHA256SUMS is out of date for {name}: run  python scripts/site_sync.py")


def test_the_readme_shows_how_to_check_the_installer():
    readme = (ROOT / "README.md").read_text()
    assert "SHA256SUMS" in readme and "sha256sum -c" in readme and "Get-FileHash" in readme


def test_a_finished_download_whose_rename_was_missed_is_checked_first(hubsrv, tmp_path, monkeypatch):
    import urllib.error
    d = tmp_path / "d"
    d.mkdir()
    (d / "m.gguf.part").write_bytes(b"GGUF" + bytes(2 * 1024 * 1024))      # complete, but not the real file
    calls = []

    def fail_416(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError("u", 416, "Range Not Satisfiable", {}, None)
        (d / "m.gguf").write_bytes(MODEL)
        return d / "m.gguf"
    monkeypatch.setattr(hub, "_download_once", fail_416)
    monkeypatch.setattr(hub, "published", lambda *a: ("sha256", hashlib.sha256(MODEL).hexdigest()))
    assert hub.download("a/b", "m.gguf", dest_dir=d, quiet=True).read_bytes() == MODEL
    assert len(calls) == 2 and not (d / "m.gguf.part").exists()
