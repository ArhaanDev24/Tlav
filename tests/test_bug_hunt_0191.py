"""The bug hunt of 0.19.1: what went wrong when something failed or was done twice, each with the case that broke."""
import io
import json
import os
import plistlib
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from tlav import catalog, chat, cli, config, engines, hub, media, media_find, online, pdf, remove, runtime, server, service, texmath
from tlav.llib import cluster_train, data, flow

ROOT = Path(__file__).parent.parent
GGUF = b"GGUF" + bytes(2 << 20)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "h"))
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    (tmp_path / "user").mkdir()
    return config.home()


# ------------------------------------------------------------------ releases wait for the tests

def test_updates_and_installers_use_the_tested_branch():
    from tlav import update
    assert "/stable/" in update.VERSION_URL and "/main/" not in update.VERSION_URL
    for f in ("install.sh", "install.ps1", "npm/bin/tlav.js"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert "stable" in text and not re.search(r"Tlav/(archive/refs/heads/)?main\b", text), f
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "refs/heads/stable" in ci
    npm = (ROOT / ".github/workflows/npm.yml").read_text(encoding="utf-8")
    assert "workflow_run" in npm and "conclusion == 'success'" in npm and "head_sha" in npm


# ------------------------------------------------------------------ the engine

def _zip(tmp_path, good: bool):
    z = tmp_path / "e.zip"
    if good:
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("build/llama-server" + runtime.EXE, "new")
    else:
        z.write_bytes(b"not a zip")
    return z


@pytest.mark.parametrize("good,starts", [(False, ""), (True, "it needs a newer system"), (True, "")])
def test_a_new_engine_never_costs_the_one_that_works(home, tmp_path, monkeypatch, good, starts):
    old = config.runtime_dir() / "prebuilt"
    old.mkdir(parents=True)
    (old / ("llama-server" + runtime.EXE)).write_text("old")
    config.save_state(runtime_bin=str(old), runtime_source="prebuilt:b1")
    z = _zip(tmp_path, good)
    monkeypatch.setattr(runtime, "_release_assets", lambda *a, **k: [("x.zip", "https://x/x.zip")])
    monkeypatch.setattr(runtime, "_fetch", lambda url, dest, what: Path(dest).write_bytes(z.read_bytes()))
    monkeypatch.setattr(runtime, "engine_starts", lambda s: starts)
    hw = SimpleNamespace(os_name="Linux", arch="x86_64", uses_gpu=False, gpu="none", simd="avx2", os_version="",
                         offload_capable=False)
    try:
        ok = runtime.install_prebuilt(hw)
    except Exception:  # noqa: BLE001 - a damaged download may raise; the engine in use must stay
        ok = False
    now = Path(config.load_state()["runtime_bin"]) / ("llama-server" + runtime.EXE)
    assert now.read_text() == ("new" if good and not starts else "old") and bool(ok) == (good and not starts)
    if ok:
        assert not old.exists()


def test_the_music_engines_version_is_kept(home):
    config.save_state(music_engines=engines.VERSION, sd_gpu_tried="t", online="on")
    st = config.load_state()
    assert st["music_engines"] == engines.VERSION and st["sd_gpu_tried"] == "t" and st["online"] == "on"


# ------------------------------------------------------------------ models and downloads

def _active(home, name="Qwen_Qwen3-8B-Q4_K_M.gguf"):
    m = next(m for m in catalog.load() if m.id.startswith("qwen3-8b"))
    f = config.models_dir() / name
    f.write_bytes(GGUF)
    config.save_state(active={"path": str(f), "plan": {"model": m.id}, "settings": {}})
    return m, f


def test_a_good_model_stays_when_its_publisher_changed_the_file(home, monkeypatch):
    m, f = _active(home)
    hub.remember(f, m.repo, f.name, ("sha256", hub.file_checksum(f, "sha256")))
    monkeypatch.setattr(hub, "file_size", lambda *a: 999)
    monkeypatch.setattr(hub, "download", lambda *a, **k: pytest.fail("downloaded a good model again"))
    assert not cli._refetch_damaged(f) and f.exists()
    (home / "checksums.json").unlink()
    assert not cli._refetch_damaged(f, engine_says_damaged=False) and f.exists()       # a start that failed for memory


def test_a_damaged_model_is_kept_when_there_is_no_internet(home, monkeypatch):
    m, f = _active(home)
    hub.remember(f, m.repo, f.name, ("sha256", "0" * 64))

    def offline(*a, **k):
        raise urllib.error.URLError("no network")
    monkeypatch.setattr(hub, "download", offline)
    assert not cli._refetch_damaged(f)
    assert f.exists() and not list(config.models_dir().glob("*.damaged"))


@pytest.mark.parametrize("name,mine", [("Qwen_Qwen3-8B-Q4_K_M.gguf", True), ("Qwen3-8B-Q6_K.gguf", True), ("Qwen3-8B-UD-Q4_K_XL.gguf", True),
                                       ("Qwen_Qwen3-8B-bf16-fit4.10G-imat.gguf", True), ("Qwen_Qwen3-8B-tlav-Q5_K_M.gguf", True),
                                       ("Qwen3-8B-abliterated-Q4_K_M.gguf", False), ("Qwen3-8B-Base-Q4_K_M.gguf", False),
                                       ("deepseek-ai_DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf", False),
                                       ("qwen3-8b-maths-tlav-llib-Q4_K_M.gguf", False)])
def test_only_the_models_own_file_counts_as_downloaded(home, name, mine):
    m = next(m for m in catalog.load() if m.id.startswith("qwen3-8b"))
    assert cli._is_file_of(m, name) is mine
    if not mine:
        assert (cli._catalog_model_for(name, 5 << 30) or [None])[0] is not m


def test_every_catalog_models_own_file_counts(home):
    for m in catalog.load():
        name = m.repo.split("/")[-1]
        name = name[:-5] if name.lower().endswith("-gguf") else name
        assert cli._is_file_of(m, name + "-Q4_K_M.gguf"), m.repo


def test_someone_elses_version_isnt_shown_as_the_original(home):
    m = next(m for m in catalog.load() if m.repo.lower().endswith("-gguf"))
    base = m.repo.split("/")[-1][:-5]
    assert cli._catalog_model_for(base + "-Q4_K_M.gguf")[0].repo == m.repo
    assert cli._catalog_model_for(base + "-UD-Q4_K_M.gguf")
    assert cli._catalog_model_for(base + "-abliterated-Q4_K_M.gguf") is None


def test_two_downloads_that_finish_together_are_both_noted(home):
    fs = [config.models_dir() / f"m{i}.gguf" for i in range(12)]
    for f in fs:
        f.write_bytes(b"x")
    ts = [threading.Thread(target=hub.remember, args=(f, "a/b", f.name, None)) for f in fs]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(hub.checksum_records()) == 12


def test_a_file_another_window_is_downloading_isnt_written_twice(home, monkeypatch):
    part = config.models_dir() / "m.gguf.part"
    part.write_bytes(b"x")
    stop = threading.Event()

    def other_window():
        while not stop.is_set():
            with open(part, "ab") as f:
                f.write(b"x")
            time.sleep(0.05)
    t = threading.Thread(target=other_window)
    t.start()
    monkeypatch.setattr(hub, "_download_once", lambda *a: pytest.fail("both wrote the same file"))
    try:
        with pytest.raises(RuntimeError, match="another Tlav window"):
            hub.download("a/b", "m.gguf")
    finally:
        stop.set()
        t.join()


def test_the_hugging_face_token_stays_with_hugging_face():
    req = lambda u: urllib.request.Request(u, headers={"Authorization": "Bearer t"})     # noqa: E731
    away = hub.same_host_token(req("https://huggingface.co/a"), req("https://cdn.example/a"))
    same = hub.same_host_token(req("https://huggingface.co/a"), req("https://huggingface.co/b"))
    assert not away.has_header("Authorization") and same.has_header("Authorization")


def test_another_compression_replaces_the_old_only_once_it_is_here(home, monkeypatch):
    m = media.by_id("ace-step")
    m.folder().mkdir(parents=True)
    old = m.folder() / "old-Q4_K_M.gguf"
    old.write_bytes(b"old")

    def offline(*a, **k):
        raise urllib.error.URLError("x")
    monkeypatch.setattr(hub, "download", offline)
    with pytest.raises(urllib.error.URLError):
        media.download(m)
    assert old.exists()

    def fetch(repo, path, dest_dir=None, quiet=False):
        p = dest_dir / path
        p.write_bytes(GGUF)
        hub.remember(p, repo, path, ("sha256", "1" * 64))
        return p
    monkeypatch.setattr(hub, "download", fetch)
    media.download(m)
    assert not old.exists() and m.present()
    # the note about each file went with it, and it is what "damaged" is judged by
    assert all(".parts" not in k for k in hub.checksum_records())
    monkeypatch.setattr(hub, "file_size", lambda *a: 5)
    assert media.damaged(m) == []
    m.local(m.files[0]).write_bytes(GGUF[:-9])
    assert media.damaged(m) == [m.files[0]]


def test_a_failed_look_for_voice_models_keeps_last_weeks_list(home, monkeypatch):
    media_find.path().write_text('{"models": ["kept"]}')
    monkeypatch.setattr(media_find, "inspect", lambda *a: None)
    with pytest.raises(ConnectionError):
        media_find.update(lister=lambda url: [{"id": "a/tts-GGUF"}])
    assert "kept" in media_find.path().read_text()


# ------------------------------------------------------------------ settings, services, stopping

def test_two_programs_saving_at_once_lose_nothing(home):
    code = "import sys\nfrom tlav import config\nfor i in range(25): config.save_state(**{sys.argv[1] + str(i): i})"
    ps = [subprocess.Popen([sys.executable, "-c", code, k], cwd=str(ROOT), env=dict(os.environ)) for k in "abc"]
    assert [p.wait(60) for p in ps] == [0, 0, 0]
    st = config.load_state()
    assert sum(1 for k in st if re.fullmatch(r"[abc]\d+", k)) == 75 and not (home / "state.lock").exists()


def test_a_lock_left_behind_is_ignored(home):
    (home / "state.lock").write_text("")
    os.utime(home / "state.lock", (1, 1))
    t0 = time.time()
    config.save_state(a=1)
    assert time.time() - t0 < 2 and config.load_state()["a"] == 1


def test_a_mac_login_item_doesnt_undo_tlav_stop(home, monkeypatch):
    path = home / "x.plist"
    path.write_text("<plist><dict><key>KeepAlive</key><true/></dict></plist>")
    monkeypatch.setattr(service.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(service, "_paths", lambda role: {"Darwin": path})
    service.refresh()
    assert plistlib.loads(path.read_bytes())["KeepAlive"] == {"SuccessfulExit": False}


def test_a_crash_and_a_stop_are_told_apart(home):
    config.save_state(server_pid=77)
    assert cli._stopped_on_purpose(77, -15)
    assert not cli._stopped_on_purpose(77, 139, wait=0.3)
    config.save_state(server_pid=None)
    assert cli._stopped_on_purpose(77, 1, wait=0.3)


@pytest.mark.skipif(os.name == "nt", reason="signals")
def test_ctrl_c_while_a_model_loads_ends_it(home, tmp_path):
    exe = tmp_path / "slow-engine"
    exe.write_text(f"#!/bin/sh\necho $$ > '{tmp_path}/pid'\nexec sleep 60\n")
    exe.chmod(0o755)
    code = ("import sys\nfrom tlav import server\n"
            "try: server.start(['--port', '18999', '--host', '127.0.0.1'], detach=True, exe=sys.argv[1])\n"
            "except KeyboardInterrupt: sys.exit(9)")
    p = subprocess.Popen([sys.executable, "-c", code, str(exe)], cwd=str(ROOT),
                         preexec_fn=lambda: signal.signal(signal.SIGINT, signal.default_int_handler))
    end = time.time() + 20
    while time.time() < end and not ((tmp_path / "pid").exists() and (tmp_path / "pid").read_text().strip()):
        time.sleep(0.05)
    pid = int((tmp_path / "pid").read_text())
    time.sleep(0.3)
    p.send_signal(signal.SIGINT)
    assert p.wait(20) == 9
    assert not server.pid_alive(pid) and not config.load_state().get("server_pid")


def test_uninstall_says_llib_goes_and_keeps_what_verify_needs(home):
    (home / "llib" / "work").mkdir(parents=True)
    (home / "llib" / "work" / "x").write_text("x")
    (home / "models" / "m.gguf").parent.mkdir(exist_ok=True)
    (home / "models" / "m.gguf").write_text("x")
    (home / "checksums.json").write_text("{}")
    assert any("LLIB" in label for label, _, _ in remove.plan())
    remove.uninstall(keep_models=True)
    assert (home / "models" / "m.gguf").exists() and (home / "checksums.json").exists() and not (home / "llib").exists()


def test_leftovers_of_a_model_go_with_it(home):
    d = config.models_dir()
    for n in ("a.gguf", "a.gguf.damaged", "a.new.partial.gguf"):
        (d / n).write_bytes(b"x")
    files = remove.model_files()
    assert [f.name for f in files] == ["a.gguf"]
    remove.delete_models(files)
    assert not list(d.glob("a.*"))


# ------------------------------------------------------------------ LLIB

def test_building_the_same_name_again_gives_the_new_model(home, monkeypatch):
    from tlav import compress

    def quantize(src, quant, threads, out=None):
        if not Path(out).exists():               # like the real one: an existing file is handed back
            Path(out).write_bytes(Path(src).read_bytes())
        return Path(out)
    monkeypatch.setattr(compress, "quantize", quantize)
    f16 = home / "f16.gguf"
    for text in (b"first", b"second"):
        f16.write_bytes(text)
        out = flow.finished(f16, "mine", 2)
    assert out.read_bytes() == b"second" and len(list(config.models_dir().glob("mine*"))) == 1


def test_changed_examples_start_over(tmp_path):
    job = {"model": "m", "steps": 1, "accum": 1, "lr": 1, "rank": 1, "max_len": 1, "examples_id": "a"}
    old = tmp_path / "job.json"
    old.write_text(json.dumps(job))
    assert flow.other_run(old, job) == ""
    assert "examples" in flow.other_run(old, dict(job, examples_id="b"))
    assert "settings" in flow.other_run(old, dict(job, steps=2))


def test_equal_sizes_arent_equal_files(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(bytes(9 << 20))
    b.write_bytes(bytes(5 << 20) + b"\1" * (1 << 20) + bytes(3 << 20))
    assert cluster_train.sample_id(a) != cluster_train.sample_id(b)
    b.write_bytes(a.read_bytes())
    assert cluster_train.sample_id(a) == cluster_train.sample_id(b)


def test_examples_from_excel_and_windows_are_read(tmp_path):
    q = "question;answer\nWie heißt die Stadt?;Köln am Rhein\n"
    for i, enc in enumerate(("utf-8", "cp1252", "utf-16")):
        f = tmp_path / f"{i}.csv"
        f.write_bytes(q.encode(enc))
        assert "Köln am Rhein" in json.dumps(data.from_file(f), ensure_ascii=False), enc


def test_a_bad_line_is_named_and_doesnt_stop_the_folder(tmp_path):
    d = tmp_path / ".hidden" / "ex"
    d.mkdir(parents=True)
    (d / "bad.jsonl").write_text('{"question": "a", "answer": "b"}\n{oops\n')
    (d / "good.jsonl").write_text('{"question": "a", "answer": "b"}\n')
    with pytest.raises(RuntimeError, match=r"bad\.jsonl, line 2"):
        data.from_file(d / "bad.jsonl")
    said = []
    assert len(data.from_path(d, said.append)) == 1 and "bad.jsonl" in said[0]


# ------------------------------------------------------------------ text

def test_letters_beyond_the_first_65536_in_a_pdf():
    assert pdf._hex16("D835DC65") == "𝑥" and pdf._hex16("00410042") == "AB" and pdf._hex16("D835") == ""


def test_an_unclosed_root_ends():
    done = []
    t = threading.Thread(target=lambda: done.append(texmath.to_text(r"\sqrt[3")), daemon=True)
    t.start()
    t.join(3)
    assert done
    assert texmath.to_text(r"\sqrt[5]{x}") == "⁵√x" and texmath.to_text(r"\sqrt[3]{x}") == "∛x"


def test_windows_text_and_utf16():
    for enc in ("utf-8", "utf-8-sig", "cp1252", "utf-16"):
        assert chat.decode_text("Größe: café".encode(enc)) == "Größe: café"


# ------------------------------------------------------------------ messages

def test_errors_name_the_right_site(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    err = lambda url, code: cli.friendly_error(urllib.error.HTTPError(url, code, "x", {}, io.BytesIO()))    # noqa: E731
    assert "GitHub" in err("https://api.github.com/x", 403) and "Hugging Face" not in err("https://api.github.com/x", 403)
    assert "Hugging Face" in err("https://huggingface.co/x", 404)
    assert "4 GB" in cli.friendly_error(OSError(27, "File too large"))


def test_a_tools_install_that_was_cut_off_doesnt_block_for_ever(home):
    d = online.tools_dir()
    d.mkdir(parents=True)
    (d / "installing").write_text(str(os.getpid()))
    assert online._installing()
    os.utime(d / "installing", (1, 1))
    assert not online._installing()


# ------------------------------------------------------------------ found by using it

def test_remove_never_deletes_what_wasnt_named(home, monkeypatch, capsys):
    f = config.models_dir() / "Qwen2.5-0.5B-Instruct-Q8_0.gguf"
    f.write_bytes(b"x")
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    for argv in (["remove", "0"], ["remove", "qwen"], ["remove", "--all"]):       # "0" is inside the name; nobody to say yes
        with pytest.raises(SystemExit):
            cli.main(argv)
        assert f.exists()
    cli.main(["remove", "qwen", "--yes"])
    assert not f.exists()


def test_going_online_isnt_allowed_by_nobody(monkeypatch):
    from tlav import ui
    monkeypatch.setattr("builtins.input", lambda *a: (_ for _ in ()).throw(EOFError()))
    assert ui.ask("x") and not ui.ask("x", ended="n")


def test_saved_chats_keep_their_names(home):
    c = chat.Chat.__new__(chat.Chat)
    c.info, c.messages = {}, [{"role": "user", "content": "a"}]
    names = [c.save(n).name for n in ("été", "thé", "日本", "a b", "con")]
    assert names == ["été.json", "thé.json", "日本.json", "a-b.json", "chat-con.json"]
    (chat.Chat.chats_dir() / "l.json").write_text(json.dumps({"messages": [{"role": "user", "content": "old"}]}))
    assert c.load("él") and c.messages[0]["content"] == "old"                    # saved by an older Tlav
    assert sorted(p.name for p in chat.Chat.chats_dir().iterdir()) == sorted(names + ["l.json"])


def test_a_full_disk_isnt_called_too_little_memory(home, monkeypatch):
    import dataclasses
    from tlav import hardware, planner
    hw = dataclasses.replace(hardware.simulated(16), disk_free_gb=0.1)
    m = catalog.get("qwen2.5-0.5b")
    q = catalog.QUANT_BY_NAME["Q8_0"]
    assert planner.evaluate_nodes(m, q, [planner.Node(hw, 15)]) is None
    assert planner.evaluate_nodes(m, q, [planner.Node(hw, 15)], on_disk=True)     # `tlav use` on a full disk
    args = SimpleNamespace(hf=None, model="qwen2.5-0.5b", quant=None, task="chat", kv="q8_0", min_tps=2.5)
    with pytest.raises(SystemExit, match="disk space"):
        cli._resolve_plan(args, [planner.Node(hw, 15)])


def test_a_service_that_was_never_there_isnt_removed(home, monkeypatch):
    monkeypatch.setattr(service.platform, "system", lambda: "Linux")
    monkeypatch.setattr(service, "_paths", lambda role: {"Linux": home / "nope.service"})
    assert "nothing to remove" in service.uninstall("server")


def test_a_downloaded_original_needs_no_internet(home, monkeypatch):
    from tlav import llib
    d = llib.model_dir("a/b")
    d.mkdir(parents=True)
    for n in ("config.json", "m.safetensors", ".tlav-complete"):
        (d / n).write_text("x")
    monkeypatch.setattr(hub, "list_sizes", lambda r: pytest.fail("asked Hugging Face"))
    said = []
    assert llib.fetch("a/b", said.append) == d and "already" in said[0]


def test_the_picture_pages_header_fits_a_phone():
    page = (ROOT / "tlav/web/studio.html").read_text(encoding="utf-8")
    phone = "".join(re.findall(r"@media \(max-width: 560px\) \{(.*?)\n\}", page, re.S))
    assert "#swBtn .lbl" in phone and ".swmenu, .mempop { position: fixed" in phone
    assert "grid-template-columns: minmax(0, 1fr)" in re.search(r"^\.dock \{[^}]*\}", page, re.M).group(0)


@pytest.mark.skipif(os.name == "nt", reason="a shell script as the engine")
def test_moving_to_the_next_port_once_isnt_for_good(home, tmp_path):
    """The browser keeps saved chats by address: after one start on the next port they were out of sight for good."""
    import socket
    exe = tmp_path / "engine"
    exe.write_text(f"#!{sys.executable}\nimport http.server, sys\n"
                   "class H(http.server.BaseHTTPRequestHandler):\n"
                   "    def do_GET(self):\n        self.send_response(200); self.end_headers(); self.wfile.write(b'{\"status\":\"ok\"}')\n"
                   "    def log_message(self, *a): pass\n"
                   "http.server.HTTPServer(('127.0.0.1', int(sys.argv[sys.argv.index('--port') + 1])), H).serve_forever()\n")
    exe.chmod(0o755)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    mine = s.getsockname()[1]
    p = server.start(["--host", "127.0.0.1", "--port", str(mine)], detach=True, exe=str(exe))
    try:
        assert not config.load_state()["server_url"].endswith(f":{mine}") and config.default_port() == mine
    finally:
        s.close()
        p.kill()
        p.wait()
    config.save_state(port=1234)
    assert config.default_port() == 1234
