"""The deep bug hunt of 0.21.5: each of these failed on the code before it."""
import os
import re
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tlav import apps, cli, cluster, config, gguf, hub, remove, server, service


# ---------------------------------------------------------------- never someone else's files

def test_an_empty_tlav_home_is_the_usual_one(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "me"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "me"))
    monkeypatch.setenv("TLAV_HOME", "")
    monkeypatch.chdir(tmp_path)
    assert config.home() == tmp_path / "me" / ".tlav" == remove._home()


def _uninstall(monkeypatch):
    monkeypatch.setattr(remove, "_remove_services", lambda: [])
    monkeypatch.setattr(remove, "_windows_path_cleanup", lambda *a: False)
    monkeypatch.setattr(remove, "_launcher", lambda: None)
    monkeypatch.setattr(server, "stop", lambda: False)
    return remove.uninstall()


def test_uninstall_leaves_a_folder_that_was_never_tlavs(monkeypatch, tmp_path):
    work = tmp_path / "project"
    for d in ("models", "bin", "web"):
        (work / d).mkdir(parents=True)
        (work / d / "mine.txt").write_text("my work")
    monkeypatch.setenv("TLAV_HOME", str(work))
    notes = _uninstall(monkeypatch)
    assert all((work / d / "mine.txt").exists() for d in ("models", "bin", "web"))
    assert any("isn't Tlav's" in n for n in notes)


def test_uninstall_still_empties_a_folder_that_is(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    config.save_state(purpose="everyday")
    (config.models_dir() / "a.gguf").write_bytes(b"GGUF")
    _uninstall(monkeypatch)
    assert not (tmp_path / "t").exists()


@pytest.fixture
def two_sizes(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    d = config.models_dir()
    for n in ("Qwen_Qwen3.5-9B-Q4_K_M.gguf", "Qwen_Qwen3.5-9B-Q8_0.gguf", "mmproj-Qwen_Qwen3.5-9B-f16.gguf"):
        (d / n).write_bytes(b"GGUF" * 100)
    return d


def test_both_sizes_of_a_model_have_the_picture_part(two_sizes):
    files = remove.model_files()
    assert len(files) == 2 and all([e.name for e in f.extras] == ["mmproj-Qwen_Qwen3.5-9B-f16.gguf"] for f in files)
    assert sum(f.size for f in files) == 1200                       # and it is counted once


def test_deleting_one_size_keeps_the_picture_part_for_the_other(two_sizes):
    proj = two_sizes / "mmproj-Qwen_Qwen3.5-9B-f16.gguf"
    a, b = remove.model_files()
    assert remove.delete_models([a]) == 400 and proj.exists() and b.path.exists()
    assert remove.delete_models(remove.model_files()) == 800 and not proj.exists()


def test_a_changed_copy_doesnt_take_the_originals_picture_part(two_sizes):
    (two_sizes / "Qwen_Qwen3.5-9B-abliterated-Q4_K_M.gguf").write_bytes(b"GGUF")
    copy = next(f for f in remove.model_files() if "abliterated" in f.path.name)
    assert copy.extras == []


@pytest.mark.parametrize("what", ["uninstall", "delete"])
def test_a_model_that_is_still_loading_is_stopped_too(monkeypatch, two_sizes, what):
    stopped = []
    monkeypatch.setattr(server, "status", lambda: {"running": False})
    path = two_sizes / "Qwen_Qwen3.5-9B-Q8_0.gguf"
    config.save_state(active={"path": str(path), "settings": {}, "plan": {}}, mode="chat")
    if what == "uninstall":
        monkeypatch.setattr(remove, "_remove_services", lambda: [])
        monkeypatch.setattr(remove, "_launcher", lambda: None)
        monkeypatch.setattr(server, "stop", lambda: stopped.append(1) or True)
        remove.uninstall()
    else:
        monkeypatch.setattr(server, "stop", lambda: stopped.append(1) or True)
        remove.delete_models([f for f in remove.model_files() if f.path == path])
    assert stopped


# ---------------------------------------------------------------- helpers and starting at login

def test_a_helper_started_before_the_network_waits_for_it(monkeypatch):
    ips = ["127.0.0.1", "127.0.0.1", "192.168.1.7"]
    monkeypatch.setattr(cluster, "lan_ip", lambda: ips.pop(0) if len(ips) > 1 else ips[0])
    waits = []
    monkeypatch.setattr(cluster.time, "sleep", lambda s: waits.append(s))
    monkeypatch.setattr(cluster.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert cluster._wait_for_network(None, False) == "192.168.1.7" and len(waits) == 2


def test_a_helper_moves_only_when_its_address_is_gone(monkeypatch):
    monkeypatch.setattr(cluster, "lan_ip", lambda: "10.8.0.2")           # a VPN came up: the old one still works
    assert cluster._new_address("127.0.0.1") is None or cluster._new_address("127.0.0.1") == "10.8.0.2"
    monkeypatch.setattr(cluster, "_mine", lambda ip: True)
    assert cluster._new_address("192.168.1.7") is None
    monkeypatch.setattr(cluster, "_mine", lambda ip: False)
    assert cluster._new_address("192.168.1.7") == "10.8.0.2"
    monkeypatch.setattr(cluster, "lan_ip", lambda: "127.0.0.1")           # the Wi-Fi is off for a moment: stay
    assert cluster._new_address("192.168.1.7") is None


def test_installing_the_service_again_restarts_it(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(service.platform, "system", lambda: "Linux")
    monkeypatch.setattr(service, "_paths", lambda role: {"Linux": tmp_path / f"tlav-{role}.service"})
    monkeypatch.setattr(service.subprocess, "run", lambda cmd, **k: ran.append(cmd[2:]) or SimpleNamespace(returncode=0))
    service.install("server", "127.0.0.1", 9999)
    assert ["restart", "tlav-server.service"] in ran and ["enable", "tlav-server.service"] in ran


def test_the_workers_port_is_passed_on(monkeypatch, tmp_path):
    got = []
    monkeypatch.setattr(service, "install", lambda role, **k: got.append((role, k)) or "ok")
    parse = cli.build_parser().parse_args
    cli.cmd_service(parse(["service", "install", "--worker", "--port", "50099"]))
    assert got[0][1]["port"] == 50099
    assert "50099" in service._command("worker", None, 50099) and "--port" not in service._command("worker", None, None)


def test_a_percent_sign_in_a_folder_is_a_letter_to_systemd(monkeypatch):
    monkeypatch.setenv("TLAV_HOME", "/home/me/100%data")
    unit = service.systemd_unit("server", ["/home/me/100%data/venv/bin/python", "-m", "tlav", "$HOME"])
    assert "ExecStart=/home/me/100%%data/venv/bin/python -m tlav $$HOME" in unit
    assert "Environment=TLAV_HOME=/home/me/100%%data" in unit


# ---------------------------------------------------------------- downloads and apps

def test_file_names_with_spaces_and_accents_can_be_downloaded(monkeypatch):
    seen = []

    def urlopen(req, timeout=0):
        seen.append(req.full_url)
        raise OSError("enough")
    monkeypatch.setattr(hub.urllib.request, "urlopen", urlopen)
    hub.file_size("a/b", "Mon modèle Q4.gguf")
    hub.published("a/b", "mes fichiers/Mon modèle.gguf")
    monkeypatch.setattr(hub, "_open", lambda req, t: seen.append(req.full_url) or (_ for _ in ()).throw(OSError("enough")))
    with pytest.raises(OSError):
        hub._download_once("a/b", "Mon modèle Q4.gguf", Path(os.devnull), True)
    try:
        gguf.read_remote("a/b", "Mon modèle Q4.gguf")
    except Exception:  # noqa: BLE001
        pass
    assert len(seen) >= 3 and all(re.fullmatch(r"[\x21-\x7e]+", u) for u in seen), seen
    assert "Mon%20mod%C3%A8le%20Q4.gguf" in seen[0] and "/mes%20fichiers" in seen[1]


def test_stopping_one_app_never_loses_another_that_starts(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    apps._save({"old": {"pid": 1}})
    load = apps._load
    monkeypatch.setattr(apps, "_load", lambda: (load(), time.sleep(0.15))[0])       # read... and a slow moment

    def begin():
        with config.file_lock("apps.lock", wait=30, stale=30):
            data = load()
            data["new"] = {"pid": 2}
            apps._save(data)
    t = threading.Thread(target=apps._forget, args=("old",))
    t.start()
    time.sleep(0.05)
    begin()
    t.join()
    assert load() == {"new": {"pid": 2}}


def test_forgetting_never_drops_a_newer_start_of_the_same_app(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    apps._save({"a": {"pid": 22}})
    apps._forget("a", pid=11)
    assert apps._load() == {"a": {"pid": 22}}


def test_an_engine_download_survives_a_hiccup(monkeypatch, tmp_path):
    from tlav import runtime
    import urllib.error
    tries = []

    def once(url, dest, what):
        tries.append(1)
        if len(tries) < 3:
            raise ConnectionError("dropped")
        dest.write_text("engine")
    monkeypatch.setattr(runtime, "_fetch_once", once, raising=False)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    runtime._fetch("http://127.0.0.1:9/x", tmp_path / "e", "AI engine")
    assert len(tries) == 3 and (tmp_path / "e").exists()
    tries.clear()

    def missing(*a):
        tries.append(1)
        raise urllib.error.HTTPError("u", 404, "no", {}, None)
    monkeypatch.setattr(runtime, "_fetch_once", missing, raising=False)
    with pytest.raises(urllib.error.HTTPError):
        runtime._fetch("http://127.0.0.1:9/x", tmp_path / "f", "AI engine")
    assert len(tries) == 1                               # there is none: asking again doesn't help


def test_uninstall_says_so_when_it_removes_nothing(monkeypatch, tmp_path):
    (tmp_path / "models").mkdir()
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    with pytest.raises(SystemExit, match="nothing was removed"):
        cli.cmd_uninstall(SimpleNamespace(yes=True, keep_models=False))
