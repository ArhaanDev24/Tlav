"""Windows PCs that only run signed programs (Smart App Control, App Control/WDAC, AppLocker).

Tlav itself runs through the signed python.exe; when Windows blocks one of the unsigned engines,
people get one plain message and Tlav doesn't try other builds that would be blocked the same way."""
import subprocess
from pathlib import Path

import pytest

from tlav import cli, engines, media, runtime, server
from tlav.hardware import Hardware

ROOT = Path(__file__).resolve().parent.parent


def blocked(code=4551, text="An Application Control policy has blocked this file", name="llama-server.exe"):
    e = OSError(13, text, name)
    e.winerror = code
    return e


def test_recognises_windows_blocks():
    assert runtime.blocked_by_windows(blocked())
    assert runtime.blocked_by_windows(blocked(1260, "This program is blocked by group policy"))
    assert runtime.blocked_by_windows(OSError("Program 'tlav.exe' failed to run: An Application Control "
                                              "policy has blocked this file"))
    assert not runtime.blocked_by_windows(FileNotFoundError(2, "No such file", "x.exe"))
    assert not runtime.blocked_by_windows(OSError(8, "Exec format error"))
    assert not runtime.blocked_by_windows(RuntimeError("Application Control policy"))
    import urllib.error
    assert not runtime.blocked_by_windows(urllib.error.HTTPError("u", 401, "x", {}, None))


def test_message_is_plain_and_names_the_program():
    msg = runtime.blocked_message(r"C:\Users\a\.tlav\runtime\prebuilt\llama-server.exe")
    assert "llama-server.exe" in msg and "Smart App Control" in msg and "IT" in msg
    assert "Traceback" not in msg
    assert "()" not in runtime.blocked_message(None)


def test_engine_check_raises_instead_of_a_vague_reason(monkeypatch, tmp_path):
    def run(*a, **k):
        raise blocked()
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(runtime.EngineBlocked, match="llama-server.exe"):
        runtime.engine_starts(tmp_path / "llama-server.exe")
    # an ordinary failure still just gives a reason
    def broken(*a, **k):
        raise OSError(8, "Exec format error")
    monkeypatch.setattr(subprocess, "run", broken)
    assert "doesn't start" in runtime.engine_starts(tmp_path / "llama-server.exe")


def test_install_doesnt_fall_back_when_blocked(monkeypatch):
    def prebuilt(hw):
        raise runtime.EngineBlocked(runtime.blocked_message("llama-server.exe"))
    def never(*a, **k):
        raise AssertionError("would be blocked too: must not be tried")
    monkeypatch.setattr(runtime, "install_prebuilt", prebuilt)
    monkeypatch.setattr(runtime, "build_from_source", never)
    monkeypatch.setattr(runtime, "install_llamafile", never)
    monkeypatch.setattr(runtime, "has_compiler", lambda: True)
    hw = Hardware(os_name="Windows", os_version="11", arch="x86_64", cpu_model="x", physical_cores=8, logical_cores=16)
    with pytest.raises(runtime.EngineBlocked):
        runtime.install(hw)


def test_server_start_says_blocked(monkeypatch, tmp_path):
    def popen(*a, **k):
        raise blocked()
    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(runtime.EngineBlocked, match="llama-server.exe"):
        server.start(["--port", "18731"], exe=str(tmp_path / "llama-server.exe"))


def test_picture_and_music_engines_say_blocked(monkeypatch, tmp_path):
    def run(*a, **k):
        raise blocked(name="sd-server.exe")
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(runtime.EngineBlocked, match="sd-server.exe"):
        media._runs(tmp_path / "sd-server.exe")
    with pytest.raises(runtime.EngineBlocked):
        engines._runs(tmp_path / "ace-step.exe")


def test_cli_prints_plain_words():
    assert "Smart App Control" in cli.friendly_error(blocked())
    assert "Smart App Control" in cli.friendly_error(runtime.EngineBlocked(runtime.blocked_message("x.exe")))


def test_installer_doesnt_depend_on_the_launcher():
    ps = (ROOT / "install.ps1").read_text(encoding="utf-8")
    assert "--version" in ps and "tlav.cmd" in ps and "-m tlav %*" in ps
    assert "& $vpy -m tlav welcome" in ps and "& $vpy -m tlav install-runtime" in ps
    assert "& $tlav welcome" not in ps and "& $tlav install-runtime" not in ps
