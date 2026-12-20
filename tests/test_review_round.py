"""Bugs found in a full read-through of the code (each test fails on the code before the fix)."""
import argparse
import io
import os
import urllib.error

import pytest

from tlav import chat, cli, config, hardware, hub, remove, service


def test_a_state_file_that_isnt_an_object_never_crashes(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    (tmp_path / "state.json").write_text("[1, 2]")
    assert config.load_state() == {}
    assert config.save_state(x=1)["x"] == 1


def test_tlav_home_with_a_tilde_is_the_real_home_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("TLAV_HOME", "~/tlavdata")
    assert config.home() == tmp_path / "tlavdata"


def test_uninstall_lists_the_studio_page_too(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    (tmp_path / "studio").mkdir()
    (tmp_path / "studio" / "index.html").write_text("x" * 10)
    assert "studio" in remove.OWN_ENTRIES
    assert any(tmp_path / "studio" in paths for _, paths, _ in remove.plan())


def test_bad_numbers_on_the_command_line_get_plain_words():
    for bad in ("abc", "0", "70000"):
        with pytest.raises(argparse.ArgumentTypeError):
            cli._port(bad)
    p = cli.build_parser()
    with pytest.raises(SystemExit):
        p.parse_args(["compress", "--model", "x", "--size", "-3"])
    with pytest.raises(SystemExit):
        p.parse_args(["worker", "--threads", "0"])


def test_chat_with_another_server_never_restarts_this_ones_model(monkeypatch):
    got = {}
    monkeypatch.setattr(chat.Chat, "loop", lambda self: got.setdefault("restart", self.restart))
    monkeypatch.setattr(cli.server, "healthy", lambda url: True)
    monkeypatch.setattr(cli, "_chat_url", lambda: "http://127.0.0.1:8080")       # Tlav's own model runs too
    monkeypatch.setattr(config, "load_state", lambda: {"active": {"path": "x"}})
    cli.cmd_chat(argparse.Namespace(think=None, url="http://other-pc:8080", system=None, model=None, port=8080))
    assert got["restart"] is None


def test_a_file_dragged_into_the_mac_terminal_is_found(tmp_path):
    if os.name == "nt":
        return
    f = tmp_path / "My File (2).txt"
    f.write_text("hello there")
    escaped = str(f).replace(" ", "\\ ").replace("(", "\\(").replace(")", "\\)")
    got, why = chat.read_attachment(escaped, False)
    assert got and got["text"] == "hello there", why


def test_webp_pictures_are_explained_not_sent(tmp_path):
    p = tmp_path / "cat.webp"
    p.write_bytes(b"RIFF....WEBPVP8 ")
    got, why = chat.read_attachment(str(p), True)
    assert got is None and "PNG or JPG" in why


def test_an_engine_refusal_that_isnt_about_length_is_shown_as_is(monkeypatch, capsys):
    def refuse(*a, **k):
        raise urllib.error.HTTPError("u", 400, "bad", {}, io.BytesIO(b'{"error":{"message":"failed to load image"}}'))
    monkeypatch.setattr(chat, "stream", refuse)
    c = chat.Chat("http://127.0.0.1:9", {"model": "M", "ctx": 4096})
    c.pending = [{"name": "x.png", "image": "data:image/png;base64,AAAA"}]
    c.ask("what is this?")
    out = capsys.readouterr().out
    assert "failed to load image" in out and "too long" not in out and c.messages == []


def test_a_web_page_saved_instead_of_a_model_is_caught(tmp_path, monkeypatch):
    from tlav import hub as _hub
    monkeypatch.setattr(_hub, "published", lambda *a: None)     # no checksum to ask for offline
    class R:
        body = b"<html>Please log in to the Wi-Fi</html>"
        status, headers = 200, {"Content-Length": str(len(body))}
        def __init__(self): self.data = io.BytesIO(self.body)
        def read(self, n): return self.data.read(n)
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(hub, "_open", lambda req, timeout=0: (R(), None))
    with pytest.raises(ValueError, match="web page"):
        hub._download_once("a/b", "m.gguf", tmp_path / "m.gguf", quiet=True)
    assert not (tmp_path / "m.gguf").exists() and not (tmp_path / "m.gguf.part").exists()


def test_arm_boards_count_every_core(monkeypatch):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(hardware, "parse_cpuinfo", lambda text: ("Cortex-A72", ["asimd", "neon"], 0))
    monkeypatch.setattr(hardware, "_sysfs_cores", lambda: 0)
    _, physical, logical, _ = hardware._cpu()
    assert physical == logical == 4                 # was 2: half the cores left idle on a Raspberry Pi


def test_service_files_keep_a_folder_with_spaces_whole(monkeypatch):
    monkeypatch.setenv("TLAV_HOME", "/home/me/My Files/tlav")
    unit = service.systemd_unit("server", ["/usr/bin/python3", "-m", "tlav"])
    assert 'Environment="TLAV_HOME=/home/me/My Files/tlav"' in unit
    from pathlib import PurePosixPath          # a Mac path, whatever system runs the test
    plist = service.launchd_plist("server", ["python3"], PurePosixPath("/Users/me/A & B"))
    assert "<string>/Users/me/A &amp; B/service-server.log</string>" in plist
