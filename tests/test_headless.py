"""On a computer with no screen (a headless server, or reached over SSH) Tlav doesn't pretend it opened
a browser: it says how to use the chat from another computer (a field report)."""
import sys

import pytest

from tlav import cli, config, server


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    for v in ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY"):
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def test_a_linux_server_without_a_desktop_has_no_screen(clean_env):
    clean_env.setattr(sys, "platform", "linux")
    assert not server.has_screen()
    clean_env.setenv("DISPLAY", ":0")
    assert server.has_screen()
    clean_env.delenv("DISPLAY")
    clean_env.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert server.has_screen()


def test_over_ssh_there_is_no_screen_for_the_person_anywhere(clean_env):
    for plat in ("linux", "darwin", "win32"):
        clean_env.setattr(sys, "platform", plat)
        clean_env.setenv("DISPLAY", ":0")
        clean_env.setenv("SSH_CONNECTION", "192.168.1.20 51000 192.168.1.10 22")
        assert not server.has_screen(), plat


def test_macs_and_windows_have_a_screen(clean_env):
    for plat in ("darwin", "win32"):
        clean_env.setattr(sys, "platform", plat)
        assert server.has_screen(), plat


def test_choosing_the_browser_without_a_screen_says_what_to_do(clean_env, capsys):
    clean_env.setattr(server, "has_screen", lambda: False)
    opened = []
    clean_env.setattr(server, "open_browser", lambda url: opened.append(url))
    clean_env.setattr(cli, "_open_chat", lambda url: opened.append("terminal"))
    cli._open_where("http://127.0.0.1:28765", "web")
    out = capsys.readouterr().out
    assert not opened, "no browser, and no terminal chat started without asking"
    assert "No screen here" in out and "tlav run --host 0.0.0.0" in out and "tlav chat" in out
    assert "Opened" not in out


def test_with_the_chat_opened_to_the_network_it_just_goes_on(clean_env, capsys):
    clean_env.setattr(server, "has_screen", lambda: False)
    config.save_state(server_host="0.0.0.0")
    opened = []
    clean_env.setattr(server, "open_browser", lambda url: opened.append(url))
    cli._open_where("http://127.0.0.1:28765", "web")
    assert "No screen here" not in capsys.readouterr().out


def test_the_question_defaults_to_the_terminal_without_a_screen(clean_env, capsys):
    clean_env.setattr(server, "has_screen", lambda: False)
    clean_env.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    clean_env.setattr("builtins.input", lambda prompt="": "")
    assert cli._ask_where("web") == "terminal"
    assert "no screen here" in capsys.readouterr().out
    clean_env.setattr(server, "has_screen", lambda: True)
    assert cli._ask_where("web") == "web"
