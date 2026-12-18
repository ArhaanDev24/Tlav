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


def test_over_ssh_it_gives_the_tunnel_command_filled_in(clean_env):
    clean_env.setenv("SSH_CONNECTION", "192.168.1.20 51000 192.168.1.50 22")
    clean_env.setattr("getpass.getuser", lambda: "arno")
    assert server.ssh_tunnel(28765) == "ssh -L 28765:127.0.0.1:28765 arno@192.168.1.50"
    msg = server.no_screen_help(28765, chat=False)
    assert "ssh -L 28765:127.0.0.1:28765 arno@192.168.1.50" in msg and "http://127.0.0.1:28765" in msg
    assert "nothing is opened to the network" in msg
    clean_env.delenv("SSH_CONNECTION")
    assert server.ssh_tunnel(28765) is None
    assert "tlav run --host 0.0.0.0" in server.no_screen_help(28765)          # the chat, at the console


def test_tlav_use_says_when_tlav_opens_the_picture_maker(clean_env, capsys, tmp_path):
    from types import SimpleNamespace
    f = SimpleNamespace(name="Qwen_Qwen3.5-9B-Q4_K_M.gguf", path=tmp_path / "q.gguf", size=6.6 * 1024 ** 3)
    config.save_state(active={"path": str(f.path)}, studio={"id": "sd-turbo", "kind": "pictures"}, mode="studio")
    clean_env.setattr(cli, "_chat_models", lambda: [f])
    clean_env.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    cli.cmd_use(SimpleNamespace(name=None))
    out = capsys.readouterr().out
    assert "Right now `tlav` opens SD-Turbo" in out and "Pick a chat model to chat instead" in out
    assert "(last chat model)" in out and "(in use)" not in out
    config.save_state(mode="chat")
    cli.cmd_use(SimpleNamespace(name=None))
    out = capsys.readouterr().out
    assert "(in use)" in out and "Right now" not in out


def test_tlav_chat_switches_plain_tlav_back_to_the_chat(clean_env, tmp_path):
    from types import SimpleNamespace
    config.save_state(active={"path": str(tmp_path / "q.gguf")}, studio={"id": "sd-turbo", "kind": "pictures"},
                      mode="studio")
    for name in ("_tell_better_chat", "_better_chat_model"):
        clean_env.setattr(cli, name, lambda: None)
    clean_env.setattr(cli, "_chat_url", lambda: "http://127.0.0.1:28765")
    clean_env.setattr(cli, "_open_chat", lambda *a, **k: None)
    cli.cmd_chat(SimpleNamespace(think=None, url=None, model=None, system=None, port=28765))
    assert config.load_state()["mode"] == "chat"


def test_engines_listening_on_every_address_are_reached_on_this_computer():
    from tlav import server
    assert server.reach_host("0.0.0.0") == "127.0.0.1" and server.reach_host("") == "127.0.0.1"
    assert server.reach_host("::") == "::1" and server.url_host("::") == "[::1]"
    assert server.url_host("192.168.1.5") == "192.168.1.5" and server.url_host("fe80::1") == "[fe80::1]"
