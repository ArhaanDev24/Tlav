"""Over SSH the model menu's own port comes through the tunnel too, and `tlav use` lists the picture,
video, voice and music models next to the chat models (a field report)."""
import sys
from types import SimpleNamespace

import pytest

from tlav import cli, config, media, server, switcher


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    for v in ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY"):
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def test_the_tunnel_brings_the_model_menu_too(home):
    home.setenv("SSH_CONNECTION", "192.168.1.20 51000 192.168.1.50 22")
    home.setattr("getpass.getuser", lambda: "arno")
    home.setattr(switcher, "info", lambda: {"port": 8970, "token": "t"})
    msg = server.no_screen_help(8080, chat=False)
    assert "ssh -L 8080:127.0.0.1:8080 -L 8970:127.0.0.1:8970 arno@192.168.1.50" in msg
    # opened to the network with its key: the browser reaches the menu directly, nothing more to forward
    home.setattr(switcher, "info", lambda: {"port": 8970, "key": True})
    assert "-L 8970" not in server.no_screen_help(8080, chat=False)
    # no menu: the tunnel works as before
    home.setattr(switcher, "info", lambda: None)
    assert "ssh -L 8080:127.0.0.1:8080 arno@192.168.1.50" in server.no_screen_help(8080, chat=False)


def test_the_pages_say_how_when_the_menu_cant_be_reached_over_ssh():
    from pathlib import Path
    web = Path(cli.__file__).parent / "web"
    assert "Over SSH? Add  -L ${cfg.switch.port}:127.0.0.1:${cfg.switch.port}" in (web / "index.html").read_text(encoding="utf-8")
    assert "Over SSH? Add  -L ${s.port}:127.0.0.1:${s.port}" in (web / "studio.html").read_text(encoding="utf-8")


def _models(home, tmp_path):
    f = SimpleNamespace(name="Qwen3-0.6B-Q4_K_M.gguf", path=tmp_path / "q.gguf", size=0.4 * 1024 ** 3, aliases=[])
    sd = media.by_id("sd-turbo")
    home.setattr(cli, "_chat_models", lambda: [f])
    home.setattr(switcher, "media_models", lambda: [sd])
    config.save_state(active={"path": str(f.path)}, mode="chat")
    return f, sd


def test_tlav_use_lists_the_picture_models_too(home, tmp_path, capsys):
    _models(home, tmp_path)
    home.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    cli.cmd_use(SimpleNamespace(name=None))
    out = capsys.readouterr().out
    assert "Qwen3-0.6B" in out and "SD-Turbo (make pictures)" in out
    assert out.index("SD-Turbo") < out.index("Get a new model")


def test_tlav_use_opens_a_picture_model_by_number_or_name(home, tmp_path):
    _, sd = _models(home, tmp_path)
    opened = []
    home.setattr(cli, "_open_studio", lambda m, port=None, hw=None: opened.append(m.id))
    cli.cmd_use(SimpleNamespace(name="2"))
    cli.cmd_use(SimpleNamespace(name="sd turbo"))
    assert opened == ["sd-turbo", "sd-turbo"]
    st = config.load_state()
    assert st["mode"] == "studio" and st["studio"]["id"] == "sd-turbo"
    with pytest.raises(SystemExit, match="No downloaded model matches"):
        cli.cmd_use(SimpleNamespace(name="flux"))


def test_tlav_use_picks_a_picture_model_from_the_list(home, tmp_path):
    _models(home, tmp_path)
    home.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    home.setattr(cli, "_ask_number", lambda n, default: 2)
    opened = []
    home.setattr(cli, "_open_studio", lambda m, port=None, hw=None: opened.append(m.id))
    cli.cmd_use(SimpleNamespace(name=None))
    assert opened == ["sd-turbo"]
