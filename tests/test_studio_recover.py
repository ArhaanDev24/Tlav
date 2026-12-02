"""A Create model that stops while starting (the YuE2 music model on a Windows laptop): a damaged
file is downloaded again, and a model the graphics card can't run moves to the processor."""
from types import SimpleNamespace

import pytest

from tlav import cli, config, hub, media, server


def _music(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    m = media.by_id("yue2-3b")
    m.folder().mkdir(parents=True)
    for f in m.files:
        m.local(f).write_bytes(b"GGUF" + b"\0" * (2 << 20))
    return m


def _hw(gpu=True):
    return SimpleNamespace(uses_gpu=gpu, gpu="vulkan" if gpu else None, physical_cores=4, gpu_vram_gb=8)


def test_graphics_card_failure_moves_to_processor(tmp_path, monkeypatch):
    m = _music(tmp_path, monkeypatch)
    monkeypatch.setattr(hub, "file_size", lambda repo, path: (2 << 20) + 4)     # files are whole
    tries = []

    def start(args, **kw):
        tries.append(args)
        if "--device" not in args:
            raise server.EngineStopped("The model couldn't start: the engine said: vk error")
        config.save_state(server_url="http://127.0.0.1:8080")
    monkeypatch.setattr(server, "start", start)
    said = []
    page = tmp_path / "studio" / "index.html"
    args = cli._studio_second_try(m, _hw(), page, "127.0.0.1", 8080, "llama-server",
                                  server.EngineStopped("x"), said.append)
    assert args[args.index("--device") + 1] == "none"
    assert any("processor" in s for s in said)
    # kept: the next start goes straight to the processor
    assert "--device" in media.engine_args(m, _hw(), page, "127.0.0.1", 8080)


def test_damaged_file_is_downloaded_again(tmp_path, monkeypatch):
    m = _music(tmp_path, monkeypatch)
    model = m.local(m.files[0])
    monkeypatch.setattr(hub, "file_size", lambda repo, path: (2 << 20) + 4 if "mmproj" in path else 9 << 20)
    assert media.damaged(m) == [m.files[0]]
    fetched = []
    monkeypatch.setattr(media, "download", lambda mm, progress=None: fetched.append(model.exists()))
    monkeypatch.setattr(server, "start", lambda args, **kw: None)
    cli._studio_second_try(m, _hw(), tmp_path / "p.html", "127.0.0.1", 8080, "x", server.EngineStopped("x"), None)
    assert fetched == [False]           # the damaged one was removed first, then fetched again


def test_nothing_left_to_try_says_how_to_choose_another(tmp_path, monkeypatch):
    m = _music(tmp_path, monkeypatch)
    monkeypatch.setattr(hub, "file_size", lambda repo, path: None)             # offline: can't tell
    first = server.EngineStopped("The model couldn't start: no luck")
    with pytest.raises(server.EngineStopped) as e:
        cli._studio_second_try(m, _hw(gpu=False), tmp_path / "p.html", "127.0.0.1", 8080, "x", first, None)
    assert e.value is first
    monkeypatch.setattr(server, "start", lambda a, **k: (_ for _ in ()).throw(server.EngineStopped("still no")))
    with pytest.raises(server.EngineStopped, match="tlav setup"):
        cli._studio_second_try(m, _hw(), tmp_path / "p.html", "127.0.0.1", 8080, "x", first, None)
    assert m.id not in (config.load_state().get("studio_processor") or [])     # not kept: it didn't help
