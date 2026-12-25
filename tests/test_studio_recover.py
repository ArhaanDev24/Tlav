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


def test_tight_graphics_memory_keeps_the_second_part_in_ram(tmp_path, monkeypatch):
    m = _music(tmp_path, monkeypatch)
    small = SimpleNamespace(uses_gpu=True, gpu="vulkan", physical_cores=4, gpu_vram_gb=6)
    big = SimpleNamespace(uses_gpu=True, gpu="cuda", physical_cores=4, gpu_vram_gb=24)
    assert "--no-mmproj-offload" in media.engine_args(m, small, tmp_path, "127.0.0.1", 8080)
    assert "--no-mmproj-offload" not in media.engine_args(m, big, tmp_path, "127.0.0.1", 8080)


def test_damaged_chat_file_is_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    from tlav import catalog
    model = catalog.load()[0]
    path = config.models_dir() / "x-Q4_K_M.gguf"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + b"\0" * (2 << 20))
    config.save_state(active={"path": str(path), "plan": {"model": model.id}})
    monkeypatch.setattr(hub, "file_size", lambda repo, name: path.stat().st_size)
    assert not cli._refetch_damaged(path)             # whole: nothing to do
    monkeypatch.setattr(hub, "file_size", lambda repo, name: 5 << 20)
    got = []
    monkeypatch.setattr(hub, "download", lambda repo, name, dest_dir=None: got.append((repo, name, path.exists())))
    assert cli._refetch_damaged(path)
    assert got == [(model.repo, "x-Q4_K_M.gguf", False)]
    outside = tmp_path.parent / "mine.gguf"
    assert not cli._refetch_damaged(outside)         # a file the person brought: never deleted


def test_a_better_chat_model_is_mentioned_a_few_times(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    from tlav import benchmark, discover, planner
    monkeypatch.setattr(discover, "refresh_if_stale", lambda progress=None: None)
    monkeypatch.setattr(benchmark, "cached_or_run", lambda: {"effective_gbps": 20.0})
    hw = __import__("tlav.hardware", fromlist=["x"]).simulated(16, cores=8, simd="avx2", gpu=None, vram_gb=0)
    monkeypatch.setattr(cli, "_local_hw", lambda: hw)
    best = planner.candidates(hw, 20.0)[0]
    config.save_state(active={"path": "x", "plan": {"model": "some-old-model", "quality": best.quality - 10}})
    cli._better_chat_model().join(10)
    assert config.load_state()["better_offer"] is None    # first look: today's best is what was on offer
    config.save_state(setup_best="some-old-model", better_checked_at=0)    # ...but setup offered an older one
    cli._better_chat_model().join(10)
    assert config.load_state()["better_offer"]["id"] == best.model.id
    for _ in range(4):
        cli._tell_better_chat()
    assert capsys.readouterr().out.count(best.model.name) == 3
    assert cli._better_chat_model() is None          # checked this week already
    config.save_state(active={"path": "x", "plan": {"model": best.model.id, "quality": best.quality}},
                      better_checked_at=0)
    cli._better_chat_model().join(10)
    assert config.load_state()["better_offer"] is None   # already the best: nothing to say


def test_a_better_media_model_is_offered(monkeypatch):
    hw = SimpleNamespace(arch="x86_64", os_name="Windows", uses_gpu=True, gpu="cuda", physical_cores=8, gpu_vram_gb=12, simd="avx2")
    small = media.by_id("wan21-1.3b")
    best = media.better_than(small, hw, 30)
    assert best and best.kind == "video" and best.quality > small.quality
    assert media.better_than(best, hw, 30) is None
