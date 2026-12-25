"""What setup promises is what gets downloaded: real files, real sizes, and the best model that truly fits."""
import dataclasses
import json
from types import SimpleNamespace

import pytest

from tlav import apps, catalog, cli, discover, finder, hardware, planner, tuner

Q = catalog.QUANT_BY_NAME
KNOWN = json.loads(catalog.FILE_SIZES.read_text(encoding="utf-8"))
GEMMA = "gemma-4-26b-a4b"


def _pc(ram, vram=0.0):
    hw = dataclasses.replace(hardware.simulated(ram, os_name="Windows"), disk_free_gb=500.0)
    return dataclasses.replace(hw, gpu="vulkan", gpu_name="GeForce RTX 3050", gpu_vram_gb=vram, gpu_kind="discrete", gpu_offload=True) if vram else hw


def test_every_scored_model_has_its_real_files():
    for m in catalog.load(include_discovered=False):
        assert m.sizes and m.ready_made("Q4_K_M"), m.name
        for q in m.ready_made("Q4_K_M"):
            assert m.weights_gb(q) == pytest.approx(KNOWN[m.repo][q.name] / 1024 ** 3, rel=0.01), (m.name, q.name)


def test_the_size_shown_is_the_files_size():
    m = catalog.get(GEMMA)
    assert m.weights_gb(Q["Q4_K_M"]) > 15.5                                   # the usual bits per weight say 14.2
    assert dataclasses.replace(m, sizes={}).weights_gb(Q["Q4_K_M"]) < 14.5


def test_only_files_that_exist_are_offered():
    own = {"Q8_0": 25.0, "Q4_K_XL": 13.9, "Q2_K_XL": 8.0, "BF16": 47.0}
    m = dataclasses.replace(catalog.get(GEMMA), sizes=own)
    assert [q.name for q in m.ready_made("Q4_K_M")] == ["Q8_0", "Q4_K_XL"]
    p = planner.plan_for_model(m, [planner.Node(_pc(23.7), 40)])
    assert p.quant.name == "Q4_K_XL" and p.model.weights_gb(p.quant) == 13.9


def test_a_slightly_smaller_file_before_a_weaker_model():
    m = catalog.get(GEMMA)
    p = planner.plan_for_model(m, [planner.Node(_pc(15.7, 4), 24)], min_tps=2.0)
    assert p.quant.name in ("Q4_K_S", "IQ4_XS") and p.memory_gb - p.gpu_gb <= planner.system_ram_budget_gb(_pc(15.7, 4)) + .3
    assert planner.plan_for_model(m, [planner.Node(_pc(63.7), 24)]).quant.name not in ("Q4_K_S", "IQ4_XS")
    # smaller, but no quicker: the promised speed is the ordinary file's
    assert m.active_gb(m.level("IQ4_XS")) == m.active_gb(Q["Q4_K_M"])


def test_a_busy_moment_at_hugging_face_never_costs_the_best_model(monkeypatch, capsys):
    monkeypatch.setattr(discover, "refresh_if_stale", lambda *a, **k: None)
    nodes = [planner.Node(_pc(31.7), 30)]
    best = planner.candidates(nodes[0].hw, 30, min_tps=2.5)[0]

    def busy(repo):
        if repo == best.model.repo:
            raise OSError("HTTP Error 429: Too Many Requests")
        return {q: (f"x-{q}.gguf", b) for q, b in KNOWN[repo].items()}
    monkeypatch.setattr(finder, "repo_files", busy)
    args = SimpleNamespace(offline=False, task="chat", min_tps=2.5, kv="q8_0", aggressive=False, min_quant=None)
    got = cli._choose(args, nodes)
    assert got[0].model.id == best.model.id and "429" not in capsys.readouterr().out
    assert len({p.model.id for p in got}) == len(got)


def test_everyone_agrees_how_much_ram_a_file_with_a_table_needs(monkeypatch, tmp_path):
    from tlav import gguf
    f = tmp_path / "m.gguf"
    f.write_bytes(b"GGUF" + b"\0" * (4 << 20))
    model = catalog.Model("t", "T", "x/y", 10.0, 30, 4, 128, 8192, stream_params_b=6.0)
    monkeypatch.setattr(gguf, "read", lambda p: SimpleNamespace(to_model=lambda i: model, kv_groups=None, layers=30, kv_heads=4, head_dim=128))
    size = f.stat().st_size / 1024 ** 3
    assert planner.file_ram_gb(f) == pytest.approx(size * (1 - 3.4 / 10))
    monkeypatch.setattr(hardware, "detect", lambda: _pc(16))
    assert apps.preflight(f, need_gb=None)["need_gb"] <= round(planner.file_ram_gb(f) + apps.kv_gb(f, 4096) + 0.4, 2) + .01


def test_the_table_stays_in_the_file_with_a_graphics_card_too():
    s = {"ctx": 4096, "threads": 4, "threads_batch": 4, "batch": 512, "ubatch": 256, "mmap": False}
    h = "--load-mode MODE --lazy-mode MODE"
    assert "--lazy-mode on" in " ".join(tuner.server_args("m.gguf", s, help_text=h))
    assert "--lazy-mode" not in " ".join(tuner.server_args("m.gguf", dict(s, mmap=True), help_text=h))
    assert "--lazy-mode" not in " ".join(tuner.server_args("m.gguf", s, help_text="--load-mode MODE"))


def test_a_model_is_locked_in_ram_only_when_it_fits_twice(monkeypatch, tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x" * (1 << 20))
    s = {"ctx": 4096, "threads": 4, "threads_batch": 4, "batch": 512, "ubatch": 256, "mlock": True}
    for ram, gb, locked in ((32.0, 20, False), (32.0, 5, True), (8.0, 2.8, False)):
        monkeypatch.setattr(hardware, "_ram", lambda ram=ram: (ram, ram))
        monkeypatch.setattr(tuner.os.path, "getsize", lambda p, gb=gb: gb * 1024 ** 3)
        assert ("mlock" in " ".join(tuner.server_args(str(f), s, help_text="--load-mode MODE"))) is locked, (ram, gb)


def test_a_missing_model_file_is_said_in_plain_words(tmp_path):
    with pytest.raises(RuntimeError, match="isn't there any more: gone.gguf"):
        cli._launch(tmp_path / "gone.gguf", {}, "127.0.0.1", 1, False)


def test_a_helper_known_by_its_address_keeps_it():
    def n(name):
        return SimpleNamespace(name=name, endpoint=f"{name}:50052")
    two = [n("192.168.1.20"), n("192.168.1.21"), n("arno-pc.fritz.box")]
    assert [cli._node_label(x, two) for x in two] == ["192.168.1.20", "192.168.1.21", "arno-pc"]


def test_an_odd_address_is_said_before_asking_to_go_online(monkeypatch, capsys):
    from tlav import chat, online, ui
    monkeypatch.setattr(online, "allowed", lambda: None)
    monkeypatch.setattr(ui, "ask", lambda *a, **k: pytest.fail("asked first"))
    assert chat.Chat.online(chat.Chat.__new__(chat.Chat), "read", "http://") is False and "!" in capsys.readouterr().out


def test_no_model_with_a_memory_too_short_to_chat():
    for ram, card in ((23.7, 0), (5.7, 2), (7.7, 0)):
        plans = planner.candidates(_pc(ram, card), 20, min_tps=2.0)
        assert len(plans) > 5 and all(p.ctx >= 2048 for p in plans)
