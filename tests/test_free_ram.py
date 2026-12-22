"""Setup's speed when other programs hold the RAM: a 24B model was promised 2.5 tokens/s and ran at 0.5 (0.19.4)."""
import dataclasses

import pytest

from tlav import catalog, cli, config, hardware, planner

M24 = catalog.Model("m24", "Model 24B", "x/m24", 23.57, 40, 8, 128, 32768, {"chat": 80}, ["chat"], stream_params_b=22.9)
Q4 = catalog.QUANT_BY_NAME["Q4_K_M"]


def _pc(free, ram=32.0, **kw):
    return dataclasses.replace(hardware.simulated(ram, os_name="Windows"), ram_available_gb=free, **kw)


def test_a_model_the_free_ram_cant_hold_gets_its_real_slow_speed():
    ok, short = (planner.evaluate(M24, Q4, _pc(f), 37.0) for f in (22.0, 6.0))
    assert ok.est_tps > 2 and ok.short_gb == 0
    assert short.est_tps < 0.2 and 4 < short.short_gb < 6            # 14.4 GB needed, 6 free, 3 more from idle programs
    assert planner.plan_for_model(M24, [planner.Node(_pc(6.0), 37.0)], min_tps=2.0) is None      # so it isn't offered
    assert planner.plan_for_model(M24, [planner.Node(_pc(22.0), 37.0)], min_tps=2.0) is not None


def test_a_card_that_holds_the_model_needs_no_free_ram():
    card = dict(gpu="vulkan", gpu_name="GeForce RTX 3090", gpu_vram_gb=24.0, gpu_kind="discrete", gpu_offload=True)
    assert planner.evaluate(M24, Q4, _pc(4.0, **card), 37.0).short_gb == 0


def test_free_ram_that_isnt_known_changes_nothing():
    assert planner.evaluate(M24, Q4, _pc(0.0), 37.0).est_tps == planner.evaluate(M24, Q4, _pc(25.0), 37.0).est_tps


@pytest.mark.parametrize("ram", [2, 4, 8, 16, 32, 64])
def test_an_ordinary_computer_gets_the_same_picks_as_before(ram):
    hw = hardware.simulated(ram, os_name="Linux")
    picks = [planner.best(h, 16.0) for h in (hw, dataclasses.replace(hw, ram_available_gb=0.0))]
    assert picks[0].model.id == picks[1].model.id and picks[0].ctx == picks[1].ctx


def test_a_speed_learned_from_a_small_model_isnt_promised_to_a_big_one():
    small = catalog.get("qwen2.5-1.5b")
    hw = _pc(25.0)
    per_gb = [planner.estimate_tps(m, Q4, 20.0, hw) * m.active_gb(Q4) for m in (small, M24)]
    assert 0.84 < per_gb[1] / per_gb[0] < 0.9


def test_a_containers_file_cache_is_free_ram():
    v2 = "anon 100\nfile 900\ninactive_file 300\nactive_file 500\n"
    assert hardware._without_cache("1000", v2) == "200"
    v1 = "inactive_file 1\nactive_file 1\ntotal_inactive_file 300\ntotal_active_file 600\n"
    assert hardware._without_cache("1000", v1) == "100" and hardware._without_cache("", v1) == ""


def test_the_model_running_now_counts_as_free(monkeypatch, tmp_path):
    from tlav import server
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    assert hardware._own_model_gb() == 0
    config.save_state(server_pid=4242)
    monkeypatch.setattr(server, "pid_alive", lambda pid: True)
    monkeypatch.setattr(server, "is_engine", lambda pid: True)
    monkeypatch.setattr(server, "memory_gb", lambda pid: {"used": 3.0, "cache": 9.0})
    assert hardware._own_model_gb() == 3.0                             # its mapped file already counts as free...
    config.save_state(active={"path": "m", "settings": {"mlock": True}})
    assert hardware._own_model_gb() == 12.0                            # ...unless it was locked in RAM


def _args(**kw):
    return cli.build_parser().parse_args(["setup"] + [x for k, v in kw.items() for x in ("--" + k, v)])


def test_setup_says_what_closing_programs_would_give(monkeypatch, capsys):
    args = _args()
    args.min_tps, args.task = 2.5, "chat"
    small = catalog.get("qwen2.5-1.5b")
    big = dataclasses.replace(M24, quality={"chat": 95})
    monkeypatch.setattr(planner.catalog, "load", lambda *a, **k: [small, big])
    nodes = [planner.Node(_pc(6.0), 60.0)]
    ranked = planner.candidates(nodes[0].hw, 60.0)
    assert [p.model.id for p in ranked] == [small.id]
    cli._say_ram(ranked[0], nodes, args, ranked)
    out = " ".join(capsys.readouterr().out.split())
    assert "6.0 GB of RAM is free now" in out and "Model 24B would run too" in out
    nodes = [planner.Node(_pc(24.0), 60.0)]
    cli._say_ram(ranked[0], nodes, args, planner.candidates(nodes[0].hw, 60.0))
    assert capsys.readouterr().out == ""


def test_a_model_asked_for_by_name_is_set_up_with_a_warning(capsys):
    args = _args(model="qwen3-14b")
    args.min_tps, args.task = 2.5, "chat"
    nodes = [planner.Node(_pc(3.0), 37.0)]
    plan, _ = cli._resolve_plan(args, nodes)
    cli._say_ram(plan, nodes, args, [])
    out = " ".join(capsys.readouterr().out.split())
    assert plan.model.id == "qwen3-14b" and "close other programs" in out and "tokens/s instead of" in out


def test_a_start_with_too_little_free_ram_says_so(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    f = tmp_path / "m.gguf"
    with open(f, "wb") as fh:
        fh.truncate(600 * 1024 ** 2)
    config.save_state(hardware=_pc(1.5, ram=2.0).to_dict())
    monkeypatch.setattr(hardware, "_ram", lambda: (2.0, 0.1))
    cli._warn_low_ram(f, {})
    assert "Only 0.1 GB of RAM is free" in capsys.readouterr().out
    monkeypatch.setattr(hardware, "_ram", lambda: (2.0, 1.5))
    cli._warn_low_ram(f, {})
    assert capsys.readouterr().out == ""
