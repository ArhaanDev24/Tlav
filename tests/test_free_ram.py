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
    busy, free = (planner.plan_for_model(M24, [planner.Node(_pc(f), 37.0)], min_tps=2.0) for f in (6.0, 22.0))
    assert busy.short_gb > 4 and free.short_gb == 0 and busy.quant == free.quant and busy.est_tps == free.est_tps
    assert planner.plan_for_model(M24, [planner.Node(_pc(6.0), 37.0)], min_tps=2.0, now=True) is None    # nor said to run now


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
    import os
    import sys
    if os.name == "nt" or sys.platform == "darwin":                    # there a mapped file in use isn't counted as free
        assert hardware._own_model_gb() == 12.0
    else:
        assert hardware._own_model_gb() == 3.0                         # Linux: it already is...
    monkeypatch.setattr(hardware.sys, "platform", "darwin")            # (the Mac's rule, checked everywhere)
    assert hardware._own_model_gb() == 12.0
    monkeypatch.undo()
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(server, "pid_alive", lambda pid: True)
    monkeypatch.setattr(server, "is_engine", lambda pid: True)
    monkeypatch.setattr(server, "memory_gb", lambda pid: {"used": 3.0, "cache": 9.0})
    config.save_state(active={"path": "m", "settings": {"mlock": True}})
    assert hardware._own_model_gb() == 12.0                            # ...unless it was locked in RAM


def _args(**kw):
    return cli.build_parser().parse_args(["setup"] + [x for k, v in kw.items() for x in ("--" + k, v)])


@pytest.mark.parametrize("ram,gbps,card", [(8, 20, 0), (16, 35, 0), (24, 45, 0), (32, 25, 0), (32, 68, 0), (64, 60, 0), (16, 35, 8), (32, 45, 8), (32, 45, 12)])
def test_what_is_open_never_changes_what_is_recommended(ram, gbps, card):
    """A 32 GB PC that ran a 35B model was offered a 9B, because a browser was open (0.19.4 to 0.20.0)."""
    extra = dict(gpu="vulkan", gpu_name="GeForce RTX 3060", gpu_vram_gb=float(card), gpu_kind="discrete", gpu_offload=True) if card else {}
    want = None
    for free in (0.9, 0.6, 0.3, 0.1):
        hw = _pc(ram * free, float(ram), **extra, **({"gpu_vram_free_gb": card * free} if card else {}))
        got = [(p.model.id, p.quant.name, p.ctx, round(p.est_tps, 2)) for p in planner.candidates(hw, gbps)]
        want = want or got
        assert got == want, free
    assert planner.candidates(hw, gbps)[0].short_gb > 0                                   # but it is said


def test_the_photo_of_the_small_models():
    """32 GB, fast memory, 8 GB free: it showed Qwen3.5 9B, Gemma 4 12B and Qwen3 14B."""
    best = planner.candidates(_pc(8.0), 68.0)[0]
    assert best.model.id == "qwen3.6-35b-a3b" and best.est_tps > 25 and best.short_gb > 5


def test_setup_keeps_the_model_in_use_and_one_that_fits_right_now(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    args = _args()
    args.min_tps, args.task = 2.5, "chat"
    nodes = [planner.Node(_pc(8.0), 68.0)]
    ranked = planner.candidates(nodes[0].hw, 68.0)
    old = ranked[9]
    config.save_state(active={"path": "m.gguf", "plan": {"model": old.model.id}, "settings": {}})
    choices, extra = cli._with_todays_choices(args, nodes, ranked, ranked[:3])
    assert choices[0] is ranked[0] and choices[-1] is old is extra["mine"] and len(choices) == 4
    assert not extra["now"].short_gb and extra["now"] in choices
    assert "Close other programs first" in cli._model_card(ranked[0], "x", "").about
    nodes = [planner.Node(_pc(28.0), 68.0)]
    ranked = planner.candidates(nodes[0].hw, 68.0)
    choices, extra = cli._with_todays_choices(args, nodes, ranked, ranked[:3])
    assert "now" not in extra and choices[:3] == ranked[:3]                               # nothing to say with room to spare


def test_a_speed_test_in_a_crowded_memory_isnt_learned(monkeypatch, tmp_path, capsys):
    from tlav import benchmark, runtime
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(benchmark, "real_benchmark", lambda *a, **k: {"gen_tps": 0.4})
    monkeypatch.setattr(benchmark, "fastest_threads", lambda *a, **k: None)
    monkeypatch.setattr(runtime, "require", lambda t: t)
    hw = _pc(6.0)
    for free, learned in ((6.0, False), (28.0, True)):
        plan = planner.plan_for_model(M24, [planner.Node(hw, 37.0)], min_tps=2.0)
        monkeypatch.setattr(hardware, "_ram", lambda: (32.0, free))
        assert cli._speed_check(plan, "m.gguf", hw, []) == 0.4
        assert (config.load_state().get("calibration", 1.0) < 0.9) is learned


# What Tlav recommended on these computers, and how good it is (score after compression). An update may find something
# better; it must never quietly go down. Lower a number here only on purpose, and say so in the release notes.
# (Lowered by 1.3 in 0.22.4: files are now counted at their real size, up to 30% more than was assumed, so some models
# come as Q4_K_M where Q5_K_M never really fitted. The models are the same.)
FLOOR = {(4, 12, 0): 65.3, (8, 20, 0): 77.6, (16, 35, 0): 79.2, (24, 45, 0): 80.9, (32, 25, 0): 82.9, (32, 68, 0): 82.9, (64, 60, 0): 84.9,
         (8, 20, 4): 78.0, (16, 35, 8): 79.9, (32, 45, 12): 84.2, (32, 45, 24): 85.7}


@pytest.mark.parametrize("pc", FLOOR)
def test_an_update_never_recommends_a_worse_model(pc, monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))                                         # the built-in list only
    ram, gbps, card = pc
    extra = dict(gpu="vulkan", gpu_name="GeForce RTX 3060", gpu_vram_gb=float(card), gpu_kind="discrete", gpu_offload=True) if card else {}
    best = planner.candidates(_pc(ram * 0.3, float(ram), **extra), gbps)[0]
    assert best.quality >= FLOOR[pc] - 0.5, best.label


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
