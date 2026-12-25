"""Arno's report from a 2008 laptop: `tlav setup --custom` ran 2 hours without saying how far it was, a
"no" to the faster pick after it looped forever, and the website's install command hid under its Copy
button."""
import argparse
import inspect
import re
from pathlib import Path


from tlav import cli, compress, hardware


def test_a_no_to_the_faster_pick_keeps_the_model_already_built(monkeypatch):
    """After "Pick again using the measured speed?", setup can't ask anything else in that round: a "no"
    to the new pick started setup again, which picked the same model and asked again, forever."""
    def again(args):
        raise AssertionError("setup started again: the loop")
    monkeypatch.setattr(cli, "cmd_setup", again)
    args = argparse.Namespace(_rechecked=True, _asked=True, _first={})
    assert cli._back_to_menu(args) is cli._DECLINED
    # and the speed-test re-pick goes on with the model it had when it hears that "no"
    src = inspect.getsource(cli)
    assert "if cmd_setup(args) is not _DECLINED:" in src and "Keeping {plan.model.name}" in src


def test_a_no_without_the_re_pick_still_goes_back_to_the_question(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "cmd_setup", lambda args: seen.append(args.purpose) or "menu")
    args = argparse.Namespace(_rechecked=False, _asked=True, _first={}, purpose="fast", media=None)
    assert cli._back_to_menu(args) == "menu" and seen == [None]


def test_the_measuring_steps_say_how_long_is_left():
    clock = [100.0]
    step, on_text = compress._chunk_step("Weight importance", "finding the weights that matter most", now=lambda: clock[0])
    notes = []
    step.status = notes.append
    on_text("computing over 4 chunks\n")
    clock[0] += 600
    on_text("[1]12.3,")
    clock[0] += 600
    on_text("[2]11.9,")
    assert notes[0].endswith("part 1 of 4")
    assert notes[-1].endswith("part 3 of 4 · about 20 min left"), notes[-1]


def test_the_steps_of_a_custom_build_are_numbered(capsys):
    assert compress._label("Compressing") == "Compressing"
    with compress.numbered(cli.CUSTOM_STEPS):
        assert compress._label("Weight importance") == "Weight importance (2 of 5)"
        assert compress._label("Same answers?") == "Same answers? (5 of 5)"
    assert compress._label("Weight importance") == "Weight importance"
    assert compress.time_left(30) == "about 30 s" and compress.time_left(1260) == "about 21 min"
    assert compress.time_left(5400) == "about 1 h 30 min"


def test_without_avx2_it_asks_before_building_for_hours(monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(cli.ui, "ask", lambda q, default="y": asked.append(q) or False)
    plan = type("P", (), {"model": type("M", (), {"name": "Qwen3.5 9B", "params_b": 9.0})()})()
    old = hardware.simulated(4, simd="avx")             # a 2008 laptop: SSE/AVX at best
    assert cli._custom_go_ahead(plan, old, yes=False) is False and asked == ["Build it here anyway?"]
    out = capsys.readouterr().out
    assert "Ctrl+C stops it safely" in out and "no AVX2" in out
    asked.clear()
    assert cli._custom_go_ahead(plan, hardware.simulated(16), yes=False) is True and asked == []
    assert cli._custom_go_ahead(plan, old, yes=True) is True and asked == []


def test_the_websites_commands_are_never_cut_off():
    page = (Path(__file__).parent.parent / "site" / "index.html").read_text(encoding="utf-8")
    rule = re.search(r"\n\.cmd code \{([^}]*)\}", page).group(1)
    assert "white-space: normal" in rule and "nowrap" not in rule and "overflow-x" not in rule


def test_small_models_get_no_custom_tip_and_a_question_first(monkeypatch, capsys):
    """A tester's exact-fit Qwen3 0.6B on a 2008 laptop answered worse than the ready-made file: below 2B
    setup doesn't suggest --custom, and asked for anyway, it says why and asks (default no)."""
    from tlav import catalog, planner
    asked = []
    monkeypatch.setattr(cli.ui, "ask", lambda q, default="y": asked.append((q, default)) or False)
    tiny = type("P", (), {"model": type("M", (), {"name": "Qwen3 0.6B", "params_b": 0.6})()})()
    assert cli._custom_go_ahead(tiny, hardware.simulated(16), yes=False) is False
    assert asked == [("Build it here anyway?", "n")] and "as well or better" in capsys.readouterr().out
    assert cli._custom_go_ahead(tiny, hardware.simulated(16), yes=True) is True      # --yes: as asked
    # no tip for a small model
    hw = hardware.simulated(4)
    plan = planner.plan_for_model(catalog.get("qwen3-0.6b"), [planner.Node(hw, 16.0)], "chat", 0.5,
                                  catalog.DEFAULT_MIN_QUANT, "q8_0")
    args = argparse.Namespace(custom=False, min_tps=2.5)
    capsys.readouterr()
    cli._custom_tip(plan, args)
    assert "--custom" not in capsys.readouterr().out


# ---- the same tester's second evening: web chat speed, stopping, pictures, the browser's messages

def test_a_picture_on_a_core_2_duo_isnt_promised_in_a_minute(monkeypatch):
    """SD-Turbo took 13 minutes for one picture on a Core 2 Duo T7300; setup had said 'about a minute'."""
    import dataclasses
    from tlav import media, runtime
    old = dataclasses.replace(hardware.simulated(3, cores=2, simd=""), os_name="Windows")       # no AVX: before 2011
    m = media.by_id("sd-turbo")
    assert media.estimate_seconds(m, old) > 8 * 60                   # with the engine he had, still the one on Windows
    # Tlav's own engine (tlav/oldcpu.py) is three to five times faster there: minutes, still not "a minute"
    monkeypatch.setattr(runtime, "mac_version", lambda: (10, 13))
    for os_name in ("macOS", "Linux"):
        quicker = media.estimate_seconds(m, dataclasses.replace(old, os_name=os_name))
        assert 3 * 60 < quicker < 6 * 60, os_name
    assert media.estimate_seconds(m, hardware.simulated(16)) < 60


def test_a_build_says_honestly_how_long_and_why_it_uses_fewer_cores(monkeypatch):
    from tlav import runtime
    old = hardware.simulated(3, cores=2, simd="")
    monkeypatch.setattr(runtime, "build_jobs", lambda hw: 1)
    note = runtime.build_note(old, "5-20 minutes")
    assert "a couple of hours" in note and "using 1 of 4 cores" in note and "1.5 GB" in note
    monkeypatch.setattr(runtime, "build_jobs", lambda hw: hw.logical_cores)
    assert runtime.build_note(hardware.simulated(16, cores=8), "5-20 minutes") == "one time only (5-20 minutes)"


def test_opening_the_browser_keeps_its_messages_out_of_the_terminal(monkeypatch):
    """Chromium printed 'FATAL ... zygote ... Check failed' into Tlav's terminal when it opened the page."""
    from tlav import server
    calls = []
    monkeypatch.setattr(server.sys, "platform", "linux")
    monkeypatch.setattr(server.shutil, "which", lambda name: "/usr/bin/xdg-open")
    monkeypatch.setattr(server.subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)))
    server.open_browser("http://127.0.0.1:28765")
    (cmd, kw), = calls
    assert cmd == ["xdg-open", "http://127.0.0.1:28765"]
    assert kw["stdout"] is server.subprocess.DEVNULL and kw["stderr"] is server.subprocess.DEVNULL
