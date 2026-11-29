"""'What do you want your AI for?' is asked before any model is picked, and changes the pick."""
import argparse

from tlav import catalog, chat, cli, config, hardware, planner


def _plans(hw, gbps, ids):
    nodes = [planner.Node(hw, gbps)]
    out = [planner.plan_for_model(catalog.get(i), nodes, "chat", 0.5, catalog.DEFAULT_MIN_QUANT, "q8_0") for i in ids]
    return [p for p in out if p]


def test_fast_answers_prefer_speed_and_deep_thinking_prefers_models_that_reason():
    hw = hardware.simulated(16)
    ids = ["qwen3.5-9b", "qwen3.5-2b", "qwen2.5-7b"]
    planner.use_purpose("everyday")
    assert planner.rank(_plans(hw, 16.0, ids))[0].model.id == "qwen3.5-9b"
    planner.use_purpose("fast")
    fast = planner.rank(_plans(hw, 16.0, ids))[0]
    assert fast.est_tps >= 6
    planner.use_purpose("thinking")
    deep = planner.rank(_plans(hw, 16.0, ["qwen3.5-9b", "qwen2.5-7b"]))[0]
    assert "reasoning" in deep.model.tags


def test_each_purpose_sets_the_slowest_speed_it_accepts():
    for key, low in (("fast", 6.0), ("everyday", 2.5), ("thinking", 2.0)):
        args = argparse.Namespace(purpose=key, task="chat", min_tps=None)
        cli._apply_purpose(args)
        assert args.min_tps == low
    args = argparse.Namespace(purpose="code", task="chat", min_tps=None)
    cli._apply_purpose(args)
    assert args.task == "code"
    args = argparse.Namespace(purpose="fast", task="chat", min_tps=1.0)     # an explicit --min-tps wins
    cli._apply_purpose(args)
    assert args.min_tps == 1.0


def test_setup_asks_and_remembers(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr("builtins.input", lambda prompt="": "3")
    args = argparse.Namespace(purpose=None, task="chat", min_tps=None)
    assert cli._apply_purpose(args, ask=True).key == "thinking"
    config.save_state(purpose=args.purpose)
    later = argparse.Namespace(purpose=None, task="chat", min_tps=None)          # e.g. `tlav recommend`
    assert cli._apply_purpose(later).key == "thinking"


def test_the_chat_follows_the_choice(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    info = {"reasons": True, "est_tps": 2.0, "params_b": 9}
    assert chat.default_think(info) is False                 # slow PC: Tlav would answer directly...
    config.save_state(purpose="thinking")
    assert chat.default_think(info) is True                  # ...unless deep thinking was asked for
    config.save_state(purpose="fast")
    assert chat.default_think(dict(info, est_tps=30)) is False
    assert chat.default_think({"reasons": False}) is False   # a model that can't reason never does


def test_a_wrong_answer_is_asked_again_not_taken_as_the_default(monkeypatch, capsys):
    from tlav import cli, ui
    answers = iter(["banana", "12", "2"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    assert cli._ask_purpose() == list(cli.planner.PURPOSES)[1]
    assert capsys.readouterr().out.count("Type a number") == 2
    answers = iter(["", ])
    assert cli._ask_purpose("code") == "code"                          # Enter keeps the default
    answers = iter(["maybe", "yse", "n"])
    assert ui.ask("Delete?") is False
    answers = iter(["3", "web"])
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    assert cli._ask_where() == "web"


def test_a_narrow_terminal_gets_short_lines_broken_between_words(monkeypatch, capsys):
    from tlav import cli, hardware, planner
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli.ui, "width", lambda: 40)
    hw = hardware.simulated(16)
    plans = planner.candidates(hw, 20.0)
    cli._print_plans(plans, 3)
    cli._say("why: best quality for its speed on this PC (at least 2.5 tokens/s); Q4_K_M keeps most", "     ")
    out = capsys.readouterr().out.splitlines()
    assert out and all(len(line) <= 40 for line in out)
    assert not any(line.startswith(("ality", "eps")) for line in out)          # no word cut in two


def test_the_top_three_get_clear_tags_and_any_of_them_can_be_chosen(monkeypatch, capsys):
    from tlav import cli
    assert cli._tags([4.0, 6.0, 2.0], True, "fastest") == ["recommended", "fastest", ""]
    assert cli._tags([10, 600, 3000], False, "fastest") == ["recommended", "", ""]
    answers = iter(["7", "two", "2"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    k = cli._pick_one("Which model?", [("A", "1 GB", "recommended"), ("B", "2 GB", "fastest"), ("C", "3 GB", "")])
    assert k == 1 and capsys.readouterr().out.count("Type a number") == 2


def test_no_at_the_install_question_goes_back_to_the_first_question(monkeypatch):
    import argparse
    from tlav import cli
    calls = []
    monkeypatch.setattr(cli, "cmd_setup", lambda a: calls.append((a.purpose, a.media, a._again, a.min_tps, a.task)))
    asked = argparse.Namespace(_asked=True, purpose="code", media=None, min_tps=2.5, task="code",
                               _first={"min_tps": None, "task": "chat"})
    cli._back_to_menu(asked)
    assert calls == [(None, None, True, None, "chat")]                  # asked again, as if fresh
    chosen = argparse.Namespace(_asked=False)
    assert cli._back_to_menu(chosen) is None and len(calls) == 1      # --model / --for: just stops
