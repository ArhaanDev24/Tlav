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
