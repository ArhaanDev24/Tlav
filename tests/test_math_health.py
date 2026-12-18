"""Maths and health questions: two more things the AI can be for, with models made for them."""
import argparse
import json

from tlav import catalog, chat, cli, config, hardware, hub, planner, web


def _top(ram, key, ids=None):
    planner.use_purpose(key)
    try:
        hw = hardware.simulated(ram)
        u = planner.purpose()
        models = [catalog.get(i) for i in ids] if ids else catalog.load(include_discovered=False)
        return planner.candidates(hw, 16.0, task=u.task, min_tps=u.min_tps, models=models)
    finally:
        planner.use_purpose("everyday")


def test_maths_picks_a_model_that_reasons_or_was_trained_on_maths():
    plans = _top(8, "math")
    assert plans and all({"math", "reasoning"} & set(p.model.tags) for p in plans)
    assert plans[0].model.id == "deepseek-r1-distill-qwen-7b"
    assert _top(4, "math")[0].model.id == "deepseek-r1-distill-qwen-1.5b"


def test_health_questions_prefer_medgemma_where_it_fits():
    assert _top(8, "health")[0].model.id == "medgemma-4b"
    assert _top(16, "health")[0].model.id == "medgemma-4b"


def test_maths_models_are_not_picked_for_everyday_chat():
    ids = [p.model.id for p in _top(8, "everyday")[:5]]
    assert not any(i.startswith(("deepseek-r1-distill", "qwen2.5-math")) for i in ids)


def test_new_scores_come_with_their_sources_noted():
    note = json.loads(catalog._catalog_path().read_text(encoding="utf-8"))["_note"]
    assert "MedQA" in note and "MATH" in note
    for m in catalog.load(include_discovered=False):
        assert all(0 < v <= 92 for v in m.quality.values()), m.id
        if "health" in m.quality:
            assert "health" in m.tags


def test_the_purposes_can_be_chosen_by_flag_and_by_word(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    for key in ("math", "health"):
        args = argparse.Namespace(purpose=key, task="chat", min_tps=None)
        assert cli._apply_purpose(args).task == key
    monkeypatch.setattr("builtins.input", lambda prompt="": "maths")
    assert cli._ask_purpose() == "math"
    monkeypatch.setattr("builtins.input", lambda prompt="": "health")
    assert cli._ask_purpose() == "health"


def test_health_models_carry_the_not_a_doctor_note(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    active = {"path": str(tmp_path / "google_medgemma-4b-it-Q4_K_M.gguf"), "plan": {"model": "medgemma-4b"}}
    assert chat.model_info(active)["health"] is True
    assert chat.model_info({"path": "x.gguf", "plan": {"model": "qwen3.5-4b"}})["health"] is False
    assert chat.file_info(str(tmp_path / "medgemma-27b-text-it-Q4_K_M.gguf"))["health"] is True
    out = web.prepare({"model": "MedGemma 4B", "health": True})
    data = json.loads((out / "tlav.json").read_text(encoding="utf-8"))
    assert data["health"] and "doctor" in data["health_note"]
    assert 'id="healthNote"' in (out / "index.html").read_text(encoding="utf-8")
    # set up for health questions: the note shows whatever model was picked
    config.save_state(purpose="health")
    p = tmp_path / "Qwen3.5-4B-Q4_K_M.gguf"
    info = chat.running_info({"model_path": str(p), "active": {"path": str(p), "plan": {"model": "qwen3.5-4b"}}})
    assert info["health"] is True


def test_picture_parts_named_only_by_precision_get_the_models_name():
    # two repos that both call it mmproj-F16.gguf must not share one file
    assert hub.mmproj_local_name("unsloth/medgemma-4b-it-GGUF", "mmproj-F16.gguf") == "mmproj-medgemma-4b-it-F16.gguf"
    assert hub.mmproj_local_name("unsloth/gemma-3-4b-it-GGUF", "mmproj-BF16.gguf") == "mmproj-gemma-3-4b-it-BF16.gguf"
    assert hub.mmproj_local_name("unsloth/x-GGUF", "mmproj.gguf") == "mmproj-x-f16.gguf"
    named = "mmproj-google_medgemma-4b-it-f16.gguf"
    assert hub.mmproj_local_name("bartowski/google_medgemma-4b-it-GGUF", named) == named


def test_everyday_words_for_a_purpose_work_too():
    for word, key in (("maths", "math"), ("Medical", "health"), ("coding", "code"), ("images", "pictures")):
        assert cli._purpose_word(word) == key
    assert cli._purpose_word("thinking") == "thinking"


def test_the_terminal_points_graphs_to_the_web_chat():
    assert chat.PLOT_FENCE.search("Here it is:\n```plot\ny = x^2\n```")
    assert chat.PLOT_FENCE.search("~~~graph\ny = 2x\n~~~")
    assert not chat.PLOT_FENCE.search("```python\nplot(x)\n```")
    assert chat.PLOT_FENCE.search("```chart\ntype: pie\nA: 1\nB: 2\n```")


def test_an_answer_may_use_all_the_memory_the_question_leaves():
    c = chat.Chat.__new__(chat.Chat)
    c.ctx = 8192
    prompt = [{"role": "user", "content": "Explain how insulin works, step by step."}]
    room = c._answer_room(prompt, 2048)
    assert room > 7000                          # not cut at 2048 tokens
    big = [{"role": "user", "content": "word " * 30000}]
    assert c._answer_room(big, 2048) == 2048    # never less than what was set aside
