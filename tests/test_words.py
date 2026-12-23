"""Finding the right part of a long file, in every kind of writing (0.21.1).
tests/words.json is shared with tests/web_check.js: the terminal and the web chat follow the same rules."""
import json
import os

import pytest

from tlav import chat

with open(os.path.join(os.path.dirname(__file__), "words.json"), encoding="utf-8") as f:
    SHARED = json.load(f)


@pytest.mark.parametrize("case", SHARED["words"], ids=range(len(SHARED["words"])))
def test_words(case):
    assert chat._terms(case["text"]) == case["words"]


def _file(c):
    parts = [f"{i}. " + c["filler"] * 6 for i in range(100, 340)]
    parts[160] += c["fact"]
    return "\n\n".join(parts)


@pytest.mark.parametrize("case", SHARED["files"], ids=[c["name"] for c in SHARED["files"]])
def test_the_part_with_the_answer_is_kept(case):
    doc = _file(case)
    assert case["fact"] in chat.squeeze(doc, case["question"], len(doc) // 8)[0]


@pytest.mark.parametrize("case", SHARED["files"], ids=[c["name"] for c in SHARED["files"]])
def test_a_summary_is_spread_over_the_whole_file(case):
    doc = _file(case)
    out = chat.squeeze(doc, case["summary"], len(doc) // 4)[0]
    seen = [i for i in range(100, 340) if f"{i}. " in out]
    assert seen[0] == 100 and seen[-1] == 339 and any(200 <= i <= 240 for i in seen)


def test_a_question_with_no_word_in_the_file_is_spread_too():
    doc = _file(SHARED["files"][1])
    out = chat.squeeze(doc, "completely unrelated words", len(doc) // 4)[0]
    assert "100. " in out and "339. " in out


def test_long_paragraphs_split_at_the_sentence_end():
    for c in SHARED["files"][:2]:
        parts = chat._chunks((c["filler"] * 60).strip())
        assert len(parts) > 1 and all(p.rstrip()[-1] in "\u3002\u0964" for p in parts)


def test_curly_quotes_take_the_quick_way_with_the_same_words():
    text = "The tenant\u2019s deposit \u2014 750 \u20ac \u2014 is in caf\u00e9 No\u00ebl, ref TXN-001"
    assert not any(chat._special(c) for c in set(text))
    quick = chat._terms(text)
    assert quick == chat._terms(text + " \u0928\u0926\u0940")[:-1] and "tenant" in quick and "txn-001" in quick


def test_a_search_that_finds_nothing_says_so(monkeypatch, capsys):
    from types import SimpleNamespace
    from tlav import cli, finder
    monkeypatch.setattr(cli, "_nodes", lambda a: [None])
    monkeypatch.setattr(cli, "_apply_purpose", lambda a: None)
    monkeypatch.setattr(cli, "_min_quant", lambda a: None)
    monkeypatch.setattr(finder, "search", lambda *a, **k: [])
    cli.cmd_search(SimpleNamespace(query="zzzz", top=5, task="chat", min_tps=0))
    out = capsys.readouterr().out
    assert "Nothing on Hugging Face matches" in out and "Repository" not in out


def test_a_narrow_window_keeps_the_models_name():
    from tlav import screen, ui
    item = screen.Item("Qwen3 0.6B", "", "~48.5 tokens/s \u00b7 0.7 GB", "In use \u00b7 Downloaded")
    for chosen in (True, False):
        line = ui.re.sub(r"\x1b\[[0-9;]*m", "", item.lines(chosen, 57, False, False, True)[0])
        assert "Qwen3 0.6B" in line and "In use" in line and len(line) <= 58
