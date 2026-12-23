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
