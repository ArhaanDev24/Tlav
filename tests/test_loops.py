"""A model stuck repeating itself is noticed, taken back and carried on (0.21.0)."""
import http.server
import json
import threading
from pathlib import Path

import pytest

from tlav import chat, loops

CASES = json.loads((Path(__file__).parent / "loops.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("c", CASES["loops"], ids=lambda c: c["name"])
def test_a_loop_is_cut_after_its_first_time_round(c):
    assert c["text"][:loops.find(c["text"])] == c["kept"]


@pytest.mark.parametrize("c", CASES["fine"], ids=lambda c: c["name"])
def test_ordinary_repeating_text_is_left_alone(c):
    text = c["text"]
    assert [i for i in range(100, len(text) + 1, 7) if loops.find(text[:i]) is not None] == []      # at no moment while it is written


def test_tlavs_own_code_and_notes_are_no_loops():
    root = Path(__file__).parent.parent
    for f in list((root / "tlav").glob("*.py"))[:25] + [root / "README.md", root / "docs" / "GUIDE.md"]:
        s = f.read_text(encoding="utf-8")
        assert [i for i in range(2000, len(s), 2500) if loops.find(s[max(0, i - 5000):i]) is not None] == [], f.name


def test_a_look_is_quick():
    import time
    text = "".join(f"{i} words that differ a little each time, {i * 7919 % 1000}. " for i in range(400))
    t = time.perf_counter()
    for _ in range(20):
        loops.find(text)
    assert (time.perf_counter() - t) / 20 < 0.1


ANIMALS = "Animals:\n1. Lion\n2. Whale\n3. Zebra\n"
LOOP = ANIMALS + "".join(f"{i}. Zebu\n" for i in range(4, 60))
KEPT = ANIMALS + "4. Zebu\n"


@pytest.fixture
def engine():
    """A stand-in engine: gives the answers in `says`, one per request, a few letters at a time."""
    box = {"says": [], "asked": []}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            box["asked"].append(body)
            say = box["says"].pop(0)
            if isinstance(say, int):
                self.send_response(say)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            field = "content"
            if isinstance(say, tuple):
                field, say = say
            try:
                for n, i in enumerate(range(0, len(say), 5), 1):
                    d = {"choices": [{"delta": {field: say[i:i + 5]}}], "timings": {"predicted_n": n, "predicted_per_second": 9.0}}
                    self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
                self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
            except OSError:
                pass                                          # stopped reading: what the chat does at a loop

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    box["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield box
    srv.shutdown()


def _ask(engine, says, question="List animals", **info):
    engine["says"] = list(says)
    c = chat.Chat(engine["url"], dict({"model": "M", "ctx": 4096}, **info))
    c.ask(question)
    return c


def test_it_carries_on_from_before_the_loop(engine, capsys):
    c = _ask(engine, [LOOP, "5. Yak\n6. Emu\nThat is all."])
    assert c.messages[-1]["content"] == KEPT + "5. Yak\n6. Emu\nThat is all." == c.last
    first, second = engine["asked"]
    assert not set(loops.UNSTICK) - {"temperature"} & set(first)                      # an answer without a loop is asked as always
    assert second["messages"] == first["messages"] + [{"role": "assistant", "content": KEPT}]
    assert {k: second[k] for k in loops.UNSTICK} == loops.UNSTICK and second["max_tokens"] < first["max_tokens"]
    out = capsys.readouterr().out
    assert "began to repeat itself" in out and "Yak" in out


def test_an_ordinary_answer_is_asked_once_and_untouched(engine, capsys):
    c = _ask(engine, ["Rain is water.\nIt falls from clouds."])
    assert c.last == "Rain is water.\nIt falls from clouds." and len(engine["asked"]) == 1
    assert "repeat" not in capsys.readouterr().out


def test_stuck_again_and_again_ends_clean(engine, capsys):
    more = "5. Ox\n" * 40
    c = _ask(engine, [LOOP, more, more])
    assert len(engine["asked"]) == 1 + loops.TRIES and c.last.count("Zebu") == 1 and c.last.count("Ox") <= 2
    assert "ended the answer there" in capsys.readouterr().out


@pytest.mark.parametrize("trouble", [400, 500, ""])
def test_an_engine_that_cant_carry_on_leaves_the_clean_part(engine, trouble):
    c = _ask(engine, [LOOP, trouble])
    assert c.last.strip() == KEPT.strip() and c.messages[-1]["role"] == "assistant"


def test_asked_for_repetition_is_given(engine):
    text = "hello again\n" * 50
    c = _ask(engine, [text], "Write 'hello again' 50 times")
    assert c.last == text.strip() and len(engine["asked"]) == 1
    assert loops.asked_for("repeat after me") and not loops.asked_for("What time is it in Rome?")


def test_an_answer_from_a_file_ends_there_instead_of_inventing(engine, capsys):
    engine["says"] = [LOOP]
    c = chat.Chat(engine["url"], {"model": "M", "ctx": 4096})
    c.pending = [{"name": "a.txt", "text": "Lion, whale, zebra."}]
    c.ask("Which animals?")
    assert c.last.strip() == KEPT.strip() and len(engine["asked"]) == 1 and "ended the answer there" in capsys.readouterr().out


def test_round_in_circles_while_thinking_asks_again_directly(engine, capsys):
    thought = "Wait, let me check that again from the start. " * 60
    c = _ask(engine, [("reasoning_content", thought), "It is 4."], "What is 2+2?", reasons=True, params_b=8, est_tps=50)
    assert c.last == "It is 4." and engine["asked"][1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "circles while thinking" in capsys.readouterr().out and c.think is True


def test_the_note_doesnt_break_the_code_frame(capsys):
    m = chat.Mark(enabled=True, interval=60)
    m.width, m.live = 70, False
    m.start()
    m.write("```python\nx = 1\n")
    m.aside("a note")
    m.write("y = 2\n```\nDone **now**")
    m.stop()
    import re
    shown = []
    for ch in re.sub(r"\x1b\[[0-9;]*[mK]", "", capsys.readouterr().out):
        shown.pop() if ch == "\b" else shown.append(ch)
    out = "".join(shown)
    assert "a note" in out and out.count("╭─ python") == 2 and "│ y = 2" in out and "Done now" in out and "```" not in out


@pytest.mark.parametrize("question", CASES["asked"])
def test_a_repetition_that_was_asked_for_in_any_language(question):
    assert loops.asked_for(question)


@pytest.mark.parametrize("question", CASES["not_asked"])
def test_an_ordinary_question_keeps_the_guard(question):
    assert not loops.asked_for(question)
