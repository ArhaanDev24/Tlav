"""The terminal chat's look and its slash commands (0.19.2)."""
import contextlib
import io
import random
import re

import pytest

from tlav import chat, texmath


def _screen(text, width=60, seed=0):
    """What is left on the screen after `text` arrived in random pieces."""
    rnd, buf = random.Random(seed), io.StringIO()
    with contextlib.redirect_stdout(buf):
        m = chat.Mark(enabled=True, interval=100)
        m.width, m.live = width, False
        m.start()
        maths, i = texmath.Stream(), 0
        while i < len(text):
            n = rnd.randint(1, seed or 300)
            piece, i = maths.feed(text[i:i + n]), i + n
            if piece:
                m.write(piece)
        m.write(maths.flush() or "")
        m.stop()
    out = []
    for ch in re.sub(r"\x1b\[[0-9;]*[mK]", "", buf.getvalue().split("Tlav\n", 1)[1]):
        if ch == "\b":
            out.pop()
        else:
            out.append(ch)
    return "\n".join(x.rstrip() for x in "".join(out).split("\n")).rstrip()


TEXT = """Look:

```python
def f(*a, **kw):  # $x$ and $y$
    return a ** 2 * 3
```

1. In a list:
   ```sh
   echo $HOME/$USER
     ```
   after it

- a bullet that is long enough to go on to a second line under its own text
> quoted

| Name | Note | n |
|---|---|---:|
| **a** | a long cell that has to be wrapped to fit in this narrow window | 5 |
| 模型 | short | 10 |

End 2*3 *"""


def test_code_is_shown_as_written_and_tables_line_up():
    out = _screen(TEXT)
    assert "│ def f(*a, **kw):  # $x$ and $y$" in out and "│     return a ** 2 * 3" in out     # no maths, no bold in code
    assert "```" not in out and "│ echo $HOME/$USER" in out and "after it" in out.split("echo")[1].split("╰─")[1]
    lines = out.split("\n")
    k = next(i for i, x in enumerate(lines) if x.strip().startswith("a bullet") or "• a bullet" in x)
    assert lines[k].startswith("  • ") and lines[k + 1].startswith("    ") and lines[k + 1].strip()
    rows = [x for x in lines if " │ " in x and not x.startswith("  │")]
    assert len({chat.cells(x[:x.index("│")]) for x in rows}) == 1                                 # one straight line
    assert out.endswith("End 2*3 *") and all(chat.cells(x) < 60 for x in lines)


@pytest.mark.parametrize("width", [30, 60, 100])
def test_the_answer_looks_the_same_however_it_arrives(width):
    want = _screen(TEXT, width)
    assert all(_screen(TEXT, width, seed) == want for seed in range(1, 25))


def test_an_answer_stopped_halfway_shows_all_of_it():
    assert "│ x = 1" in _screen("```python\nx = 1") and _screen("| a | b |\n|---|---|\n| 1 | 2").endswith("1 │ 2")
    assert _screen("text\n- ") .endswith("-") and _screen("a\n``").strip().startswith("a")


def _chat(n=5, **info):
    c = chat.Chat("http://x", dict({"model": "M", "ctx": 4096}, **info))
    for i in range(n):
        c.messages += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"answer {i} " * 60}]
    return c


def _answer(text, stopped=False):
    a = chat.Answer()
    a.text, a.tokens, a.tps, a.seconds, a.finished, a.stopped = text, 5, 5.0, 1.0, True, stopped
    return a


def test_ctrl_c_during_compact_changes_nothing(monkeypatch, capsys):
    c = _chat()
    was = list(c.messages)
    monkeypatch.setattr(chat, "stream", lambda *a, **k: _answer("half of a summary that is long enough to be taken", True))
    c.command("compact", "")
    assert c.messages == was and "nothing changed" in capsys.readouterr().out


def test_undo_brings_the_messages_back_and_keeps_what_came_after(monkeypatch, capsys):
    c = _chat()
    was = list(c.messages)
    monkeypatch.setattr(chat, "stream", lambda *a, **k: _answer("- The user asked five questions about answers.\n- The user asked five questions about answers."))
    c.command("compact", "")
    assert len(c.messages) == 5 and c.messages[0]["content"].count("five questions") == 1
    new = [{"role": "user", "content": "later"}, {"role": "assistant", "content": "yes"}]
    c.messages += new
    c.command("undo", "")
    assert c.messages == was + new
    c.command("undo", "")
    assert "Nothing to undo" in capsys.readouterr().out and c.messages == was + new


def test_new_and_load_leave_the_old_chat_behind(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    c = _chat()
    c.command("save", "trip")
    c.messages.insert(0, {"role": "system", "content": "Be brief.\n\n" + chat.SUMMARY_HEAD + "a secret"})
    c.pending, c.last = [{"name": "a", "text": "x"}], "old answer"
    c.command("new", "")
    assert c.messages == [{"role": "system", "content": "Be brief."}] and c.pending == [] and c.last == ""
    c.command("load", "trip")
    assert c.last.startswith("answer 4") and "q4" in capsys.readouterr().out          # shows where it ended


def test_retry_replaces_the_answer_or_keeps_the_old_one(monkeypatch, capsys):
    c = _chat(2)
    monkeypatch.setattr(chat, "stream", lambda *a, **k: _answer("better"))
    c.command("retry", "")
    assert [m["content"] for m in c.messages[-2:]] == ["q1", "better"] and len(c.messages) == 4
    monkeypatch.setattr(chat, "stream", lambda *a, **k: _answer("", True))
    c.command("retry", "")
    assert c.messages[-1]["content"] == "better" and len(c.messages) == 4


def test_export_never_writes_over_a_file(tmp_path, capsys):
    c = _chat(1)
    (tmp_path / "x.md").write_text("mine")
    c.command("export", str(tmp_path / "x.md"))
    assert (tmp_path / "x.md").read_text() == "mine" and "**You**\n\nq0" in (tmp_path / "x-2.md").read_text(encoding="utf-8")


def test_wrong_words_are_explained(capsys):
    c = _chat(0)
    say = lambda name, arg="": (c.command(name, arg), capsys.readouterr().out)[1]       # noqa: E731
    assert "Did you mean /search?" in say("serach") and "no reasoning mode" in say("thoughts")
    assert "0.4" in say("temp", "0,4") and c.temperature == 0.4
    c.reasons, c.think = True, True
    assert "Usage: /think on" in say("think", "maybe") and c.think is True


def test_a_failed_model_switch_keeps_the_chat(monkeypatch, capsys):
    from tlav import switcher
    monkeypatch.setattr(switcher, "models", lambda: [
        {"kind": "chat", "path": "a", "name": "A", "size": "1 GB", "active": True, "slow": False},
        {"kind": "chat", "path": "b", "name": "B", "size": "2 GB", "active": False, "slow": True}])
    monkeypatch.setattr(chat.sys, "stdin", type("S", (), {"isatty": lambda s: True})())
    monkeypatch.setattr("builtins.input", lambda *_: "2")
    c = _chat(1)
    c.switch = lambda path: ("http://a", {"model": "A", "ctx": 2048}, "B didn't start: no memory. The model you had is back.")
    c.command("models", "")
    assert "no memory" in capsys.readouterr().out and c.info["model"] == "A" and c.ctx == 2048 and len(c.messages) == 2


@pytest.mark.parametrize("width", [44, 60, 100])
def test_help_lists_every_command_and_fits(width):
    text = re.sub(r"\x1b\[[0-9;]*m", "", chat.help_text(0.7, width))
    assert all(f"/{n}" in text for n, _, _ in chat.COMMANDS if n != "help")
    assert all(len(x) < width for x in text.split("\n"))
