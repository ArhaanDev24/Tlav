from tlav import chat


def test_trim_keeps_system_and_newest():
    msgs = [{"role": "system", "content": "be brief"}]
    for i in range(40):
        msgs += [{"role": "user", "content": "q" * 700}, {"role": "assistant", "content": "a" * 700}]
    msgs.append({"role": "user", "content": "latest question"})
    out, dropped = chat.trim_history(msgs, ctx=2048, reserve=512)
    assert out[0]["role"] == "system" and out[-1]["content"] == "latest question"
    assert dropped > 0 and chat.estimate_tokens(out) <= 2048 - 512
    assert out[1]["role"] == "user"  # pairs are dropped together


def test_trim_noop_when_it_fits():
    msgs = [{"role": "user", "content": "hi"}]
    assert chat.trim_history(msgs, 4096, 1024) == (msgs, 0)


def test_think_splitter_across_chunks():
    s = chat.ThinkSplitter()
    parts = []
    for piece in ["<th", "ink>let me ", "think</thi", "nk>The answer", " is 4."]:
        parts += s.feed(piece)
    think = "".join(t for k, t in parts if k == "think")
    answer = "".join(t for k, t in parts if k == "answer")
    assert think == "let me think" and answer == "The answer is 4."


def test_parse_command():
    assert chat.parse_command("/temp 0.3") == ("temp", "0.3")
    assert chat.parse_command("/EXIT") == ("exit", "")
    assert chat.parse_command("hello") == ("", "hello")
    assert chat.parse_command("//not a command") == ("", "/not a command")


def test_save_and_load(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    c = chat.Chat("http://x", {"model": "m", "ctx": 4096})
    c.messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    c.save("my chat/../x")
    d = chat.Chat("http://x", {"model": "m", "ctx": 4096})
    assert d.load("my chat/../x") and d.messages == c.messages
    assert all(p.parent == tmp_path / "chats" for p in (tmp_path / "chats").iterdir())


def test_think_default_follows_speed():
    assert chat.Chat("u", {"est_tps": 2.7, "reasons": True}).think is False
    assert chat.Chat("u", {"est_tps": 20, "reasons": True}).think is True
    assert chat.Chat("u", {"est_tps": 37, "params_b": 0.8, "reasons": True}).think is False   # tiny models over-think
    assert chat.Chat("u", {"est_tps": 20, "reasons": False}).think is False
    assert chat.Chat("u", {"est_tps": 20}).think is False                    # unknown model: no reasoning


def test_the_running_engine_decides_whether_there_is_reasoning(monkeypatch):
    from tlav import gguf
    assert gguf.template_reasons("{% if enable_thinking %}<think>{% endif %}")
    assert gguf.template_reasons("<|turn>system\n<|think|>") and not gguf.template_reasons("<|im_start|>{{ m }}")
    c = chat.Chat("u", {"est_tps": 20, "reasons": True})
    monkeypatch.setattr(chat.server, "get_json", lambda url: {"chat_template": "<|im_start|>{{ content }}<|im_end|>"})
    c.check_reasons()
    assert c.reasons is False and c.think is False                         # the file name said yes, the model says no
    c2 = chat.Chat("u", {"est_tps": 20})
    monkeypatch.setattr(chat.server, "get_json", lambda url: {"chat_template": "{%- if enable_thinking %}"})
    c2.check_reasons()
    assert c2.reasons is True
    monkeypatch.setattr(chat.server, "get_json", lambda url: None)        # an engine that won't say: keep the guess
    c2.check_reasons()
    assert c2.reasons is True


def test_mark_cursor_circles_and_cleans_up(capsys):
    import time
    m = chat.Mark(enabled=True, interval=0.01)
    m.live = False
    m.start("  ")
    m.write("Hello")
    time.sleep(0.3)      # plenty of frames even on a slow CI machine
    m.stop()
    m.stop()  # second stop does nothing
    out = capsys.readouterr().out
    assert out.endswith("\b \bHello")                        # pen erased, last word printed
    assert sum(out.count(f) for f in chat.Mark.FRAMES) >= 4   # it moved
    assert "Tlav" in out.split("Hello")[0]                    # header settled into the logo first
    assert out.count("\b \b") == 1


def test_mark_header_shows_old_computer_words(capsys, monkeypatch):
    import time
    m = chat.Mark(enabled=True, interval=0.01, verb_every=2.0, verbs=["Dialing up", "Rewinding the tape"])
    clock = [m.t0]
    monkeypatch.setattr(chat.time, "time", lambda: clock[0])      # a controlled clock: no timing luck
    say = lambda: next(v for v in ("Dialing up…", "Rewinding the tape…") if v in m._header())
    first = say()                                   # the list is shuffled, so either can come first
    clock[0] += 2.5
    second = say()
    assert {first, second} == {"Dialing up…", "Rewinding the tape…"}   # phrases rotate
    clock[0] += 2.0
    assert say() == first
    monkeypatch.undo()
    m.start()
    time.sleep(0.05)
    m.stop()
    assert capsys.readouterr().out.endswith("\r\033[K")          # nothing left behind if no answer


def test_mark_off_writes_plain_text(capsys):
    m = chat.Mark(enabled=False)
    m.start("  ")
    m.write("Hi")
    m.stop()
    assert capsys.readouterr().out == "  Hi"


def test_mark_wraps_words_with_indent(capsys):
    m = chat.Mark(enabled=True, interval=10)
    m.width = 20
    m.live = False
    m.start()
    m.write("alpha beta gamma delta epsilon")
    m.stop()
    out = capsys.readouterr().out
    import re
    text = re.sub(r"\x1b\[[0-9;]*[mK]", "", out.split("Tlav")[-1])
    vis = []
    for ch in text:
        if ch == "\b":
            vis.pop()
        else:
            vis.append(ch)
    lines = "".join(vis).split("\n")[1:]
    assert not any(f in "".join(vis) for f in chat.Mark.FRAMES)   # no square left behind
    assert all(len(l) <= 18 for l in lines)                      # room left for the square
    assert all(l.startswith("  ") for l in lines)                # indent kept on wrapped lines
    assert " ".join(w for l in lines for w in l.split()) == "alpha beta gamma delta epsilon"


def test_reasoning_counts_on_status_line(capsys):
    m = chat.Mark(enabled=True, interval=10)
    m.start()
    m.thought("let me think")
    m.thought(" more")
    m.write("Answer")
    m.stop()
    out = capsys.readouterr().out
    assert "thinking, 2 tokens" in out and "let me think" not in out


def test_markdown_shown_as_styles(capsys, monkeypatch):
    monkeypatch.setattr(chat, "_COLOR", True)   # styles only exist where the terminal shows colour
    import re
    m = chat.Mark(enabled=True, interval=10)
    m.width = 60
    m.start()
    m.write("## Tips\n* use **bold** and `code` here\nprice 2*3 = 6")
    m.stop()
    out = capsys.readouterr().out.split("Tlav", 1)[-1]
    assert "\x1b[1mbold" in out and "\x1b[38;5;180mcode" in out      # styled, not symbols
    plain = re.sub(r"\x1b\[[0-9;]*[mK]", "", out)
    vis = []
    for ch in plain:
        vis.pop() if ch == "\b" else vis.append(ch)
    text = "".join(vis)
    assert "**" not in text and "`" not in text and "##" not in text
    assert "• use bold and code here" in text and "2*3 = 6" in text  # bullets and lone stars kept readable


def test_live_speed_on_bottom_row(capsys):
    import time
    m = chat.Mark(enabled=True, interval=0.05)
    m.rows = 30
    m.start()
    for w in ["Old ", "computers ", "are ", "slow."]:
        m.count()
        m.write(w)
        time.sleep(0.4)
    m.stop()
    out = capsys.readouterr().out
    assert "\0337\033[1;29r\0338" in out                 # last row kept out of the scrolling area
    assert "\033[30;1H" in out and "tokens/s" in out        # speed drawn on row 30
    assert "4 tokens" in out or "3 tokens" in out
    assert out.rstrip().endswith("\0338") and "\033[r" in out   # region released and row cleared at the end


def test_a_stuck_model_is_restarted_and_the_message_sent_again(monkeypatch, capsys):
    import io, urllib.error
    from tlav import chat
    calls = []

    def fake_stream(url, prompt, *a, **k):
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(url, 500, "err", {}, io.BytesIO(b'{"error":{"message":"decode failed"}}'))
        return chat.Answer(text="Hello!", tokens=2, tps=5.0, seconds=0.4) if hasattr(chat, "Answer") else None

    monkeypatch.setattr(chat, "stream", fake_stream)
    c = chat.Chat("http://127.0.0.1:8080", {"model": "M", "ctx": 4096}, restart=lambda: "http://127.0.0.1:8081")
    try:
        c.ask("hi")
    except Exception:
        pass
    out = capsys.readouterr().out
    assert "decode failed" in out and "Starting the model again" in out
    assert calls == ["http://127.0.0.1:8080", "http://127.0.0.1:8081"]


def test_a_closed_terminal_saves_the_chat_and_quits_instead_of_spinning(monkeypatch):
    import os
    import threading
    termios = __import__("pytest").importorskip("termios")
    from tlav import chat
    calls = iter([None])                        # the first check works, then the terminal is gone

    def tcgetattr(fd):
        try:
            return next(calls)
        except StopIteration:
            raise termios.error(5, "Input/output error")
    monkeypatch.setattr(termios, "tcgetattr", tcgetattr)
    monkeypatch.setattr(chat.sys.stdin, "fileno", lambda: 0, raising=False)
    monkeypatch.setattr(chat.time, "sleep", lambda s: None)
    done, saved = threading.Event(), []
    def fake_exit(code):
        done.set()
        threading.Event().wait()                 # the real exit never returns
    monkeypatch.setattr(os, "_exit", fake_exit)
    chat._watch_terminal(lambda: saved.append(True))
    assert done.wait(5) and saved == [True]


def test_ctrl_c_while_a_piece_is_drawn_finishes_drawing_it_then_stops(monkeypatch):
    import io
    import json as _json
    import signal as _signal
    from tlav import chat
    lines = [("data: " + _json.dumps({"choices": [{"delta": {"content": w}}]}) + "\n").encode()
             for w in ["# The ", "history ", "of ", "trees", "\n\nTrees ", "grew"]]

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(chat.urllib.request, "urlopen", lambda *a, **k: Resp(b"".join(lines)))
    drawn = []

    def on_text(kind, text):
        if text == "of ":
            _signal.raise_signal(_signal.SIGINT)      # Ctrl+C right in the middle of drawing (on every OS)
        drawn.append(text)                            # ...the drawing still finishes
    ans = chat.stream("http://x", [], 0.7, 64, None, on_text)
    assert ans.stopped and drawn == ["# The ", "history ", "of "]
    assert _signal.getsignal(_signal.SIGINT) is _signal.default_int_handler   # Ctrl+C is normal again


def test_a_model_that_dies_mid_answer_is_started_again_and_asked_once_more(monkeypatch, capsys):
    from tlav import chat
    calls, alive = [], {"ok": False}

    def fake_stream(url, prompt, temperature, budget, think, on_text):
        calls.append(url)
        a = chat.Answer()
        if len(calls) == 1:                      # the model dies after a few words: never finished
            on_text("answer", "1, 2, 3")
            a.text, a.tokens = "1, 2, 3", 3
            return a
        on_text("answer", "Bonjour")
        a.text, a.finished, a.tokens, a.tps = "Bonjour", True, 1, 5.0
        return a
    monkeypatch.setattr(chat, "stream", fake_stream)
    monkeypatch.setattr(chat.server, "healthy", lambda url: alive["ok"])

    def restart():
        alive["ok"] = True
        return "http://127.0.0.1:8081"
    c = chat.Chat("http://127.0.0.1:8080", {"model": "M", "ctx": 4096}, restart=restart)
    c.ask("Say hello in French.")
    out = capsys.readouterr().out
    assert "stopped in the middle" in out and "Starting the model again" in out
    assert calls == ["http://127.0.0.1:8080", "http://127.0.0.1:8081"]
    assert [m["content"] for m in c.messages] == ["Say hello in French.", "Bonjour"]   # asked once, answered once


def test_files_given_in_the_terminal_go_with_the_next_question(tmp_path, monkeypatch, capsys):
    from tlav import chat
    sent = []

    def fake_stream(url, prompt, temperature, budget, think, on_text):
        sent.append(chat.wire(prompt))
        a = chat.Answer(); a.text, a.finished, a.tokens, a.tps = "ok", True, 1, 5.0
        return a
    monkeypatch.setattr(chat, "stream", fake_stream)
    (tmp_path / "notes.csv").write_text("name,age\nAda,36\n")
    (tmp_path / "pic.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 100)
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.4")
    c = chat.Chat("http://x", {"model": "M", "ctx": 4096})
    c._sees = True
    c.command("file", str(tmp_path / "notes.csv"))
    c.command("file", f'"{tmp_path / "pic.png"}"')
    c.command("file", str(tmp_path / "doc.pdf"))
    c.command("file", str(tmp_path / "missing.txt"))
    out = capsys.readouterr().out
    assert "Attached notes.csv" in out and "Attached pic.png (picture)" in out
    assert "web chat" in out and "No file at" in out
    c.ask("")                                                   # Enter alone: a summary of what was given
    parts = sent[-1][-1]["content"]
    assert parts[0]["type"] == "text" and "Attached file: notes.csv" in parts[0]["text"] and "Ada,36" in parts[0]["text"]
    assert parts[1]["type"] == "image_url" and parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert not c.pending
    c.ask("and now?")                                           # the next question goes without them again
    assert sent[-1][-1] == {"role": "user", "content": "and now?"}
    c._sees = False
    got, why = chat.read_attachment(str(tmp_path / "pic.png"), False)
    assert got is None and "can't look at pictures" in why
    path = c.save("with pictures")
    assert "base64" not in path.read_text()                     # saved chats don't carry the pictures


def test_thinking_that_never_answers_is_asked_again_without_reasoning(monkeypatch, capsys):
    seen = []

    def fake_stream(url, prompt, temperature, budget, think, on_text):
        seen.append((think, prompt[-1]["content"]))
        a = chat.Answer()
        a.finished, a.tokens, a.tps = True, 40, 5.0
        if think:                                   # round in circles until the room is used up
            on_text("think", "Hmm, wait, let me think again...")
            a.reasoning, a.hit_limit = "Hmm, wait, let me think again...", True
            return a
        on_text("answer", "5 cents.")
        a.text = "5 cents."
        return a
    monkeypatch.setattr(chat, "stream", fake_stream)
    c = chat.Chat("http://127.0.0.1:9", {"model": "M", "ctx": 4096, "reasons": True}, think=True)
    c.ask("How much is the ball?")
    out = capsys.readouterr().out
    assert [t for t, _ in seen] == [True, False] and seen[0][1] == seen[1][1]
    assert "asking again with reasoning off" in out and "5 cents." in out
    assert c.think is True and [m["role"] for m in c.messages] == ["user", "assistant"]


def test_no_terminal_is_no_crash_and_a_paste_is_one_message(monkeypatch):
    import os
    import sys
    if os.name == "nt":
        return
    r, w = os.pipe()
    stdin = os.fdopen(r)
    monkeypatch.setattr(sys, "stdin", stdin)
    chat._watch_terminal(lambda: None)                 # a pipe, not a terminal: no termios.error
    assert chat._more_waiting(0.01) is False
    os.write(w, b"second line\n")
    assert chat._more_waiting(0.2) is True             # the rest of a paste is already waiting
    os.close(w)
    stdin.close()
