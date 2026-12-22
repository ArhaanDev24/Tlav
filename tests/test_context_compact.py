"""The model's memory in the terminal chat: /context shows how full it is, /compact summarizes."""
import urllib.error

from tlav import chat


def _answer(text):
    a = chat.Answer()
    a.text, a.tokens, a.tps, a.seconds, a.finished = text, 30, 8.0, 4.0, True
    return a


def _long_chat(ctx=4096):
    c = chat.Chat("http://127.0.0.1:8080", {"model": "M", "ctx": ctx}, system="Be brief.")
    for i in range(6):
        c.messages += [{"role": "user", "content": f"question {i}: my server is called lil-spark" if i == 0 else f"question {i}"},
                       {"role": "assistant", "content": "a long answer " * 120}]
    return c


def test_compact_keeps_the_last_two_exchanges_and_a_summary_with_the_instructions(monkeypatch, capsys):
    asked = []

    def fake_stream(url, prompt, temperature, budget, think, on_text):
        asked.append(prompt)
        return _answer("The user runs a server called lil-spark and asked six questions about it.")

    monkeypatch.setattr(chat, "stream", fake_stream)
    c = _long_chat()
    before = chat.estimate_tokens(c.messages)
    c.command("compact", "")
    out = capsys.readouterr().out
    assert "8 messages summarized" in out and "tokens freed" in out
    assert c.messages[0]["role"] == "system" and c.messages[0]["content"].startswith("Be brief.")
    assert chat.SUMMARY_HEAD in c.messages[0]["content"] and "lil-spark" in c.messages[0]["content"]
    assert [m["role"] for m in c.messages[1:]] == ["user", "assistant", "user", "assistant"]
    assert c.messages[1]["content"] == "question 4"
    assert chat.estimate_tokens(c.messages) < before
    assert "lil-spark" in asked[0][-1]["content"]                       # the model read the older part


def test_compact_falls_back_to_tlavs_own_shortening(monkeypatch, capsys):
    def broken(*a, **k):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(chat, "stream", broken)
    c = _long_chat()
    c.command("compact", "")
    out = capsys.readouterr().out
    assert "Tlav shortened them itself" in out and "lil-spark" in c.messages[0]["content"]


def test_compact_twice_keeps_the_earlier_summary_and_system_keeps_it_too(monkeypatch, capsys):
    monkeypatch.setattr(chat, "stream", lambda *a, **k: _answer("First summary: the server is lil-spark, it runs Nextcloud."))
    c = _long_chat()
    c.command("compact", "")
    c.messages += [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}] * 2
    monkeypatch.setattr(chat, "stream", lambda url, prompt, *a, **k: _answer("Second: " + ("lil-spark" if "lil-spark" in prompt[-1]["content"] else "?") + " and more facts carried over from before."))
    c.command("compact", "")
    assert "Second: lil-spark" in c.messages[0]["content"]
    c.command("system", "Answer in French.")
    assert c.messages[0]["content"].startswith("Answer in French.") and "Second: lil-spark" in c.messages[0]["content"]


def test_a_short_chat_has_nothing_to_compact(capsys):
    c = chat.Chat("u", {"model": "M", "ctx": 4096})
    c.messages += [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    c.command("compact", "")
    assert "Nothing to compact yet" in capsys.readouterr().out and len(c.messages) == 2


def test_context_shows_the_split_and_notes_come_once(capsys):
    c = _long_chat(ctx=4096)
    c.command("context", "")
    out = capsys.readouterr().out
    assert "used: ~" in out and "instructions" in out and "conversation" in out and "kept free for the answer" in out
    k = c.context()
    assert k["used"] == k["system"] + k["conversation"] and k["room"] == 4096 - k["answer"]
    c._memory_note()
    c._memory_note()
    assert capsys.readouterr().out.count("/compact") == 1                # said once, not after every answer
