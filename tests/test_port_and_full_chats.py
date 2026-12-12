"""From a field report: a short question in a long chat was called 'too long', and port 8080 clashed."""
import io
import json
import urllib.error

from tlav import chat, cli, config


def _answer(text):
    a = chat.Answer()
    a.text, a.tokens, a.tps, a.seconds, a.finished = text, 12, 7.0, 1.7, True
    return a


def _refuse(url, used, ctx):
    body = json.dumps({"error": {"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": used, "n_ctx": ctx,
                                 "message": "the request exceeds the available context size, try increasing it"}})
    return urllib.error.HTTPError(url, 400, "Bad Request", {}, io.BytesIO(body.encode()))


def test_a_full_chat_leaves_out_its_oldest_messages_instead_of_blaming_a_short_question(monkeypatch, capsys):
    sent = []

    def fake_stream(url, prompt, *a, **k):
        sent.append([m["content"] for m in prompt])
        real = sum(len(m["content"]) for m in prompt) // 2           # code: about 2 characters a token
        if real + 512 > 2048:
            raise _refuse(url, real, 2048)
        return _answer("Yes, Nextcloud is a self-hosted file sync suite.")

    monkeypatch.setattr(chat, "stream", fake_stream)
    c = chat.Chat("http://127.0.0.1:8080", {"model": "M", "ctx": 2048})
    code = "```powershell\n" + "Get-ChildItem C:\\Users\\x -Recurse | Where-Object { $_.Name -like '*watson*' }\n" * 22 + "```"
    for i in range(4):
        c.messages += [{"role": "user", "content": f"step {i}"}, {"role": "assistant", "content": code}]
    c.ask("are you familiar with nextcloud?")
    out = capsys.readouterr().out
    assert "too long" not in out
    assert "older messages left out" in out
    assert sent[-1][-1] == "are you familiar with nextcloud?"          # the question went whole
    assert len(sent[-1]) < len(sent[0])
    assert c.messages[-1]["content"].startswith("Yes, Nextcloud")


def test_another_refusal_shows_the_engines_own_words(monkeypatch, capsys):
    def fake_stream(url, prompt, *a, **k):
        raise urllib.error.HTTPError(url, 400, "Bad Request", {},
                                     io.BytesIO(b'{"error":{"message":"Conversation roles must alternate user/assistant"}}'))

    monkeypatch.setattr(chat, "stream", fake_stream)
    c = chat.Chat("http://127.0.0.1:8080", {"model": "M", "ctx": 4096})
    c.ask("really?")
    out = capsys.readouterr().out
    assert "roles must alternate" in out and "too long" not in out and "/new" in out


def test_refusal_reads_the_real_token_count():
    r = chat.refusal(_refuse("u", 3120, 2048))
    assert r["context"] and r["used"] == 3120 and r["ctx"] == 2048
    assert chat.refusal(_refuse("u", 3120, 2048))["text"]                 # reading twice is fine (cached)


def test_the_port_new_installs_existing_ones_and_your_own(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    assert config.default_port() == config.NEW_PORT == 28765               # a new install: an uncommon port
    config.save_state(active={"path": "m.gguf"})
    assert config.default_port() == config.NEW_PORT                        # set up but never run: still new
    config.save_state(server_url="http://127.0.0.1:8080")
    assert config.default_port() == 8080                                   # ran before: stays, chats kept
    config.save_state(server_url="http://127.0.0.1:8090")
    assert config.default_port() == 8090                                   # where it last ran
    config.save_state(port=30000)
    assert config.default_port() == 30000                                  # yours wins


def test_tlav_port_sets_and_shows_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    cli.main(["port", "31337"])
    assert config.load_state()["port"] == 31337
    cli.main(["port"])
    assert "31337" in capsys.readouterr().out
    assert cli.build_parser().parse_args(["run"]).port == 31337            # every command's default follows it


def test_a_port_given_on_the_command_line_is_remembered(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "cmd_run", lambda a: None)
    p = cli.build_parser()
    for s in p._subparsers._group_actions[0].choices.values():
        if s.prog.endswith(" run"):
            s.set_defaults(func=lambda a: None)
    cli.main(["run", "--port", "28999"])
    assert config.load_state()["port"] == 28999


def test_a_cluster_never_locks_the_whole_model_in_the_main_computers_ram():
    """Measured: with the file locked, the main computer held all of a model whose share there was a third,
    so a main computer with less RAM than the model ran out of memory while loading."""
    from tlav import tuner
    s = {"threads": 4, "threads_batch": 4, "batch": 256, "ubatch": 128, "ctx": 2048, "mlock": True,
         "rpc": ["10.0.0.2:50052"], "tensor_split": [8], "gpu_layers": 8}
    args = tuner.server_args("m.gguf", s, help_text="--load-mode --mlock --rpc --tensor-split")
    assert "--mlock" not in args and "mmap+mlock" not in args
    alone = tuner.server_args("m.gguf", dict(s, rpc=[], tensor_split=[]), help_text="--load-mode --mlock")
    assert "mmap+mlock" in alone                     # one computer with spare RAM still locks it
