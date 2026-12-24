"""From a field report: a short question in a long chat was called 'too long', and port 8080 clashed."""
import pytest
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


def test_a_tiny_model_memory_with_thinking_still_answers_a_one_word_message(monkeypatch, capsys):
    """Seen with a 2,048-token model and Reasoning on: half the memory was set aside for the answer,
    and a one-word 'test' after a long chat was called too long."""
    sent = []

    def fake_stream(url, prompt, temperature, budget, think, on_text):
        sent.append((len(prompt), budget, think))
        used = sum(len(m["content"]) for m in prompt) // 2          # the engine reports the prompt only
        if used + budget > 2048:
            raise _refuse(url, used, 2048)
        return _answer("It works.")

    monkeypatch.setattr(chat, "stream", fake_stream)
    c = chat.Chat("http://127.0.0.1:8080", {"model": "M", "ctx": 2048, "reasons": True, "est_tps": 20},
                  system="You are a careful assistant. " * 90)
    c.think = True
    for i in range(3):
        c.messages += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "x " * 600}]
    c.ask("test")
    out = capsys.readouterr().out
    assert "more than this model" not in out and c.messages[-1]["content"] == "It works."
    assert sent[-1][1] < 1024 and sent[-1][2] is False          # a shorter, direct answer


def _windows_pc(ram, vram, free=0.0):
    import dataclasses
    from tlav import hardware
    hw = hardware.simulated(ram, cores=8, os_name="Windows", **(dict(gpu="vulkan", vram_gb=vram) if vram else {}))
    return dataclasses.replace(hw, gpu_name="GeForce RTX 3060" if vram else "", gpu_offload=bool(vram), ram_available_gb=free)


@pytest.mark.parametrize("ram,vram,free,least", [(15.7, 8, 0, 20), (15.7, 8, 6, 20), (15.7, 6, 0, 20), (15.7, 12, 0, 30), (23.4, 8, 0, 30),
                                                 (23.4, 4, 0, 20), (31.9, 8, 25, 30), (31.9, 0, 0, 20)])
@pytest.mark.parametrize("purpose", ["thinking", "everyday"])
def test_a_card_brings_the_big_models_not_small_ones(ram, vram, free, least, purpose):
    """A pilot's 16 GB PC with an 8 GB card ran a 26B model well, then setup offered it a 9B at half the speed: Tlav
    counted all the experts of a mixture of experts as RAM, while the engine fills the rest of the card with them."""
    from tlav import planner
    planner.use_purpose(purpose)
    try:
        top = planner.candidates(_windows_pc(ram, vram, free), 24, min_tps=planner.purpose().min_tps)[0]
        assert top.model.params_b >= least and top.est_tps >= 8 and top.ctx >= 8192, (top.label, top.est_tps)
        assert top.memory_gb - top.gpu_gb <= planner.system_ram_budget_gb(top.nodes[0].hw)
    finally:
        planner.use_purpose(None)


def test_more_hardware_never_brings_a_weaker_pick():
    """The mistake above, found another way: adding a card or RAM may not make the recommended model worse."""
    from tlav import planner
    planner.use_purpose("thinking")
    try:
        best = {(r, v): planner.worth(planner.candidates(_windows_pc(r, v), 24, min_tps=2.0)[0]) for r in (8, 16, 24, 32) for v in (0, 4, 6, 8, 12, 16)}
        for (r, v), w in best.items():
            for r2, v2 in best:
                if r2 >= r and v2 >= v:
                    assert best[r2, v2] >= w - 1.5, ((r, v), w, (r2, v2), best[r2, v2])
    finally:
        planner.use_purpose(None)


def test_an_moe_model_with_the_card_keeps_its_experts_mapped_and_its_planned_chat_memory():
    from tlav import tuner
    s = {"threads": 6, "threads_batch": 12, "batch": 512, "ubatch": 256, "ctx": 8192, "mlock": False, "moe": True}
    import dataclasses
    from tlav import hardware
    hw = dataclasses.replace(hardware.detect(), os_name="Windows", arch="x86_64", gpu="cuda", gpu_kind="discrete",
                             gpu_vram_gb=8.0, gpu_offload=True)
    g = tuner.gpu_settings(s, hw)
    assert "mmap" not in g and g["gpu_layers"] == "auto"
    assert tuner.gpu_settings(dict(s, moe=False), hw)["mmap"] is False          # a dense model: into the card
    args = tuner.server_args("m.gguf", g, help_text="--fit 'auto' --fit-target --fit-ctx --load-mode -ngl")
    assert args[args.index("--fit-ctx") + 1] == "8192" and "none" not in args


def test_the_card_never_lets_an_moe_pick_overfill_the_ram():
    """A 35B mixture of experts on 32 GB with an 8 GB card: the card took Q6 (27 GB) whose experts stay in
    RAM, filling it to 96%. Now it picks a file whose experts fit."""
    import dataclasses
    from tlav import catalog, hardware, planner
    hw = dataclasses.replace(hardware.detect(), ram_total_gb=31.9, ram_available_gb=25.0, os_name="Windows", arch="x86_64", physical_cores=6,
                             logical_cores=12, gpu="cuda", gpu_kind="discrete", gpu_vram_gb=8.0, disk_free_gb=500)
    m = next(x for x in catalog.load() if x.id == "qwen3.6-35b-a3b")
    planner.use_purpose("thinking")
    try:
        card = planner.plan_for_model(m, [planner.Node(dataclasses.replace(hw, gpu_offload=True), 17.7)], "chat", 2.0)
        assert card.quant.name != "Q6_K" and card.ctx >= 8192
        ram_part = card.memory_gb - card.memory_gb * m.active_params_b / m.params_b
        assert ram_part <= planner.system_ram_budget_gb(hw) + 0.01
    finally:
        planner.use_purpose(None)


def test_a_big_lookup_table_needs_disk_not_ram():
    """Qwen4 35B-A3B: 35B of weights and a 20B table the engine reads one row of per word. Counted as RAM, the best model
    in the list was hidden from every ordinary 32 GB PC."""
    from tlav import catalog, planner
    q = catalog.QUANT_BY_NAME["Q4_K_M"]
    m = catalog.Model("q4", "Qwen4 35B A3B", "x/Qwen4-35B-A3B-GGUF", 56.377, 41, 2, 256, 262144, {"chat": 87}, ["chat", "reasoning"], active_params_b=24.391,
                      stream_params_b=3.3234, kv_groups=[[10, 2, 256, 0]], released="2026-12", base="Qwen/Qwen4-35B-A3B", estimated=True)
    assert 19 < m.table_b < 21 and m.weights_gb(q) > 31 and 19 < m.resident_gb(q) < 21
    p = planner.plan_for_model(m, [planner.Node(_windows_pc(31.7, 0), 24)], min_tps=2.0)
    assert p and p.memory_gb < 24
    small_disk = _windows_pc(31.7, 0)
    small_disk.disk_free_gb = 25
    assert not planner.evaluate_nodes(m, q, [planner.Node(small_disk, 24)])                    # the whole file still has to fit there
    plain = catalog.Model("a", "Qwen3 8B", "x/y", 8.2, 36, 8, 128, 40960, stream_params_b=7.6)
    assert plain.table_b == 0 and plain.resident_gb(q) == plain.weights_gb(q)


def test_new_mixtures_are_scored_like_the_ones_scored_by_hand():
    from tlav import catalog
    known = [m for m in catalog.load(include_discovered=False) if m.is_moe and not m.estimated]
    assert len(known) >= 3
    for m in known:
        assert abs(catalog.guess(m)["chat"] - m.quality["chat"]) <= 4, (m.name, catalog.guess(m), m.quality)
    m = known[0]
    import dataclasses
    padded = dataclasses.replace(m, params_b=m.params_b + 20, active_params_b=m.active_params_b + 20)      # a table isn't size
    assert abs(catalog.guess(padded)["chat"] - catalog.guess(m)["chat"]) <= 1


def test_setups_page_says_what_it_sees_and_every_models_quality(monkeypatch):
    import re
    from tlav import cli, planner
    planner.use_purpose("thinking")
    try:
        hw = _windows_pc(15.7, 8)
        ranked = planner.candidates(hw, 45, min_tps=2.0)
        assert cli._this_pc(ranked[:3]) == "16 GB of RAM and the RTX 3060 (8 GB)"
        import dataclasses
        off = planner.candidates(dataclasses.replace(hw, gpu_offload=False), 45, min_tps=2.0)
        assert "(8 GB, not used)" in cli._this_pc(off[:3])
        three = cli._with_a_quick_one(ranked[:3], ranked)
        assert max(p.est_tps for p in three) >= 8 and len(three) == 3
        for p in ranked[:5]:
            for bars, single in ((True, False), (False, False), (False, True)):
                for w in (60, 90):
                    text = re.sub(r"\x1b\[[0-9;]*m", "", "\n".join(cli._model_card(p, "x", "").lines(False, w, False, bars, single)))
                    assert re.search(rf"quality ~?{p.quality:.0f}\b", text) and p.model.name[:12] in text, text
    finally:
        planner.use_purpose(None)
