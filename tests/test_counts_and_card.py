"""Token counts, RAM and the graphics card (0.19.3): what users of newer models saw go wrong."""
import dataclasses
import io
import json

import pytest

from tlav import benchmark, chat, cli, config, hardware, planner, runtime, server, tuner

HELP = "-ngl 'auto' --fit --load-mode --log-verbosity --ctx-checkpoints --cache-ram"


def _pc(**kw):
    base = dict(gpu="vulkan", gpu_name="NVIDIA GeForce RTX 3060", gpu_vram_gb=12.0, gpu_kind="discrete", gpu_offload=True)
    return dataclasses.replace(hardware.simulated(16, os_name="Linux"), **dict(base, **kw))


def _reply(monkeypatch, chunks):
    body = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n"
    monkeypatch.setattr(chat.config, "local_open", lambda req, timeout=0: io.BytesIO(body))


def _piece(text, n, tps=20.0):
    return {"choices": [{"delta": {"content": text}}], "timings": {"predicted_n": n, "predicted_per_second": tps, "prompt_n": 9}}


def test_tokens_are_the_engines_count_not_the_pieces(monkeypatch):
    _reply(monkeypatch, [_piece("न", 3), _piece("दी", 7)])          # two pieces, seven tokens, and stopped before the end
    seen = []

    def on_text(kind, text):
        pass
    on_text.counted = lambda n, tps: seen.append((n, tps))
    a = chat.stream("http://x", [], 0.7, 10, None, on_text)
    assert a.tokens == 7 and a.tps == 20.0 and seen == [(3, 20.0), (7, 20.0)]


def test_one_token_has_no_speed_of_a_million(monkeypatch):
    _reply(monkeypatch, [_piece("Hi", 1, 1000000.0)])
    assert chat.stream("http://x", [], 0.7, 10, None, lambda k, t: None).tps < 1e5


def test_an_engine_that_gives_no_count_is_counted_by_pieces(monkeypatch):
    _reply(monkeypatch, [{"choices": [{"delta": {"content": x}}]} for x in "abc"])
    assert chat.stream("http://x", [], 0.7, 10, None, lambda k, t: None).tokens == 3


def test_the_live_line_shows_the_engines_numbers():
    m = chat.Mark(enabled=True, interval=60)
    m.count(5)
    m.counted(9, 12.34)
    assert m._status_text().startswith("  9 tokens · 12.3 tokens/s")


def test_the_chats_size_is_counted_with_the_models_tokenizer(monkeypatch):
    asked = []
    monkeypatch.setattr(chat, "count_tokens", lambda url, t: asked.append(t) or 1000)
    c = chat.Chat("http://x", {"model": "M", "ctx": 4096})
    c.messages += [{"role": "user", "content": "河流"}, {"role": "assistant", "content": "ok"}]
    assert c.context()["conversation"] == 2008 and c.context()["conversation"] == 2008 and len(asked) == 2     # each text once
    monkeypatch.setattr(chat, "count_tokens", lambda url, t: None)
    c = chat.Chat("http://x", {"model": "M", "ctx": 4096})                       # another chat: other counts
    c.messages += [{"role": "user", "content": "x" * 350}]
    assert c.context()["conversation"] == 104


def test_the_engines_saved_states_are_limited():
    s = {"threads": 4, "threads_batch": 4, "ctx": 4096, "batch": 256, "ubatch": 128, "kv": "f16", "rpc": [], "gpu_layers": 0}
    args = tuner.server_args("m.gguf", s, help_text=HELP)                        # settings saved by an older Tlav too
    assert args[args.index("--ctx-checkpoints") + 1] == str(tuner.CHECKPOINTS)
    assert "--ctx-checkpoints" not in tuner.server_args("m.gguf", s, help_text="-m")


def test_room_on_the_card_is_not_room_in_ram():
    from tlav import catalog
    hw = dataclasses.replace(_pc(gpu_vram_gb=24.0), ram_total_gb=8.0)
    plan = planner.evaluate_nodes(catalog.get("qwen3-8b"), catalog.QUANT_BY_NAME["Q4_K_M"], [planner.Node(hw, 20.0)])
    s = tuner.settings(plan, hw)
    assert s["cache_ram_mb"] / 1024 + (plan.memory_gb - plan.gpu_gb) <= planner.system_ram_budget_gb(hw)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    (tmp_path / "m.gguf").write_bytes(b"x" * 100)
    config.save_state(hardware=_pc().to_dict(), gpu_offload=True, runtime_gpu=True)
    return tmp_path


def test_a_card_out_of_reach_is_said_and_the_ram_settings_used(home, monkeypatch, capsys):
    s = {"gpu_layers": "auto", "mmap": False, "ctx": 4096, "rpc": []}
    monkeypatch.setattr(runtime, "needs_gpu_engine", lambda hw: False)
    monkeypatch.setattr(runtime, "gpu_devices", lambda: [])
    out = cli._card_settings(s, home / "m.gguf")
    assert out["gpu_layers"] == 0 and "mmap" not in out                         # mapped: RAM the system can take back
    assert "can't reach your graphics card" in capsys.readouterr().out and config.load_state()["gpu_report"] == {"no_device": True}
    for seen in (["Vulkan0: x"], None):                                         # reachable, or an engine that can't say
        monkeypatch.setattr(runtime, "gpu_devices", lambda: seen)
        assert cli._card_settings(s, home / "m.gguf")["gpu_layers"] == "auto"


def test_a_start_without_the_card_forgets_what_was_on_it(home):
    config.save_state(gpu_offload=False, gpu_report={"layers": [33, 33], "gb": 4.5})
    assert cli._card_settings({"rpc": []}, home / "m.gguf")["gpu_layers"] == 0 and config.load_state()["gpu_report"] == {}


def test_the_card_version_of_the_engine_is_fetched_when_missing(home, monkeypatch, capsys):
    tried = []
    monkeypatch.setattr(runtime, "needs_gpu_engine", lambda hw: True)
    monkeypatch.setattr(runtime, "gpu_devices", lambda: [])

    def fetch(hw):
        tried.append(1)
        raise OSError("no internet")
    monkeypatch.setattr(cli, "_ensure_gpu_engine", fetch)
    for _ in range(2):
        assert cli._card_settings({"rpc": []}, home / "m.gguf")["gpu_layers"] == 0
    assert len(tried) == 1 and "no internet" in capsys.readouterr().out         # not again at every start


def test_devices_as_the_engine_lists_them():
    text = "Available devices:\n  Vulkan0: NVIDIA GeForce RTX 3060 (12288 MiB, 11800 MiB free)\n  BLAS: OpenBLAS (0 MiB, 0 MiB free)\n"
    assert runtime.parse_devices(text) == ["Vulkan0: NVIDIA GeForce RTX 3060 (12288 MiB, 11800 MiB free)"]
    assert runtime.parse_devices("Available devices:\n  (none)\n") == []


@pytest.mark.parametrize("name,vram,kind", [
    ("Intel(R) Arc(TM) Graphics", 2.0, "integrated"), ("Intel(R) Arc(TM) 140V GPU (16GB)", 16.0, "integrated"),
    ("Intel(R) Arc(TM) B580 Graphics", 12.0, "discrete"), ("Intel(R) Arc(TM) Pro A40", 6.0, "discrete"),
    ("Intel(R) Arc(TM) A370M Graphics", 4.0, "discrete"), ("AMD Radeon 780M Graphics", 4.0, "integrated"),
    ("AMD Radeon(TM) 890M", 8.0, "integrated"), ("AMD Radeon RX 6600M", 8.0, "discrete"), ("Phoenix1", 4.0, "integrated"),
    ("AMD Radeon RX 7800 XT", 16.0, "discrete"), ("NVIDIA GeForce RTX 5070", 12.0, "discrete")])
def test_new_built_in_graphics_are_not_taken_for_cards(name, vram, kind):
    assert hardware.classify_gpu(name, vram) == kind


def test_the_cards_speed_is_learned_apart(home):
    benchmark.calibrate(50, 100, "gpu_calibration")
    st = config.load_state()
    assert st["gpu_calibration"] < 1 and st.get("calibration", 1.0) == 1.0
    assert planner.gpu_gbps(cli._local_hw()) < planner.gpu_gbps(_pc())


def test_memory_on_windows_leaves_out_the_mapped_file():
    gb = 1024 ** 3
    assert server.windows_split(6 * gb, 2 * gb) == {"used": 2.0, "cache": 4.0}
    assert server.windows_split(2 * gb, 5 * gb) == {"used": 2.0, "cache": 0.0}


@pytest.mark.skipif(__import__("os").name != "nt", reason="Windows")
def test_memory_is_read_on_windows():
    m = server.memory_gb(__import__("os").getpid())
    assert m["used"] and 0.001 < m["used"] < 8
