"""Setup's calm pages (0.20.0): keys, layouts for every window size, and the plain version where they can't be shown."""
import os
import re

import pytest

from tlav import screen, ui

plain = lambda s: re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", s)       # noqa: E731


@pytest.fixture
def term(monkeypatch):
    """A terminal of a chosen size where the given keys are pressed."""
    monkeypatch.setattr(ui, "ON", True)
    monkeypatch.setattr(screen, "_flow", None)
    box = {"size": (90, 30), "keys": []}
    monkeypatch.setattr(screen, "size", lambda: box["size"])

    class Fake:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, wait=0):
            k = box["keys"].pop(0)
            if isinstance(k, BaseException):
                raise k
            return k
    monkeypatch.setattr(screen, "Keys", Fake)
    return box


def _items(n):
    return [screen.Item(f"Model {i}", "what it is good at", "~5.0 tokens/s · 3.0 GB", bars=[("smart", .5), ("fast", .3)]) for i in range(n)]


def test_arrows_numbers_words_and_enter(term, capsys):
    term["keys"] = ["down", "down", "up", "enter"]
    assert screen.choose(_items(4)) == 1
    term["keys"] = ["up", "enter"]
    assert screen.choose(_items(4)) == 3                                   # round the end
    term["keys"] = ["1", "2", "enter"]
    assert screen.choose(_items(12), single=True) == 11                    # two digits
    term["keys"] = ["9", "enter"]
    assert screen.choose(_items(4), at=2) == 2                             # no such number: stays
    term["keys"] = list("mat") + ["enter"]
    assert screen.choose(_items(4), match=lambda t: 3 if "maths".startswith(t) else None) == 3
    term["keys"] = ["esc", "enter"]
    assert screen.choose(_items(4)) == 0                                   # Esc does nothing where there is no way back
    term["keys"] = ["esc"]
    assert screen.choose(_items(4), back=True) is None
    out = capsys.readouterr().out
    assert out.count("\x1b[?25l") == out.count("\x1b[?25h") == 7           # the cursor always comes back


def test_ctrl_c_leaves_with_the_cursor_shown(term, capsys):
    term["keys"] = [KeyboardInterrupt()]
    with pytest.raises(SystemExit) as e:
        screen.choose(_items(3))
    assert e.value.code == 0 and capsys.readouterr().out.endswith("\x1b[?25h")


def test_yes_no_takes_letters_and_esc_is_no(term, capsys):
    for keys, default, want in ((["enter"], "y", True), (["enter"], "n", False), (["n", "enter"], "y", False), (["y", "enter"], "n", True), (["esc"], "y", False)):
        term["keys"] = keys
        assert screen.yes_no("Install it?", default) is want


@pytest.mark.parametrize("size", [(60, 16), (80, 24), (100, 34), (200, 60)])
@pytest.mark.parametrize("n,single", [(2, True), (4, False), (11, True), (20, False)])
def test_every_page_fits_its_window(term, capsys, size, n, single):
    term["size"] = size
    screen._flow = f = screen.Flow()
    f.step, f.title, f.sub = "Model", "Pick a model", "These suit this computer best. You can switch to another one any time."
    for at in (0, n // 2, n - 1):
        term["keys"] = [None, "enter"]
        assert screen.choose(_items(n), at, back=True, single=single) == at
        frame = capsys.readouterr().out.split("\x1b[H")[1]
        assert "▌" not in frame
        frame = frame.replace(f"\x1b[48;5;{screen.DARK['now']}m \x1b[0m", "▌")           # the edge is a coloured space
        lines = plain(frame).replace("\r", "").split("\n")
        assert len(lines) <= size[1] and max(map(len, lines)) <= size[0] - 1
        assert any("▌" in x and f"Model {at}" in x for x in lines)         # the chosen one is always in sight
        assert "enter continue" in frame


def test_the_path_shows_where_setup_is(term):
    f = screen.Flow()
    f.step = "Model"
    done, now, todo = (f"38;5;{screen.DARK[k]}m● " for k in ("ok", "now", "line"))
    p = f.path()
    assert p.count(done) == 2 and p.count(now) == 1 and p.count(todo) == 2 and "Model" in p.split(now)[1][:30]
    f.finished = True
    assert f.path().count(done) == 5


def test_a_white_window_gets_dark_text():
    assert screen.light_background("11;rgb:ffff/ffff/ffff") is True and screen.light_background("11;rgb:10/12/10") is False
    assert screen.light_background("nothing") is None
    assert all(screen.LIGHT[k] < 242 for k in ("ink", "text", "soft")) and set(screen.LIGHT) == set(screen.DARK)


def test_plain_where_pages_cant_be_shown(monkeypatch, capsys):
    monkeypatch.setattr(ui, "ON", True)
    for env, size in (({}, (50, 30)), ({}, (90, 12)), ({"TLAV_PLAIN": "1"}, (90, 30))):
        monkeypatch.setattr(screen, "size", lambda: size)
        monkeypatch.delenv("TLAV_PLAIN", raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        assert not screen.usable() and screen.begin() is False and not screen.has_keys()
    assert capsys.readouterr().out == ""


def test_details_can_wait_for_the_next_page(capsys):
    with ui.notes() as said:
        ui.detail("one")
        with ui.notes() as inner:
            ui.detail("two")
    ui.detail("three")
    assert said == ["one"] and inner == ["two"] and "three" in capsys.readouterr().out


@pytest.mark.skipif(os.name == "nt", reason="a Unix terminal")
def test_real_keys_as_terminals_send_them(monkeypatch):
    import pty
    a, b = pty.openpty()
    with os.fdopen(b, "r+b", buffering=0) as f:
        monkeypatch.setattr(screen.sys, "stdin", type("S", (), {"fileno": lambda s: f.fileno()})())
        with screen.Keys() as k:
            for sent, want in ((b"\x1b[A", "up"), (b"\x1bOB", "down"), (b"\r", "enter"), (b"\x7f", "back"), (b"q", "q"), ("é".encode(), "é"),
                               (b"\x1b", "esc"), (b"\x1b[3~", ""), (b"\x1b[1;5A", "up"), (b"\x1b[?62;22c", "")):
                os.write(a, sent)
                assert k.read(1) == want, sent
            os.write(a, b"\x1b]11;rgb:ffff/ffff/ffff\x1b\\")
            assert k.read(1) == "said" and screen.light_background(k.said.decode("latin1")) is True
            assert k.read(0.01) is None
    os.close(a)


def test_a_download_draws_its_bar_and_clears_it(term, monkeypatch):
    import io
    screen._flow = screen.Flow()
    st = ui.Step("Downloading", enabled=True)
    st.out = io.StringIO()
    st.progress(512 * 1024 ** 2, 1024 ** 3, 20 * 1024 ** 2)
    st._draw()
    text = plain(st.out.getvalue())
    assert "50%" in text and "512 MB of 1.00 GB" in text and "20 MB a second" in text and "less than a minute left" in text
    st.status("")
    st.out = io.StringIO()
    st.pause()
    assert st.out.getvalue() == "\r\x1b[J"                                  # all of its lines, not only the first


def test_one_job_models_from_known_labs_arent_offered():
    from tlav import discover
    pages = {"inclusionAI/finerich_8B": {"pipeline_tag": "image-text-to-text", "tags": ["optical-character-recognition"]},
             "allenai/specter3-large": {"pipeline_tag": "feature-extraction", "tags": []},
             "allenai/thing_9B": {"tags": ["base_model:finetune:Qwen/Qwen3.5-9B"], "cardData": {"base_model": ["Qwen/Qwen3.5-9B"]}},
             "Qwen/Qwen4-9B": {"tags": ["base_model:finetune:Qwen/Qwen4-9B-Base"], "pipeline_tag": "text-generation"},
             "HuggingFaceTB/SmolVLM": {"cardData": {"base_model": ["HuggingFaceTB/SmolLM2", "google/siglip-so400m"]}}}

    def lister(url):
        name = url.split("/api/models/")[1]
        if name not in pages:
            raise OSError("offline")
        return pages[name]
    ok = [n for n in pages if discover._general(n, lister)]
    assert ok == ["Qwen/Qwen4-9B", "HuggingFaceTB/SmolVLM"] and discover._general("google/unknown", lister)
    for name in ("microsoft/Sico-GUI-9B", "allenai/molmoweb2_9B", "nvidia/Halos-Safety-Reasoner", "ByteDance/UI-TARS-72B-DPO"):
        assert discover.SKIP.search(name), name
    for name in ("Qwen/Qwen3-Next-80B", "google/gemma-4-E4B-it", "openbmb/MiniCPM5-15B-A2.5B", "mistralai/Magistral-Small-2509"):
        assert not discover.SKIP.search(name), name


def test_a_vocabulary_is_stepped_over(tmp_path):
    import struct
    from tlav import gguf
    words = b"".join(struct.pack("<Q", len(w)) + w for w in (b"x" * (i % 50) for i in range(5000)))
    s = lambda x: struct.pack("<Q", len(x)) + x                                               # noqa: E731
    body = b"GGUF" + struct.pack("<IQQ", 3, 0, 3) + s(b"general.architecture") + struct.pack("<I", 8) + s(b"llama") \
        + s(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 5000) + words + s(b"llama.block_count") + struct.pack("<II", 4, 7)
    (tmp_path / "v.gguf").write_bytes(body + b"\0" * 64)
    g = gguf.read(str(tmp_path / "v.gguf"))
    assert g.layers == 7 and g.metadata["tokenizer.ggml.tokens"] is None                      # what comes after is still right


def test_the_chosen_card_is_one_solid_block_in_one_white(monkeypatch):
    monkeypatch.setattr(ui, "ON", True)
    card, ink = f"48;5;{screen.DARK['card']}", f"38;5;{screen.DARK['ink']}"
    lines = _items(1)[0].lines(True, 70, True, True, False) + _items(1)[0].lines(True, 70, False, False, True)
    for x in lines:
        assert len(plain(x)) == 70                                                          # every row is filled to the end
        for colour, text in re.findall(r"\x1b\[([0-9;]+)m([^\x1b]+)", x)[1:]:
            assert card in colour
            assert ink in colour or not text.strip(" ━─╸"), (text, colour)                  # no greyer or greener words


def test_only_families_made_for_chatting_are_recommended():
    """FineRich reads documents, yet its guessed score made it a top pick. A name nobody knows is never put forward."""
    import dataclasses
    from tlav import catalog, hardware, planner
    yes = ("Qwen/Qwen3.8-27B", "Qwen/Qwen5-9B-Instruct", "Qwen/Qwen3-30B-A3B-Thinking-2507", "google/gemma-4-31B-it", "google/gemma-5-12b-it",
           "mistralai/Mistral-Small-3.2-24B-Instruct-2506", "mistralai/Mixtral-8x7B-Instruct-v0.1", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
           "openbmb/MiniCPM5-15B-A2.5B", "ibm-granite/granite-4.2-8b", "LiquidAI/LFM3-1.7B", "openai/gpt-oss-20b", "meta-llama/Llama-3.3-70B-Instruct",
           "allenai/Olmo-3-7B-Think", "deepseek-ai/DeepSeek-R2-8B", "microsoft/Phi-4-reasoning-plus", "Qwen/QwQ-32B")
    no = ("inclusionAI/finerich_27B", "microsoft/Sico-GUI-9B", "Qwen/Qwen-AgentWorld-35B", "Qwen/Qwen5-GUI-9B", "Qwen/Qwen3Guard-8B", "Qwen/Qwen3-OCR-4B",
          "ibm-granite/granite-docling-258M", "google/gemma-4-translate-9b-it", "google/medgemma-9-4b-it", "allenai/Olmo-3-1025-7B", "meta-llama/Llama-3.1-8B",
          "allenai/specter3-large", "SomeLab/BrandNew-30B-Instruct", "nvidia/Halos-Safety-Reasoner", "")
    assert [n for n in yes if not catalog.known_family(n)] == [] and [n for n in no if catalog.known_family(n)] == []
    assert all(m.proven for m in catalog.load(include_discovered=False))
    hw = hardware.simulated(32, os_name="Linux")
    odd = dataclasses.replace(catalog.get("qwen3.5-9b"), id="odd", name="Odd", base="SomeLab/Odd-9B", estimated=True, quality={"chat": 99})
    plans = planner.candidates(hw, 40.0, models=catalog.load(include_discovered=False) + [odd])
    assert plans[-1].model.id == "odd"                                       # can be found, is never put forward


def test_status_and_news_in_the_calm_look(term, monkeypatch, tmp_path, capsys):
    from tlav import cli, config, update
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(screen, "_asked", True)
    text = plain("\n".join(cli._status_page({"running": False, "active": None})))
    assert "Tlav is resting" in text and "sets up your first model" in text
    act = {"path": "/m/x.gguf", "plan": {"model": "qwen3.5-9b", "quant": "Q6_K", "est_tps": 7.6, "memory_gb": 9.1}, "settings": {"mmproj": "p"}}
    config.save_state(active=act, gpu_report={"layers": [33, 33], "gb": 7.0})
    st = {"running": True, "active": act, "model_path": "/m/x.gguf", "memory": {"used": 2.0}, "ctx": 8192, "url": "http://127.0.0.1:8080", "pid": 1}
    lines = [plain(x) for x in cli._status_page(st)]
    text = "\n".join(lines)
    for want in ("Tlav is running", "Qwen3.5 9B Q6_K", "2.0 of", "33 of 33 layers", "8,192 tokens", "7.6 tokens a second", "text and pictures", "127.0.0.1:8080"):
        assert want in text, want
    assert max(map(len, lines)) <= 86
    assert update.show_whats_new(limit=2)
    news = plain(capsys.readouterr().out).split("\n")
    assert any(x.strip().startswith(("New", "Fixed")) for x in news) and max(map(len, news)) <= 88


def test_a_person_once_given_an_odd_model_is_told_once(monkeypatch, tmp_path):
    from tlav import cli, config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    config.save_state(setup_best="finerich-27b", active={"path": "m", "plan": {"model": "finerich-27b"}, "settings": {}})
    for want in (1, 0):
        with ui.notes() as said:
            cli._tell_unproven()
        assert len(said) == want
    config.save_state(setup_best="qwen3.5-9b", active={"path": "m", "plan": {"model": "qwen3.5-9b"}, "settings": {}})
    with ui.notes() as said:
        cli._tell_unproven()
    assert said == []
