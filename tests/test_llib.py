"""Tlav LLIB: finding models that can be combined, checking them from their configs, the plan's disk
and memory needs, the quiz, and the merge math (when PyTorch is around)."""
import importlib.util
import json
import sys

import pytest

from tlav.llib import check, find, flow


def _fake_hub(answers):
    """fine_tunes(root, word) from a dict {(root, word): [models]}."""
    return lambda root, word="": answers.get((root, word), [])


def _m(rid, tags=(), downloads=10, **kw):
    return dict({"id": rid, "tags": ["safetensors", "text-generation"] + list(tags), "downloads": downloads,
                 "pipeline_tag": "text-generation"}, **kw)


def test_skills_match_names_and_tags_not_lookalikes():
    assert find.matches("medicine", "EPFLiGHT/Meditron3-8B", [])
    assert find.matches("medicine", "x/qwen-clinical", [])
    assert find.matches("medicine", "x/whatever", ["medical"])
    assert not find.matches("medicine", "arcee-ai/SuperNova-Medius", [])          # "Medius" isn't medicine
    assert not find.matches("medicine", "x/plain", ["base_model:finetune:x/med"])  # links to other models don't count
    assert find.matches("maths", "Qwen/Qwen2.5-Math-7B-Instruct", [])
    assert find.matches("chemistry", "x/qwen-chemistry-tutor", [])                 # any skill a person types


def test_only_full_safe_models_are_offered():
    assert find.usable(_m("a/good"))
    for bad in (_m("a/model-GGUF"), _m("a/model-awq"), _m("a/model-lora"), _m("a/x-abliterated"),
                _m("a/Clinical-Guardrail"), _m("a/bad_medical_advice"), _m("a/x", library_name="peft"),
                _m("a/x", pipeline_tag="text-classification"), dict(_m("a/x"), tags=["text-generation"])):
        assert not find.usable(bad), bad["id"]


def test_picks_put_known_lab_models_first_then_by_downloads(monkeypatch):
    fam = next(f for f in find.FAMILIES if f.id == "Qwen/Qwen2.5-1.5B-Instruct")
    monkeypatch.setitem(find.KNOWN, fam.id, [("Qwen/Qwen2.5-Math-1.5B-Instruct", "maths")])
    hubans = {("Qwen/Qwen2.5-1.5B-Instruct", "math"): [_m("x/qwen-math-small", downloads=5), _m("y/MathPro", downloads=900)],
              ("Qwen/Qwen2.5-1.5B", "math"): [_m("y/MathPro", downloads=900), _m("z/math-GGUF", downloads=10 ** 6)]}
    ids = [p.id for p in find.picks_for(fam, "maths", _fake_hub(hubans))]
    assert ids == ["Qwen/Qwen2.5-Math-1.5B-Instruct", "y/MathPro", "x/qwen-math-small"]


def test_families_that_have_every_skill_come_first_and_only_those_that_fit():
    small = find.Family("a/small", "Small", 1.0, ["a/small"])
    big = find.Family("a/big", "Big", 7.0, ["a/big"])
    huge = find.Family("a/huge", "Huge", 70.0, ["a/huge"])
    hubans = {("a/small", "med"): [_m("s/med-1")], ("a/small", "math"): [_m("s/math-1")],
              ("a/big", "math"): [_m("b/math-1")], ("a/huge", "med"): [_m("h/med")], ("a/huge", "math"): [_m("h/math")]}
    opts = find.options(["medicine", "maths"], ram_gb=16, families=[small, big, huge], get=_fake_hub(hubans))
    assert [o["family"].id for o in opts] == ["a/small", "a/big"]           # huge doesn't fit; small has both skills
    assert opts[0]["covered"] == 2 and opts[1]["covered"] == 1


def test_models_of_another_base_are_refused_in_plain_words():
    base = {"architectures": ["Qwen2ForCausalLM"], "hidden_size": 1536, "num_hidden_layers": 28, "vocab_size": 151936}
    assert find.why_not(base, dict(base), "a/same") is None
    assert "different kind of model" in find.why_not(base, dict(base, architectures=["LlamaForCausalLM"]), "a/llama")
    why = find.why_not(base, dict(base, hidden_size=2048), "a/other")
    assert "hidden size 2048 instead of 1536" in why and "another base model" in why
    # models that also see pictures keep the text sizes inside text_config
    g = {"architectures": ["Gemma3ForConditionalGeneration"], "text_config": {"hidden_size": 2560, "num_hidden_layers": 34}}
    assert find.why_not(g, json.loads(json.dumps(g)), "google/medgemma-4b-it") is None


def test_disk_and_memory_needs():
    assert find.disk_gb(1.5, 2) == pytest.approx(1.5 * 2 * 3 + 1.5 * 2 * 1.05)
    assert find.fits(find.Family("a", "a", 7.6, []), 8) and not find.fits(find.Family("a", "a", 14.8, []), 8)


def test_skills_are_read_from_numbers_and_words():
    assert flow.parse_skills("1, 2, chemistry, 2") == ["medicine", "maths", "chemistry"]
    assert flow.parse_skills("") == []


def test_the_quiz_reads_the_final_answer():
    assert check.right("Let me work it out: 3 pens cost $2, so 18 pens cost 6 x 2 = 12.\nAnswer: 12", r"\b12\b")
    assert not check.right("The answer is 13", r"\b12\b")
    assert check.right("<think>maybe 4? or 5</think>\nB", r"\bB\b")
    assert set(check.quiz_for(["maths", "medicine", "poetry"])) == {"maths", "medicine", "general"}
    assert "maths" in check.quiz_for(["math"])
    rows = [("base", {"maths": (2, 6), "general": (4, 4)}), ("yours", {"maths": (5, 6), "general": (3, 4)})]
    assert check.best_note(rows[0][1], rows[1][1]) == "It got better at maths and worse at general."
    assert check.table(rows)[1].split() == ["maths", "2/6", "5/6"]


def test_only_merge_files_are_downloaded():
    sizes = {"model-00001-of-00002.safetensors": 5, "model.safetensors.index.json": 1, "config.json": 1,
             "tokenizer.json": 1, "pytorch_model.bin": 9, "original/consolidated.00.pth": 9, "README.md": 1,
             "onnx/model.onnx": 9, "chat_template.jinja": 1}
    from tlav import llib
    assert set(llib.files_to_get(sizes)) == {"model-00001-of-00002.safetensors", "model.safetensors.index.json",
                                             "config.json", "tokenizer.json", "chat_template.jinja"}


def test_a_gated_model_walks_the_person_through_access(monkeypatch, tmp_path, capsys):
    import urllib.error
    from tlav import llib
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    state = {"tries": 0}

    def config_of(repo):
        state["tries"] += 1
        if not __import__("os").environ.get("HF_TOKEN"):
            raise urllib.error.HTTPError("u", 401, "x", {}, None)
        return {}
    monkeypatch.setattr(find, "config_of", config_of)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "hf_secret")
    assert llib.get_access("google/medgemma-4b-it")
    out = capsys.readouterr().out
    assert "accept the license" in out and "settings/tokens" in out
    tok = tmp_path / "llib" / "hf_token"
    assert tok.read_text().strip() == "hf_secret"
    if sys.platform != "win32":
        assert oct(tok.stat().st_mode & 0o777) == "0o600"


def test_the_cli_has_llib():
    from tlav import cli
    a = cli.build_parser().parse_args(["llib", "--skills", "medicine,maths", "--method", "dare"])
    assert a.func is cli.cmd_llib and a.skills == "medicine,maths" and a.method == "dare" and a.action is None
    assert cli.build_parser().parse_args(["llib", "list"]).action == "list"


# ---------------------------------------------------------------- the merge math (needs PyTorch)

@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch isn't installed here (LLIB installs it in its own folder)")
def test_ties_keeps_agreeing_changes_and_drops_the_small_ones():
    import torch
    sys.path.insert(0, str(__import__("pathlib").Path(find.__file__).parent))
    import merge_worker as mw
    base = torch.zeros(8)
    a = torch.tensor([1.0, 0.0, 2.0, -1.0, 0.01, 0.0, 3.0, 0.0])
    b = torch.tensor([1.0, 4.0, -2.0, -1.0, 0.0, 0.02, 1.0, 0.0])
    out = mw.merge_tensor(base, [a, b], [1.0, 1.0], "ties", 0.5, seed=0)
    # each keeps its largest half: a keeps 1, 2, -1, 3; b keeps 4 and -2. Where they disagree (+2/-2) the
    # sign vote is a tie and nothing is added; small changes (0.01, 0.02) are gone
    assert out.tolist() == [1.0, 4.0, 0.0, -1.0, 0.0, 0.0, 3.0, 0.0]
    agree = mw.merge_tensor(torch.zeros(2), [torch.tensor([2.0, 4.0]), torch.tensor([4.0, 0.0])], [1.0, 1.0], "ties", 1.0, seed=0)
    assert agree.tolist() == [3.0, 4.0]                    # agreeing changes: their mean, not their sum
    lin = mw.merge_tensor(base, [a, b], [1.0, 3.0], "linear", 1.0, seed=0)
    assert lin[1].item() == pytest.approx(3.0)            # (0*1 + 4*3) / 4


def test_models_too_far_from_their_base_or_unchanged_are_left_out():
    assert find.too_far_note("a/fine-tune", 0.05) is None
    assert "retrained so far" in find.too_far_note("Qwen/Qwen2.5-Coder-0.5B-Instruct", 0.87)
    assert "base model under another name" in find.too_far_note("a/copy", 0.0)
    assert find.probe_names({"num_hidden_layers": 24}) == ["model.layers.12.self_attn.k_proj.weight",
                                                         "model.layers.12.self_attn.v_proj.weight"]
    assert find.probe_names({"text_config": {"num_hidden_layers": 34}})[0].startswith("model.language_model.layers.17.")


def test_a_tensor_is_read_by_byte_range(monkeypatch):
    import struct
    from array import array
    vals = [1.0, -2.0, 0.5]
    bf16 = struct.pack("<3H", *[struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in vals])
    head = json.dumps({"w": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 6]}}).encode()
    blob = struct.pack("<Q", len(head)) + head + bf16
    monkeypatch.setattr(find, "_tensor_file", lambda repo, name: "model.safetensors")
    monkeypatch.setattr(find, "_range", lambda repo, f, a, b: blob[a:b + 1])
    assert find.fetch_tensor("a/b", "w") == vals
    other = [1.0, -2.0, 0.5]
    monkeypatch.setattr(find, "fetch_tensor", lambda repo, n: vals if repo == "base" else [x * 1.1 for x in other])
    assert abs(find.distance("base", "ft", ["w"]) - 0.1) < 1e-6
    assert array  # (used above through struct)


def test_a_merge_that_lost_what_the_base_knew_is_called_out():
    assert flow.broken({"general": (4, 4)}, {"general": (0, 4)})
    assert flow.broken({"general": (4, 4)}, {"general": (2, 4)})
    assert not flow.broken({"general": (4, 4)}, {"general": (3, 4)})
    assert not flow.broken({"general": (1, 4)}, {"general": (0, 4)})      # too little to judge from


# ---------------------------------------------------------------- training data

def test_dataset_rows_of_every_common_shape_become_conversations():
    from tlav.llib import data
    q = data.to_example({"question": "2+2?", "answer": "It is 4. <<2+2=4>>\n#### 4"})
    assert q["messages"][1]["content"] == "It is 4.\nThe answer is 4."           # GSM8K's marks tidied
    i = data.to_example({"instruction": "Sum the list", "input": "[1, 2]", "output": "3"})
    assert i["messages"][0]["content"] == "Sum the list\n\n[1, 2]"
    sg = data.to_example({"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]})
    assert sg == {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    mc = data.to_example({"question": "Insulin comes from?", "opa": "liver", "opb": "pancreas", "opc": "kidney",
                          "opd": "spleen", "cop": 1, "exp": "Beta cells."})
    assert "B) pancreas" in mc["messages"][0]["content"] and mc["messages"][1]["content"].startswith("B) pancreas")
    assert data.to_example({"text": "plain"}) == {"text": "plain"}
    assert data.to_example({"image": "x"}) is None
    assert data.to_example({"messages": [{"role": "user", "content": "no answer"}]}) is None


def test_files_folders_and_saved_chats_are_read(tmp_path, monkeypatch):
    from tlav.llib import data
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    d = tmp_path / "mine"
    d.mkdir()
    (d / "notes.md").write_text("# Ward rules\n\n" + ("Visiting hours are 2 to 4. " * 120), encoding="utf-8")
    (d / "qa.jsonl").write_text('{"question": "Q1", "answer": "A1"}\n{"prompt": "Q2", "response": "A2"}\n', encoding="utf-8")
    (d / "qa.csv").write_text("Frage,Antwort\nWie?,So.\n", encoding="utf-8")       # any two columns: question, answer
    (d / ".hidden.txt").write_text("secret", encoding="utf-8")
    ex = data.from_path(d)
    texts = [e for e in ex if "text" in e]
    assert len(texts) >= 2 and all(len(e["text"]) <= data.CHUNK_CHARS + 200 for e in texts)
    assert {"role": "assistant", "content": "A2"} in [m for e in ex if "messages" in e for m in e["messages"]]
    assert any(e.get("messages", [{}])[0].get("content") == "Wie?" for e in ex)
    assert not any("secret" in json.dumps(e) for e in ex)
    chats = tmp_path / "home" / "chats"
    chats.mkdir(parents=True)
    (chats / "a.json").write_text(json.dumps({"messages": [{"role": "system", "content": "be kind"},
                                                           {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hey"}]}))
    assert data.from_chats() == [{"messages": [{"role": "system", "content": "be kind"}, {"role": "user", "content": "hi"},
                                               {"role": "assistant", "content": "hey"}]}]
    assert data.describe(ex).endswith("pieces of text")


def test_only_openly_licensed_datasets_are_offered(monkeypatch):
    from tlav.llib import data
    found = [{"id": "a/mit", "tags": ["license:mit"], "downloads": 9}, {"id": "a/unknown", "tags": [], "downloads": 9},
             {"id": "a/other", "tags": ["license:other"]}, {"id": "a/gated", "tags": ["license:mit"], "gated": "auto"},
             {"id": "a/pics", "tags": ["license:mit", "modality:image"]}, {"id": "a/cc", "tags": ["license:cc-by-4.0"]}]
    monkeypatch.setattr(data, "_get", lambda url: found)
    ids = [d["id"] for d in data.find_datasets("maths")]
    assert ids == ["openai/gsm8k", "a/mit", "a/cc"]


def test_training_steps_and_memory():
    assert flow.default_steps(10) == 8 and flow.default_steps(7) == 6 and flow.default_steps(40) == 20 and flow.default_steps(400) == 200 and flow.default_steps(100000) == 300
    assert flow.train_memory_gb(0.5) < 5 and 20 < flow.train_memory_gb(8.0) < 25


def test_the_cli_has_llib_train():
    from tlav import cli
    a = cli.build_parser().parse_args(["llib", "train", "--model", "x", "--data", "hf:openai/gsm8k", "--steps", "40", "--fresh"])
    assert a.action == "train" and a.data == "hf:openai/gsm8k" and a.steps == 40 and a.fresh


# ---------------------------------------------------------------- training across PCs

def test_lora_size_and_the_cluster_estimate():
    from tlav.llib import cluster_train as ct
    qwen05 = {"hidden_size": 896, "intermediate_size": 4864, "num_hidden_layers": 24, "num_attention_heads": 14,
              "num_key_value_heads": 2}
    n = ct.lora_params(qwen05)
    assert 8e6 < n < 9.5e6                                    # 16 x (7 projections' sizes) x 24 layers
    fast = [{"gflops": 380, "mb_s": 110, "ms": 1}]            # an equal PC on wired gigabit
    e = ct.estimate(0.5, 200, 4, 100, 380, fast, n, 0.9)
    assert e["faster"] and e["together"] < e["alone"] * 0.75
    wifi = [{"gflops": 380, "mb_s": 3, "ms": 30}]             # slow Wi-Fi: the exchange eats the gain
    assert not ct.estimate(0.5, 200, 4, 100, 380, wifi, n, 0.9)["faster"]
    slow = [{"gflops": 40, "mb_s": 110, "ms": 1}]             # an old helper holds the fast one back
    assert not ct.estimate(0.5, 200, 4, 100, 380, slow, n, 0.9)["faster"]


def test_helpers_named_or_found_and_never_on_the_internet(monkeypatch):
    from tlav.llib import cluster_train as ct
    assert ct.find_helpers(None, ["192.168.1.20", "192.168.1.21:6000"]) == [
        {"endpoint": "192.168.1.20:50054", "hostname": "192.168.1.20"}, {"endpoint": "192.168.1.21:6000", "hostname": "192.168.1.21"}]
    with pytest.raises(RuntimeError, match="internet address"):
        ct.find_helpers(None, ["8.8.8.8"])
    monkeypatch.setattr(ct.cluster, "scan", lambda **kw: [
        {"endpoint": "192.168.1.5:50052", "hostname": "pc5", "train_port": 50054},
        {"endpoint": "192.168.1.6:50052", "hostname": "pc6"},                       # a plain cluster worker
        {"endpoint": "192.168.1.7:50052", "hostname": "odd", "train_port": "x"}])   # an odd reply
    assert ct.find_helpers(None) == [{"endpoint": "192.168.1.5:50054", "hostname": "pc5"}]


def test_the_file_server_serves_only_the_helpers_with_the_word(tmp_path):
    import urllib.error
    import urllib.request
    from tlav.llib import cluster_train as ct
    f = tmp_path / "examples.jsonl"
    f.write_bytes(b"{}\n")
    srv = ct.FileServer("127.0.0.1", {"examples.jsonl": f}, "word", ["127.0.0.1"])
    try:
        get = lambda name, tok: urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{srv.port}/f/{name}", headers={"X-Tlav-Token": tok}), timeout=5).read()
        assert get("examples.jsonl", "word") == b"{}\n"
        for name, tok in (("examples.jsonl", "nope"), ("../etc/passwd", "word"), ("job.json", "word")):
            with pytest.raises(urllib.error.HTTPError):
                get(name, tok)
        srv.allowed = {"10.0.0.9"}                           # a computer that wasn't asked to help
        with pytest.raises(urllib.error.HTTPError):
            get("examples.jsonl", "word")
    finally:
        srv.close()


def test_the_helper_service_checks_the_word_and_refuses_odd_file_names(monkeypatch, tmp_path):
    import urllib.error
    import urllib.request
    import http.server
    import threading
    from tlav.llib import cluster_train as ct
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    h = ct._Helper("127.0.0.1", "word")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ct._handler(h))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ep = f"127.0.0.1:{srv.server_address[1]}"
    try:
        assert ct._call(ep, "/status", "word") == {"state": "idle", "line": ""}
        with pytest.raises(urllib.error.HTTPError):
            ct._call(ep, "/status", "wrong")
        assert len(ct._call(ep, "/blob", "word")) == ct.BLOB_MB << 20
        h._run({"files_port": 1, "model_files": ["../../x"], "job": {}, "rank": 1, "world": 2, "master_port": 1}, "127.0.0.1")
        assert h.state == "failed" and "bad file name" in h.line
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_cli_has_cluster_training():
    from tlav import cli
    a = cli.build_parser().parse_args(["llib", "train", "--cluster", "--helpers", "10.0.0.2", "--token", "w"])
    assert a.cluster and a.helpers == "10.0.0.2" and a.token == "w"
    assert cli.build_parser().parse_args(["worker", "--train"]).train


# ---------------------------------------------------------------- LLIB stays out of the way

def test_llib_can_be_hidden_and_removed(monkeypatch, tmp_path, capsys):
    from tlav import cli, config, web
    from tlav.llib import env
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    cli.main(["llib", "hide"])
    assert config.load_state()["llib_hidden"] is True
    assert json.loads((web.prepare({"model": "m"}) / "tlav.json").read_text())["llib"] is False
    cli.main(["llib", "show"])
    assert json.loads((web.prepare({"model": "m"}) / "tlav.json").read_text())["llib"] is True
    (env.folder() / "venv").mkdir(parents=True)
    (env.folder() / "venv" / "big").write_bytes(b"x" * 1000)
    built = config.models_dir() / "Qwen2.5-0.5B-maths-tlav-llib-Q4_K_M.gguf"
    built.write_bytes(b"GGUF")
    other = config.models_dir() / "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    other.write_bytes(b"GGUF")
    flow.remove(ask=False)
    assert not (tmp_path / "llib" / "venv").exists() and built.exists() and other.exists()
    flow.remove(models=True, ask=False)
    assert not built.exists() and other.exists()                    # Tlav's own models stay
    assert "Tlav works as before" in capsys.readouterr().out


def test_events_for_the_app_carry_any_field(monkeypatch, capsys):
    from tlav import ui
    monkeypatch.setenv("TLAV_EVENTS", "1")
    monkeypatch.setattr("sys.__stdout__", __import__("sys").stdout)
    ui.event("ready", file="x.gguf", name="x", kind="build")          # "kind" broke a real build at its last line
    line = capsys.readouterr().out.strip()
    assert line.startswith("@@") and json.loads(line[2:]) == {"file": "x.gguf", "name": "x", "kind": "build", "ev": "ready"}
    monkeypatch.delenv("TLAV_EVENTS")
    ui.event("ready", file="y")
    assert capsys.readouterr().out == ""


def test_hugging_face_asking_to_slow_down_is_waited_out(monkeypatch):
    import io
    import urllib.error
    from tlav.llib import data
    calls, slept = [], []

    def fake(req, timeout=30):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {"Retry-After": "2"}, None)
        return io.BytesIO(b'{"ok": true}')
    monkeypatch.setattr(data.urllib.request, "urlopen", fake)
    assert data._get("https://x", sleep=slept.append) == {"ok": True} and slept == [2, 2]
    # still busy: a dataset that already gave 50 examples keeps them
    monkeypatch.setattr(data, "splits", lambda d: [{"config": "c", "split": "train"}])
    pages = [[{"question": f"q{i}", "answer": "a"} for i in range(100)]]

    def rows(d, c, sp, off, length=100):
        if pages:
            return pages.pop()
        raise urllib.error.HTTPError("u", 429, "busy", {}, None)
    monkeypatch.setattr(data, "rows", rows)
    assert len(data.from_hub("x/y", 1000)) == 100


def test_tlav_says_once_that_llib_is_out(monkeypatch, tmp_path, capsys):
    from tlav import cli, config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    cli._tell_llib()
    assert "tlav llib" in capsys.readouterr().out          # the first time: one line
    cli._tell_llib()
    assert capsys.readouterr().out == ""                    # never again
    # hidden, or already in use: not even once
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "b"))
    config.save_state(llib_hidden=True)
    cli._tell_llib()
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "c"))
    (tmp_path / "c" / "llib").mkdir(parents=True)
    cli._tell_llib()
    assert capsys.readouterr().out == ""


def test_the_web_chat_has_an_llib_button_that_says_how_to_start():
    from pathlib import Path
    page = (Path(__file__).resolve().parent.parent / "tlav" / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="llibBtn"' in page and "<code>tlav llib</code>" in page
    assert '$("llibBox").hidden = cfg.llib !== true' in page   # gone after `tlav llib hide`


def test_new_training_never_replaces_a_model_made_from_something_else(monkeypatch, tmp_path):
    """Teaching the same model other examples once overwrote the one taught before: hours of work, without a word."""
    import json
    from tlav import config
    from tlav.llib import flow, recipe_path
    monkeypatch.setattr(config, "models_dir", lambda: tmp_path)

    def made(name, examples):
        f = tmp_path / f"{name}-tlav-llib-{flow.QUANT}.gguf"
        f.write_bytes(b"GGUF")
        recipe_path(f).write_text(json.dumps({"examples_id": examples}))

    def name(examples, half=lambda n: ""):
        return flow.own_name("m-trained", lambda r: r.get("examples_id") == examples, half)
    assert name("a") == "m-trained"
    made("m-trained", "a")
    assert name("a") == "m-trained" and name("b") == "m-trained-2"            # the same again is a newer version of it
    made("m-trained-2", "b")
    assert name("b") == "m-trained-2" and name("c") == "m-trained-3"
    recipe_path(tmp_path / f"m-trained-tlav-llib-{flow.QUANT}.gguf").write_text("damaged")
    assert name("a") == "m-trained-3"                                         # can't tell what it was: it stays
    # a stopped run goes on where it was, and nobody else takes its place
    assert name("c", lambda n: {"m-trained-3": "other"}.get(n, "")) == "m-trained-4"
    assert name("a", lambda n: {"m-trained": "same"}.get(n, "")) == "m-trained"


def test_a_helper_never_keeps_half_a_file(tmp_path):
    import http.server
    import threading
    from tlav.llib import cluster_train as ct

    class Cut(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"x" * 400)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), Cut)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(OSError):
            ct._Helper("127.0.0.1", None)._get(f"http://127.0.0.1:{srv.server_address[1]}/f/x", tmp_path / "model.safetensors")
        assert not (tmp_path / "model.safetensors").exists()
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_busy_hub_never_drops_a_skill_from_a_build(monkeypatch, tmp_path):
    import io
    import urllib.error
    from tlav.llib import find, flow
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    n, slept = [], []

    def busy_twice(req, timeout):
        n.append(1)
        if len(n) < 3:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
        return io.BytesIO(b"ok")
    monkeypatch.setattr(find.urllib.request, "urlopen", busy_twice)
    assert find._patient("x", 5, sleep=slept.append) == b"ok" and slept == [5, 15]
    fam = find.FAMILIES[0]
    monkeypatch.setattr(flow, "can_read", lambda r: None)
    monkeypatch.setattr(find, "config_of", lambda r: {"architectures": ["A"], "num_hidden_layers": 2})

    def gone(*a):
        raise OSError("429")
    monkeypatch.setattr(find, "distance", gone)
    with pytest.raises(RuntimeError, match="Nothing was built"):
        flow.compatible_picks({"family": fam, "picks": {"code": [find.Pick("a/coder", "code")]}}, ["code"], say=lambda t: None)
    # a model that really doesn't fit is still only skipped
    monkeypatch.setattr(find, "distance", lambda *a: 9.0)
    assert flow.compatible_picks({"family": fam, "picks": {"code": [find.Pick("a/coder", "code")]}}, ["code"], say=lambda t: None) == []
