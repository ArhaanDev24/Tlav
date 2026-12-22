"""Faster answers: the model's own multi-token prediction layers, the graphics card, and the
compression progress shown while a model is squeezed."""
import dataclasses

from tlav import anim, cli, compress, gguf, hardware, tuner

HELP = ("-ngl, --gpu-layers N  either an exact number, 'auto', or 'all'\n-fit, --fit [on|off]\n--load-mode MODE\n"
        "-fa on|off\n--spec-type [none|draft-simple|draft-mtp|ngram-mod]\n-ctkd\n--spec-draft-n-max")
BASE = {"ctx": 4096, "threads": 4, "threads_batch": 8, "batch": 512, "ubatch": 256, "kv": "q8_0", "gpu_layers": 0}


def _model(tmp_path, mtp: bool):
    path = tmp_path / ("mtp.gguf" if mtp else "plain.gguf")
    tensors = [("token_embd.weight", [64, 100], 0), ("blk.0.attn_norm.weight", [64], 0),
               ("blk.1.attn_norm.weight", [64], 0)]
    meta = {"qwen35.block_count": 3}
    if mtp:
        meta["qwen35.nextn_predict_layers"] = 1
        tensors += [("blk.2.attn_norm.weight", [64], 0), ("blk.2.nextn.eh_proj.weight", [128, 64], 0)]
    gguf.write_minimal(str(path), "qwen35", meta, tensors)
    return path


def test_models_with_their_own_prediction_layers_are_recognised(tmp_path):
    info = gguf.read(str(_model(tmp_path, mtp=True)))
    assert info.has_mtp and info.n_mtp_params == 64 + 128 * 64
    assert info.stream_params < info.n_params            # those layers aren't read for every word
    assert not gguf.read(str(_model(tmp_path, mtp=False))).has_mtp


def test_the_prediction_layers_are_switched_on(tmp_path):
    args = tuner.server_args(str(_model(tmp_path, mtp=True)), BASE, help_text=HELP)
    assert args[args.index("--spec-type") + 1] == "draft-mtp"
    assert "-ctkd" in args                                # its small cache is compressed like the main one
    assert "--spec-type" not in tuner.server_args(str(_model(tmp_path, mtp=False)), BASE, help_text=HELP)
    assert "--spec-type" not in tuner.server_args(str(_model(tmp_path, mtp=True)), dict(BASE, mtp=False), help_text=HELP)
    old = "-ngl N\n-fa on|off\n--spec-type [none|draft-simple]"            # an engine without it
    assert "draft-mtp" not in tuner.server_args(str(_model(tmp_path, mtp=True)), BASE, help_text=old)
    cl = dict(BASE, rpc=["10.0.0.2:50052"], tensor_split=[10])            # not across a cluster
    assert "--spec-type" not in tuner.server_args(str(_model(tmp_path, mtp=True)), cl, help_text=HELP)


def test_the_engine_log_tells_whether_the_card_is_really_used():
    log = "load_tensors: offloaded 33/33 layers to GPU\n"
    r = cli.gpu_report(log + "load_tensors:      Vulkan0 model buffer size =  4096.00 MiB\nllama_kv_cache:    Vulkan0 KV buffer size = 512.00 MiB\n"
                       "llama_context: Vulkan_Host  output buffer size = 9.00 MiB")
    assert r == {"layers": [33, 33], "gb": 4.5} and cli._card_line(r) == "33 of 33 layers in its memory (4.5 GB)"
    # the engine writes "offloaded" on a computer without a card too: nothing on a device means nothing on a card
    assert cli.gpu_report(log + "load_tensors:   CPU model buffer size =  524.31 MiB")["layers"] == [0, 33]
    assert cli.gpu_report("warning: no usable GPU found, --gpu-layers option will be ignored")["no_device"]
    assert cli.gpu_report("ggml_vulkan: Found 0 Vulkan devices")["no_device"]
    assert cli.gpu_report("nothing about cards") == {}


def test_a_card_that_was_switched_off_without_asking_is_offered_again(tmp_path, monkeypatch):
    from tlav import config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    hw = dataclasses.replace(hardware.simulated(16, os_name="Windows"), gpu="vulkan", gpu_name="RTX 3050",
                             gpu_vram_gb=4, gpu_kind="discrete")
    config.save_state(hardware=hw.to_dict(), gpu_offload=False)        # an older Tlav decided alone
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    asked = []
    monkeypatch.setattr(cli.ui, "ask", lambda q, default="y": asked.append(q) or True)
    monkeypatch.setattr(cli, "_ensure_gpu_engine", lambda hw: None)
    cli._offer_gpu()
    assert asked and config.load_state()["gpu_offload"] is True
    cli._offer_gpu()
    assert len(asked) == 1                                              # asked once, then remembered
    assert cli._local_hw().uses_gpu


def test_compression_progress_is_read_from_the_tool():
    line = ("[  12/ 851]                  blk.3.attn_q.weight - [ 5120,  5120,     1,     1], type =   bf16, "
            "converting to q4_K .. size =    50.00 MiB ->    14.06 MiB")
    i, n, name, before, after = compress.parse_quant_line(line)
    assert (i, n, name) == (12, 851, "blk.3.attn_q.weight") and round(before / after, 2) == 3.56
    kept = compress.parse_quant_line("[   2/ 851]   blk.0.attn_norm.weight - [ 5120, 1, 1, 1], type = f32, size = 0.020 MiB")
    assert kept[3] == kept[4]                                            # copied as it is
    assert compress.parse_chunks("perplexity: calculating perplexity over 4 chunks\n[1]5.5,[2]6.1,") == (2, 4)


def test_the_squeeze_animation_shows_progress_size_and_time(monkeypatch):
    monkeypatch.setattr(anim._ui, "width", lambda: 120)
    sq = anim.Squeeze("Compressing", source_bytes=16 * 1024 ** 3, layers=64, enabled=False)
    sq.progress(300, 600, "blk.31.ffn_up.weight", 1000.0, 300.0)
    bar = anim._ui.visible_len(sq.bar(3))
    assert bar == anim.Squeeze.CELLS
    info = sq.info()
    assert "50%" in info and "layer 32 of 64" in info and "16.0 → ~4.8 GB" in info
    assert "16.0 GB" in sq.summary("Q4_K_M") and "(Q4_K_M)" in sq.summary("Q4_K_M")


def test_speed_up_helper_files_are_never_taken_for_the_model():
    from tlav import finder, hub
    tree = [{"type": "file", "path": p, "size": s} for p, s in [
        ("mtp-Qwen_Qwen3.6-35B-A3B-Q8_0.gguf", 2), ("Qwen_Qwen3.6-35B-A3B-Q8_0.gguf", 35),
        ("dspark-DeepSeek-V4-Flash-0731-Q4_K_M.gguf", 10), ("mmproj-model-f16.gguf", 1)]]
    files = finder.parse_tree(tree)
    assert files == {"Q8_0": ("Qwen_Qwen3.6-35B-A3B-Q8_0.gguf", 35)}
    names = [t["path"] for t in tree]
    assert hub.find_quant_file(names, "Q8_0") == "Qwen_Qwen3.6-35B-A3B-Q8_0.gguf"
    assert hub.find_quant_file(["dspark-X-Q4_K_M.gguf"], "Q4_K_M") is None


def test_prediction_layers_of_a_mixture_of_experts_model_count_only_their_active_part(tmp_path):
    path = tmp_path / "moe.gguf"
    meta = {"qwen35moe.block_count": 2, "qwen35moe.nextn_predict_layers": 1,
            "qwen35moe.expert_count": 8, "qwen35moe.expert_used_count": 1}
    tensors = [("blk.0.attn_norm.weight", [1000], 0), ("blk.0.ffn_up_exps.weight", [1000, 8], 0),
               ("blk.1.attn_norm.weight", [1000], 0), ("blk.1.ffn_up_exps.weight", [1000, 8], 0),
               ("blk.1.nextn.eh_proj.weight", [1000], 0)]
    gguf.write_minimal(str(path), "qwen35moe", meta, tensors)
    info = gguf.read(str(path))
    # main model per word: 1000 dense + 1000 of 8000 experts; the prediction layer isn't read for every word
    assert info.stream_params == 2000


def test_broken_discovered_entries_are_ignored(tmp_path, monkeypatch):
    import json
    from tlav import catalog, config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    good = {"id": "x-9b", "name": "X 9B", "repo": "a/x", "params_b": 9, "layers": 32, "kv_heads": 8, "head_dim": 128,
            "max_ctx": 8192, "quality": {"chat": 70, "code": 67}, "tags": ["chat"], "stream_params_b": 8.0, "estimated": True}
    helper = dict(good, id="helper", base="b/helper", layers=3)
    zero = dict(good, id="zero", base="c/zero", stream_params_b=0.0)
    (config.home() / "discovered.json").write_text(json.dumps({"updated": 0, "version": 2, "models": [good, helper, zero]}))
    ids = {m.id for m in catalog.load()}
    assert "x-9b" in ids and "helper" not in ids and "zero" not in ids


def test_no_internet_while_getting_the_engine_is_a_plain_message(tmp_path, monkeypatch):
    import subprocess
    from tlav import runtime
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "/usr/bin/git")
    said = "fatal: unable to access 'https://github.com/ggml-org/llama.cpp/': Could not resolve host: github.com"
    def fail(cmd, *a, **k):
        return subprocess.CompletedProcess(cmd, 128, "", said)
    monkeypatch.setattr(runtime.subprocess, "run", fail)
    try:
        runtime._fetch_source(tmp_path)
    except ConnectionError as e:
        # plain words, and Git's own error with them (it used to say only "no internet?")
        assert "no internet" in str(e) and "Could not resolve host" in str(e)
        assert "Traceback" not in cli.friendly_error(e)
    else:
        raise AssertionError("expected a ConnectionError")
    assert not (tmp_path / "llama.cpp").exists()
