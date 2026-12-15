"""Speed, measured: the model's own multi-token prediction only where it pays (about 7B up; on a 4-core
PC with b12974 the 2B wrote 20% slower with it and the 9B 13-75% faster), never across a cluster
(each guess costs its own network trip), and the thread count that writes fastest on this computer."""
import json
import os
import stat
import sys

import pytest

from tlav import benchmark, catalog, cli, config, hardware, planner, tuner


@pytest.mark.parametrize("physical, logical, tried", [
    (1, 1, [1]), (2, 2, [2]), (2, 4, [2, 4]), (4, 4, [4, 3]), (4, 8, [4, 3, 8]),
    (8, 16, [8, 7, 4, 16]), (16, 16, [16, 15, 8]),
])
def test_the_thread_counts_tried(physical, logical, tried):
    assert benchmark.thread_candidates(physical, logical) == tried   # the usual rule always first


def _fake_bench(tmp_path, speeds, fail=False):
    """A stand-in llama-bench: prints the writing speed for each thread count it's given."""
    exe = tmp_path / "llama-bench.py"
    exe.write_text(f"""#!{sys.executable}
import json, sys
speeds = {json.dumps({str(k): v for k, v in speeds.items()})}
if {fail!r}:
    sys.exit(1)
ts = sys.argv[sys.argv.index("-t") + 1].split(",")
print(json.dumps([{{"n_threads": int(t), "n_prompt": 0, "n_gen": 32, "avg_ts": speeds[t]}} for t in ts]))
""")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    if os.name == "nt":                     # Windows doesn't run a "#!" script by itself
        cmd = tmp_path / "llama-bench.cmd"
        cmd.write_text(f'@"{sys.executable}" "{exe}" %*\n')
        return str(cmd)
    return str(exe)


def test_a_faster_thread_count_wins_only_by_a_clear_margin(tmp_path):
    clear = _fake_bench(tmp_path, {4: 5.0, 3: 5.6, 8: 4.1})            # 12% faster with 3
    assert benchmark.fastest_threads("m.gguf", clear, [4, 3, 8]) == {"threads": 3, "speeds": {4: 5.0, 3: 5.6, 8: 4.1}}
    noise = _fake_bench(tmp_path, {4: 5.0, 3: 5.2, 8: 4.1})            # 4%: measuring noise
    assert benchmark.fastest_threads("m.gguf", noise, [4, 3, 8])["threads"] == 4
    hyper = _fake_bench(tmp_path, {4: 5.0, 3: 4.8, 8: 5.9})            # the hyper-threads help here
    assert benchmark.fastest_threads("m.gguf", hyper, [4, 3, 8])["threads"] == 8


def test_no_answer_from_the_test_changes_nothing(tmp_path):
    assert benchmark.fastest_threads("m.gguf", _fake_bench(tmp_path, {}, fail=True), [4, 3]) is None
    assert benchmark.fastest_threads("m.gguf", "/no/such/llama-bench", [4, 3]) is None
    assert benchmark.fastest_threads("m.gguf", "/no/such/llama-bench", [4]) is None   # nothing to compare


def test_the_measured_count_is_used_on_the_processor_only(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    base = {"threads": 4, "threads_batch": 8, "gpu_layers": 0, "rpc": []}
    assert cli._with_tuned_threads(base, model) == base                       # nothing measured yet
    cli._save_threads(model, 3)
    tuned = cli._with_tuned_threads(base, model)
    assert tuned["threads"] == 3 and tuned["threads_batch"] == 8              # reading a prompt keeps every core
    assert cli._with_tuned_threads(dict(base, gpu_layers="auto"), model)["threads"] == 4   # the card does the work
    assert cli._with_tuned_threads(dict(base, rpc=["10.0.0.2:50052"]), model)["threads"] == 4
    assert config.load_state()["tuned_threads"] == {str(model.resolve()): 3}


@pytest.mark.parametrize("name, on", [("Qwen3.5 2B", False), ("Qwen3.5 4B", False), ("Qwen3.5 9B", True),
                                      ("Qwen3.6 35B-A3B", True)])
def test_the_prediction_layers_are_used_from_about_7b(name, on):
    m = next(x for x in catalog.load() if x.name == name)
    hw = hardware.simulated(64, os_name="Linux")
    plan = planner.evaluate_nodes(m, catalog.QUANT_BY_NAME["Q4_K_M"], [planner.Node(hw, 16.0)], kv=planner.DEFAULT_KV)
    assert tuner.settings(plan, hw)["mtp"] is on


def test_settings_saved_before_the_rule_follow_the_file(tmp_path, monkeypatch):
    from tlav import gguf
    small = tmp_path / "small.gguf"
    gguf.write_minimal(str(small), "qwen35", {"qwen35.block_count": 1}, [("token_embd.weight", [64, 100], 0)])
    assert cli._mtp_pays(small) is False                                    # a tiny model
    assert cli._mtp_pays(tmp_path / "missing.gguf") is True                 # unreadable: as before
    monkeypatch.setattr(tuner, "MTP_MIN_PARAMS_B", 0.000001)
    assert cli._mtp_pays(small) is True
