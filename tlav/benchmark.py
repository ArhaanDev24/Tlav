"""Benchmarks.

Token generation on CPU is limited by memory bandwidth: every generated token
streams the full set of weights through the CPU once. So the quick benchmark
measures bandwidth (pure Python, memcpy-speed via bytearray slicing) and the
planner turns that into a tokens/sec prediction. When llama.cpp is installed,
`real_benchmark` measures actual tokens/sec on a model with llama-bench.
"""

import json
import re
import subprocess
import time
from typing import Optional

from . import config

# Ratio between llama.cpp's multi-threaded decode bandwidth and our
# single-threaded memcpy figure. Single-thread copies under-use the memory
# channels, while decoding only reads; on DDR3/DDR4 desktops the two end up
# roughly equal, so 1.0 (calibrate with `tlav bench --real`).
DECODE_EFFICIENCY = 1.0


def _test_size_mb(want: int = 256) -> int:
    """Two buffers of this size are needed; keep them small on PCs with little free memory."""
    try:
        from .hardware import _ram
        avail_gb = _ram()[1]
        return max(32, min(want, int(avail_gb * 1024 / 8)))
    except Exception:  # noqa: BLE001
        return 64


def memory_bandwidth_gbps(size_mb: Optional[int] = None, rounds: int = 6) -> float:
    size_mb = size_mb or _test_size_mb()
    while True:
        try:
            size = size_mb * 1024 * 1024
            src = bytearray(size)
            dst = bytearray(size)
            break
        except MemoryError:
            if size_mb <= 16:
                raise
            size_mb //= 2
    for i in range(0, size, 4096):  # touch pages so the OS really allocates them
        src[i] = 1
    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        dst[:] = src
        best = min(best, time.perf_counter() - t0)
    # a copy reads `size` bytes and writes `size` bytes
    return (2 * size / best) / 1e9


def quick_benchmark(save: bool = True) -> dict:
    bw = memory_bandwidth_gbps()
    result = {"bandwidth_gbps": round(bw, 2), "effective_gbps": round(bw * DECODE_EFFICIENCY, 2),
              "timestamp": time.time()}
    if save:
        config.save_state(benchmark=result)
    return result


def cached_or_run() -> dict:
    """Benchmark result with the speed calibration from real runs applied."""
    state = config.load_state()
    b = dict(state.get("benchmark") or quick_benchmark())
    cal = state.get("calibration", 1.0)
    b["effective_gbps"] = round(b["effective_gbps"] * cal, 2)
    b["calibration"] = cal
    return b


def calibrate(measured_tps: float, predicted_tps: float, key: str = "calibration") -> float:
    """Remember how far predictions were off on this machine (bounded, smoothed). `key`: "calibration" for
    the processor and RAM, "gpu_calibration" for the graphics card, learned apart."""
    if predicted_tps <= 0 or measured_tps <= 0:
        return config.load_state().get(key, 1.0)
    ratio = max(0.3, min(3.0, measured_tps / predicted_tps))
    old = config.load_state().get(key, 1.0)
    new = max(0.3, min(3.0, round(old * ratio ** 0.7, 3)))   # partial step: avoid over-reacting to one noisy run
    config.save_state(**{key: new})
    return new                           # the value really saved (and used)


def parse_llama_bench_json(text: str) -> dict:
    """Extract prompt-processing and generation tok/s from `llama-bench -o json`."""
    data = json.loads(text)
    out = {}
    for row in data:
        if row.get("n_gen", 0) > 0:
            out["gen_tps"] = round(float(row["avg_ts"]), 2)
        elif row.get("n_prompt", 0) > 0:
            out["prompt_tps"] = round(float(row["avg_ts"]), 2)
    return out


def thread_candidates(physical: int, logical: int) -> list:
    """Thread counts worth trying for writing words: every core first (the usual rule), then one fewer,
    half, and every logical core. Writing is limited by memory speed, so fewer threads are often as fast
    and the hyper-threads sometimes help, sometimes hurt: only measuring tells."""
    out = [max(1, physical)]
    for n in (physical - 1 if physical >= 3 else 0,     # one core left for the system
              physical // 2 if physical >= 8 else 0,    # half: only pays on bigger processors
              logical if logical > physical else 0):    # the hyper-threads
        if n >= 1 and n not in out:
            out.append(n)
    return out


def fastest_threads(model_path: str, bench_bin: str, candidates: list, gpu_layers: Optional[int] = 0,
                    min_gain: float = 0.05) -> Optional[dict]:
    """Writing speed at each thread count (one llama-bench run). The first candidate is the usual rule;
    another wins only when it is at least `min_gain` faster, so measuring noise never changes anything.
    Returns {"threads": best, "speeds": {threads: tok/s}}, or None when the test didn't run."""
    if len(candidates) < 2:
        return None
    cmd = [bench_bin, "-m", model_path, "-t", ",".join(str(n) for n in candidates), "-p", "0", "-n", "32",
           "-r", "2", "-o", "json"]
    if gpu_layers is not None:
        cmd += ["-ngl", str(gpu_layers)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=900)
        m = re.search(r"\[.*\]", out.stdout, re.S)
        rows = json.loads(m.group(0)) if m else []
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    speeds = {int(r["n_threads"]): round(float(r["avg_ts"]), 2) for r in rows
              if r.get("n_gen", 0) > 0 and "n_threads" in r and "avg_ts" in r}
    if candidates[0] not in speeds:
        return None
    usual = candidates[0]
    fastest = max(speeds, key=lambda n: speeds[n])
    best = fastest if speeds[fastest] >= speeds[usual] * (1 + min_gain) else usual
    return {"threads": best, "speeds": speeds}


def real_benchmark(model_path: str, threads: int, bench_bin: str, gpu_layers: Optional[int] = 0) -> Optional[dict]:
    """Real tokens/s. `gpu_layers` must match how the model will run: llama-bench otherwise puts
    every layer on the graphics card (too big for many cards, or not wanted). None: engine default
    (Apple Silicon)."""
    cmd = [bench_bin, "-m", model_path, "-t", str(threads), "-p", "64", "-n", "32", "-r", "2", "-o", "json"]
    if gpu_layers is not None:
        cmd += ["-ngl", str(gpu_layers)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=900)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"\[.*\]", out.stdout, re.S)
    if not m:
        return None
    try:
        res = parse_llama_bench_json(m.group(0))
    except (ValueError, KeyError):
        return None
    res["model"] = model_path
    state = config.load_state()
    results = state.get("real_benchmarks", {})
    results[model_path] = res
    config.save_state(real_benchmarks=results)
    return res
