"""Model size and backend advice for one computer (`tlav api advise`), above all low-memory ones and
those with graphics built into the processor.

It is the planner's own reasoning, written out for someone deciding which machine gets which task:
how much memory a model may use, which way of running it is fastest there and why, the threads and
context that fit, and the best models in a few size classes, each with its memory and expected speed.
Nothing here changes a setting; it only answers. A simulated machine (--ram, --graphics...) works too,
for a computer Tlav isn't installed on yet.
"""
from dataclasses import replace
from typing import List

from . import hardware, planner
from .hardware import Hardware

# The memory a model may use, and what size of model that means in practice (Q4_K_M, a short context).
TIERS = [
    (2.0, "tiny", "models up to about 1B: quick answers, simple tasks"),
    (4.0, "small", "up to about 3-4B: everyday questions, summaries"),
    (8.0, "medium", "up to about 8-9B, or a small mixture-of-experts model"),
    (16.0, "large", "up to about 14B, or a 30B mixture-of-experts model that reads only 3B per word"),
    (1e9, "very large", "27-35B, and bigger mixture-of-experts models"),
]


def machine(args) -> tuple:
    """(hardware, memory speed GB/s, simulated?) for this computer, or the one --ram etc. describe."""
    if getattr(args, "ram", None):
        g = getattr(args, "graphics", None) or "none"
        cores = getattr(args, "cores", None) or 4
        if g == "apple":
            hw = hardware.simulated(args.ram, cores=cores, simd="neon", gpu="metal", os_name="macOS")
        elif g == "discrete":
            hw = hardware.simulated(args.ram, cores=cores, gpu="vulkan", os_name="Windows", vram_gb=args.vram or 4.0)
            hw = replace(hw, gpu_name="graphics card", gpu_offload=True)
        else:
            hw = hardware.simulated(args.ram, cores=cores, os_name="Windows")
            if g == "integrated":
                hw = replace(hw, gpu_kind="integrated", gpu_name="integrated graphics")
        return hw, float(getattr(args, "bandwidth", None) or (60.0 if g == "apple" else 16.0)), True
    if any(getattr(args, k, None) for k in ("graphics", "cores", "vram", "bandwidth")):
        raise ValueError("To describe another computer, give its RAM too, e.g. --ram 8 --graphics integrated")
    from . import benchmark
    hw = hardware.detect()
    return hw, float(benchmark.cached_or_run()["effective_gbps"]), False


def backend(hw: Hardware) -> dict:
    """Which way of running a model is fastest on this computer, and why, in plain words."""
    if hw.gpu == "metal":
        return {"backend": "metal", "gpu_layers": "all",
                "why": "Apple's graphics share the computer's memory and read it fast, so the whole model runs on them. "
                       "The model's memory still comes out of the RAM."}
    if hw.offload_capable:
        kind = "cuda" if hw.gpu == "cuda" else "vulkan"
        return {"backend": kind, "gpu_layers": "as many as fit (Tlav works it out)",
                "why": f"The graphics card has {hw.gpu_vram_gb:.0f} GB of its own memory: layers placed there run faster "
                       "and free the same amount of RAM. The rest of the model stays on the processor."}
    if hw.gpu_kind == "integrated":
        return {"backend": "cpu", "gpu_layers": 0,
                "why": "Graphics built into the processor share the same RAM and the same memory speed, so moving the "
                       "model there adds no memory, and generating words is rarely faster. On recent built-in graphics, "
                       "reading a long prompt can be quicker with Vulkan: worth measuring once with your own prompts "
                       "(tlav api start MODEL --gpu-layers 99) before relying on it."}
    return {"backend": "cpu", "gpu_layers": 0,
            "why": "No graphics card Tlav can use: the processor runs the model. Speed comes from memory speed, so a "
                   "smaller model or a mixture-of-experts model (reads only part of itself per word) is faster."}


def advise(m: tuple, ctx: int = 4096, top: int = 3) -> dict:
    """The advice for (hardware, GB/s, simulated): memory, backend, settings and models by size class."""
    hw, gbps, simulated = m
    budget = planner.ram_budget_gb(hw)
    ram_budget = planner.system_ram_budget_gb(hw)
    tier = next((name, what) for limit, name, what in TIERS if budget < limit)
    low = budget < 6
    plans = planner.candidates(hw, gbps, min_tps=1.5 if low else 2.5)
    plans = [p for p in plans if p.model.proven] or plans
    pick = lambda ps: [_row(p) for p in ps[:top]]      # noqa: E731
    usable = [p for p in plans if p.quality >= 55] or plans          # least memory, among models worth talking to
    small = sorted(usable, key=lambda p: (p.memory_gb, -p.quality))
    fast = sorted(plans, key=lambda p: -p.est_tps)
    threads = max(1, hw.physical_cores or 1)
    tips: List[str] = []
    if low:
        tips.append("Keep the context short (2,048-4,096 tokens): each extra 1,000 tokens of chat memory costs RAM "
                    "that a bigger model could use. Tlav stores it compressed (q8_0), half the size of f16.")
        tips.append("Close other large programs before starting a model; `tlav api preflight MODEL` says whether it "
                    "fits the memory that is free right now, not just the total.")
    if hw.physical_cores and hw.physical_cores <= 2:
        tips.append("With 2 cores, use both for the model (--threads 2) and expect a slow first answer while the "
                    "prompt is read.")
    if hw.logical_cores and hw.physical_cores and hw.logical_cores > hw.physical_cores:
        tips.append(f"Use {threads} threads, one per physical core: the extra logical cores share the same memory "
                    "path and make it slower, not faster.")
    if any(p.model.is_moe for p in plans[:top]):
        tips.append("A mixture-of-experts model (like 30B-A3B) holds many experts but reads only a few per word: on a "
                    "processor it answers like a 3B model while knowing much more, as long as it fits in RAM.")
    return {"api_version": 1, "simulated": simulated,
            "computer": {"ram_gb": hw.ram_total_gb, "cores": hw.physical_cores, "threads": hw.logical_cores,
                         "simd": hw.simd, "os": hw.os_name,
                         "graphics": hw.gpu_name or ("Apple graphics" if hw.gpu == "metal" else None if hw.gpu == "none" else hw.gpu),
                         "graphics_memory": hw.gpu_kind or None, "vram_gb": hw.gpu_vram_gb, "memory_speed_gbps": round(gbps, 1)},
            "memory": {"model_budget_gb": round(budget, 2), "from_ram_gb": round(ram_budget, 2),
                       "from_graphics_gb": round(budget - ram_budget, 2), "size_class": tier[0], "means": tier[1]},
            "run": dict(backend(hw), threads=threads, ctx=(2048 if budget < 3 else min(ctx, 4096)) if low else ctx,
                        kv_cache="q8_0"),
            "models": {"best": pick(plans), "least_memory": pick(small), "fastest": pick(fast)},
            "tips": tips}


def _row(p) -> dict:
    return {"model": p.model.id, "name": p.model.name, "quant": p.quant.name, "memory_gb": round(p.memory_gb, 2),
            "est_tps": round(p.est_tps, 1), "quality": round(p.quality, 1), "mixture_of_experts": p.model.is_moe,
            "gpu_layers": p.gpu_layers or 0}


def show(r: dict) -> None:
    c, mem, run = r["computer"], r["memory"], r["run"]
    who = "This simulated computer" if r["simulated"] else "This computer"
    print(f"  {who}: {c['ram_gb']:.0f} GB RAM, {c['cores']} cores, {c['graphics'] or 'no graphics card'}"
          f" · memory speed ~{c['memory_speed_gbps']:.0f} GB/s")
    print(f"  A model may use {mem['model_budget_gb']:.1f} GB: {mem['size_class']}, {mem['means']}.")
    print(f"  Run it on: {run['backend']} · {run['threads']} threads · context {run['ctx']} · chat memory {run['kv_cache']}")
    print(f"    {run['why']}")
    if not r["models"]["best"]:
        print("\n  No model Tlav lists runs well in that little memory.")
    for title, key in (("Best here", "best"), ("Least memory", "least_memory"), ("Fastest", "fastest")):
        rows = r["models"][key]
        if rows:
            print(f"\n  {title}:")
            for m in rows:
                print(f"    {m['name']:<30} {m['quant']:<8} {m['memory_gb']:>5.1f} GB  ~{m['est_tps']:.1f} tokens/s"
                      + ("  (mixture of experts)" if m["mixture_of_experts"] else ""))
    if r["tips"]:
        print()
        for t in r["tips"]:
            print("  - " + t)
