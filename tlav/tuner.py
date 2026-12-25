"""Turn a plan + hardware into concrete llama.cpp launch settings."""

import os
from typing import List, Optional

from . import runtime
from .hardware import Hardware
from .planner import Plan


MTP_MIN_PARAMS_B = 7.0

# Newer models (Qwen3.5, Gemma 3 and 4, LFM2...) can't step back in a chat, so the engine keeps copies of
# their state: up to 32 by default, one per message. Measured with Qwen3.5 2B: 40 MB of RAM more after every
# message (over 1 GB in the end; bigger models more), where older models stay flat. With 2 or more, the next
# message and Retry read exactly as little as with 32; only editing a message far back reads more again.
CHECKPOINTS = 4


def settings(plan: Plan, hw: Hardware, low_ram: bool = False, fast_kv: bool = True) -> dict:
    """fast_kv: on a processor, keep the chat memory uncompressed when there is room for it (False when
    the person chose its format with --kv)."""
    # Decoding is memory-bound: more threads than physical cores only adds
    # contention, and hyper-threads hurt on old Intel CPUs.
    threads = max(1, hw.physical_cores)
    budget = plan.nodes[0].budget if plan.nodes else 0
    local_share = plan.split[0] / plan.model.layers if plan.is_cluster and plan.model.layers else 1.0
    headroom = budget - plan.memory_gb * local_share
    if (fast_kv and plan.kv not in ("f16", "f32", "bf16") and not plan.is_cluster and not low_ram
            and not hw.uses_gpu and hw.gpu != "metal"):
        # A compressed chat memory (q8_0) halves its size, but on a processor the engine reads a prompt
        # 2-4x slower with it (measured: 35 vs 127 tokens/s with 4,000 tokens already in the chat), so a
        # long system prompt or file took minutes before the first word. Uncompressed when it fits.
        from .planner import KV_BYTES
        extra = plan.model.kv_cache_gb(plan.ctx, KV_BYTES["f16"]) - plan.model.kv_cache_gb(plan.ctx, KV_BYTES[plan.kv])
        if headroom - extra >= 1.0:
            plan.kv, plan.memory_gb, headroom = "f16", plan.memory_gb + extra, headroom - extra
    if hw.uses_gpu and hw.gpu != "metal" and not plan.is_cluster:
        # room on the card isn't room in RAM: only what stays in RAM, against RAM's own share
        from .planner import system_ram_budget_gb
        headroom = min(headroom, system_ram_budget_gb(hw) - max(0.0, plan.memory_gb - plan.gpu_gb))
    small = low_ram or hw.ram_total_gb < 12
    s = {
        "threads": threads,
        "threads_batch": max(threads, min(hw.logical_cores, threads * 2)),
        "ctx": plan.ctx,
        "batch": 256 if small else 512,
        "ubatch": 128 if small else 256,
        # mlock keeps weights from being swapped out, but only when there is spare RAM
        "mlock": headroom > 2.0 and hw.os_name != "Windows" and not low_ram,
        "gpu_layers": 0,
        "kv": plan.kv,
        "rpc": [],
        "tensor_split": [],
        "draft": None,
        # the model's own multi-token prediction (when it has the layers): measured on a 4-core PC with
        # b12974, it pays from about 7B up (Qwen3.5 9B: prose +13%, code +60-75%) and costs below
        # (2B: 20% slower; 4B: even), where checking the guesses takes as long as writing the words
        "mtp": plan.model.params_b >= MTP_MIN_PARAMS_B,
        # One person uses an old PC: one slot avoids per-slot buffers. The prompt
        # cache (llama-server defaults to 8 GB!) only gets RAM that is truly spare.
        "parallel": 1,
        "moe": bool(plan.model.is_moe),
        "checkpoints": 2 if small else 8 if headroom > 4 else CHECKPOINTS,
        "cache_ram_mb": int(max(0, min(1024, (headroom - 1.0) * 1024 * 0.5))),
    }
    if plan.is_cluster:
        # llama.cpp keeps the first (layers - ngl) layers on this CPU and
        # offloads the rest to the RPC devices, divided by --tensor-split.
        remote = plan.split[1:]
        s["rpc"] = [n.endpoint for n in plan.nodes[1:]]
        s["gpu_layers"] = sum(remote)
        s["tensor_split"] = remote
    elif hw.gpu == "metal":
        s["gpu_layers"] = 999
    elif hw.uses_gpu:
        from .planner import gpu_layers_fit
        # Our own estimate (shown in setup, and used by old engines and the speed test): newer
        # llama.cpp measures the card's free memory when it starts and fills it itself ("auto";
        # for MoE models the small parts of every layer first, then whole layers with their experts).
        n = gpu_layers_fit(plan.model, plan.quant, plan.ctx, plan.kv, hw)
        s["gpu_layers_est"] = 999 if n >= plan.model.layers else n
    return gpu_settings(s, hw)


def gpu_settings(s: dict, hw: Hardware) -> dict:
    """Bring a saved launch setting up to date with the graphics-card choice (it may have changed
    since setup). With the card in use the model's layers go into its own memory, so the file is
    neither memory-mapped nor locked in RAM: otherwise all of it would count as used RAM too."""
    s = dict(s)
    if s.get("rpc") or hw.gpu == "metal":
        return s
    if hw.uses_gpu:
        s["gpu_layers"] = "auto"
        s["mlock"] = False
        # A dense model's layers go into the card, so the file isn't mapped (or it would count twice).
        # A mixture of experts keeps many of its experts in RAM: mapped, they stay file cache the system can drop
        # under pressure instead of fixed memory (read in whole, a 27 GB file filled a 32 GB PC to 96%).
        if s.get("moe"):
            s.pop("mmap", None)
        else:
            s["mmap"] = False
        # leave room on the card for the screen and other apps (more on laptops and Windows)
        s["fit_margin_mb"] = 1024 if hw.os_name == "Windows" or hw.gpu_vram_gb <= 8 else 768
    else:
        s["gpu_layers"] = 0          # explicit: a GPU-capable engine would otherwise use the card by itself
        s.pop("mmap", None)
    return s


def has_mtp(model_path: str) -> bool:
    try:
        from . import gguf
        return gguf.read(model_path).has_mtp
    except Exception:  # noqa: BLE001 - not a readable GGUF: just no speculation
        return False


def opened(host: str) -> bool:
    """Can devices other than this computer reach an engine listening here?"""
    return any(h.strip() not in ("127.0.0.1", "localhost", "::1", "") for h in (host or "").split(","))


def room_to_lock(model_path: str) -> bool:
    """Is there RAM for the model twice? The engine makes its own faster copy of most files and works from that; a
    lock pins the original as well (measured: 6.1 GB held for a 2.8 GB model; a 20 GB one could fill a 32 GB PC)."""
    from .hardware import _ram
    try:
        return _ram()[0] >= 2.2 * os.path.getsize(model_path) / 1024 ** 3 + 4
    except OSError:
        return True             # no such file: the engine says so itself


def server_args(model_path: str, s: dict, host: str = "127.0.0.1", port: int = 8080,
                draft_path: Optional[str] = None, help_text: Optional[str] = None,
                web_path: Optional[str] = None) -> List[str]:
    """llama-server arguments, adapted to the flags the installed llama.cpp version has."""
    h = runtime.help_text("llama-server") if help_text is None else help_text
    known = bool(h)

    def has(flag: str) -> bool:
        return (not known) or (flag in h)

    args = ["-m", model_path, "-c", str(s["ctx"]), "-t", str(s["threads"]),
            "-tb", str(s["threads_batch"]), "-b", str(s["batch"]), "-ub", str(s["ubatch"]),
            "--host", host, "--port", str(port)]
    if opened(host):
        # other devices can reach the chat: it asks for a key (from a file, so it isn't on show in
        # the list of running programs)
        from . import remote
        k = remote.key()
        args += ["--api-key-file", str(remote.key_file())] if has("--api-key-file") else ["--api-key", k]
    kv = s.get("kv", "f16")
    if kv != "f16":
        # quantized V cache needs flash attention; older builds take a bare -fa
        args += (["-fa", "on"] if (not known or "on|off" in h) else ["-fa"]) + ["-ctk", kv, "-ctv", kv]
    if s.get("parallel") and has("--parallel"):
        args += ["-np", str(s["parallel"])]
    if known and "--ctx-checkpoints" in h:
        args += ["--ctx-checkpoints", str(s.get("checkpoints", CHECKPOINTS))]
    if "cache_ram_mb" in s and known and "--cache-ram" in h:
        args += ["-cram", str(s["cache_ram_mb"])]
    # In a cluster most layers live on the other computers: locking the file in this one's RAM would
    # hold the whole model here (measured: 2.8 GB peak for a 2.1 GB model whose share here was 0.7 GB),
    # and a main computer with less RAM than the model runs out of memory while loading.
    lock = s.get("mlock") and not s.get("rpc") and room_to_lock(model_path)
    if lock:
        if known and "--load-mode" in h:
            args += ["--load-mode", "mmap+mlock"]
        elif known and "--mlock" in h:
            args.append("--mlock")
    elif s.get("mmap") is False:
        if known and "--load-mode" in h:
            args += ["--load-mode", "none"]       # read straight into the graphics card, not into RAM
        elif known and "--no-mmap" in h:
            args.append("--no-mmap")
    if known and "--lazy-mode" in h and not s.get("rpc") and (lock or s.get("mmap") is False):
        # a big lookup table stays in the file here too: by itself the engine does that only above 4 GB, and Gemma 4
        # E4B took 6.1 GB of RAM instead of 3.9
        args += ["--lazy-mode", "on"]
    if web_path and known and "--path" in h:
        args += ["--path", web_path]   # Tlav's own web chat instead of llama.cpp's built-in one
    if s.get("mmproj") and os.path.exists(s["mmproj"]) and has("--mmproj") and not s.get("rpc"):
        args += ["--mmproj", s["mmproj"]]          # the model can look at pictures (some also hear sound)
        if not s.get("gpu_layers") and has("--no-mmproj-offload"):
            args.append("--no-mmproj-offload")
    if s.get("rpc"):
        args += ["--rpc", ",".join(s["rpc"])]
        if s.get("tensor_split"):
            args += ["-ts", ",".join(str(x) for x in s["tensor_split"])]
    ngl = s.get("gpu_layers")
    if ngl == "auto" and "--log-verbosity" in h:
        args += ["--log-verbosity", "4"]           # the only level that says what went into the card's memory
    if ngl == "auto":
        if known and "--fit" in h and "'auto'" in h:
            args += ["-ngl", "auto", "--fit", "on", "--fit-target", str(s.get("fit_margin_mb", 1024))]
            if "--fit-ctx" in h:
                args += ["--fit-ctx", str(s["ctx"])]   # fit by moving layers back to RAM, never by a shorter chat
        else:                                   # older engine: our own estimate
            args += ["-ngl", str(s.get("gpu_layers_est", 999))]
    elif ngl:
        args += ["-ngl", str(ngl)]
    elif ngl == 0 and not s.get("rpc") and (not known or "-ngl" in h):
        args += ["-ngl", "0"]
    if not draft_path and not s.get("rpc") and s.get("mtp", True) and known and "draft-mtp" in h \
            and has_mtp(model_path):
        # The model's own multi-token prediction layers draft a few words ahead and the model checks
        # them in one pass: same model, same quality, measured 17-48% faster on a 4-core PC.
        args += ["--spec-type", "draft-mtp"]
        if kv != "f16" and has("-ctkd"):
            args += ["-ctkd", kv, "-ctvd", kv]
    if draft_path:
        args += ["-md", draft_path]
        if known and "--spec-type" in h and "draft-simple" in h:
            args += ["--spec-type", "draft-simple"]   # newer builds default to no speculation
        if known and "--spec-draft-n-max" in h:      # newer llama.cpp naming
            args += ["--spec-draft-n-max", "8", "--spec-draft-n-min", "1"]
        else:
            args += ["--draft-max", "8", "--draft-min", "1"]
        if kv != "f16" and has("-ctkd"):
            args += ["-ctkd", kv, "-ctvd", kv]
    return args
