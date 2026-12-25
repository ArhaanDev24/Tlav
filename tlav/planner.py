"""Pick the best model + compression level + settings for one machine or a cluster.

For every model and every quantization level we estimate:
  memory = weights + KV cache(context) + runtime overhead
  speed  = usable memory bandwidth / bytes read per token
and keep the combos that fit and are fast enough to be usable. The winner is
the highest quality after compression, so a big model compressed to Q4_K_M
beats a small model kept at Q8_0 when that is better.

Clusters: llama.cpp's RPC backend splits a model's layers across machines, so
their RAM adds up. Each token still flows through every machine in turn, so
the time per token is the *sum* of each machine's share plus network delay.
Clustering lets you run a bigger model; it does not make a model faster.
"""

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from . import catalog
from .catalog import KV_BYTES, Model, Quant
from .hardware import Hardware

RUNTIME_OVERHEAD_GB = 0.4      # llama.cpp buffers, compute graph (per machine, cluster plans)
CONTEXT_CHOICES = (8192, 4096, 2048, 1024)
MIN_CTX = 1024                 # 1024 tokens is still a usable chat on a 2 GB machine


def overhead_gb(model: Model) -> float:
    """Compute buffers scale with model size: tiny models need far less than 0.4 GB."""
    return min(RUNTIME_OVERHEAD_GB, 0.15 + 0.05 * model.params_b)
# Each word waits for about one trip to every helper and back (measured with the pinned engine and a
# delayed link: 10 ms -> +11.6 ms a word, 40 ms -> +43 ms), plus ~1 ms of work around it. A little
# margin on top for real networks, which jitter.
RPC_ROUNDTRIPS_PER_TOKEN = 1.2
RPC_FIXED_MS_PER_TOKEN = 1.0
DEFAULT_KV = "q8_0"            # halves context memory; quality impact is negligible (verified by --kv-check)


GPU_VRAM_USE = 0.85            # share of a graphics card's memory for the model (the screen keeps the rest)
GPU_GBPS = 100.0               # an old GTX 900/RX 400-class card (the slowest Tlav plans for)

# Usable memory speed of a graphics card (GB/s, about 70% of its rated figure), by how much memory
# it has: cards with more memory have wider, faster memory. Old generations and laptop chips are slower.
_GPU_SPEED_BY_VRAM = ((2, 70), (4, 110), (6, 190), (8, 260), (12, 300), (16, 400), (20, 500), (24, 650))
_OLD_GPU = re.compile(r"\bgtx\s*(9\d\d|7\d\d|6\d\d)\b|\bgt\s*\d|radeon\s+(r[579]|hd)\b|rx\s*(4|5)\d\d\b", re.I)
_LAPTOP_GPU = re.compile(r"laptop|mobile|max-?q|\bm\b|notebook", re.I)


def gpu_gbps(hw: Hardware) -> float:
    """How fast the graphics card reads a model's weights (a cautious estimate from its name and memory)."""
    v = hw.gpu_vram_gb
    speed = GPU_GBPS
    for vram, gbps in _GPU_SPEED_BY_VRAM:
        if v >= vram - 0.3:
            speed = gbps
    name = hw.gpu_name or ""
    if _OLD_GPU.search(name):
        speed = min(speed, 160.0)
    if _LAPTOP_GPU.search(name):
        speed *= 0.7
    return max(GPU_GBPS * 0.7, speed) * (hw.gpu_factor or 1.0)


EXPERTS_AIR_GB = 0.5          # RAM kept spare when experts sit on the card: how many it takes is the engine's own guess
GPU_BUFFERS_GB = 0.35         # the engine's working buffers on the card


def gpu_budget_gb(hw: Hardware) -> float:
    if not hw.uses_gpu:
        return 0.0
    most = hw.gpu_vram_gb * GPU_VRAM_USE
    # other programs (a game, a browser, another model) may hold part of the card
    return min(most, hw.gpu_vram_free_gb * 0.95) if hw.gpu_vram_free_gb else most


def gpu_layers_fit(model: Model, quant: Quant, ctx: int, kv: str, hw: Hardware) -> int:
    """How many of the model's layers the graphics card's memory holds. Each layer brings its
    weights and its part of the chat memory (context cache); the engine's buffers come first."""
    if not hw.uses_gpu or not model.layers:
        return 0
    if hw.gpu == "metal":
        return model.layers                  # Apple Silicon: one shared memory
    per_layer = (model.resident_gb(quant) + model.kv_cache_gb(ctx, KV_BYTES.get(kv, 1.0))) / model.layers
    room = gpu_budget_gb(hw) - GPU_BUFFERS_GB
    return max(0, min(model.layers, int(room / per_layer))) if per_layer > 0 else 0


def system_ram_budget_gb(hw: Hardware) -> float:
    """The part of the computer's own RAM the model may use; the rest stays free for the OS and apps."""
    if hw.ram_total_gb >= 6:
        reserve = max(2.0, hw.ram_total_gb * 0.25)
    else:
        # Small machines (2-4 GB netbooks, old laptops) usually run a light OS:
        # keep ~30% for it instead of a flat 2 GB, or nothing would ever fit.
        reserve = max(0.7, hw.ram_total_gb * 0.3)
    if hw.os_name == "macOS":
        reserve += 1.0 if hw.ram_total_gb >= 6 else 0.5  # macOS is heavier than a minimal Linux
    return max(0.25, hw.ram_total_gb - reserve)


DISK_GBPS = 1.5        # a model that doesn't fit in the free RAM is read from the disk again for every word


def file_ram_gb(path) -> float:
    """How much of a model file has to be in memory: all of it but a big lookup table, which the engine reads row by
    row. One place, so setup, `tlav api` and the warnings before a start all say the same."""
    from . import gguf
    size = Path(path).stat().st_size / 1024 ** 3
    try:
        m = gguf.read(str(path)).to_model("x")
        return size * (1 - m.table_b / m.params_b)
    except Exception:  # noqa: BLE001 - an unreadable header: the whole file, to be safe
        return size


def short_of_ram_gb(ram_part_gb: float, hw: Hardware) -> float:
    """How much more RAM would have to be free now for this much of a model (0: enough, or not known). A tenth of
    the RAM is allowed on top of what is free: idle programs give that up."""
    if not hw.ram_available_gb:
        return 0.0
    return max(0.0, ram_part_gb - hw.ram_available_gb - max(0.5, hw.ram_total_gb * 0.1))


def apps_closed(nodes: list) -> list:
    """The same computers without counting what other programs use right now, in RAM or on the graphics card."""
    import dataclasses
    return [dataclasses.replace(n, hw=dataclasses.replace(n.hw, ram_available_gb=0.0, gpu_vram_free_gb=0.0)) for n in nodes]


def size_drag(per_token_gb: float) -> float:
    """Big models read memory a little slower than small ones (measured on one computer: 14.6 GB/s with a 1 GB model,
    12.6 with an 11 GB one), so a speed learned from a small model promised too much for a big one."""
    return 1.0 - 0.15 * min(1.0, max(0.0, (per_token_gb - 2.0) / 8.0))


def ram_budget_gb(hw: Hardware) -> float:
    """Memory the model may use: part of the RAM, plus the graphics card's own memory when it's used."""
    return system_ram_budget_gb(hw) + gpu_budget_gb(hw)


@dataclass
class Node:
    """One machine: the local one (endpoint None) or a `tlav worker` on the network."""
    hw: Hardware
    gbps: float                      # usable memory bandwidth
    endpoint: Optional[str] = None   # "ip:port" of its rpc-server
    latency_ms: float = 0.0          # round trip from the main machine
    name: str = "this PC"

    @property
    def budget(self) -> float:
        return ram_budget_gb(self.hw)


@dataclass
class Plan:
    model: Model
    quant: Quant
    ctx: int
    memory_gb: float
    est_tps: float
    quality: float                  # task score after compression
    kv: str = DEFAULT_KV
    nodes: List[Node] = field(default_factory=list)
    split: List[int] = field(default_factory=list)   # layers per node, same order as nodes
    draft: Optional[Model] = None
    short_gb: float = 0.0            # RAM that would have to be freed first (other programs use it now)
    tight: bool = False              # across computers with nearly all their RAM (asked for by name, fits no other way)
    # (computers, chat memory) it would have had with fewer, when the rest joined only for a longer memory
    fewer: Optional[tuple] = None
    leans: bool = False              # a mixture of experts that fits only with some of its experts on the graphics card
    gpu_layers: int = 0              # layers in this PC's graphics card memory (the rest stay in RAM)

    @property
    def gpu_gb(self) -> float:
        """Model weights held by the graphics card."""
        return self.model.resident_gb(self.quant) * self.gpu_layers / self.model.layers if self.model.layers else 0.0

    @property
    def is_cluster(self) -> bool:
        return len(self.nodes) > 1

    @property
    def quality_original(self) -> float:
        """The model's score before compression (quality is this times what the compression keeps)."""
        return self.quality / self.quant.retention if self.quant.retention else self.quality

    @property
    def seconds_per_100_words(self) -> float:
        """How long a 100-word answer takes to write (about 133 tokens)."""
        return 133 / self.est_tps if self.est_tps > 0 else float("inf")

    @property
    def label(self) -> str:
        s = f"{self.model.name} @ {self.quant.name}"
        return s + (f" across {len(self.nodes)} computers" if self.is_cluster else "")

    def to_dict(self) -> dict:
        d = {"model": self.model.id, "quant": self.quant.name, "ctx": self.ctx, "kv": self.kv,
             "memory_gb": round(self.memory_gb, 2), "est_tps": round(self.est_tps, 1),
             "quality": round(self.quality, 1), "quality_original": round(self.quality_original, 1),
             "retention": round(self.quant.retention, 4), "bpw": self.quant.bpw,
             "seconds_per_100_words": round(self.seconds_per_100_words, 1) if self.est_tps > 0 else None}
        if self.is_cluster:
            d["nodes"] = [n.endpoint or "local" for n in self.nodes]
            d["split"] = self.split
        if self.draft:
            d["draft"] = self.draft.id
        if self.gpu_layers:
            d["gpu_layers"] = self.gpu_layers
        return d


def _node_gbps(node: Node, model: Model, quant: Quant, weights_here_gb: float) -> float:
    gbps = max(node.gbps or 0.0, 0.5)      # a damaged saved benchmark (0 or missing) must not stop every pick
    if quant.name.startswith("IQ") and node.hw.simd in ("baseline", "avx"):
        gbps *= 0.65  # lattice codebooks decode slowly without AVX2 (e.g. pre-2013 Intel)
    if node.hw.gpu == "metal":
        gbps = max(gbps, 60.0)
    return gbps


def estimate_tps(model: Model, quant: Quant, effective_gbps: float, hw: Hardware, ctx: int = 4096,
                 kv: str = DEFAULT_KV) -> float:
    node = Node(hw, effective_gbps)
    return _cluster_tps(model, quant, [node], [1.0], ctx, kv)


def _cluster_tps(model: Model, quant: Quant, nodes: List[Node], shares: List[float], ctx: int = 4096,
                 kv: str = DEFAULT_KV) -> float:
    per_token_gb = model.active_gb(quant) * 1.074  # GiB -> GB
    t = 0.0
    for node, share in zip(nodes, shares):
        if share <= 0:
            continue
        here = model.weights_gb(quant) * share
        gbps = _node_gbps(node, model, quant, here)
        on_gpu = 0.0
        if here > 0 and node.hw.uses_gpu and node.hw.gpu != "metal" and len(nodes) == 1:
            on_gpu = min(1.0, gpu_layers_fit(model, quant, ctx, kv, node.hw) / max(1, model.layers) / share)
        gbps *= size_drag(per_token_gb * (1 - on_gpu))
        # layers in the graphics card's memory are read at its speed, the rest from RAM
        t += per_token_gb * share * (on_gpu / max(gpu_gbps(node.hw), gbps) + (1 - on_gpu) / gbps)
        if node.endpoint:
            t += (RPC_ROUNDTRIPS_PER_TOKEN * max(node.latency_ms, 0.5) + RPC_FIXED_MS_PER_TOKEN) / 1000
    return 1.0 / t if t else 0.0


def _split_layers(layers: int, capacities: List[float]) -> List[int]:
    total = sum(capacities)
    raw = [layers * c / total for c in capacities]
    out = [int(r) for r in raw]
    # hand out remaining layers to the largest remainders
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[: layers - sum(out)]:
        out[i] += 1
    return out


def _within(split: List[int], most: List[int]) -> List[int]:
    """The same split with no computer holding more layers than it has room for (`most`, enough in total): what is
    too much for one goes to those with the most room left."""
    out = [min(s, m) for s, m in zip(split, most)]
    for _ in range(sum(split) - sum(out)):
        i = max(range(len(out)), key=lambda i: most[i] - out[i])
        out[i] += 1
    return out


def tight_ram_gb(hw: Hardware) -> float:
    """The most RAM a model can be given when it was asked for by name and fits no other way: only what the system
    itself needs stays free, so other programs have to be closed."""
    return max(0.0, hw.ram_total_gb - max(1.5 if hw.os_name != "macOS" else 2.5, hw.ram_total_gb * 0.1))


def kv_for(model: Model, kv: str) -> str:
    """The chat memory's format this model can really use. A compressed one (q8_0...) packs numbers in
    blocks of 32, so the engine refuses it when the model's attention heads aren't a multiple of 32
    wide (some small and older models): those keep it uncompressed."""
    if kv not in ("f16", "f32", "bf16") and model.head_dim and model.head_dim % 32:
        return "f16"
    return kv


def evaluate_nodes(model: Model, quant: Quant, nodes: List[Node], task: str = "chat",
                   kv: str = DEFAULT_KV, on_disk: bool = False, tight: bool = False) -> Optional[Plan]:
    """Fit a model on one or more machines. Returns None if it does not fit. on_disk: its file is here already,
    so the free disk space doesn't matter. tight: across computers, use nearly all their RAM (tight_ram_gb)."""
    kv = kv_for(model, kv)
    weights = model.weights_gb(quant)
    main = nodes[0]
    if not on_disk and weights * 1.1 > main.hw.disk_free_gb > 0:
        return None  # the main machine stores the file; workers receive weights over the network
    from_disk = None
    if len(nodes) == 1 and main.hw.gpu != "metal":
        weights = model.resident_gb(quant)         # (a big lookup table stays in the file)
    for ctx in CONTEXT_CHOICES:
        ctx = min(ctx, model.max_ctx)
        need = weights + model.kv_cache_gb(ctx, KV_BYTES[kv])
        if len(nodes) == 1:
            mem = need + overhead_gb(model)
            if mem <= main.budget:
                gl = gpu_layers_fit(model, quant, ctx, kv, main.hw) if main.hw.gpu != "metal" else 0
                # the card holds its layers (with their chat memory); the rest must fit the RAM budget
                # (all of it when the card can't take even one layer)
                on_card = need * gl / max(1, model.layers)
                # A mixture of experts: the engine puts every layer's small parts on the card first (about the active
                # share), then fills what is left of the card with whole layers, experts too (llama.cpp's fit.cpp,
                # step 4). Tlav once counted only the small parts, and 20-35B models that ran well on a 16 GB PC with
                # an 8 GB card were never offered again.
                small = on_card
                if model.is_moe and model.active_params_b:
                    small = need * (model.active_params_b - model.table_b) / max(model.params_b - model.table_b, 0.1)
                if mem - on_card > system_ram_budget_gb(main.hw) + 1e-9:
                    continue
                tps = _cluster_tps(model, quant, nodes, [1.0], ctx, kv)
                plan = Plan(model, quant, ctx, mem, tps, model.score(task) * quant.retention, kv,
                            nodes=list(nodes), split=[model.layers], gpu_layers=gl)
                plan.leans = mem - min(on_card, small) > system_ram_budget_gb(main.hw) + 1e-9
                # (how many experts the card takes is the engine's own guess: 4.5 GB must stay free, or a little more than usual)
                if plan.leans and mem - on_card > min(main.hw.ram_total_gb - 4.5, system_ram_budget_gb(main.hw)) \
                        and mem - on_card > system_ram_budget_gb(main.hw) - EXPERTS_AIR_GB:
                    continue
                plan.short_gb = short_of_ram_gb(mem - on_card, main.hw)
                if not plan.short_gb:
                    return plan
                # Other programs hold the RAM it needs. Measured: a 24B model promised 1.5 tokens/s and wrote
                # under 0.1, reading its file again for every word. A shorter chat memory may still fit.
                in_ram = 1 - on_card / need if need else 1.0
                # (a mixture of experts reads other experts for each word: only those that found no room come from the disk)
                missing = min(1.0, 1.5 * plan.short_gb / need) if model.is_moe else 1.0
                plan.est_tps = 1 / (1 / tps + model.active_gb(quant) * 1.074 * in_ram * missing / DISK_GBPS)
                from_disk = from_disk or plan
            continue
        # a cluster runs from RAM: the layers are split across the computers' memory (llama.cpp's
        # network backend), so graphics cards don't add room here
        caps = [max(0.0, (tight_ram_gb if tight else system_ram_budget_gb)(n.hw) - RUNTIME_OVERHEAD_GB) for n in nodes]
        most = [int(cap / need * model.layers + 1e-9) for cap in caps]         # whole layers each has room for
        if sum(most) < model.layers:
            continue
        split = _within(_split_layers(model.layers, caps), most)
        shares = [s / model.layers for s in split]
        tps = _cluster_tps(model, quant, nodes, shares, ctx, kv)
        # A helper that gets no layers would only be one more machine that has to be online.
        keep = [i for i, n in enumerate(split) if n > 0 or i == 0]
        used = [nodes[i] for i in keep]
        mem = need + RUNTIME_OVERHEAD_GB * len(used)
        return Plan(model, quant, ctx, mem, tps, model.score(task) * quant.retention, kv,
                    nodes=used, split=[split[i] for i in keep])
    return from_disk


def evaluate(model: Model, quant: Quant, hw: Hardware, effective_gbps: float,
             task: str = "chat", kv: str = DEFAULT_KV) -> Optional[Plan]:
    return evaluate_nodes(model, quant, [Node(hw, effective_gbps)], task, kv)


COMFORTABLE_TPS = 5.0  # roughly reading speed


def _quants_for(min_quant: str, quants: Optional[List[Quant]] = None) -> List[Quant]:
    """Compression levels to try, best quality first.

    `quants` describes the files that actually exist (e.g. a Hugging Face repo),
    using their real bits per weight; otherwise Tlav's standard levels are used.
    """
    if quants is not None:
        # Judge real files by how much quality their level keeps, not by bits/weight: hybrid
        # models ship smaller files, and IQ4_XS keeps almost Q4_K_M quality in less space.
        floor = catalog.QUANT_BY_NAME[min_quant].retention - 1e-9
        ok = [q for q in quants if q.retention >= floor and q.bpw < 12 and q.name not in ("F16", "BF16")]
        return sorted(ok, key=lambda q: (-q.retention, q.bpw))
    return [q for q in catalog.quants_down_to(min_quant) if q.name != "F16"]  # F16 never pays off on CPU


def plan_for_model(model: Model, nodes: List[Node], task: str = "chat", min_tps: float = 2.5,
                   min_quant: str = catalog.DEFAULT_MIN_QUANT, kv: str = DEFAULT_KV,
                   quants: Optional[List[Quant]] = None, now: bool = False) -> Optional[Plan]:
    """Pick the compression level (and machines) for one model.

    What other programs use at this moment doesn't change the pick (a 32 GB PC that ran a 35B model was offered a 9B
    because a browser was open): it is noted on the plan as `short_gb`, the RAM to free first. now=True: only what
    runs well in the memory that is free this minute.

    Use the least compression that still runs comfortably fast; if none is
    comfortable, use the most compressed allowed level (fastest), since the
    quality gap between Q6_K and Q4_K_M is far smaller than the speed gap.
    A model that fits on this computer alone is never split across the network.
    """
    small = model.a_little_smaller() if quants is None and min_quant == catalog.DEFAULT_MIN_QUANT else []
    real, nodes = nodes, nodes if now else apps_closed(nodes)
    ready = _quants_for(min_quant, quants) if quants is not None else model.ready_made(min_quant) or _quants_for(min_quant)

    def best_on(ns):
        usable = []
        # (the slightly smaller 4-bit files only when nothing else leaves room for a real chat: better a 9B at 97% of its
        # quality than a 4B at 97.5%)
        for levels in (ready, small):
            if not any(p.ctx >= 4096 for p in usable):
                for quant in levels:
                    plan = evaluate_nodes(model, quant, ns, task, kv)
                    if plan and plan.est_tps >= min_tps:
                        usable.append(plan)
        if not usable:
            return None
        # a compression level that squeezes the chat memory below 4,096 tokens (too short for a
        # file or a long chat) only when no level leaves that much
        roomy = [p for p in usable if p.ctx >= 4096]
        usable = roomy or usable
        # a file whose experts all fit in the RAM comes first; one that needs the card for them is taken as small as
        # allowed, to leave the RAM some air (a 27 GB file once filled a 32 GB PC to 96%)
        firm = [p for p in usable if not p.leans]
        if not firm:
            return usable[-1]
        usable = firm
        comfy = [p for p in usable if p.est_tps >= _purpose.comfortable]
        best = comfy[0] if comfy else usable[-1]
        # A level at least twice as fast that is worth more overall wins: typically the one that
        # fits entirely in a graphics card's memory instead of spilling into RAM.
        jump = [p for p in usable if p.est_tps >= best.est_tps * 2 and worth(p) > worth(best)]
        return max(jump, key=worth) if jump else best

    local = best_on(nodes[:1])
    if local and not now:
        today = evaluate_nodes(model, local.quant, real[:1], task, kv, on_disk=True)
        local.nodes = list(real[:1])
        local.short_gb = today.short_gb if today else max(0.5, local.memory_gb - ram_budget_gb(real[0].hw))
        if today and today.ctx < local.ctx and not today.short_gb:      # it fits today with a shorter chat memory only
            local.short_gb = max(0.5, short_of_ram_gb(local.memory_gb - local.gpu_gb, real[0].hw))
    if local or len(nodes) == 1:
        return local
    return best_on(nodes)


def attach_draft(plan: Plan, min_params_b: float = 3.0) -> Plan:
    """Add a small draft model for speculative decoding when RAM allows.

    The big model verifies every drafted token, so the output is exactly what
    the big model alone would produce; only speed changes.
    """
    if plan.is_cluster or plan.model.is_moe or not plan.model.draft or plan.model.params_b < min_params_b:
        return plan
    try:
        d = catalog.get(plan.model.draft)
    except KeyError:
        return plan
    dq = catalog.QUANT_BY_NAME["Q8_0"]
    extra = d.weights_gb(dq) + d.kv_cache_gb(plan.ctx, KV_BYTES[plan.kv]) + 0.2
    if plan.memory_gb + extra <= plan.nodes[0].budget and d.weights_gb(dq) < plan.model.weights_gb(plan.quant) / 3:
        plan.draft = d
        plan.memory_gb += extra
    return plan


def candidates(hw: Hardware, effective_gbps: float, task: str = "chat", min_tps: float = 2.5,
               min_quant: str = catalog.DEFAULT_MIN_QUANT, kv: str = DEFAULT_KV,
               workers: Optional[List[Node]] = None, models: Optional[List[Model]] = None, now: bool = False) -> List[Plan]:
    """Best plan per model, sorted best first. `workers` enables cluster plans. now: see plan_for_model."""
    nodes = [Node(hw, effective_gbps)] + list(workers or [])
    plans = []
    for model in models if models is not None else catalog.load():
        if task == "code" and "code" not in model.tags and model.score("code") < 60:
            continue
        if task == "math" and not ({"math", "reasoning"} & set(model.tags) or "math" in model.quality):
            continue           # step-by-step solving needs a model that reasons or was trained on maths
        plan = plan_for_model(model, nodes, task, min_tps, min_quant, kv, now=now)
        if plan:
            plans.append(plan)
    # a chat memory of 1,024 tokens is over after a question or two: only when nothing else fits
    plans = [p for p in plans if p.ctx >= 2048] or plans
    # quality first; prefer faster when quality is within 1 point
    return rank(plans)


def fit_target(model: Model, node: Node, kv: str = DEFAULT_KV, min_bpw: float = 3.9,
               min_tps: float = 0.0) -> Optional[tuple]:
    """(file size in GB, context) for an exact-fit build: the RAM left after the context
    cache and buffers goes to weights, capped at Q8_0 (more bits stop helping) and at the
    size that still generates `min_tps` tokens per second."""
    q8 = model.weights_gb(catalog.QUANT_BY_NAME["Q8_0"])
    if min_tps > 0:
        # bytes read per token scale with file size: stream share of all weights
        share = model.active_gb(catalog.QUANT_BY_NAME["Q8_0"]) / q8
        q8 = min(q8, _node_gbps(node, model, catalog.QUANT_BY_NAME["Q8_0"], q8) / min_tps / 1.074 / share)
    for ctx in CONTEXT_CHOICES:
        ctx = min(ctx, model.max_ctx)
        room = (node.budget - model.kv_cache_gb(ctx, KV_BYTES[kv]) - overhead_gb(model)) / (1 - model.table_b / model.params_b)
        if room * 8 * 1024 ** 3 / (model.params_b * 1e9) >= max(min_bpw, 4.5 if ctx > 2048 else min_bpw):
            return round(min(room, q8) * 0.98, 2), ctx
    return None


def shortlist(plans: List[Plan], n: int = 5) -> List[Plan]:
    """The top `n` models (one plan per model, already sorted best first)."""
    seen, out = set(), []
    for p in plans:
        if p.model.id not in seen:
            seen.add(p.model.id)
            out.append(p)
    return out[:n]


@dataclass(frozen=True)
class Purpose:
    """What the person wants the AI for: it changes how speed is weighed against quality."""
    key: str
    label: str
    hint: str
    task: str = "chat"
    min_tps: float = 2.5          # slower than this is never picked
    comfortable: float = 5.0      # reading speed: below it, every halving costs `slow_weight`
    enough: float = 10.0          # faster than this no longer counts: quality decides
    speed_weight: float = 4.0     # quality points per doubling of speed, between comfortable and enough
    slow_weight: float = 6.0
    thinking_bonus: float = 0.0   # for models that can reason step by step before answering
    think: Optional[bool] = None  # reasoning on in the chat (None: Tlav decides from the speed)


PURPOSES = {
    "everyday": Purpose("everyday", "Everyday chat", "a good balance of smart and quick"),
    "fast": Purpose("fast", "Fast answers", "replies appear quickly; a lighter model",
                    min_tps=6.0, comfortable=10.0, enough=25.0, speed_weight=7.0, slow_weight=10.0, think=False),
    "thinking": Purpose("thinking", "Deep thinking", "thinks hard questions through step by step; slower",
                        min_tps=2.0, comfortable=4.0, enough=8.0, speed_weight=2.5, slow_weight=5.0,
                        thinking_bonus=6.0, think=True),
    "code": Purpose("code", "Coding", "writes, fixes and explains code", task="code"),
    "math": Purpose("math", "Maths", "solves maths problems step by step; slower",
                    task="math", min_tps=2.0, comfortable=4.0, enough=8.0, speed_weight=2.5, slow_weight=5.0,
                    thinking_bonus=6.0, think=True),
    "health": Purpose("health", "Health questions", "medical knowledge; it is not a doctor", task="health"),
}

HEALTH_NOTE = ("Health answers can be wrong. They are not medical advice: "
               "see a doctor for anything that matters.")
_purpose = PURPOSES["everyday"]


def use_purpose(key: Optional[str]) -> Purpose:
    """Set what the picks are for (stays until changed). Unknown or None: everyday chat."""
    global _purpose
    _purpose = PURPOSES.get(key or "everyday", PURPOSES["everyday"])
    return _purpose


def purpose() -> Purpose:
    return _purpose


def worth(p: Plan) -> float:
    """Quality, adjusted for speed and chat memory, for what the person wants (`use_purpose`).
    Everyday chat: each doubling of tokens/s up to 10 is worth 4 quality points, each halving below
    reading speed (5) costs 6. So a model a few points better that answers five times slower doesn't
    win (a dense 27B at 3 tokens/s against a mixture-of-experts 35B at 18), while on an old PC the
    clearly better model still does (Qwen3.5 9B at 3 tokens/s beats Qwen3.5 4B at 5). Fast answers
    weigh speed far more; deep thinking weighs it less and prefers models that can reason."""
    u = _purpose
    tps = min(max(p.est_tps, 0.1), u.enough)
    # a short chat memory (context) counts against a model too: 2 points per halving below 4096
    short = 2.0 * math.log2(4096 / p.ctx) if 0 < p.ctx < 4096 else 0.0
    gain = math.log2(tps / u.comfortable)
    weight = u.speed_weight if gain >= 0 else u.slow_weight     # slower than reading speed hurts more
    guess = 2.0 if p.model.estimated else 0.0     # quality only estimated (found on Hugging Face): no close calls
    thinks = u.thinking_bonus if "reasoning" in p.model.tags else 0.0
    return p.quality + weight * gain - short - guess + thinks


def rank(plans: List[Plan]) -> List[Plan]:
    """Best first: quality adjusted for speed; faster when within 1 point, then more free RAM. Models Tlav doesn't
    know to be made for chatting come after all the others, however good their guessed score."""
    return sorted(plans, key=lambda p: (p.model.proven, round(worth(p)), p.est_tps, -p.memory_gb), reverse=True)


def best(hw: Hardware, effective_gbps: float, **kw) -> Optional[Plan]:
    c = candidates(hw, effective_gbps, **kw)
    return c[0] if c else None


def best_quant_for(model: Model, hw: Hardware, effective_gbps: float,
                   min_quant: str = catalog.AGGRESSIVE_MIN_QUANT, kv: str = DEFAULT_KV,
                   workers: Optional[List[Node]] = None) -> Optional[Plan]:
    """Least compression that still fits (used by `tlav compress --fit` and `setup --model`)."""
    nodes = [Node(hw, effective_gbps)] + list(workers or [])
    for ns in ([nodes[0]], nodes) if workers else ([nodes[0]],):
        for quant in _quants_for(min_quant):
            plan = evaluate_nodes(model, quant, ns, kv=kv)
            if plan:
                return plan
    return None
