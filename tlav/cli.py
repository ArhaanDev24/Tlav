"""Tlav command line interface."""

import argparse
import contextlib
import http.client
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

from . import (__version__, anim, benchmark, catalog, chat, cluster, compress, config, discover, engines, finder, gguf,
               hardware, hub, media, media_find, planner, remote, runtime, screen, server, service, tuner, ui, web)


# ------------------------------------------------------------------ helpers

def _min_quant(args) -> str:
    if getattr(args, "max_quality", False):
        return "Q6_K"
    return catalog.AGGRESSIVE_MIN_QUANT if getattr(args, "aggressive", False) else catalog.DEFAULT_MIN_QUANT


def _nodes(args) -> List[planner.Node]:
    """This computer (real or simulated) plus cluster workers if requested."""
    rams = getattr(args, "ram", None)
    if rams:
        sims = [hardware.simulated(r, cores=args.cores, simd=args.simd, gpu=args.gpu, vram_gb=args.vram)
                for r in rams]
        bw = args.bandwidth or 16.0  # dual-channel DDR3-1600 (e.g. 2013 iMac) decodes at ~16 GB/s
        nodes = [planner.Node(sims[0], bw)]
        nodes += [planner.Node(h, bw, endpoint=f"simulated-{i}:50052", latency_ms=0.5, name=f"simulated PC {i}")
                  for i, h in enumerate(sims[1:], 2)]
        return nodes
    hw = hardware.detect()
    nodes = [planner.Node(hw, benchmark.cached_or_run()["effective_gbps"])]
    if getattr(args, "cluster", False):
        workers = cluster.saved_workers()
        if not workers:
            sys.exit("No cluster workers saved. Run `tlav worker` on the other PCs, then `tlav cluster scan`.")
        nodes += cluster.to_nodes(workers)
        if len(nodes) == 1:
            sys.exit("None of the saved workers are reachable.")
    return nodes


def _where(p: planner.Plan) -> str:
    if not p.is_cluster:
        if p.gpu_layers:
            return "graphics card" if p.gpu_layers >= p.model.layers else f"card {p.gpu_layers}/{p.model.layers} + RAM"
        return "this PC"
    return " + ".join(f"{_node_label(n, p.nodes)}:{s}L" for n, s in zip(p.nodes, p.split))


def _feel(tps: float) -> str:
    return "fast" if tps >= 15 else "comfortable" if tps >= 6 else "steady" if tps >= 2.5 else "slow"


def _secs(x: float) -> str:
    return "-" if x == float("inf") else f"{x:.0f} s" if x < 90 else f"{x / 60:.1f} min"


def _facts(p: planner.Plan) -> dict:
    """What a model will be like on this computer, in words: one place, so every list says the same."""
    est = "~" if p.model.estimated else ""
    ctx = f"{p.ctx // 1024}K" if p.ctx >= 1024 else str(p.ctx)
    runs = [_where(p) if p.is_cluster or p.gpu_layers else "processor and RAM", f"{p.memory_gb:.1f} GB",
            f"{ctx} context"] + (["+ helper model"] if p.draft else [])
    return {
        "compression": f"{p.quant.name} · {p.quant.bpw:.1f} bits",
        "kept": f"{p.quant.retention * 100:.1f}%",
        "quality": f"{est}{p.quality:.0f}",
        "original": f"{est}{p.quality_original:.0f}",
        "quality_line": f"quality {est}{p.quality:.0f} ({est}{p.quality_original:.0f} uncompressed) · "
                        f"{p.quant.name} keeps ~{p.quant.retention * 100:.1f}%",
        "speed_line": f"~{p.est_tps:.1f} tokens/s ({_feel(p.est_tps)}) · 100 words in ~{_secs(p.seconds_per_100_words)}",
        "runs_line": " · ".join(runs),
        "words": _secs(p.seconds_per_100_words),
        "feel": _feel(p.est_tps),
    }


MORE_SHOWN = 20          # setup's "More models": how many it lists


def _say_ram(plan, nodes, args, ranked) -> None:
    """Setup, when other programs hold much of the RAM: the picked model would be slow until some are closed."""
    hw = nodes[0].hw
    if plan.is_cluster or not hw.ram_available_gb:
        return
    free = f"{hw.ram_available_gb:.1f} GB of RAM is free now"
    here = planner.evaluate_nodes(plan.model, plan.quant, nodes[:1], args.task, plan.kv, on_disk=True)
    if here and here.short_gb:
        ui.detail(f"{free}: close other programs before you use it (about {here.short_gb:.0f} GB more), or it reads from the "
                  f"disk for every word (~{here.est_tps:.1f} tokens/s instead of ~{plan.est_tps:.1f})")
        return


def _warn_low_ram(model_path, s: dict) -> None:
    """Said before a start: the free RAM is too little for the model, so it would crawl."""
    if s.get("rpc"):
        return
    hw = _local_hw()
    import dataclasses
    now = dataclasses.replace(hw, ram_available_gb=hardware._ram()[1])
    need = planner.file_ram_gb(model_path) + 0.4
    if s.get("gpu_layers") == "auto":
        need -= planner.gpu_budget_gb(hw)
    short = 0.0 if hw.gpu == "metal" and not now.ram_available_gb else planner.short_of_ram_gb(need, now)
    if short:
        ui.warn(f"Only {now.ram_available_gb:.1f} GB of RAM is free and this model needs about {need:.1f} GB.")
        ui.detail("It will be very slow, reading from the disk for every word. Close other programs, or pick a smaller "
                  "model with tlav setup.")


def _choice_row(p: planner.Plan, tag: str = "") -> tuple:
    """One short line per model when setup asks which to download: size, speed, quality."""
    return (p.model.name, f"{p.model.weights_gb(p.quant):.1f} GB · {_feel(p.est_tps)}, "
                          f"tokens/s ~{p.est_tps:.1f} · quality {_facts(p)['quality']}", tag)


def _about(p: planner.Plan, shown: List[planner.Plan], first: bool) -> str:
    """What sets this model apart from the others on the page, in a few words."""
    smart = (p.quality, p.est_tps) == max((x.quality, x.est_tps) for x in shown)        # (equally good: the quicker one)
    quick = p.est_tps == max(x.est_tps for x in shown)
    light = p.memory_gb == min(x.memory_gb for x in shown)
    slow = p.est_tps < 5
    if not p.model.proven:
        return "Not known to be a chat model"
    if smart:
        return "The most capable of these" + (", takes its time" if slow else ", and quick" if p.est_tps >= 10 else "")
    if first:
        return "The best balance for this computer"
    if light:
        return "The lightest of these"
    if quick:
        return "The quickest of these"
    return {"slow": "Slow here", "steady": "A steady pace"}.get(_feel(p.est_tps), "A comfortable pace")


def _model_card(p: planner.Plan, about: str, tag: str) -> "screen.Item":
    """A model on setup's page: speed and size at the right, and two bars to compare them at a glance (speed on a
    doubling scale: 1 token/s is empty, 64 is full)."""
    fast = math.log2(max(1.0, p.est_tps)) / 6
    if p.short_gb:
        about = f"Close other programs first, to free {p.short_gb:.0f} GB" if p.short_gb >= 1 else "Close a program or two first"
    facts = f"~{p.est_tps:.1f} tokens/s · {p.model.weights_gb(p.quant):.1f} GB"
    quality = f"quality {_facts(p)['quality']}"
    return screen.Item(p.model.name, about, facts, tag, facts=f"{quality} · {facts}",
                       bars=[(quality.ljust(11), (p.quality - 30) / 65), ("fast", fast)])


def _this_pc(choices) -> str:
    """What the picks were made for, in a few words: a wrong memory size or a card that isn't used shows at once."""
    nodes = max((p.nodes for p in choices), key=len)
    if not nodes:
        return "this computer"
    if len(nodes) > 1:
        return f"these {len(nodes)} computers"
    hw = nodes[0].hw
    card = re.sub(r"NVIDIA |GeForce |AMD |\((?:R|TM)\)", "", hw.gpu_name or "").strip()
    out = f"{hw.ram_total_gb:.0f} GB of RAM"
    if hw.gpu == "metal":
        return out + " (Apple graphics)"
    if hw.gpu_kind == "discrete" and card:
        out += f" and the {card} ({hw.gpu_vram_gb:.0f} GB" + ("" if hw.uses_gpu else ", not used") + ")"
    return out


def _pick_model(choices, tags, more, files) -> Optional[tuple]:
    """Setup's model page: (chosen plan), or None for "back". "More models" opens the longer list."""
    page = screen.flow()
    at = 0
    while True:
        page.title, page.notes = "Pick a model", []
        page.sub = f"The best for {_this_pc(choices)}. Quality is out of 100" + (
            ", ~ means estimated." if any(p.model.estimated for p in choices) else ".")
        cards = [_model_card(p, _about(p, choices, i == 0), " · ".join(
            x.capitalize() for x in tags[i].split(" · ") if x in ("recommended", "downloaded", "in use", "fits right now"))) for i, p in enumerate(choices)]
        if more:
            cards.append(screen.Item("More models", f"{len(more)} more that run here, best first"))
        k = screen.choose(cards, at, back=True)
        if k is None:
            return None
        if k < len(choices):
            return choices[k]
        rest = more[:MORE_SHOWN]
        page.title, page.sub = "More models", f"The best {len(rest)} of {len(more)} more that run on this computer."
        j = screen.choose([_model_card(p, _feel(p.est_tps).capitalize(), "Downloaded" if _model_file_present(p, files) else
                                       "" if p.model.proven else "may not chat")
                           for p in rest], 0, back=True)
        if j is not None:
            return rest[j]
        at = k


def _node_label(n, nodes) -> str:
    """A computer's short name; with its port when two helpers share a name (two on one PC)."""
    def short(full: str) -> str:                       # "arno-pc.fritz.box" -> "arno-pc"; an address stays whole
        return full if re.fullmatch(r"[\d.]+", full) else full.split(".")[0]
    name = short(n.name)
    if n.endpoint and sum(1 for m in nodes if short(m.name) == name) > 1:
        return f"{name} :{n.endpoint.rsplit(':', 1)[1]}"
    return name


def _say(text: str, indent: str = "") -> None:
    """print(), but a long line in a narrow terminal breaks between words, not inside them."""
    if sys.stdout.isatty() and len(text) > ui.width():
        import textwrap
        text = "\n".join(textwrap.wrap(text, ui.width() - 1, subsequent_indent=indent or "  "))
    print(text)


def _print_plans(plans, top):
    """Every listed model with its quality after compression and how it will run here."""
    if sys.stdout.isatty() and ui.width() < 100:            # a narrow window: three short lines per model
        for i, p in enumerate(plans[:top], 1):
            f = _facts(p)
            print(f"{i:<3}{p.model.name} · {p.quant.name}{' +draft' if p.draft else ''}")
            _say(f"   {f['quality_line']}", "   ")
            _say(f"   {f['speed_line']} · {f['runs_line']}", "   ")
    else:
        print(f"{'#':<3}{'Model':<28}{'Compression':<12}{'Kept':>7}{'Quality':>9}{'(orig)':>7}{'RAM':>8}"
              f"{'Speed':>11}{'100 words':>11}  {'Context':<8}Where")
        for i, p in enumerate(plans[:top], 1):
            f = _facts(p)
            print(f"{i:<3}{p.model.name[:27]:<28}{p.quant.name:<12}{f['kept']:>7}{f['quality']:>9}"
                  f"{'(' + f['original'] + ')':>7}{p.memory_gb:>6.1f}GB{p.est_tps:>7.1f} t/s{f['words']:>11}  "
                  f"{p.ctx:<8}{_where(p)}{' +draft' if p.draft else ''}")
    _say("Quality: out of 100, after compression (uncompressed in brackets) · "
         "Kept: how much of the original the compression keeps.")
    if any(p.model.estimated for p in plans[:top]):
        _say("~ quality estimated from size and release date (model found on Hugging Face)")


def _cluster_notes(plan: planner.Plan) -> None:
    if not plan.is_cluster:
        return
    print("\n  Cluster: layers are split across machines, so their RAM adds up. Every token passes through")
    print("  each machine in turn: this runs a BIGGER model, not a faster one. Use Ethernet if you can.")
    for n, s in zip(plan.nodes, plan.split):
        lat = f", {n.latency_ms:.1f} ms, {cluster.network_advice(n.latency_ms, cluster.is_far(n.endpoint))}" if n.endpoint else ""
        print(f"    {_node_label(n, plan.nodes):<22} {s:>3} layers  budget {n.budget:.1f} GB{lat}")
    far = [(n, s) for n, s in zip(plan.nodes, plan.split) if n.endpoint and cluster.is_far(n.endpoint)]
    for n, s in far:
        gb = plan.model.weights_gb(plan.quant) * s / max(1, plan.model.layers)
        print(f"  The first time, {gb:.1f} GB of the model travels to {n.name} over the internet (that can take a "
              "while); it keeps a copy, so later starts are quick.")


def _fast_hint(plan, speed: float, nodes, args) -> Optional[str]:
    """A slow pick (under reading speed): name what `--for fast` would pick here, when it's clearly quicker.
    People reading 3 tokens/s often don't know a lighter model answers three times faster."""
    if not speed or speed >= 5 or plan.is_cluster or getattr(args, "purpose", None) == "fast" or not nodes:
        return None
    keep = planner.purpose().key
    try:
        u = planner.use_purpose("fast")
        kv = getattr(args, "kv", None) or planner.DEFAULT_KV
        plans = planner.candidates(nodes[0].hw, nodes[0].gbps, task="chat", min_tps=u.min_tps,
                                   min_quant=_min_quant(args), kv=kv)[:5]
        # the same check `--for fast` makes: the real files on Hugging Face (a few KB each), so the hint
        # names what it would really pick. Offline: no hint rather than a guess.
        plans = planner.rank([c.plan for c in finder.refine(plans, nodes, "chat", u.min_tps, _min_quant(args), kv)
                              if c.plan])
    except Exception:  # noqa: BLE001 - only a hint
        return None
    finally:
        planner.use_purpose(keep)
    fast = next((p for p in plans if p.model.id != plan.model.id), None)
    if not fast or fast.est_tps < 1.5 * max(speed, plan.est_tps):
        return None
    return f"Want quicker answers? `tlav setup --for fast` picks {fast.model.name} (~{fast.est_tps:.0f} tokens/s here)."


def _apply_purpose(args, ask: bool = False) -> planner.Purpose:
    """What the AI is for: from --for, --task code, the person's answer (setup), or the last choice."""
    key = getattr(args, "purpose", None)
    if not key and getattr(args, "task", "chat") == "code":
        key = "code"
    if not key and ask:
        key = _ask_purpose(config.load_state().get("purpose") or "everyday")
    args.media = key if key in media.KINDS else None
    if args.media:
        key = None                    # the chat side keeps its last purpose
    key = key or config.load_state().get("purpose") or "everyday"
    u = planner.use_purpose(key)
    args.purpose = u.key
    args.task = u.task
    if getattr(args, "min_tps", None) is None:
        args.min_tps = u.min_tps
    return u


# other words people use for a purpose (`--for maths`, `--for medical`)
PURPOSE_WORDS = {"maths": "math", "mathematics": "math", "medical": "health", "medicine": "health",
                 "doctor": "health", "coding": "code", "think": "thinking", "picture": "pictures",
                 "images": "pictures", "image": "pictures", "songs": "music", "speech": "voice"}


def _purpose_word(v: str) -> str:
    v = (v or "").strip().lower()
    return PURPOSE_WORDS.get(v, v)


# The first question, as people read it: what they want to do, in plain professional words.
MENU = {
    "everyday": ("Everyday assistant", "Questions, writing and advice"),
    "fast": ("Quick answers", "A lighter model that replies fast"),
    "thinking": ("Deep reasoning", "Works hard problems through step by step"),
    "code": ("Coding", "Writes, fixes and explains code"),
    "math": ("Maths", "Solves maths problems step by step"),
    "health": ("Health questions", "Medical knowledge; not a doctor"),
    "pictures": ("Images", "Pictures from a description, or edit your own"),
    "video": ("Video", "Short clips from a description"),
    "voice": ("Text to speech", "Natural voices, saved as audio files"),
    "listen": ("Speech to text", "Transcribe recordings or the microphone"),
    "music": ("Music", "Songs with vocals from a style and lyrics"),
}


def _section(title: str, note: str = "") -> None:
    head = title + (f" · {note}" if note else "")
    rule = "─" * max(4, 46 - len(head))
    print(f"    {ui.c(ui.BOLD, title)}{ui.c(ui.DIM, (' · ' + note) if note else '')} {ui.c(ui.DIM, rule)}"
          if ui.ON else f"    {head}")


def _ask_number(n: int, default: int, extra=None) -> int:
    """'Choose 1-n [default]': a number (or a word `extra` understands); asks again on anything else."""
    while True:
        try:
            ans = input(f"  Choose 1-{n} {ui.c(ui.DIM, f'[{default}]')}: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
        if not ans:
            return default
        if ans.isdecimal() and 1 <= int(ans) <= n:
            return int(ans)
        hit = extra(ans) if extra else None
        if hit:
            return hit
        print(f"  {ui.c(ui.DIM, f'Type a number from 1 to {n}, or press Enter for {default}.')}")


def _ask_purpose(default: str = "everyday") -> str:
    """Asked before any model is picked: the pick depends on it. Chat first, then the models that
    create images, video, speech and music (in the browser). A kind this computer has too little
    memory for says so before anyone picks it."""
    chats, makes = list(planner.PURPOSES), list(media.KINDS)
    keys = chats + makes
    try:
        hw = _local_hw()
        budget = planner.system_ram_budget_gb(hw)
    except Exception:  # noqa: BLE001
        hw, budget = None, None
    calm = screen.flow() and screen.has_keys()
    items = []
    if not calm:
        print(f"  {ui.c(ui.ORANGE, '?')} {ui.c(ui.BOLD, 'What would you like to do?')}")
        print()
    for i, k in enumerate(keys, 1):
        if i == 1 and not calm:
            _section("Chat", "terminal or browser")
        if i == len(chats) + 1 and not calm:
            print()
            _section("Create", "opens in your browser")
        label, hint = MENU[k]
        note = ""
        if k in media.KINDS and budget is not None:
            need = media.too_small(k, hw)
            if need > budget:
                note = f"  (needs {need:.0f} GB of memory, this PC has {budget:.0f} GB for it)"
            elif k in ("video", "music") and hw is not None and not (hw.uses_gpu or hw.gpu == "metal"):
                note = "  (slow without a graphics card)"
        if calm:
            items.append(screen.Item(label, note.strip(" ()").replace("needs", "Needs", 1) if "needs" in note else
                                     f"{hint.split(' from ')[0]}, slow without a graphics card" if note else hint,
                                     group="Chat" if k in chats else "Create, in your browser"))
            continue
        print(f"     {ui.c(ui.BOLD, str(i))}  {label:<20} {ui.c(ui.DIM, hint + note)}")
    if not calm:
        print()
    d = keys.index(default) + 1 if default in keys else 1
    names = {k: [MENU[k][0].lower(),
                 (planner.PURPOSES[k].label if k in planner.PURPOSES else media.KINDS[k].label).lower()]
             for k in keys}

    def by_words(ans: str):
        for k in keys:
            if ans == k or k.startswith(ans) or (len(ans) >= 3 and any(n.startswith(ans) for n in names[k])):
                return keys.index(k) + 1
        words = [k for k in keys if len(ans) >= 3 and any(w.startswith(ans) for n in names[k] for w in n.split())]
        return keys.index(words[0]) + 1 if len(words) == 1 else None
    if calm:
        screen.flow().title = "What would you like to do?"
        return keys[screen.choose(items, d - 1, match=lambda t: (by_words(t) or 0) - 1 if by_words(t) else None, single=True)]
    return keys[_ask_number(len(keys), d, by_words) - 1]


def _pick_one(title: str, rows: List[tuple], back: bool = False) -> Optional[int]:
    """A short numbered list of good options, best first: [(name, details, tag)]. Returns the index."""
    if screen.flow() and screen.has_keys():
        screen.flow().title, screen.flow().sub = title, ""
        return screen.choose([screen.Item(n, d.strip() if isinstance(d, str) else " · ".join(d), tag=t.capitalize()) for n, d, t in rows], back=back)
    print(f"  {ui.c(ui.ORANGE, '?')} {ui.c(ui.BOLD, title)}")
    width = max(len(r[0]) for r in rows) + 2
    for i, (name, details, tag) in enumerate(rows, 1):
        badge = f"  {ui.c(ui.GREEN if i == 1 else ui.ORANGE, tag)}" if tag else ""
        if isinstance(details, list):       # several lines of facts under the name
            print(f"     {ui.c(ui.BOLD, str(i))}  {ui.c(ui.BOLD, name)}{badge}")
            for line in details:
                _say(f"        {line}", "        ")
            continue
        print(f"     {ui.c(ui.BOLD, str(i))}  {name:<{width}}{ui.c(ui.DIM, details)}{badge}")
    return _ask_number(len(rows), 1) - 1


def _tags(values: List[float], higher_better: bool, word: str) -> List[str]:
    """'recommended' for the first; `word` for the best of the rest on this measure."""
    tags = ["recommended"] + [""] * (len(values) - 1)
    rest = range(1, len(values))
    if len(values) > 1:
        best = max(rest, key=lambda i: values[i]) if higher_better else min(rest, key=lambda i: values[i])
        if (values[best] > values[0]) if higher_better else (values[best] < values[0]):
            tags[best] = word
    return tags


def _any_disk(nodes):
    """The same computers with the free disk space left out of it (0 means unknown)."""
    import dataclasses
    return [dataclasses.replace(nodes[0], hw=dataclasses.replace(nodes[0].hw, disk_free_gb=0.0))] + list(nodes[1:])


def _disk_words(plan, nodes) -> str:
    """It's the disk that's too full, not the memory that's too small: say that."""
    return (f"Not enough disk space: {plan.model.name} needs about {plan.model.weights_gb(plan.quant) * 1.1:.1f} GB and "
            f"only {nodes[0].hw.disk_free_gb:.1f} GB is free. Free some space (`tlav remove` deletes models you don't use), "
            "then run the same command again.")


def _choose(args, nodes, show: int = 5):
    """Rank the catalog for these machines, then check the top models against the files that
    really exist on Hugging Face (exact sizes, no weights downloaded). Returns ranked plans."""
    if not getattr(args, "offline", False):
        discover.refresh_if_stale()
    plans = planner.candidates(nodes[0].hw, nodes[0].gbps, task=args.task, min_tps=args.min_tps,
                               min_quant=_min_quant(args), kv=args.kv, workers=nodes[1:])
    if not plans:
        return []
    short = planner.shortlist(plans, show)
    if getattr(args, "offline", False):
        _say(f"  Ranked {len(plans)} models by their specs (offline: sizes are estimates).")
        return plans
    checked = finder.refine(short, nodes, args.task, args.min_tps, _min_quant(args), args.kv)
    if all(c.plan is None and c.note.startswith("could not check") for c in checked):
        _say(f"  Ranked {len(plans)} models by their specs (Hugging Face unreachable: sizes are estimates).")
        return plans
    # One that couldn't be checked keeps its place: Hugging Face being busy for a moment once cost people the best model
    unsure = [c.estimate for c in checked if c.plan is None and c.note.startswith("could not check")]
    good = [c.plan for c in checked if c.plan] + unsure
    dropped = [c for c in checked if c.plan is None and c.estimate not in unsure]
    _say(f"  Ranked {len(plans)} models by your PC's specs, then checked the top {len(short)} "
         f"against their real files:")
    for c in dropped:
        print(f"    - {c.estimate.model.name}: {c.note}")
    looked = {p.model.id for p in short}
    # (ranked all together: a model that turned out smaller or bigger than listed may now stand higher or lower)
    return planner.rank(good + [p for p in plans if p.model.id not in looked]) or plans


# ------------------------------------------------------------------ info commands

def cmd_doctor(args):
    hw = hardware.detect()
    if args.json:
        print(json.dumps(hw.to_dict(), indent=2))
        return
    print(hw.summary())
    print(f"\nModel RAM budget: {planner.ram_budget_gb(hw):.1f} GB")
    note = runtime.platform_note(hw)
    if note:
        print("Note:", note)
    rt = runtime.status()
    print("\nRuntime (llama.cpp):", "installed" if rt["llama-server"] else "not installed (`tlav install-runtime`)")
    print("Cluster support:    ", ("yes" if runtime.can_lead_cluster() else
                                   "joins as a helper only; " + runtime.no_cluster_help(hw)) if rt["rpc-server"] else
          ("no (type `tlav install-runtime` to get the engine made for this Mac, which can)"
           if runtime.old_mac_build_fits(hw) else "no: the universal engine can't join a cluster (chat works). "
           + runtime.no_cluster_help(hw))
          if runtime.is_llamafile() else
          "no (reinstall runtime: `tlav install-runtime`)")
    from . import update
    latest = update.check()
    print("Tlav:               ", __version__ + (f" (Tlav {latest} is out: `tlav update`)" if latest else ""))
    workers = cluster.saved_workers()
    if workers:
        print(f"Cluster workers:     {len(workers)} saved ({', '.join(w['endpoint'] for w in workers)})")
    config.save_state(hardware=hw.to_dict())


def _check_model_file(path) -> Path:
    """Stop early, in plain words, when a file given on the command line isn't a usable model."""
    p = Path(path).expanduser()
    if not p.is_file():
        sys.exit(f"Model file not found: {p}")
    try:
        gguf.read(str(p))
    except (ValueError, OSError, EOFError, struct.error):
        sys.exit(f"{p.name} isn't a complete model file (GGUF). If it's a download that stopped, delete it and "
                 "download it again.")
    return p


def cmd_bench(args):
    print("Measuring memory bandwidth (this decides how fast models can run)...")
    b = benchmark.quick_benchmark()
    print(f"  raw memory bandwidth:  {b['bandwidth_gbps']:.1f} GB/s")
    print(f"  usable for inference:  {b['effective_gbps']:.1f} GB/s")
    if not args.real:
        return
    active = config.load_state().get("active", {})
    model = args.model or active.get("path")
    if not model:
        sys.exit("No model to benchmark; pass --model PATH or run `tlav setup` first.")
    hw = hardware.detect()
    model = str(_check_model_file(model))
    print(f"Running llama-bench on {Path(model).name} ...")
    r = benchmark.real_benchmark(model, hw.physical_cores, runtime.require("llama-bench"))
    if not r:
        print("  llama-bench failed.")
        return
    print(f"  prompt processing: {r.get('prompt_tps', 0):.1f} tok/s")
    print(f"  generation:        {r.get('gen_tps', 0):.1f} tok/s")
    info = gguf.read(model)
    m = info.to_model("bench")
    q = catalog.quant_from_file(Path(model).stat().st_size, m.params_b)
    import dataclasses                      # this test runs on the processor, so it is compared with that
    predicted = planner.estimate_tps(m, q, b["effective_gbps"], dataclasses.replace(hw, gpu_offload=False))
    cal = benchmark.calibrate(r.get("gen_tps", 0), predicted)
    print(f"  predicted {predicted:.1f} tok/s -> calibration factor now {cal:.2f} (used for future estimates)")


def cmd_models(args):
    if args.update:
        try:
            print(f"Hand-scored catalog updated: {catalog.update()} models.")
        except Exception as e:
            import urllib.error
            why = "no internet" if isinstance(e, (urllib.error.URLError, OSError)) else str(e)[:60]
            print(f"Hand-scored catalog not updated ({why}); using the built-in one.")
        print("Searching Hugging Face for new original models from trusted publishers...")
        try:
            found = discover.update()
        except Exception as e:
            sys.exit(friendly_error(e))
        print(f"{len(found)} more models are now part of every search. `tlav models` lists them all.")
        return
    print(f"{'ID':<22}{'Name':<28}{'Params':>8}  Q4_K_M size  Tags")
    q4 = catalog.QUANT_BY_NAME["Q4_K_M"]
    models = catalog.load()
    for m in sorted(models, key=lambda m: (m.estimated, m.params_b)):
        size = f"{m.params_b:.1f}B" + ("*" if m.is_moe else "")
        src = "  (found on Hugging Face)" if m.estimated else ""
        print(f"{m.id[:21]:<22}{m.name[:27]:<28}{size:>8}  {m.weights_gb(q4):>8.1f} GB  {', '.join(m.tags)}{src}")
    print("\n* mixture-of-experts: reads only a few billion parameters per token, so it runs fast.")
    age = discover.age_days()
    print(f"{sum(m.estimated for m in models)} models found on Hugging Face "
          + (f"{age:.0f} days ago" if age is not None else "(none yet)") + "; `tlav models --update` refreshes.")
    print("Not listed? `tlav search <name>` finds any GGUF model on Hugging Face.")
    print("\nCompression levels:")
    for q in catalog.QUANTS:
        print(f"  {q.name:<8} {q.bpw:>5.2f} bits/weight  keeps ~{q.retention * 100:.1f}% quality  ({q.note})")


def cmd_recommend(args):
    u = _apply_purpose(args)
    if getattr(args, "media", None):
        return _recommend_media(args.media, _nodes(args)[0].hw, args.json)
    nodes = _nodes(args)
    total = sum(n.budget for n in nodes)
    hw = nodes[0].hw
    who = f"{len(nodes)} computers" if len(nodes) > 1 else f"{hw.ram_total_gb:.0f} GB RAM, {hw.physical_cores} cores"
    if not args.json:
        card = (f"graphics card {hw.gpu_name or hw.gpu}" if hw.uses_gpu or hw.gpu == "metal" else "no graphics card used")
        _say(f"Machine: {who}, {hw.simd.upper()}, {card}; model budget {total:.1f} GB, "
             f"~{nodes[0].gbps:.1f} GB/s usable bandwidth, context cache {args.kv}")
        _say(f"For: {u.label.lower()} ({u.hint}); `--for` everyday, fast, thinking, code, math or health")
    plans = _choose(args, nodes, max(5, args.top)) if not args.json else planner.candidates(
        nodes[0].hw, nodes[0].gbps, task=args.task, min_tps=args.min_tps, min_quant=_min_quant(args),
        kv=args.kv, workers=nodes[1:])
    plans = [planner.attach_draft(p) for p in plans] if not args.no_draft else plans
    if not args.json:
        print()
    if not plans:
        print("No model fits comfortably. Try --min-tps 1 or --aggressive.")
        return
    if args.json:
        print(json.dumps([p.to_dict() for p in plans[: args.top]], indent=2))
        return
    _print_plans(plans, args.top)
    best = plans[0]
    print()
    _say(f"Best pick: {best.label}  ->  `tlav setup{' --cluster' if best.is_cluster else ''}`")
    _say(f"  why: {finder.why(best, plans[1] if len(plans) > 1 else None, args.min_tps)}", "       ")
    _cluster_notes(best)


def cmd_search(args):
    _apply_purpose(args)
    nodes = _nodes(args)
    print(f"Searching Hugging Face for '{args.query}' and checking each model against your "
          f"{'cluster' if len(nodes) > 1 else 'machine'}...\n")
    results = finder.search(args.query, nodes, limit=args.top, task=args.task, min_tps=args.min_tps,
                            min_quant=_min_quant(args))
    if not results:
        print(f"Nothing on Hugging Face matches '{args.query}'. Try fewer or shorter words, for example:  tlav search qwen")
        return
    print(f"{'Repository':<46}{'Params':>8}  {'Best fit':<12}{'Kept':>7}{'Quality':>13}{'RAM':>8}{'Speed':>11}"
          f"{'100 words':>11}  Downloads")
    for r in results:
        params = f"{r.model.params_b:.1f}B" if r.info else "?"
        if r.plan:
            p, f = r.plan, _facts(r.plan)
            fit = (f"{p.quant.name:<12}{f['kept']:>7}{f['quality'] + ' (' + f['original'] + ')':>13}"
                   f"{p.memory_gb:>6.1f}GB{p.est_tps:>7.1f} t/s{f['words']:>11}")
        else:
            fit = f"{'-':<12}{(r.error or 'too big/slow'):<57}"[:69]
        print(f"{r.repo[:45]:<46}{params:>8}  {fit}  {r.downloads:,}")
    if any(r.plan for r in results):
        print("Quality after compression (uncompressed in brackets), estimated from size and release date.")
    print("\nInstall one with:  tlav setup --hf <repository>")


# ------------------------------------------------------------------ runtime

def cmd_install_runtime(args):
    if getattr(args, "if_changed", False):
        # after `tlav update`: replace the engine only when this version pins a different build
        if not runtime.find("llama-server"):
            return                     # not installed yet: setup installs the right one
        if runtime.is_llamafile() and (config.load_state().get("runtime_source") or "").endswith(":" + runtime.LLAMAFILE_TAG):
            if not runtime.old_mac_build_fits(hardware.detect()):
                return                 # the universal engine, already the version this Tlav uses
            print("  This Mac can now use an AI engine made for it, which also joins a cluster; getting it.")
        elif ((config.load_state().get("runtime_source") or "").endswith(":" + runtime.llama_tag())
                and not runtime.needs_gpu_engine(hardware.detect())):
            return                     # already the right build: nothing to say
        else:
            print("  This version uses a newer AI engine build; updating it so your computers keep working together.")
        if os.name == "nt" and server.status()["running"]:
            # Windows keeps a running program's files locked: replacing them would leave half an engine
            print("  Stopping the running model to replace its engine. Type `tlav` to start it again.")
            server.stop()
    hw = hardware.detect()
    note = runtime.platform_note(hw)
    if note:
        print(note)
    prefer = "source" if args.source else ("prebuilt" if args.prebuilt else "auto")
    path = runtime.install(hw, prefer=prefer)
    print(f"llama.cpp ready in {path}")


# ------------------------------------------------------------------ setup

def _resolve_plan(args, nodes):
    """Returns (plan, files) where files maps quant -> filename when using --hf."""
    if args.hf:
        model, files = finder.model_from_repo(args.hf)
        sizes = {q: s for q, (_, s) in finder.repo_files(args.hf).items()}
        quants = [catalog.quant_from_file(sizes[q], model.params_b, q) for q in files]
        if args.quant:
            offered = [q.name for q in quants]
            quants = [q for q in quants if q.name == args.quant.upper()]
            if not quants:
                sys.exit(f"{args.hf} has no {args.quant.upper()} file. It offers: {', '.join(sorted(offered))}.")
        plan = planner.plan_for_model(model, nodes, args.task, args.min_tps, _min_quant(args), args.kv, quants)
        if not plan:
            plan = planner.plan_for_model(model, nodes, args.task, 0.5, catalog.AGGRESSIVE_MIN_QUANT, args.kv, quants)
            if plan:
                print(f"  note: {args.hf} will be slow here (~{plan.est_tps:.1f} tok/s)")
        if not plan:
            roomy = planner.plan_for_model(model, _any_disk(nodes), args.task, 0.5, catalog.AGGRESSIVE_MIN_QUANT, args.kv, quants)
            if roomy:
                sys.exit(_disk_words(roomy, nodes))
            sys.exit(f"{args.hf} does not fit this {'cluster' if len(nodes) > 1 else 'machine'}.")
        return plan, files
    if args.model:
        model = catalog.get(args.model)
        if args.quant:
            q = model.level(args.quant)
            if not q:
                sys.exit(f"Unknown compression level '{args.quant}'. Choose one of: "
                         + ", ".join(dict.fromkeys([q.name for q in catalog.QUANTS[1:]] + sorted(model.sizes))) + ".")
            plan = planner.evaluate_nodes(model, q, nodes[:1], args.task, args.kv)
            if not plan and len(nodes) > 1:
                plan = planner.evaluate_nodes(model, q, nodes, args.task, args.kv)
            if not plan:
                sys.exit(f"{model.name} at {args.quant} does not fit.")
            return plan, None
        plan = planner.plan_for_model(model, nodes, args.task, 0.5, _min_quant(args), args.kv)
        if not plan:
            roomy = planner.plan_for_model(model, _any_disk(nodes), args.task, 0.5, _min_quant(args), args.kv)
            if roomy and _model_file_present(roomy, None):
                return roomy, None                      # downloaded already: the full disk doesn't matter
            if roomy:
                sys.exit(_disk_words(roomy, nodes))
            sys.exit(f"{model.name} does not fit even when compressed. Try --cluster with another PC.")
        return plan, None
    plans = _choose(args, nodes)
    args._ranked = plans
    if not plans:
        roomy = planner.candidates(_any_disk(nodes)[0].hw, nodes[0].gbps, task=args.task, min_tps=args.min_tps,
                                   min_quant=_min_quant(args), kv=args.kv)
        if roomy:
            sys.exit(_disk_words(min(roomy, key=lambda p: p.model.weights_gb(p.quant)), nodes))
        sys.exit("No model fits comfortably. Try `tlav setup --aggressive`, `--min-tps 1`, or a cluster.")
    print()
    _print_plans(plans, 3)
    print(f"\n  Best for this {'cluster' if plans[0].is_cluster else 'PC'}: {plans[0].label}")
    print(f"  why: {finder.why(plans[0], plans[1] if len(plans) > 1 else None, args.min_tps)}")
    _custom_tip(plans[0], args)
    return plans[0], None


CUSTOM_STEPS = ["Original weights", "Weight importance", "Compressing", "Original answers", "Same answers?"]
# Below this an exact-fit build isn't worth it: small models lose more from being compressed, and a tester on a
# 2008 laptop found his exact-fit Qwen3 0.6B answered worse than the ready-made file
CUSTOM_MIN_PARAMS_B = 2.0


def _custom_go_ahead(plan, hw, yes: bool) -> bool:
    """Say what an exact-fit build involves before it starts (it can take hours on an old computer),
    and on a processor without AVX2, where it is very slow, ask first."""
    ui.detail(f"Building {plan.model.name} sized exactly for this computer, in {len(CUSTOM_STEPS)} steps: download the "
              "original, measure the weights that matter, compress, then check it against the original.")
    ui.detail("Each step shows how far it is. On an older computer this can take an hour or more. Ctrl+C stops "
              "it safely: the finished steps are kept, and `tlav setup --custom` carries on from there.")
    if getattr(plan.model, "params_b", 99) < CUSTOM_MIN_PARAMS_B and not yes:
        ui.detail(f"For a model as small as {plan.model.name}, a ready-made file usually answers as well or better: "
                  "small models lose more from being compressed, and the build can take a long time.")
        return ui.ask("Build it here anyway?", default="n")
    flags = set(getattr(hw, "cpu_flags", None) or [])
    if "avx2" in flags or "neon" in flags or getattr(hw, "arch", "") == "arm64" or yes:
        return True
    ui.detail("This processor has no AVX2, so building here is very slow (hours). A ready-made file is almost "
              "as good and only needs a download.")
    return ui.ask("Build it here anyway?", default="y")


def _build_custom(plan, hw, min_tps: float = 0.0, yes: bool = False) -> Optional[Path]:
    """`setup --custom`: build the model sized exactly for this computer, each step on screen with how
    far it is (it can take hours on an old computer). None when it can't or the person chose a ready-made
    file. Runs outside setup's quiet "Downloading" step: inside it, every step's progress was hidden and
    the screen showed only "Downloading" and a clock for the whole build."""
    fit = planner.fit_target(plan.model, plan.nodes[0], plan.kv, min_tps=min_tps)
    if not fit:
        ui.detail("no room for an exact-fit build here: using a ready-made file")
        return None
    if not _custom_go_ahead(plan, hw, yes):
        ui.detail("using a ready-made file instead")
        return None
    with compress.numbered(CUSTOM_STEPS):
        with ui.Step(compress._label("Original weights")) as st:
            hub.PROGRESS = lambda d, total, spd: st.progress(d, total, spd)
            try:
                src = compress.fetch_source(plan.model, say=False)
            finally:
                hub.PROGRESS = None
            st.status("")
            st.done(f"{src.name} · {src.stat().st_size / 1024 ** 3:.2f} GB")
        res = compress.compress_to_size(src, fit[0], hw.physical_cores)
    plan.quant = catalog.quant_from_file(int(res["size_gb"] * 1024 ** 3), plan.model.params_b, "FIT")
    plan.ctx = fit[1]
    return Path(res["path"])


def _obtain_model(plan, hw, local_compress: bool, files: Optional[dict] = None, custom: bool = False,
                  min_tps: float = 0.0, yes: bool = False) -> Path:
    if custom and not plan.is_cluster:
        built = _build_custom(plan, hw, min_tps, yes)
        if built:
            return built
    local = _local_model_file(plan, files)
    if local and not local_compress:
        return local                     # already here: works offline, no network call
    if files:  # --hf repo
        fn = files[plan.quant.name]
        print(f"Downloading {fn} ...")
        return hub.download(plan.model.repo, fn)
    names = hub.list_files(plan.model.repo)
    ready = hub.find_quant_file(names, plan.quant.name)
    if ready and not local_compress:
        have = (config.models_dir() / ready).exists()
        print(f"{'Using the downloaded' if have else 'Downloading pre-compressed'} {ready} ...")
        return hub.download(plan.model.repo, ready)
    src = compress.fetch_source(plan.model)
    res = compress.compress(src, plan.quant.name, hw.physical_cores, verify=True)
    return Path(res["path"])


def _custom_tip(plan, args):
    """Tell the user when an exact-fit build would use clearly more of their RAM."""
    if getattr(args, "custom", False) or plan.is_cluster or plan.model.params_b < CUSTOM_MIN_PARAMS_B:
        return                         # (a small model: a ready-made file answers as well or better)
    fit = planner.fit_target(plan.model, plan.nodes[0], plan.kv, min_tps=args.min_tps)
    weights = plan.model.weights_gb(plan.quant)
    if fit and fit[0] > weights * 1.12:
        bpw = fit[0] * 8 * 1024 ** 3 / (plan.model.params_b * 1e9)
        q = catalog.Quant("FIT", bpw, catalog.retention_for("", bpw), "")
        tps = planner.estimate_tps(plan.model, q, plan.nodes[0].gbps, plan.nodes[0].hw)
        print(f"  tip: `tlav setup --custom` builds a version of {plan.model.name} sized exactly for "
              f"this PC ({fit[0]:.1f} GB, {bpw:.1f} bits/weight vs {plan.quant.bpw:.1f}, ~{tps:.1f} tokens/s); it downloads the "
              f"original weights first.")


def _obtain_draft(plan) -> Optional[Path]:
    if not plan.draft:
        return None
    names = hub.list_files(plan.draft.repo)
    fn = hub.find_quant_file(names, "Q8_0")
    if not fn:
        plan.draft = None
        return None
    print(f"Downloading draft model {fn} (for faster, identical answers) ...")
    return hub.download(plan.draft.repo, fn)


def _gpu_note(plan, hw) -> str:
    """How much of the model the graphics card holds (setup and recommend)."""
    if plan.is_cluster or not hw.uses_gpu or hw.gpu == "metal":
        return ""
    n, total = plan.gpu_layers, plan.model.layers
    ram_gb = plan.model.resident_gb(plan.quant) - plan.gpu_gb
    if n >= total:
        return f"graphics card: the whole model fits in its memory ({total} layers, {plan.gpu_gb:.1f} GB)"
    if n > 0:
        return (f"graphics card: {n} of {total} layers ({plan.gpu_gb:.1f} GB) in its memory, "
                f"the other {total - n} ({ram_gb:.1f} GB) in RAM")
    return "graphics card: its memory is too small for this model's layers, so the model runs from RAM"


def _faster_alternative(plan, args, nodes):
    """A clearly faster model of about the same quality (e.g. a mixture-of-experts model that reads
    only a small part of its weights per word), for someone who picked a slow one by name."""
    if plan.est_tps >= 6 or plan.is_cluster:
        return None
    try:
        with ui.quiet():
            ranked = planner.candidates(nodes[0].hw, nodes[0].gbps, task=args.task, min_tps=0.5,
                                        min_quant=_min_quant(args), kv=args.kv)
    except Exception:  # noqa: BLE001 - only a tip
        return None
    good = [p for p in ranked if p.model.proven and p.model.id != plan.model.id and p.quality >= plan.quality - 2
            and p.est_tps >= max(plan.est_tps * 1.8, 3)]
    return max(good, key=lambda p: (p.quality, p.est_tps)) if good else None


def _decide_gpu(hw, args) -> None:
    """Before any model is picked: if this computer has a graphics card that can hold a model's
    layers, say so and ask whether to use it. Only then is the model chosen, for the memory
    it really has. Saves the choice."""
    if hw.gpu == "metal" or not hw.gpu_name:
        return                      # Apple Silicon always uses its graphics; no card: nothing to say
    name, vram = hw.gpu_name, hw.gpu_vram_gb
    mark = f"  {ui.c(ui.GREEN, '■')} {'Graphics card':<{ui.Step.LABEL}} " if ui.ON else "  Graphics card: "
    if not hw.offload_capable:
        if hw.gpu_kind == "integrated":
            why = "built in: it shares this PC's RAM and isn't faster than the processor, so Tlav doesn't use it"
        elif vram <= 0:
            why = ("Tlav couldn't read how much memory it has. Install the card maker's driver "
                   "(for NVIDIA it includes nvidia-smi), then run `tlav setup` again")
        elif vram < 1.9:
            why = f"{vram:.1f} GB of its own memory is too little to hold part of a model"
        else:
            why = "Tlav has no graphics engine for this system yet, so it uses the processor"
        if ui.NOTES is None:
            print(mark + name)
            ui.detail(why)
        else:
            ui.detail(f"{name}: {why}")
        config.save_state(gpu_offload=False)
        hw.gpu_offload = False
        return
    if getattr(args, "_rechecked", False) and (config.load_state().get("gpu_report") or {}).get("no_device"):
        hw.gpu_offload = False          # the engine couldn't reach it a moment ago, and that was said
        return
    calm = screen.flow() and screen.has_keys()
    if not calm:
        print(mark + f"{name} · {vram:.0f} GB of its own memory")
    if getattr(args, "no_gpu", False):
        use = False
    elif getattr(args, "use_gpu", False) or args.yes:
        use = True
    elif getattr(args, "_rechecked", False):
        use = bool(config.load_state().get("gpu_offload"))     # already asked in this setup
    else:
        if calm:
            use = screen.yes_no("Use your graphics card?", sub=f"{name}, {vram:.0f} GB. It can hold all or part of the model: "
                                "faster answers, and less of your RAM used.", yes="Yes, use it", no="No, the processor only")
        else:
            ui.detail("it can hold all or part of the model: faster answers, and less of your RAM used")
            use = ui.ask("Use your graphics card for the AI?")
    config.save_state(gpu_offload=use, gpu_choice="asked")
    if use:
        config.save_state(gpu_report={})
    hw.gpu_offload = use
    print()


def _with_a_quick_one(choices, ranked) -> list:
    """When all three are slow, the last place goes to the best one that is much quicker and nearly as good: a 26B at
    29 tokens/s was hidden behind three 30B models at 3.5."""
    if len(choices) < 3 or max(p.est_tps for p in choices) >= 8:
        return choices
    quick = next((p for p in ranked if p.model.proven and p.est_tps >= 3 * choices[0].est_tps and p.quality >= choices[0].quality - 10), None)
    return choices[:2] + [quick] if quick else choices


def _with_todays_choices(args, nodes, ranked, choices) -> tuple:
    """Setup's short list with two that must never be missing: the model the person uses already, and, when the best one
    waits for memory other programs hold, the best that runs right now. Returns (choices, {"mine": plan, "now": plan})."""
    extra = {}
    if ranked[0].short_gb:
        now = planner.candidates(nodes[0].hw, nodes[0].gbps, task=args.task, min_tps=args.min_tps or 2.5,
                                 min_quant=_min_quant(args), kv=args.kv, now=True)
        fit = next((p for p in choices or ranked[:3] if not p.short_gb), None) or (now[0] if now else None)
        if fit:
            extra["now"] = fit
            if choices and fit not in choices:
                choices = choices[:2] + [fit]
    using = ((config.load_state().get("active") or {}).get("plan") or {}).get("model")
    mine = next((p for p in choices + ranked if p.model.id == using), None)
    if mine and choices:
        extra["mine"] = mine
        if mine not in choices:
            choices = choices + [mine]
    return choices, extra


def _setup_facts(args, plan, nodes, hw, ranked, choices, said: str) -> None:
    """What is worth knowing about the picked model: why it was picked, the card's share, RAM, tips."""
    if not (args.model or args.hf) and ranked:
        others = [p for p in ranked if p is not plan and p.model.id != plan.model.id]
        if not choices:                     # a choice from the list needs no reason given
            ui.detail(f"{plan.model.name}: {finder.why(plan, others[0] if others else None, args.min_tps)}")
        if not choices and others[:2]:
            ui.detail("also considered: " + ", ".join(f"{p.model.name} · {p.quant.name} (quality {_facts(p)['quality']}, "
                                                      f"{p.est_tps:.1f} tokens/s)" for p in others[:2]))
    _say_ram(plan, nodes, args, ranked)
    if plan.draft:
        ui.detail(f"plus {plan.draft.name} as a helper: same answers, usually faster")
    gpu_note = _gpu_note(plan, hw)
    if gpu_note:
        ui.detail(gpu_note)
    faster = _faster_alternative(plan, args, nodes) if (args.model or args.hf) else None
    if faster:
        ui.detail(f"tip: {faster.model.name} is about as good ({faster.quality:.0f} vs {plan.quality:.0f}) and runs "
                  f"~{faster.est_tps:.1f} tokens/s here instead of ~{plan.est_tps:.1f}: "
                  f"tlav setup --model {faster.model.id}")
    if plan.is_cluster:
        ui.detail("layers split: " + ", ".join(f"{_node_label(n, plan.nodes)} {s}" for n, s in zip(plan.nodes, plan.split)))
    tip = said.split("tip: ", 1)[1].strip() if "tip: " in said else ""
    if tip:
        ui.detail("tip: " + tip.replace("\n", " "))


def cmd_setup(args):
    """The whole first run: one page per step on a terminal that can show them, else one tidy line per stage."""
    outer = screen.flow() is None
    try:
        return _setup(args)
    finally:
        if outer:
            screen.end()


def _setup(args):
    show = getattr(args, "details", False)
    again = getattr(args, "_again", False)          # back at the first question after a "no"
    if not getattr(args, "_rechecked", False) and not again:
        if show or not screen.begin():
            ui.banner("Setting up the best AI this computer can run.", animate=True)
    page = screen.flow()
    keys = bool(page) and screen.has_keys()
    if page and not again:
        page.stage("Computer", "Getting to know your computer", "A quick look at its memory, processor and graphics.")
    said: List[str] = []
    if not again:
        args._first = {"min_tps": args.min_tps, "task": args.task}   # what the person asked for, before any purpose
        with ui.Step("Your computer") as st, ui.quiet(show):
            hw = hardware.detect()
            config.save_state(hardware=hw.to_dict())
            gpu = " · Apple graphics" if hw.gpu == "metal" else ""
            st.done(f"{hw.ram_total_gb:.0f} GB RAM · {hw.physical_cores} cores · {hw.simd.upper()}{gpu} · {hw.os_name}")
        if hw.arch not in runtime.SIXTY_FOUR:
            sys.exit(f"  This computer runs a 32-bit system ({hw.arch}). AI models need a 64-bit system: most "
                     "computers from 2008 on can run one (a 64-bit Windows or Linux).")
        keep = hw.ram_total_gb - planner.system_ram_budget_gb(hw)
        if page:
            page.about = (f"{hw.ram_total_gb:.0f} GB of memory, {hw.physical_cores} cores. Tlav uses up to "
                          f"{planner.system_ram_budget_gb(hw):.0f} GB, the rest is for your apps.")
            with ui.notes() as said:
                _decide_gpu(hw, args)
        else:
            ui.detail(f"Tlav may use up to {planner.system_ram_budget_gb(hw):.1f} GB of the RAM and keeps {keep:.1f} GB free "
                      f"for {hw.os_name} and your apps")
            _decide_gpu(hw, args)
        args._hw = hw
    hw = args._hw
    interactive = sys.stdin.isatty() and not args.yes and not getattr(args, "_rechecked", False)
    asking = interactive and not (args.model or args.hf or getattr(args, "purpose", None) or args.task == "code")
    args._asked = asking or getattr(args, "_asked", False)
    if page:
        page.step, page.sub, page.notes = "Purpose", page.about, said
    u = _apply_purpose(args, ask=asking)
    if asking and not page:
        print()
    if getattr(args, "media", None):
        return _setup_media(args, hw, show)
    config.save_state(purpose=u.key, mode="chat")
    if u.key == "health" and not getattr(args, "_health_said", False):
        args._health_said = True
        if not page:
            ui.detail(planner.HEALTH_NOTE)
    asked_cluster = False
    if (interactive and not again and not args.cluster and not getattr(args, "ram", None) and not args.model
            and not args.hf):
        asked_cluster = True
        if page:
            page.stage("Model")
        if _ask_cluster(args):
            args.cluster = True
        print()
    if page:
        page.stage("Model", f"Finding the best models for {MENU[u.key][0].lower() if u.key in MENU else u.label.lower()}",
                   "Tlav measures the speed of your memory, then checks which models fit.")
    with ui.Step("Memory speed") as st, ui.quiet(show):
        if not args.skip_bench and not again:
            benchmark.quick_benchmark()
        nodes = _nodes(args)
        helpers = []
        if (not args.cluster and not getattr(args, "ram", None) and not args.model and not args.hf
                and not args.yes and sys.stdin.isatty() and not again and not asked_cluster):
            st.status("looking for helper computers on your network")
            helpers = _quick_helpers()
        workers = f" · plus {len(nodes) - 1} worker computer{'s' if len(nodes) > 2 else ''}" if len(nodes) > 1 else ""
        st.done(f"{nodes[0].gbps:.1f} GB/s usable{workers}")
    if helpers:
        together, alone = _together_vs_alone(helpers)
        if _clearly_better(together, alone):
            n = len(helpers)
            print(f"  Found {n} other computer{'s' if n > 1 else ''} running Tlav. Together you can run "
                  f"{ui.c(ui.BOLD, together.model.name)} instead of {alone.model.name if alone else 'a small model'}.")
            if ui.ask("Use them too?", default="n"):
                known = {w["endpoint"] for w in helpers}
                cluster.save_workers([w for w in cluster.saved_workers() if w["endpoint"] not in known] + helpers)
                args.cluster = True
                nodes = _nodes(args)
            print()

    with ui.Step("Best model") as st:
        st.status(f"ranking every model for {u.label.lower()} on "
                  f"{'these computers' if len(nodes) > 1 else 'this computer'}")
        with ui.quiet(show) as q:
            plan, files = _resolve_plan(args, nodes)
            if not args.no_draft and not files:
                plan = planner.attach_draft(plan)
        ranked = getattr(args, "_ranked", None) or []
        choices = ranked[:3] if (interactive and not (args.model or args.hf) and len(ranked) > 1) else []
        choices = _with_a_quick_one(choices, ranked)
        extra = {}
        if ranked and not (args.model or args.hf) and not plan.is_cluster:
            choices, extra = _with_todays_choices(args, nodes, ranked, choices)
            if plan.short_gb and extra.get("now") and not interactive:
                plan = extra["now"]           # nobody here to close programs: what runs in the memory that is free
        where = f"across {len(plan.nodes)} computers" if plan.is_cluster else ""
        if choices:
            st.done(f"the {len(choices)} best for {u.label.lower()} on this "
                    f"{'cluster' if plan.is_cluster else 'computer'}")
        else:
            st.done(f"{ui.c(ui.BOLD, plan.model.name)} · {plan.quant.name} · uses {plan.memory_gb:.1f} GB of memory · "
                    f"~{plan.est_tps:.1f} tokens/s {where}".rstrip())
    picked = False
    if choices:
        tags = _tags([p.est_tps for p in choices], True, "fastest")
        smart = _tags([p.quality for p in choices], True, "most capable")
        tags = [t or m for t, m in zip(tags, smart)]
        tags = ["in use" if p is extra.get("mine") else "fits right now" if p is extra.get("now") else t for p, t in zip(choices, tags)]
        if extra.get("mine") is choices[0]:
            tags[0] = "recommended · in use"
        here = [_model_file_present(p, files) for p in choices]
        tags = [" · ".join(x for x in (t, "downloaded" if h else "") if x) for t, h in zip(tags, here)]
        # every other model that runs here, best first, one model each (its best compression)
        seen = {p.model.id for p in choices}
        more = [p for p in ranked if p.model.id not in seen and not seen.add(p.model.id)]
        rows = [_choice_row(p, t) for p, t in zip(choices, tags)]
        chosen = _pick_model(choices, tags, more, files) if keys else None
        if keys and chosen is None:
            return _back_to_menu(args)
        if more:
            rows.append(("More models", f"{len(more)} more that run on this computer, best first", ""))
        if not keys:
            k = _pick_one("Which model?", rows)
            print()
        picked = True
        if keys:
            plan = chosen
            if not args.no_draft and not files:
                plan = planner.attach_draft(plan)
        elif more and k == len(choices):
            longer = more[:MORE_SHOWN]
            k = _pick_one(f"Which model? (the best {len(longer)} of {len(more)} more)",
                          [_choice_row(p, "downloaded" if _model_file_present(p, files) else "") for p in longer])
            print()
            plan = longer[k]
            if not args.no_draft and not files:
                plan = planner.attach_draft(plan)
        elif k:
            plan = choices[k]
            if not args.no_draft and not files:
                plan = planner.attach_draft(plan)
    facts: List[str] = []
    with (ui.notes() if page else contextlib.nullcontext()) as kept:
        _setup_facts(args, plan, nodes, hw, ranked, choices, q.text)
    facts = kept or []
    if show and ranked:
        print()
        _print_plans(ranked, 5)
    print()

    size = plan.model.weights_gb(plan.quant)
    have = _model_file_present(plan, files)
    # a model picked from the list that is already downloaded needs no second yes: it was just chosen,
    # and there is nothing to install (asking "Install it?" then finding it "already here" read as a loop)
    if not (have and picked):
        question = (f"Use {plan.model.name}? (already downloaded)" if have else
                    f"Install {plan.model.name}? (about {size:.1f} GB to download)")
        if keys and not args.yes:
            sure = screen.yes_no(f"Use {plan.model.name}?" if have else f"Install {plan.model.name}?",
                                 sub="It is already downloaded." if have else f"About {size:.1f} GB to download. It then runs on this "
                                 "computer, without the internet.", yes="Yes, use it" if have else "Yes, download it", no="No, go back",
                                 notes=facts)
            facts = []
        if not args.yes and not (sure if keys else ui.ask(question)):
            return _back_to_menu(args)
        if not page:
            print()
    if page:
        page.stage("Download", f"Setting up {plan.model.name}", "This takes a few minutes, most of it the download. Ctrl+C stops it; "
                   "what is downloaded so far is kept.", facts)

    if (not runtime.find("llama-server") or (plan.is_cluster and not runtime.can_lead_cluster())
            or runtime.needs_gpu_engine(hw)):
        note = runtime.platform_note(hw)
        with ui.Step("AI engine") as st:
            st.status("getting the AI engine for this processor")
            runtime.STATUS = None if show else st.status
            try:
                with ui.quiet(show):
                    runtime.install(hw)
            finally:
                runtime.STATUS = None
            st.done("installed" + (f" · {note}" if note else ""))
    if hw.uses_gpu and hw.gpu != "metal" and not plan.is_cluster and runtime.gpu_devices() == []:
        # found out before the download: a model picked for the card's memory would overfill the RAM
        config.save_state(gpu_offload=False, gpu_choice=None, gpu_report={"no_device": True})     # asked again when it works
        hw.gpu_offload = False
        _say_no_card()
        if not (args.model or args.hf) and not getattr(args, "_rechecked", False):
            ui.detail("Picking again for your RAM alone.")
            print()
            args._rechecked = True
            return cmd_setup(args)
        fits = planner.evaluate_nodes(plan.model, plan.quant, nodes[:1], args.task, plan.kv, on_disk=True)
        if fits:
            plan = fits
        else:
            ui.detail("This model may be too big for your RAM alone.")
    if plan.is_cluster and not runtime.can_lead_cluster():
        sys.exit("This computer's AI engine can't lead a cluster: it was made without cluster support"
                 + (" (" + "; ".join(runtime.WHY_NOT) + ")" if runtime.WHY_NOT else "") + ".\n  "
                 + runtime.no_cluster_help(hw) + "\n  Or run a model on this computer alone: `tlav setup`.")

    # an exact-fit build first, in the open: its steps show how far along they are
    custom_path = _build_custom(plan, hw, args.min_tps, args.yes) if (args.custom and not plan.is_cluster) else None
    label = "Model" if (have or custom_path) else "Downloading"
    with ui.Step(label) as st:
        hub.PROGRESS = lambda d, total, spd: st.progress(d, total, spd)
        try:
            with ui.quiet(show):
                path = custom_path or _obtain_model(plan, hw, args.local_compress, files, min_tps=args.min_tps)
                draft = _obtain_draft(plan)
        finally:
            hub.PROGRESS = None
        st.status("")
        st.done(f"{Path(path).name} · {Path(path).stat().st_size / 1024 ** 3:.2f} GB" + (" (already here)" if have else ""))
    proj = None if (plan.is_cluster or getattr(args, "no_vision", False)) else _obtain_vision(plan, hw, show)
    if args.kv_check and plan.kv != "f16":
        with ui.Step("Memory check") as st, ui.quiet(show):
            res = compress.kv_check(path, hw.physical_cores, plan.kv)
            plan.kv = res["kv"]
            st.done(f"compressed chat memory changes quality by {res.get('delta_pct', '?')}%")

    measured = None
    if not plan.is_cluster and not args.skip_bench and runtime.find("llama-bench"):
        with ui.Step("Speed test") as st:
            st.status("measuring how fast it writes here, about a minute")
            with ui.quiet(show):
                predicted = plan.est_tps
                measured = _speed_check(plan, path, hw, nodes)
            st.done(f"{measured:.1f} tokens/s measured (estimated {predicted:.1f})" if measured else "skipped")
        if measured and plan.short_gb and measured < plan.est_tps * 0.6:
            ui.detail(f"Slow because other programs hold its memory: with about {max(1, round(plan.short_gb))} GB more free it "
                      f"writes about {plan.est_tps:.1f} tokens/s")
        elif (measured and measured < args.min_tps * 0.6 and not getattr(args, "_rechecked", False)
                and not (args.model or args.hf)):
            ui.detail(f"that is slower than this computer needs ({args.min_tps:g} tokens/s)")
            if args.yes or ui.ask("Pick again using the measured speed?"):
                args._rechecked = True
                args.skip_bench = True
                print()
                if cmd_setup(args) is not _DECLINED:
                    return
                # a "no" to the faster pick: the model already here (maybe built for hours) is set up after all
                args._rechecked = False
                print()
                ui.detail(f"Keeping {plan.model.name}: it's set up as it is, just slower than this computer would like")

    if not (args.model or args.hf):
        hint = _fast_hint(plan, measured or plan.est_tps, nodes, args)
        if hint:
            ui.detail(hint)
    s = tuner.settings(plan, hw, low_ram=args.low_ram, fast_kv=not getattr(args, "kv_chosen", False))
    s = _with_tuned_threads(s, path)
    if proj:
        s["mmproj"] = str(proj)
    top = getattr(args, "_ranked", None) or []
    config.save_state(setup_best=top[0].model.id if top else plan.model.id, better_offer=None,
                      better_checked_at=time.time())    # what setup offered: later hints only name newer ones
    config.save_state(mode="chat", active={"path": str(path), "draft_path": str(draft) if draft else None,
                              "plan": plan.to_dict(), "settings": s})
    if page and not args.detach:
        rows = [("Good for", MENU[u.key][0] if u.key in MENU else u.label),
                ("Speed", f"{measured:.1f} tokens a second, measured here" if measured else f"about {plan.est_tps:.1f} tokens a second"),
                ("Memory", f"{plan.memory_gb:.1f} GB while it runs"),
                ("Takes", "text and pictures" if proj else "text")]
        if hw.uses_gpu and plan.gpu_layers:
            rows.insert(2, ("Runs on", "your graphics card" + ("" if plan.gpu_layers >= plan.model.layers else " and the processor")))
        page.stage("Ready", f"{plan.model.name} is set up")
        page.finished = bool(args.no_run)
        page.rows = rows
        page.draw()
    if args.no_run:
        print()
        print("  " + ui.c(ui.GREEN, "■") + " Done. Type " + ui.c(ui.BOLD, "tlav") + " any time to chat, in the terminal or "
              "your browser" + (" (keep the workers running)." if plan.is_cluster else "."))
        return
    if args.detach:
        _launch(path, s, args.host, args.port, not args.no_browser, draft=draft, detach=True)
        return
    if plan.is_cluster:
        _launch(path, s, args.host, args.port, False, draft=draft, detach=True, quiet=True)
    else:
        with ui.Step("Starting") as st:
            st.status("loading the model into memory")
            with ui.notes() as told, ui.quiet(show):
                _launch(path, s, args.host, args.port, False, draft=draft, detach=True, quiet=True)
            st.done(f"{plan.model.name} is running on this computer, offline")
        for text in told:                       # what the start had to say (no card in reach, little free RAM)
            ui.detail(text)
        if page:
            page.finished = True
        if hw.uses_gpu and _card_line(config.load_state().get("gpu_report") or {}):
            ui.detail("graphics card: " + _card_line(config.load_state()["gpu_report"]))
    _open_where(config.load_state()["server_url"], "web" if args.web else _ask_where())


def _local_model_file(plan, files=None) -> Optional[Path]:
    """The chosen ready-made file, if it's already downloaded (no network needed to answer)."""
    if files and plan.quant.name in files:              # --hf: we know the exact file name
        f = config.models_dir() / files[plan.quant.name]
        return f if f.exists() and hub._looks_like_gguf(f) else None
    names = [f.name for f in config.models_dir().glob("*.gguf") if _is_file_of(plan.model, f.name)]
    hit = hub.find_quant_file(names, plan.quant.name)
    if hit and hub._looks_like_gguf(config.models_dir() / hit):
        return config.models_dir() / hit
    return None


def _is_file_of(model, filename: str) -> bool:
    """Is this downloaded file this model? Its name starts with the model's (after the publisher's, "Qwen_"):
    "DeepSeek-R1-0528-Qwen3-8B" and a model LLIB built from Qwen3 8B only have it inside, or go on differently."""
    low = filename.lower()
    if "-tlav-llib-" in low or ".imatrix." in low or ".partial." in low:
        return False
    rec = next((r for k, r in hub.checksum_records().items() if isinstance(r, dict) and k.rsplit("/", 1)[-1] == filename), None)
    if rec and rec.get("repo"):
        if rec["repo"].lower() == str(model.repo).lower():
            return True
    slug = lambda t: re.sub(r"[^a-z0-9.]+", "-", t.lower()).strip("-")      # noqa: E731
    # the name without what Tlav or the publisher adds for the size: -fit4.10G, -tlav-Q4_K_M, -UD-Q4_K_XL...
    base = re.sub(r"\.gguf$", "", low)
    base = re.sub(r"-fit[\d.]+g(-imat)?$", "", base)
    base = re.sub(r"[-.](tlav-)?(i?q\d[a-z0-9_]*|b?f16|f32)(-imat)?$", "", base)
    base = re.sub(r"[-.](i?q\d[a-z0-9_]*|b?f16|f32|ud)$", "", base)
    repo = re.sub(r"-gguf$", "", str(model.repo).rsplit("/", 1)[-1], flags=re.I).lower()
    have = {slug(base), slug(base.split("_", 1)[-1])}                       # "qwen_qwen3-8b" and "qwen3-8b"
    mine = {slug(repo), slug(repo.split("_", 1)[-1]), slug(model.name)}
    return bool(have & (mine | {f"{slug(model.name)}-{w}" for w in ("instruct", "it", "chat")}) - {""})


def _obtain_vision(plan, hw, show: bool) -> Optional[Path]:
    """Many chat models can also look at pictures (and some can listen) with one extra file. Get it
    when there is memory to spare for it next to the model; quietly skip it otherwise or when offline."""
    try:
        names = hub.list_files(plan.model.repo)
    except Exception:  # noqa: BLE001 - offline, or a repo that can't be listed: chat works without it
        return None
    name = hub.find_mmproj(names)
    if not name:
        return None
    local = hub.mmproj_local_name(plan.model.repo, name)
    have = (config.models_dir() / local).exists()
    size = (config.models_dir() / local).stat().st_size if have else hub.file_size(plan.model.repo, name)
    spare = planner.system_ram_budget_gb(hw) - plan.memory_gb
    if not size or size / 1024 ** 3 + 0.3 > spare:
        return None
    with ui.Step("Pictures") as st:
        st.status("adding the part that lets it look at pictures")
        hub.PROGRESS = lambda d, total, spd: st.progress(d, total, spd)
        try:
            with ui.quiet(show):
                path = hub.download(plan.model.repo, name, save_as=local)
        except Exception:  # noqa: BLE001
            st.fail("skipped (couldn't download it; chat works without it)")
            return None
        finally:
            hub.PROGRESS = None
        st.status("")
        st.done(f"it can look at pictures you give it in the web chat · {size / 1024 ** 3:.2f} GB"
                + (" (already here)" if have else ""))
    return path


def _model_file_present(plan, files) -> bool:
    return _local_model_file(plan, files) is not None


def _ask_where(default: str = "terminal", above: Optional[List[str]] = None) -> str:
    """Terminal or web browser? Asked after setup and every time `tlav` opens."""
    if not sys.stdin.isatty():
        return default
    if screen.has_keys():
        web_ok = server.has_screen()
        if screen.flow():
            screen.flow().notes = ["Where do you want to chat?"]
        k = screen.choose([screen.Item("Here in the terminal", "quick, and light on an older computer"),
                           screen.Item("In your web browser", "files, pictures and graphs" if web_ok else "no screen here: from another computer")],
                          1 if default == "web" and web_ok else 0, single=True, title="Where do you want to chat?", above=above,
                          match=lambda t: 1 if t[0] in "wb" else 0 if t[0] in "th" else None)
        if screen.flow():
            screen.flow().notes = []
            screen.flow().draw()
        return "web" if k else "terminal"
    print()
    print(f"  {ui.c(ui.ORANGE, '?')} Where do you want to chat?")
    print(f"    {ui.c(ui.BOLD, '1')}  Here in the terminal")
    shows = server.has_screen()
    print(f"    {ui.c(ui.BOLD, '2')}  In your web browser" + ("" if shows else ui.c(ui.DIM, "  (no screen here: from another computer)")))
    print(ui.c(ui.DIM, "    (tlav help: delete models, update, uninstall and more)"))
    d = "2" if default == "web" and shows else "1"
    while True:
        try:
            ans = input(f"  Choose 1 or 2 {ui.c(ui.DIM, f'[{d}]')}: ").strip().lower() or d
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
        if ans in ("2", "w", "web", "b", "browser"):
            return "web"
        if ans in ("1", "t", "terminal", "here"):
            return "terminal"
        print(f"  {ui.c(ui.DIM, f'Type 1 or 2, or press Enter for {d}.')}")


def _open_where(url: str, where: str) -> None:
    screen.end()                          # setup's pages are over: what comes next prints as usual
    if where == "web":
        if not server.has_screen() and not tuner.opened(config.load_state().get("server_host") or "127.0.0.1"):
            print("\n  " + server.no_screen_help(int(url.rsplit(":", 1)[1].split("/")[0])))
            print("  Or chat right here in the terminal: `tlav chat`.")
            return
        server.open_browser(server.browser_url(url))
        print(f"\n  Opened {url} in your browser.")
        print("  Tlav keeps running in the background: `tlav` brings you back, `tlav stop` frees its memory.")
        return
    _open_chat(url)


def cmd_welcome(args):
    """The welcome the installer shows."""
    if screen.usable():
        screen._pick_palette()
        p = screen.paint
        rows = screen.logo()
        print("\n  " + rows[0] + "\n  " + rows[1] + "   " + p("text", "Old PCs. New minds.") + "\n  " + rows[2] + "   "
              + " " * max(0, ui.visible_len(rows[1]) - ui.visible_len(rows[2])) + p("mute", "v" + __version__) + "\n")
        print("  " + p("ink", "Private AI on the computer you already own.", True) + "\n")
        print("  " + p("soft", "Type  ") + p("now", "tlav", True) + p("soft", "  to begin. It gets to know this computer, helps you pick"))
        print("  " + p("soft", "a model and opens a chat. After the download it works offline.") + "\n")
        print("  " + p("mute", "tlav help  shows every command.") + "\n")
        return
    ui.banner("Private AI on the computer you already own.", animate=True, lines=[
        "Next, type  tlav  and it measures this computer, picks the best",
        "model, shrinks it to fit and opens a chat. Everything stays offline.",
        "",
        "tlav help  shows every command (models, updates, uninstalling).",
    ])


def cmd_update(args):
    """`tlav update`: get the newest version now (Tlav also does this by itself when it starts)."""
    from . import update
    if screen.usable():
        return _update_page(args, update)
    print(f"  You have Tlav {__version__}.")
    latest = update.latest_version()
    if latest is None:
        sys.exit("Couldn't check for updates right now (no internet?). Try again later.")
    if not update.newer(latest):
        print("  That's the newest version.")
        update.show_whats_new(limit=1)        # what it added
        update.seen()
        return
    print(f"  Tlav {latest} is out. What changed: https://github.com/ArhaanDev24/Tlav/commits/main")
    if not update.installed_by_installer():
        print("  This copy was installed with pip, so update it the same way:")
        print(f"    pip install --upgrade {update.SOURCE}")
        return
    if not args.yes and not ui.ask("Update now?"):
        return
    if update.run_update():
        print(f"  Updated to Tlav {latest}. Type `tlav` to start it.")
        # the new version knows what it added: ask it (this program still runs the old code)
        subprocess.run([sys.executable, "-m", "tlav", "whats-new", "--since", __version__])


def _update_page(args, update) -> None:
    """`tlav update` in the calm look."""
    screen._pick_palette()
    with ui.Step("Looking for updates") as st:
        latest = update.latest_version()
        st.done("couldn't reach the internet" if latest is None else f"Tlav {latest}")
    if latest is None:
        sys.exit("  Try again later, or check your internet connection.")
    if not update.newer(latest):
        screen.show(screen.sheet("Tlav is up to date", f"Version {__version__} is the newest."))
        update.show_whats_new(limit=1, title="What it brought")
        update.seen()
        return
    if not update.installed_by_installer():
        screen.show(screen.sheet(f"Tlav {latest} is out", f"You have {__version__}, installed with pip. Update it the same way:"))
        print(f"  pip install --upgrade {update.SOURCE}\n")
        return
    head = screen.sheet(f"Tlav {latest} is out", f"You have {__version__}. Your models, chats and settings stay.")
    if not args.yes and not (screen.yes_no("Update now?", yes="Yes, update", no="Not now", above=head) if screen.has_keys()
                             else ui.ask("Update now?")):
        print("  " + screen.paint("mute", "Nothing changed. tlav update brings you back here.\n"))
        return
    with ui.Step("Updating") as st:
        st.status(f"getting Tlav {latest}, about a minute")
        with ui.quiet() as said:
            ok = update.run_update(quiet=True)
        if ok:
            st.done(f"Tlav {latest} is ready")
        else:
            st.fail("not finished here")
    if ok:
        subprocess.run([sys.executable, "-m", "tlav", "whats-new", "--since", __version__])
        print("  " + screen.paint("soft", "Type tlav to start it.") + "\n")
    else:
        print(said.text, end="")


def cmd_whats_new(args):
    """`tlav whats-new`: what the recent versions added, in a few plain lines."""
    from . import update
    if not (args.since and screen.usable()):
        print(f"  You have Tlav {__version__}.")
    if not update.show_whats_new(since=args.since, limit=args.count if not args.since else 99,
                                 title=None if args.since else "Release notes"):
        print("  Nothing new to show.")
    update.seen()


def cmd_open(args):
    """Plain `tlav`: start the set-up model if needed, then ask terminal or web."""
    state = config.load_state()
    if state.get("studio") and (state.get("mode") == "studio" or not state.get("active")):
        return _open_studio(media.by_id(state["studio"]["id"]), args.port)
    if not state.get("active"):
        sys.exit("No model set up yet. Type `tlav` (or `tlav setup`) and Tlav picks and installs one.")
    if screen.usable():
        return _start_page(args)
    _tell_better_chat()
    _tell_llib()
    _better_chat_model()
    url = _chat_url()
    if not url:
        _offer_gpu()
        print(chat.dim("  Starting your model (first start can take a minute on old disks)..."))
        url = _start_active(args.port)
    _open_where(url, args.where or _ask_where())


def _start_page(args) -> None:
    """Plain `tlav` on a terminal that can show it: the logo, the model waking up, then where to chat."""
    screen._pick_palette()
    p = screen.paint
    st = config.load_state()
    info = chat.model_info(st["active"])
    name = str(info.get("model") or "Your model")
    logo = screen.logo()
    top = [""] + [logo[0], screen.pad(logo[1], 33) + p("text", "Old PCs. New minds."), screen.pad(logo[2], 33) + p("mute", "v" + __version__)]
    with ui.notes() as news:
        _tell_unproven()
        _tell_better_chat()
        _tell_llib()
    _better_chat_model()
    url, cold = _chat_url(), False
    if not url:
        cold = True
        screen.show(top + [""])
        _offer_gpu()
        with ui.notes() as told:
            with ui.Step("Waking up") as step:
                step.status(f"{name} is loading, the first start can take a minute on old disks")
                with ui.quiet():
                    url = _start_active(args.port)
                step.done(name)
        news = told + news
    facts = [f"{name} is running on this computer, offline."] if not cold else []
    import textwrap
    w = min(screen.size()[0] - 4, screen.WIDE)
    lines = ([] if cold else top) + [""] + [p("mute", x) for f in facts for x in textwrap.wrap(f, w)]
    for n in news:
        lines += ([""] if lines[-1] else []) + [p("text", x) for x in textwrap.wrap(n.replace("`", ""), w)]
    if lines[-1]:
        lines.append("")
    if args.where or not sys.stdin.isatty():
        screen.show(lines)
        return _open_where(url, args.where or _ask_where())
    if news:                                   # stays readable above the chat
        screen.show(lines)
        lines = None
    _open_where(url, _ask_where(above=lines))


def _tell_unproven() -> None:
    """Someone Tlav itself once gave a model that isn't made for chatting: say so, once."""
    st = config.load_state()
    plan = (st.get("active") or {}).get("plan") or {}
    mid = plan.get("model") or ""
    if not mid or mid != st.get("setup_best") or catalog.known_family(mid):
        return
    try:
        if catalog.get(mid).proven:
            return
    except KeyError:
        pass                                   # gone from the list since: the filter took it out
    if _hint_once("unproven:" + mid, 1):
        ui.warn(f"{mid} was suggested by an earlier Tlav, but it may not be made for chatting. If its answers disappoint, "
                "tlav setup picks one that is.")


def _speed_check(plan, path, hw, nodes):
    """Measure the installed model once (no extra download) and learn this PC's real speed."""
    print("  Measuring its real speed on this PC (about a minute)...")
    card = hw.uses_gpu and hw.gpu != "metal"
    ngl = None if hw.gpu == "metal" else (plan.gpu_layers if card else 0)
    r = benchmark.real_benchmark(str(path), hw.physical_cores, runtime.require("llama-bench"), ngl)
    if not r or not r.get("gen_tps"):
        print("  (speed test skipped: llama-bench did not run)")
        return
    measured, predicted = r["gen_tps"], plan.est_tps
    import dataclasses
    crowded = planner.short_of_ram_gb(plan.memory_gb - plan.gpu_gb, dataclasses.replace(hw, ram_available_gb=hardware._ram()[1]))
    if crowded:
        # other programs hold its memory, so it read from the disk: true today, but it says nothing about this
        # computer. Learned, it made every later pick a small model
        plan.short_gb = max(plan.short_gb, crowded)
        print(f"  measured {measured:.1f} tokens/s with too little RAM free; not used for future picks")
        plan.est_tps = round(predicted, 1)
        return measured
    if not card:
        benchmark.calibrate(measured, predicted)   # learns this PC's memory speed (a card would skew it)
    elif card and plan.gpu_layers >= plan.model.layers:
        benchmark.calibrate(measured, predicted, "gpu_calibration")      # all on the card: learns the card's
    print(f"  measured {measured:.1f} tokens/s (estimated {predicted:.1f}); future picks use this PC's real speed")
    if not card and hw.gpu != "metal":
        # writing words is limited by memory speed: fewer threads (or the hyper-threads) can be faster
        t = benchmark.fastest_threads(str(path), runtime.require("llama-bench"),
                                      benchmark.thread_candidates(hw.physical_cores, hw.logical_cores), ngl)
        if t:
            _save_threads(path, t["threads"])
            if t["threads"] != hw.physical_cores and t["speeds"].get(t["threads"]):
                measured = max(measured, t["speeds"][t["threads"]])
                print(f"  {t['threads']} threads write fastest here ({t['speeds'][t['threads']]:.1f} tokens/s "
                      f"against {t['speeds'][hw.physical_cores]:.1f} with {hw.physical_cores}); Tlav uses {t['threads']}")
    plan.est_tps = round(measured, 1)
    return measured


def _save_threads(path, threads: int) -> None:
    """Remember the fastest thread count measured for this model file on this computer."""
    tuned = dict(config.load_state().get("tuned_threads") or {})
    tuned[str(Path(path).resolve())] = int(threads)
    config.save_state(tuned_threads=tuned)


def _with_tuned_threads(s: dict, path) -> dict:
    """Settings with the thread count measured fastest for this model here, when one was measured."""
    n = (config.load_state().get("tuned_threads") or {}).get(str(Path(path).resolve()))
    if n and not s.get("gpu_layers") and not s.get("rpc"):
        s = dict(s, threads=int(n), threads_batch=max(int(n), s.get("threads_batch") or n))
    return s


# ------------------------------------------------------------------ run / chat / status

def _plan_for_file(path: Path, nodes, kv: str, force_split: bool = False) -> Optional[planner.Plan]:
    try:
        info = gguf.read(str(path))
    except (ValueError, OSError, EOFError) as e:
        print(f"  could not read model header ({e}); using safe defaults")
        return None
    model = info.to_model(path.stem)
    q = catalog.quant_from_file(path.stat().st_size, model.params_b)
    plan = None if force_split else planner.evaluate_nodes(model, q, nodes[:1], kv=kv, on_disk=True)
    if not plan and len(nodes) > 1:
        plan = planner.evaluate_nodes(model, q, nodes, kv=kv, on_disk=True)
    return plan


def _reconnect(s: dict) -> None:
    """Make sure every worker of a cluster plan answers; follow workers whose address changed."""
    down = [e for e in s["rpc"] if cluster.ping(e, tries=1) is None]
    if not down:
        return
    print("Looking for cluster workers that moved to a new address...")
    moved = cluster.relocate([w for w in cluster.saved_workers() if w["endpoint"] in down])
    if moved:
        s["rpc"] = [moved.get(e, e) for e in s["rpc"]]
        state = config.load_state()
        if state.get("active", {}).get("settings", {}).get("rpc"):
            state["active"]["settings"]["rpc"] = s["rpc"]
            config.save_state(active=state["active"])
        for old, new in moved.items():
            print(f"  {old} is now at {new}")
    still = [e for e in s["rpc"] if cluster.ping(e, tries=1) is None]
    if still:
        sys.exit(f"Cluster worker(s) not reachable: {', '.join(still)}. Start `tlav worker` there first.")


def _local_hw():
    """This computer as setup saw it (no slow re-detection on every start), with today's card choice."""
    import dataclasses
    st = config.load_state()
    hw = hardware.from_dict(st.get("hardware"))
    if hw is None:
        hw = hardware.detect()
        config.save_state(hardware=hw.to_dict())
    return dataclasses.replace(hw, gpu_offload=bool(st.get("gpu_offload")), gpu_vram_free_gb=0.0,     # (it was free then)
                               gpu_factor=float(st.get("gpu_calibration") or 1.0))


def _offer_gpu() -> None:
    """A graphics card that isn't used yet: switched off by an older Tlav without asking, out of the engine's
    reach at setup, or there only since (a new card, or its driver installed later). Ask once."""
    import dataclasses
    st = config.load_state()
    if st.get("gpu_choice") or st.get("gpu_offload") or not sys.stdin.isatty():
        return
    hw = _local_hw()
    if not hw.offload_capable and hw.gpu != "metal" and time.time() - (st.get("gpu_looked_at") or 0) > 86400:
        hw = hardware.graphics_again(hw)
        config.save_state(gpu_looked_at=time.time(), hardware=hw.to_dict())
    if not hw.offload_capable:
        return
    if (st.get("gpu_report") or {}).get("no_device") and not runtime.gpu_devices():
        return                               # still out of reach: said at setup, no need to ask every time
    print(f"  {ui.c(ui.ORANGE, '?')} Your graphics card ({hw.gpu_name}, {hw.gpu_vram_gb:.0f} GB) can hold "
          "the model's layers: faster answers, and far less of your RAM is used.")
    use = ui.ask("Use it?")
    config.save_state(gpu_offload=use, gpu_choice="asked", gpu_report={})
    if use:
        _ensure_gpu_engine(dataclasses.replace(hw, gpu_offload=True))


def _ensure_gpu_engine(hw) -> None:
    if not runtime.needs_gpu_engine(hw):
        return
    with ui.Step("AI engine") as st:
        st.status("getting the graphics-card version of the AI engine")
        runtime.STATUS = st.status
        try:
            with ui.quiet():
                runtime.install(hw)
        finally:
            runtime.STATUS = None
        st.done("installed: it can use your graphics card")


def _card_settings(s: dict, model_path) -> dict:
    """The launch settings for the graphics card as it is today: with it when the engine can reach it, else for
    the processor (the card's settings would read the whole model into RAM), and why is said."""
    import dataclasses
    hw = _local_hw()
    if s.get("rpc") or hw.gpu == "metal" or not hw.uses_gpu:
        if (config.load_state().get("gpu_report") or {}).get("layers"):
            config.save_state(gpu_report={})             # that was a start with the card
        return tuner.gpu_settings(s, hw)
    if runtime.needs_gpu_engine(hw) and time.time() - (config.load_state().get("gpu_engine_tried") or 0) > 86400:
        config.save_state(gpu_engine_tried=time.time())
        try:
            _ensure_gpu_engine(hw)
        except (RuntimeError, OSError) as e:           # no internet...: the one that is here still works
            ui.detail(f"Couldn't get the graphics-card version of the AI engine ({str(e).splitlines()[0][:90]}).")
    if runtime.gpu_devices() != []:
        return tuner.gpu_settings(s, hw)
    config.save_state(gpu_report={"no_device": True})
    _say_no_card()
    if planner.file_ram_gb(model_path) > planner.system_ram_budget_gb(hw):
        ui.detail("This model was picked for the card's memory too. `tlav setup` picks one that fits your RAM.")
    return tuner.gpu_settings(s, dataclasses.replace(hw, gpu_offload=False))


def _say_no_card() -> None:
    ui.warn("The AI engine can't reach your graphics card, so it is using the processor and RAM.")
    ui.detail("Update the graphics driver (from NVIDIA, AMD or Intel"
              + ("; on Linux also the package libvulkan1" if sys.platform.startswith("linux") else "") + "), then type tlav again.")


def gpu_report(log_text: str) -> dict:
    """What the engine put in the graphics card's memory, from its start-up log: {"layers": [on the card, all],
    "gb": of its memory}. The "offloaded" line alone proves nothing (it's there without a card too): what counts
    is a buffer on a device."""
    out = {}
    sizes = re.findall(r"\b(?:Vulkan|CUDA|ROCm|SYCL|HIP)\d+\s+(\w+) buffer size\s*=\s*([\d.]+) MiB", log_text)
    if sizes:
        out["gb"] = round(sum(float(n) for _, n in sizes) / 1024, 2)
    m = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log_text)
    on_card = any(kind == "model" and float(n) > 0 for kind, n in sizes)
    if m:
        out["layers"] = [int(m[-1][0]) if on_card else 0, int(m[-1][1])]
    if re.search(r"Found 0 Vulkan devices|no usable GPU found|ggml_vulkan: No devices", log_text):
        out["no_device"] = True
    return out


def _card_line(r: dict) -> str:
    """"26 of 26 layers in its memory (1.4 GB)" from a gpu_report; "" when nothing is known."""
    if not r.get("layers"):
        return ""
    a, b = r["layers"]
    if a == 0:
        return "no room for a layer in its memory, the model runs from RAM"
    return f"{a} of {b} layers in its memory" + (f" ({r['gb']:.1f} GB)" if r.get("gb") else "") + ("" if a == b else ", the rest in RAM")


def _check_gpu_use(s, quiet: bool) -> None:
    """Say how much of the model is really on the graphics card, or why it isn't."""
    if s.get("gpu_layers") != "auto":
        return
    try:
        text = (config.home() / "server.log").read_text(errors="replace")[:400000]      # it says so while loading
    except OSError:
        return
    r = gpu_report(text)
    config.save_state(gpu_report=r)
    if r.get("no_device"):
        _say_no_card()
    elif _card_line(r) and (not quiet or r["layers"][0] == 0):
        print("  Graphics card: " + _card_line(r))


def _launch(model_path, s, host, port, browser, draft=None, detach=False, quiet=False, info=None):
    if not Path(model_path).is_file():                 # (before the model that runs now is stopped)
        raise RuntimeError(f"The model's file isn't there any more: {Path(model_path).name}. It was deleted or moved.\n"
                           "  `tlav setup` installs a model again; `tlav use` shows the ones that are here.")
    if info is None:
        active = config.load_state().get("active") or {}
        same = active.get("path") and Path(active["path"]) == Path(model_path)
        info = chat.model_info(active) if same else chat.file_info(str(model_path), ctx=s.get("ctx"))
        if same and config.load_state().get("purpose") == "health":
            info["health"] = True       # set up for health questions: the web chat shows the note too, as the terminal does
    # one model in memory at a time: whatever Tlav started before (a chat model, a picture or video
    # engine) stops first, or both would share the memory and the computer could run out of it
    server.stop()
    config.save_state(studio_running=None, chat_host=host)     # where the chat was opened (it comes back there)
    runtime.refresh_launcher()
    webdir = web.prepare(info, host)
    if "moe" not in s:
        s = dict(s, moe=_is_moe(model_path))         # settings saved before this was kept
    if "mtp" not in s:
        s = dict(s, mtp=_mtp_pays(model_path))       # settings saved before the size rule
    if not s.get("rpc"):
        s = _card_settings(s, model_path)             # follows the graphics-card choice made since setup
    _warn_low_ram(model_path, s)
    args = tuner.server_args(str(model_path), s, host=host, port=port,
                             draft_path=str(draft) if draft else None, web_path=str(webdir) if webdir else None)
    print(f"  Loading {Path(model_path).name}" + (f" across {len(s['rpc']) + 1} computers" if s.get("rpc") else "") + "...")
    print(ui.c(ui.DIM, "  the first load can take a few minutes on old disks" + (" and networks" if s.get("rpc") else "")))
    if s.get("rpc") and not runtime.can_lead_cluster():
        raise RuntimeError("This computer's AI engine can't lead a cluster: it was made without cluster support.\n  "
                           + runtime.no_cluster_help(_local_hw()))
    if s.get("rpc"):
        # the layers travel to each worker: show it, one moving link per computer
        saved_w = cluster.saved_workers()
        names = {w["endpoint"]: cluster.display_name(w, saved_w) for w in saved_w}
        links = anim.Links([("this PC", names.get(e, e)) for e in s["rpc"]], "sending its layers").start()
        gb = Path(model_path).stat().st_size / 1024 ** 3
        try:
            # the first load sends the layers over the network (later ones come from each worker's
            # cache): allow about 2 MB/s, a slow Wi-Fi, for the whole model, on top of the usual time
            proc = server.start(args, detach=detach, longest=900 + int(gb * 1024 / 2))
        except server.SlowLoad as e:
            links.finish("still sending when Tlav stopped waiting", ok=False)
            raise RuntimeError(f"{e}\n  The model ({gb:.0f} GB) was still travelling to the other computers. The first "
                               "load sends its layers over the network, which is slow over Wi-Fi; after that each "
                               "computer keeps them, so later starts are quick. Connect the computers with a network "
                               "cable and start again, or pick a smaller model with `tlav setup`.") from None
        except RuntimeError as e:
            links.finish("failed", ok=False)
            raise RuntimeError(f"{e}\n  If the computers run different AI engine builds, run `tlav install-runtime` "
                               "on each so they match.") from None
        links.finish("ready · layers loaded")
    else:
        failed = None
        try:
            proc = server.start(args, detach=detach)
        except server.EngineStopped as e:
            failed = e
        if failed is not None and _refetch_damaged(model_path, "damaged or incomplete" in str(failed)):
            try:                                 # a damaged file came down again: the same settings once more
                proc = server.start(args, detach=detach)
                failed = None
            except server.EngineStopped as e:
                failed = e
        if failed is not None:
            first = failed
            # Something in the extras didn't agree with this computer (a speed-up, the compressed chat
            # memory, the picture part, a long context...). Start once more with just the basics; when
            # that works, keep those settings so the next start simply works.
            safe = safe_settings(s)
            print(ui.c(ui.DIM, "  It stopped while starting; trying again with the safest settings..."))
            args = tuner.server_args(str(model_path), safe, host=host, port=port, draft_path=None,
                                     web_path=str(webdir) if webdir else None)
            try:
                proc = server.start(args, detach=detach)
            except server.EngineStopped:
                raise server.EngineStopped(f"{first}\n  To use another model, type `tlav setup` "
                                           "(or `tlav use` for one you already have).") from None
            s = safe
            active = config.load_state().get("active") or {}
            if active.get("path") and Path(active["path"]) == Path(model_path):
                active["settings"] = safe
                active["draft_path"] = None
                config.save_state(active=active)
            print(ui.c(ui.DIM, "  Started with the safest settings (kept for next time)."))
    _check_gpu_use(s, quiet)
    url = config.load_state()["server_url"]
    port = int(url.rsplit(":", 1)[1])   # may differ from the one asked for if it was busy
    config.save_state(server_rpc=list(s.get("rpc") or []))   # the chat needs to know it's a cluster
    if quiet:
        if tuner.opened(host):
            _say_links(host, port)
        return proc
    print(f"\nReady!  Web chat: {url}   OpenAI-compatible API: {url}/v1")
    _say_links(host, port)
    if browser and not server.has_screen():
        if not tuner.opened(host):
            print("  " + server.no_screen_help(int(port)))
    elif browser:
        server.open_browser(server.browser_url(url))
    if detach:
        print("Running in the background. `tlav status` to check, `tlav stop` to stop.")
        return
    print("Press Ctrl+C to stop.")
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        print("\nStopped.")
        return
    if code and not _stopped_on_purpose(proc.pid, code):
        # started at login (tlav service install), an error code is what has the system start it again
        why = server.crash_reason(_log_tail(server.log_path()), code)["text"]
        sys.exit(f"The model stopped by itself: {why}.\n  Details: {server.log_path()}")


def _log_tail(path, size: int = 20000) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")[-size:]
    except OSError:
        return ""


def _stopped_on_purpose(pid: int, code: int, wait: float = 3.0) -> bool:
    """Did `tlav stop` (or the system shutting down) end this engine, or did it crash? A stop also takes the
    engine out of Tlav's settings, a moment after it has ended."""
    if code in (-15, -2, 143, 130):
        return True
    end = time.time() + wait
    while time.time() < end:
        if config.load_state().get("server_pid") != pid:
            return True
        time.sleep(0.2)
    return False


def chat_hosts(host: str, far: bool = False) -> str:
    """Where the chat listens: this PC only (the default), plus the private network with --remote.
    Never an internet address."""
    if far:
        ip = remote.private_ip()
        if not ip:
            raise RuntimeError(remote.CHAT_HELP)
        return f"127.0.0.1,{ip}"
    for h in (host or "").split(","):
        if remote.is_public(h.strip()):
            raise RuntimeError(remote.CHAT_PUBLIC_HELP.format(host=h.strip()))
    return host


def _say_links(host: str, port: int) -> None:
    """The chat's addresses for other devices, with its key (shown only when it's opened to them)."""
    if not tuner.opened(host):
        return
    k = remote.key()
    hosts = [h.strip() for h in host.split(",")]
    if "0.0.0.0" in hosts:
        print(f"  From phones and other computers on your network:  {remote.chat_link(cluster.lan_ip(), port, k)}")
        ip = remote.private_ip()
        if ip:
            print(f"  From anywhere, on your private network:  {remote.chat_link(ip, port, k)}")
    for h in hosts:
        if remote.in_tailnet(h):
            print(f"  From anywhere: open {ui.c(ui.BOLD, remote.chat_link(h, port, k))}")
            print("  on your phone or laptop with Tailscale on and signed in to the same account.")
        elif h not in ("0.0.0.0", "127.0.0.1", "localhost", "::1"):
            print(f"  From other devices:  {remote.chat_link(h, port, k)}")
    print(ui.c(ui.DIM, "  The link carries the chat's key: share it only with your own devices. "
                       "A new key (old links stop working): tlav remote-key --new"))


def _refetch_damaged(model_path, engine_says_damaged: bool = True) -> bool:
    """After a failed start: is the chat model's file damaged (a download cut short, a disk error)? Then
    download it again. True when a fresh copy is in place.

    Judged by the checksum noted when it arrived. A file from before Tlav noted them is compared with
    Hugging Face's size, but only when the engine itself couldn't read it: publishers replace files, and a
    good model was deleted because the newer one has another size (after a start that failed for memory)."""
    path = Path(model_path)
    try:
        rel = path.resolve().relative_to(config.models_dir().resolve()).as_posix()
    except (ValueError, OSError):
        return False                          # a file the person brought: Tlav doesn't know its source
    plan = (config.load_state().get("active") or {}).get("plan") or {}
    model = next((m for m in catalog.load() if m.id == plan.get("model")), None)
    if not model or not path.exists():
        return False
    rec = hub.checksum_records().get(hub._key(path)) or {}
    if rec.get("checksum") and rec.get("kind") in ("sha256", "git-sha1"):
        size = rec.get("size")
        if (not isinstance(size, int) or path.stat().st_size == size) and hub._looks_like_gguf(path):
            if not engine_says_damaged:
                return False                  # whole, and the engine gave another reason (memory...)
            print(ui.c(ui.DIM, f"  Checking {path.name} against its checksum..."))
            if hub.file_checksum(path, rec["kind"]) == rec["checksum"]:
                return False
    else:
        want = hub.file_size(model.repo, rel)
        if hub._looks_like_gguf(path) and (not want or path.stat().st_size == want or not engine_says_damaged):
            return False
    print(ui.c(ui.DIM, f"  {path.name} is damaged or incomplete; downloading it again..."))
    aside = path.with_name(path.name + ".damaged")          # kept until the fresh one is here (no internet?)
    os.replace(path, aside)
    try:
        hub.download(model.repo, rel, dest_dir=config.models_dir())
    except BaseException as e:
        if not path.exists():
            os.replace(aside, path)
        if isinstance(e, Exception):
            print(ui.c(ui.DIM, f"  Couldn't download it now ({friendly_error(e).splitlines()[0]})"))
            return False
        raise
    aside.unlink()
    return True


def _is_moe(model_path) -> bool:
    """A mixture-of-experts model (from the file itself): what finds no room on a graphics card stays in RAM, mapped."""
    try:
        return gguf.read(str(model_path)).expert_count > 0
    except Exception:  # noqa: BLE001 - not readable: treat it as an ordinary model
        return False


def _mtp_pays(model_path) -> bool:
    """Does the model's own multi-token prediction make it faster? From about 7B up (see tuner)."""
    try:
        return gguf.read(str(model_path)).n_params / 1e9 >= tuner.MTP_MIN_PARAMS_B
    except Exception:  # noqa: BLE001 - not readable: as before
        return True


def safe_settings(s: dict) -> dict:
    """The fewest extras that still chat: no speed-up drafting, plain chat memory, no picture part,
    a shorter context, small buffers, the processor only."""
    safe = dict(s, ctx=min(int(s.get("ctx") or 2048), 2048), kv="f16", batch=128, ubatch=64, mlock=False,
                cache_ram_mb=0, mtp=False, gpu_layers=0, parallel=1)
    for k in ("mmproj", "mmap", "fit_margin_mb", "gpu_layers_est", "draft"):
        safe.pop(k, None)
    return safe


def cmd_run(args):
    if args.foreground:
        from . import service
        service.refresh()
    if server.status()["running"]:
        if args.foreground:         # the login item: a model runs already, nothing to do (and nothing to retry)
            return print("Tlav is already running.")
        sys.exit("Tlav is already running (`tlav status`). Stop it first with `tlav stop`.")
    nodes = _nodes(args) if args.cluster else None
    if args.model:
        path = _check_model_file(args.model)
        hw = hardware.detect()
        nodes = nodes or [planner.Node(hw, benchmark.cached_or_run()["effective_gbps"])]
        plan = _plan_for_file(path, nodes, args.kv, force_split=args.force_split)
        if plan:
            s = tuner.settings(plan, hw, low_ram=args.low_ram, fast_kv=not getattr(args, "kv_chosen", False))
            if plan.is_cluster:
                _cluster_notes(plan)
        else:
            s = {"threads": hw.physical_cores, "threads_batch": hw.logical_cores, "ctx": 2048, "batch": 256,
                 "ubatch": 128, "mlock": False, "gpu_layers": 0, "kv": args.kv, "rpc": [], "tensor_split": []}
        return _launch(path, s, args.host, args.port, not args.no_browser, detach=args.detach)
    active = config.load_state().get("active")
    if not active:
        sys.exit("No model set up yet. Run `tlav setup` first (or `tlav run --model file.gguf`).")
    config.save_state(mode="chat")              # plain `tlav` opens the chat from now on
    s = active["settings"]
    if args.cluster and not s.get("rpc"):
        sys.exit("The set-up model runs on this PC alone. Re-run `tlav setup --cluster` to plan a cluster.")
    if s.get("rpc"):
        _reconnect(s)
    draft = active.get("draft_path") if not args.no_draft else None
    _launch(active["path"], s, args.host, args.port, not args.no_browser, draft=draft, detach=args.detach)


def _status_page(st: dict) -> List[str]:
    """`tlav status` in the calm look (a pipe or --json gets the plain lines and the JSON as before)."""
    state = config.load_state()
    screen._pick_palette()
    p = screen.paint
    act = st.get("active") or {}
    plan = act.get("plan") or {}
    info = chat.model_info(act) if act else {}
    mine = str(info.get("model") or "") + (f" {plan['quant']}" if plan.get("quant") else "")
    studio = media.by_id((state.get("studio") or {}).get("id") or "")
    rows: List[tuple] = []
    if st["running"]:
        making = media.by_id(state.get("studio_running") or "")
        if making and st.get("model_path") and str(making.folder()) not in st["model_path"]:
            making = None
        path = Path(st.get("model_path") or "")
        name = making.name if making else mine if act.get("path") and Path(act["path"]) == path else path.stem or "a model"
        rows.append(("Model", name))
        used, total = (st.get("memory") or {}).get("used"), hardware._ram()[0]
        if used is not None:
            rows.append(("Memory", screen.meter(used / total if total else 0, 16) + p("text", f"  {used:.1f} of {total:.0f} GB")))
        g = state.get("gpu_report") or {}
        if not making and _card_line(g):
            rows.append(("Graphics", _card_line(g)))
        elif not making and g.get("no_device"):
            rows.append(("Graphics", "the AI engine can't reach your card: update its driver"))
        if not making and st.get("ctx"):
            rows.append(("Remembers", f"{st['ctx']:,} tokens of a chat"))
        if not making and plan.get("est_tps") and name == mine:
            rows.append(("Speed", f"about {plan['est_tps']:g} tokens a second"))
        if (act.get("settings") or {}).get("mmproj") and name == mine:
            rows.append(("Takes", "text and pictures"))
        if plan.get("nodes") and name == mine:
            rows.append(("Runs on", f"{len(plan['nodes'])} computers together"))
        rows.append(("Address", st["url"]))
        notes = ["tlav opens the chat  ·  tlav stop frees the memory" if not making else f"Open {st['url']} in your browser  ·  tlav stop frees the memory"]
        title, sub, dot = "Tlav is running", "On this computer, offline.", "ok"
    else:
        title, dot = "Tlav is resting", "line"
        sub = "No model is loaded, so it uses no memory."
        if act:
            rows.append(("Your model", mine or Path(act["path"]).stem))
            if plan.get("memory_gb"):
                rows.append(("Needs", f"about {plan['memory_gb']:g} GB of memory" + (f", {plan['est_tps']:g} tokens a second" if plan.get("est_tps") else "")))
        notes = ["tlav starts it" if act or studio else "tlav sets up your first model"]
    if studio and not (st["running"] and state.get("studio_running") == studio.id):
        rows.append((MENU[studio.kind][0], f"{studio.name}, opens with  tlav make {studio.kind}"))
    return screen.sheet(title, sub, rows, notes, dot)


def cmd_status(args):
    st = server.status()
    if args.json:                          # only JSON, so other programs can read it
        from . import apps
        st["ram_total_gb"], st["ram_available_gb"] = apps.free_ram_gb()     # memory free right now, for apps
        st["apps"] = apps.status()         # models your own apps run (tlav api)
        print(json.dumps(st, indent=2, default=str))
        return
    if screen.usable():
        return screen.show(_status_page(st))
    if not st["running"]:
        print("Tlav is not running. Type `tlav` to start your model and chat.")
    else:
        print(f"Running (pid {st['pid']}) at {st['url']}")
        mem = st.get("memory") or {}
        if mem.get("used") is not None:
            extra = f" (+{mem['cache']:.2f} GB file cache the OS can reclaim)" if mem.get("cache") else ""
            print(f"  memory in use: {mem['used']:.2f} GB{extra}")
        running_studio = media.by_id(config.load_state().get("studio_running") or "")
        if running_studio and st.get("model_path") and str(running_studio.folder()) not in st["model_path"]:
            running_studio = None              # the engine says it runs another model (the chat)
        if running_studio:
            print(f"  model: {running_studio.name}, to {media.KINDS[running_studio.kind].label.lower()} "
                  f"(open {st['url']} in your browser)")
        elif st.get("model_path"):
            print(f"  model: {Path(st['model_path']).name}   context: {st.get('ctx')}")
        g = config.load_state().get("gpu_report") or {}
        if running_studio:
            pass                               # what was noted is about the chat model
        elif _card_line(g):
            print("  graphics card: " + _card_line(g))
        elif g.get("no_device"):
            print("  graphics card: not reachable by the AI engine (update its driver); running on the processor")
    act = st.get("active")
    if act:
        p = act.get("plan") or {}
        print(f"Set-up model: {p.get('model') or Path(act['path']).stem}" + (f" @ {p['quant']}" if p.get("quant") else "")
              + (f", ~{p['memory_gb']} GB" if p.get("memory_gb") else "") + (f", ~{p['est_tps']} tok/s" if p.get("est_tps") else "")
              + (f", cluster {p['nodes']}" if p.get("nodes") else "")
              + (", sees pictures" if (act.get("settings") or {}).get("mmproj") else ""))
    studio = media.by_id((config.load_state().get("studio") or {}).get("id") or "")
    if studio:
        print(f"Set up to {media.KINDS[studio.kind].label.lower()}: {studio.name}"
              + ("  (plain `tlav` opens it)" if config.load_state().get("mode") == "studio" else
                 f"  (`tlav make {studio.kind}` opens it)"))


def cmd_api(args):
    """`tlav api`: models for your own apps, apart from the chat. JSON with --json, for programs: a stable
    interface (apps.API_VERSION, docs/API.md) where a failure is one JSON object with an error code."""
    from . import apps
    try:
        _api(args, apps)
    except apps.ApiError as e:
        _api_fail(args, e.code, str(e), e.exit_code)
    except RuntimeError as e:          # what has no code of its own yet (a lost connection...)
        from . import runtime
        code = "engine_missing" if isinstance(e, runtime.RuntimeMissing) else "internal"
        _api_fail(args, code, str(e), apps.ERRORS[code])
    except ValueError as e:
        _api_fail(args, "bad_request", str(e), apps.ERRORS["bad_request"])
    except OSError as e:               # a full disk, a folder it can't write: JSON for a program here too
        if _closed_pipe(e):
            raise
        _api_fail(args, "internal", friendly_error(e), apps.ERRORS["internal"])


def _api_fail(args, code: str, message: str, exit_code: int) -> None:
    from . import apps
    if getattr(args, "json", False):
        print(json.dumps({"api_version": apps.API_VERSION, "ok": False, "error": {"code": code, "message": message}},
                         indent=2))
        sys.exit(exit_code)
    print(message, file=sys.stderr)
    sys.exit(exit_code)


def _api(args, apps):
    out = lambda data: print(json.dumps(data, indent=2, default=str))     # noqa: E731
    name = args.name or "app"

    def need(what):
        raise apps.ApiError("bad_request", what)
    for opt in ("ctx", "threads", "wait", "max_tokens"):
        v = getattr(args, opt)
        if v is not None and v < 1:
            need(f"--{opt.replace('_', '-')} must be 1 or more (got {v}).")
    if args.action == "version":
        r = apps.version()
        return out(r) if args.json else print(f"Tlav {r['tlav']} · app interface v{r['api_version']} · engine {r['engine']}"
                                              + ("" if r["engine_installed"] else " (not installed)"))
    if args.action == "models":
        ms = apps.models(details=args.details)
        if args.json:
            return out(ms)
        if not ms:
            return print("No models downloaded yet. `tlav setup` gets one.")
        for m in ms:
            print(f"  {m['name']:<56} {m['size_gb']:>6.2f} GB" + ("  (your chat model)" if m["chat_model"] else "")
                  + (f"  {m['fingerprint']}" if m.get("fingerprint") else ""))
        return print("\nStart one for an app:  tlav api start NAME --name myapp")
    if args.action == "resources":
        r = apps.resources()
        if args.json:
            return out(r)
        print(f"  Memory: {r['ram_available_gb']:.1f} of {r['ram_total_gb']:.1f} GB free; a model may use {r['ram_budget_gb']:.1f} GB")
        print(f"  Processor: {r['cpu']} · {r['cores']} cores · {r['simd'].upper()}")
        g = r["gpu"]
        print(f"  Graphics: {g['name'] or 'none'}" + (f" · {g['vram_gb']:.1f} GB" if g["vram_gb"] else "")
              + (" (used)" if g["used_by_tlav"] else ""))
        for a in r["apps"]:
            print(f"  App '{a['name']}': {a['state']} · {a['model']}")
        return
    if args.action == "preflight":
        if not args.target:
            need("Which model?  tlav api preflight MODEL")
        r = dict(apps.preflight(apps.find_model(args.target), args.ctx, gpu_layers=args.gpu_layers), api_version=apps.API_VERSION)
        return out(r) if args.json else print(("OK: " if r["ok"] else "Careful: ") + r["message"])
    if args.action == "start":
        if not args.target:
            need("Which model?  tlav api start MODEL --name myapp   (`tlav api models` lists them)")
        apps.find_model(args.target)          # a wrong name fails before "Starting..."
        if not args.json:
            print(f"  Starting {args.target} for '{name}' (your chat model stays as it is)...")
        r = apps.start(args.target, name, args.port, args.ctx, args.threads, args.host, args.gpu_layers,
                       args.api_key, args.force, wait=args.wait, pin=args.pin)
        if args.json:
            return out(r)
        pf = r.get("preflight") or {}
        if pf.get("level") == "tight":
            print("  Careful: " + pf["message"])
        return print(f"  {'Already running' if r.get('already') else 'Running'}: {r['model']} at {r['api']} "
                     f"(OpenAI-compatible). Stop it:  tlav api stop --name {name}")
    if args.action == "status":
        rows = apps.status(args.name)
        if args.json:
            return out(rows[0] if args.name else rows)
        if not rows:
            return print("No app models. Start one:  tlav api start MODEL --name myapp")
        for r in rows:
            state = "running" if r["running"] else "loading" if r.get("loading") else "not running"
            mem = (r.get("memory_gb") or {}).get("used")
            print(f"  {r['name']}: {state}" + (f" · {r['model']} at {r['api']}" if r.get("pid") else "")
                  + (f" · {mem:.2f} GB in use" if mem else ""))
        return print(f"  Free memory now: {rows[0]['ram_available_gb']:.1f} GB")
    if args.action == "stop":
        ran = apps.stop(name)
        return out({"api_version": apps.API_VERSION, "name": name, "stopped": ran}) if args.json else \
            print("Stopped." if ran else f"'{name}' wasn't running.")
    if args.action == "refs":
        from . import refs
        if not args.target:
            need("Which file?  tlav api refs FILE   (checks a references file and shows what the model gets)")
        try:
            r = refs.load(args.target)
        except RuntimeError as e:
            raise apps.ApiError("references_invalid", str(e)) from None
        if args.json:
            return out(dict(r, api_version=apps.API_VERSION, format=refs.FORMAT, summary=refs.summary(r),
                            system=refs.guidance_block(r), data=refs.block(r)))
        s_ = refs.summary(r)
        print(f"  {s_['count']} record{'s' if s_['count'] != 1 else ''} ({r['status']}), {len(s_['ids'])} with an id, "
              f"{s_['guidance']} line{'s' if s_['guidance'] != 1 else ''} of guidance. The model gets:\n")
        return print("\n\n".join(x for x in (refs.guidance_block(r), refs.block(r)) if x))
    if args.action == "advise":
        from . import advise
        r = advise.advise(advise.machine(args), ctx=args.ctx)
        return out(r) if args.json else advise.show(r)
    if args.action == "ask":
        if not args.target:
            need("What's the question?  tlav api ask \"QUESTION\" --name myapp [--references FILE]")
        from . import refs
        try:
            records = refs.load(args.references) if args.references else None
        except RuntimeError as e:
            raise apps.ApiError("references_invalid", str(e)) from None
        r = apps.ask(name, args.target, records, args.system, args.max_tokens, api_key=args.api_key)
        return out(r) if args.json else print(r["answer"])


def cmd_stop(args):
    from . import switcher
    from .hands import app as hands
    hands.quit_running()                  # Hands can't work without a model: its light goes out too
    switcher.stop()                       # the web chat's model menu goes with the model
    from .flows import app as flows
    if flows.quit_running():
        print("Tlav Workflows is closed too. Start it again with: tlav workflows")
    print("Stopped." if server.stop() else "Tlav was not running.")


def _start_active(port: Optional[int] = None, host: str = "127.0.0.1") -> str:
    port = port or config.default_port()
    """Start the set-up model in the background (used by the chat). Returns its URL."""
    active = config.load_state().get("active")
    if not active:
        sys.exit("No model set up yet. Run `tlav` (or `tlav setup`) and Tlav picks and installs one.")
    if not Path(active["path"]).exists():
        sys.exit(f"The model file is missing ({active['path']}). `tlav use` picks another one you have, `tlav setup` gets a new one.")
    s = active["settings"]
    if s.get("rpc"):
        _reconnect(s)
    _launch(active["path"], s, host, port, False, draft=active.get("draft_path"), detach=True, quiet=True)
    return config.load_state()["server_url"]


def _chat_url() -> Optional[str]:
    """The address of the running chat model; None when nothing runs, or when what runs is a
    picture, video, voice or music engine (then the chat model has to be started instead)."""
    st = server.status()
    if not st["running"] or config.load_state().get("studio_running"):
        return None
    return st["url"]


def _open_chat(url: str, system=None, info=None, think=None, restart="active"):
    """restart: how to start the model again if it fails mid-chat. "active" = the set-up model (when
    that is what runs here); a function for another file; None when Tlav didn't start it (--url)."""
    info = info or chat.running_info(server.status())
    if restart == "active":
        def restart_model():
            # where it ran (another port; opened to phones with --remote): it comes back there
            from .switcher import engine_port
            host = config.load_state().get("server_host") or "127.0.0.1"
            port = engine_port()
            server.stop()
            return _start_active(port, host)
        managed = bool(config.load_state().get("active")) and bool(_chat_url())
        restart = restart_model if managed else None
        switch = _switch_chat if managed else None
    else:
        switch = None
    chat.Chat(url, info, system=system, think=think, restart=restart, switch=switch).loop()


def _switch_chat(path: str) -> tuple:
    """/models in the terminal chat: (address, model details, why it failed or ""). The model that was
    running comes back when the new one doesn't start. The same steps as the web chat's menu."""
    from . import switcher
    sw = switcher.Switch()
    why = sw.begin(path)
    if why:
        return config.load_state().get("server_url"), None, why
    while sw.busy():
        time.sleep(0.2)
    st = server.status()
    return st.get("url") or config.load_state().get("server_url"), chat.running_info(st) if st["running"] else None, \
        "" if sw.state["state"] == "ready" else sw.state["message"]


def cmd_chat(args):
    think = {"on": True, "off": False}.get(args.think) if args.think else None
    if getattr(args, "references", None):
        from . import refs
        try:
            records = refs.load(args.references)
        except RuntimeError as e:
            sys.exit(str(e))
        args.system = "\n\n".join(x for x in (args.system, refs.guidance_block(records), refs.block(records)) if x)
        print(chat.dim(f"  {len(records['records'])} reference record{'s' if len(records['records']) != 1 else ''} "
                       f"from {Path(args.references).name} go with this chat ({records['status']})."))
    if args.url:
        if not server.healthy(args.url):
            sys.exit(f"No model answers at {args.url}.")
        return _open_chat(args.url, args.system, {"model": args.url}, think, restart=None)   # not ours to restart
    if args.model:  # a specific file: run it for this chat
        if server.status()["running"]:
            sys.exit("A model is already running; `tlav stop` first to chat with another file.")
        _check_model_file(args.model)
        hw = hardware.detect()
        path = Path(args.model).expanduser()
        plan = _plan_for_file(path, [planner.Node(hw, benchmark.cached_or_run()["effective_gbps"])], planner.DEFAULT_KV)
        s = tuner.settings(plan, hw) if plan else {"threads": hw.physical_cores, "threads_batch": hw.logical_cores,
                                                   "ctx": 2048, "batch": 256, "ubatch": 128, "mlock": False,
                                                   "gpu_layers": 0, "kv": planner.DEFAULT_KV, "rpc": [],
                                                   "tensor_split": []}
        _launch(path, s, "127.0.0.1", args.port, False, detach=True, quiet=True)
        info = chat.file_info(str(path), ctx=s["ctx"], est_tps=plan.est_tps if plan else None)

        def restart_file():          # this same file, not the set-up model
            server.stop()
            _launch(path, s, "127.0.0.1", args.port, False, detach=True, quiet=True)
            return config.load_state()["server_url"]
        return _open_chat(config.load_state()["server_url"], args.system, info, think, restart=restart_file)
    _tell_better_chat()
    _tell_llib()
    _better_chat_model()
    if config.load_state().get("active"):
        config.save_state(mode="chat")          # chatting again: plain `tlav` opens the chat from now on
    url = _chat_url()
    if not url:
        if not config.load_state().get("active"):
            sys.exit("No model set up yet. Run `tlav` (or `tlav setup`) and Tlav picks and installs one.")
        _offer_gpu()
        print(chat.dim("  Starting your model (first start can take a minute on old disks)..."))
        url = _start_active(args.port)
    _open_chat(url, args.system, think=think)


# ------------------------------------------------------------------ cluster

def cmd_worker(args):
    if getattr(args, "train", False):
        from .llib import cluster_train
        try:
            return cluster_train.serve_helper(args.host, cluster_train.TRAIN_PORT if args.port == cluster.RPC_PORT else args.port,
                                              args.token, args.discovery_port, args.remote)
        except RuntimeError as e:
            sys.exit(str(e))
    hw = hardware.detect() if not runtime.find("rpc-server") else None
    if hw and runtime.is_llamafile() and not runtime.old_mac_build_fits(hw):
        sys.exit("This computer uses the universal AI engine (llamafile), which can't share its memory with "
                 "other computers. It can still run models on its own: type `tlav`.")
    if not args.remote or sys.stdin.isatty():       # (started at login, the private network may need a moment: it waits)
        cluster.worker_host(args.host, args.remote)     # an internet address, or no private network: say so first
    if hw:
        # also on a computer too small to run a model itself: sharing its memory only needs this part
        print("This computer needs the AI engine with cluster support; installing it now.")
        runtime.install(hw)
        if not runtime.find("rpc-server"):
            sys.exit("Couldn't get the AI engine with cluster support on this computer"
                     + (": " + "; ".join(runtime.WHY_NOT) if runtime.WHY_NOT else "")
                     + ". It can still run models on its own: type `tlav`.")
    cluster.run_worker(host=args.host, port=args.port, token=args.token, discovery_port=args.discovery_port,
                       cache=not args.no_cache, threads=args.threads, mem_mb=args.mem, far=args.remote)


def pack_targets():
    from . import pack
    return pack.TARGETS


def cmd_pack(args):
    from . import pack
    folder = Path(args.folder).expanduser().resolve()
    try:
        man = pack.pack(folder, model=args.model, target=args.target, with_model=not args.no_model,
                        say=lambda t: print("  " + t))
    except (RuntimeError, OSError) as e:
        sys.exit(friendly_error(e))
    what = man["main_model"] or "no model (a cluster helper)"
    print(f"\nPacked in {folder}: Tlav {man['tlav']}, the AI engine for {man['os']} ({man['arch']}), {what}.")
    print("On the computer with no internet (it needs Python 3.8 or newer), run:")
    where = str(Path(args.folder) / "install.py")
    print(f"  {'py' if man['os'] == 'Windows' else 'python3'} " + (f'"{where}"' if re.search(r"[^\w./\\:~-]", where) else where))


def cmd_unpack(args):
    from . import pack
    try:
        done = pack.unpack(Path(args.folder).expanduser().resolve(), say=lambda t: print("  " + t))
    except (RuntimeError, OSError) as e:
        sys.exit(friendly_error(e))
    if done["model"]:
        print(f"\nReady, with no internet: {done['model']}. Type  tlav  to chat.")
        if not done["fits"]:
            print("  It's tight for this computer's memory: answers may be slow. A smaller model fits better.")
    else:
        print("\nThe AI engine is ready. To share this computer with a cluster, type  tlav worker")


def _worker_summary(w: dict) -> str:
    hw = w.get("hardware") or {}
    return f"{hw.get('ram_total_gb', 0):.0f} GB RAM, {hw.get('physical_cores', '?')} cores" if hw else "size unknown"


def _probe_worker(w: dict, links, i: int, notes: list, args) -> bool:
    """Check a discovered helper really accepts work; settle its line. True if it's usable."""
    name = w.get("hostname") or w["endpoint"]
    lat = cluster.reachable(w)
    w.pop("candidates", None)
    if lat is None:
        links.done(i, "found it, but its firewall blocks Tlav", ok=False)
        os_name = (w.get("hardware") or {}).get("os_name")
        notes.append(f"{name}: " + cluster.firewall_help(os_name, int(w["endpoint"].rsplit(":", 1)[1]),
                                                         args.discovery_port))
        return False
    w["latency_ms"] = round(lat, 2)
    links.done(i, f"connected · {_worker_summary(w)} · {lat:.1f} ms, {cluster.network_advice(lat, cluster.is_far(w['endpoint']))}")
    warn = cluster.engine_mismatch(w)
    if warn:
        notes.append(warn)
    return True


def _together_vs_alone(workers: List[dict]):
    """(best plan with the helpers, best plan on this PC alone), from the specs (fast, offline)."""
    hw = hardware.detect()
    gbps = benchmark.cached_or_run()["effective_gbps"]
    with ui.quiet():
        alone = planner.candidates(hw, gbps)
        together = planner.candidates(hw, gbps, workers=cluster.to_nodes(workers, refresh_latency=False))
    return (together[0] if together else None), (alone[0] if alone else None)


def _clearly_better(together, alone) -> bool:
    """Only worth bothering people when the helpers unlock a noticeably smarter model."""
    if not together or not together.is_cluster:
        return False
    return alone is None or together.quality >= alone.quality + 4


def _ask_cluster(args) -> bool:
    """Setup's question: use other computers too? Then how they're connected (the same network:
    Tlav's own cluster; different places: Tailscale), and find them. True when helpers joined."""
    if not (screen.flow() and screen.has_keys()):
        _say(ui.c(ui.DIM, "  Other computers with Tlav can lend their memory: together they run a bigger, smarter model."), "  ")
    if screen.flow() and screen.has_keys():
        if not screen.yes_no("Do you have other computers to add?", "n", "Computers with Tlav can lend their memory: together they "
                             "run a bigger, smarter model.", yes="Yes, combine them", no="No, just this one"):
            return False
    elif not ui.ask("Combine other computers with this one?", default="n"):
        return False
    print()
    way = _pick_one("How are the computers connected?", [
        ("Tlav's own cluster", "on the same Wi-Fi or router: nothing else to install", "recommended"),
        ("Tailscale", "in different places (home, office, a friend's): a free app joins them, encrypted", "")], back=True)
    if way is None:                   # Esc: back to the question before
        return _ask_cluster(args)
    print()
    far = way == 1
    if far and not _tailscale_ready():
        print("  Carrying on with this computer alone. Later, with Tailscale on:  tlav cluster")
        return False
    opts = SimpleNamespace(token=None, discovery_port=cluster.DISCOVERY_PORT, wait=600.0, timeout=2.0)
    online, notes = _connect_helpers(opts, far=far)
    if not online:
        if not notes:
            print("\n" + (FAR_NOT_FOUND if far else cluster.NOT_FOUND_HELP))
        print("\n  Carrying on with this computer alone. When your helpers are ready:  tlav cluster")
        return False
    print()
    return True


def _tailscale_ready() -> bool:
    """Is this computer on a private network (Tailscale)? If not, how to get it, and wait for it."""
    if remote.private_ip():
        print(f"  {ui.c(ui.GREEN, '■')} Tailscale is on: this computer is {remote.private_ip()} on your private network.")
        return True
    print("  Tailscale isn't on this computer yet:")
    print("    1. Download it (free for personal use): " + ui.c(ui.BOLD, TAILSCALE_URL))
    print("    2. Install it and sign in. Use the same account on every computer you want to combine.")
    if ui.ask("Open the download page now?"):
        server.open_browser(TAILSCALE_URL)
    while True:
        try:
            ans = input(f"  Press Enter when Tailscale is on and signed in {ui.c(ui.DIM, '(or type skip)')}: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if ans.strip().lower() in ("skip", "s", "no", "n", "q"):
            return False
        if remote.private_ip():
            print(f"  {ui.c(ui.GREEN, '■')} Tailscale is on: this computer is {remote.private_ip()} on your private network.")
            return True
        print(ui.c(ui.DIM, "  Not yet: Tailscale isn't on or signed in. (Its icon is by the clock; open it and sign in.)"))


TAILSCALE_URL = "https://tailscale.com/download"


def _quick_helpers(timeout: float = 1.5) -> List[dict]:
    """Helpers that answer a quick search and really accept work (used by setup)."""
    out = []
    try:
        for w in cluster.scan(timeout=timeout):
            lat = cluster.reachable(w)
            if lat is not None and not cluster.engine_mismatch(w):
                w.pop("candidates", None)
                w["latency_ms"] = round(lat, 2)
                out.append(w)
    except OSError:
        pass
    return out


def _awake_helpers() -> List[dict]:
    """The saved helper computers that answer now. One whose address changed (routers hand out new ones) is looked
    for by its name; with none saved, whoever answers on the network."""
    from concurrent.futures import ThreadPoolExecutor
    saved = cluster.saved_workers()
    if not saved:
        found = _quick_helpers()
        if found:
            cluster.save_workers(found)
        return found

    def up(ws):
        with ThreadPoolExecutor(max_workers=8) as ex:
            return [w for w, ms in zip(ws, ex.map(lambda w: cluster.ping(w["endpoint"], tries=1), ws)) if ms is not None]
    awake = up(saved)
    if len(awake) < len(saved):
        try:
            moved = cluster.relocate([w for w in saved if w not in awake])
        except OSError:
            moved = {}
        if moved:
            awake = up(cluster.saved_workers())
    return awake


def _downloaded_for(workers: List[dict]) -> List[tuple]:
    """[(file, plan)]: the downloaded chat models these computers can run without a new download, best first (how
    good it is and how fast it runs here)."""
    out = []
    for f in _chat_models():
        try:
            plan = _plan_across(f, workers)
        except Exception:  # noqa: BLE001 - one unreadable file must not stop the offer
            plan = None
        if plan and plan.est_tps >= 0.5:            # slower than that is no way to chat
            out.append((f, plan))
    return sorted(out, key=lambda x: (x[1].tight, -planner.worth(x[1])))       # (one that only just fits: last)


def _offer_cluster_setup(workers: List[dict]) -> None:
    from . import remove
    ready, active = _downloaded_for(workers), remove._active_paths()[0]
    if not any(p.is_cluster for _, p in ready) and any(str(f.path) == active for f, _ in ready):
        ready = []                     # the model in use already runs best on this PC alone: nothing to change
    if ready:
        f, plan = ready[0]
        n = len(workers) + 1
        used = len(plan.nodes)

        def how(p, short=False):
            if not p.is_cluster:
                return "this PC" if short else "on this PC alone (it fits, and that's fastest)"
            if short:
                return f"{len(p.nodes)} computers"
            return (f"on {len(p.nodes)} of these {n} computers" if len(p.nodes) < n else f"across {n} computers")
        print()
        if len(ready) == 1:
            print(f"  {ui.c(ui.BOLD, f.path.stem)} is already downloaded: it runs {how(plan)}, ~{plan.est_tps:.1f} tokens/s.")
        else:
            print(f"  {len(ready)} models you already have run on these computers.")
        if plan.is_cluster and used < n:
            print(ui.c(ui.DIM, "  More computers than a model needs only add trips over the network, so the others "
                               "stay free (one model doesn't get faster on more computers)."))
        if not sys.stdin.isatty():
            for g, _ in ready[:6]:
                print(ui.c(ui.DIM, f"  To use it:  tlav use {g.path.stem} --cluster"))
            print(ui.c(ui.DIM, "  For a bigger model:  tlav setup --cluster"))
            return
        together, _ = _together_vs_alone(workers)
        bigger = together and together.model.name.lower() not in f.path.stem.lower().replace("-", " ") \
            and together.quality >= plan.quality + 4
        shown = ready[:6]
        rows = [(f"Use {g.path.stem}", f"no download · ~{p.est_tps:.1f} tokens/s" + (f" · {how(p, True)}" if len(ready) > 1 else ""),
                 " · ".join(t for t in ("recommended" if k == 0 else "", "in use" if str(g.path) == active else "") if t))
                for k, (g, p) in enumerate(shown)]
        rows.append(("Look for another model", (f"e.g. {together.model.name}, ~{together.est_tps:.1f} tokens/s, "
                                                f"a new download" if bigger else "Tlav ranks every model for these computers"), ""))
        print()
        k = _pick_one("What should these computers run?", rows)
        if k < len(shown):
            print()
            return _use_file(shown[k][0], workers)
        print()
        sub = build_parser().parse_args(["setup", "--cluster"])
        return sub.func(sub)
    together, alone = _together_vs_alone(workers)
    n = len(workers) + 1
    ram = sum((w.get("hardware") or {}).get("ram_total_gb", 0) for w in workers) + hardware.detect().ram_total_gb
    print()
    if not _clearly_better(together, alone):
        best = alone.model.name if alone else "the best model"
        print(f"  This PC can already run {best} on its own, and the helpers wouldn't add a clearly better")
        print("  model, so Tlav keeps using this PC alone. The helpers stay saved for later.")
        return
    print(f"  Together: {n} computers, {ram:.0f} GB RAM. They can run {ui.c(ui.BOLD, together.model.name)} "
          f"(~{together.est_tps:.1f} tokens/s)")
    print(f"  instead of {alone.model.name if alone else 'nothing'} on this PC alone." if alone else "")
    if sys.stdin.isatty() and ui.ask("Set it up across these computers now?"):
        sub = build_parser().parse_args(["setup", "--cluster"])
        sub.func(sub)
    else:
        print(ui.c(ui.DIM, "  Any time:  tlav setup --cluster"))


def cmd_cluster_connect(args):
    """`tlav cluster`: find the helper computers by itself, show them live, then offer to use them."""
    online, notes = _connect_helpers(args)
    if online:
        _offer_cluster_setup(list(online.values()))
    elif not notes:
        print("\n" + cluster.NOT_FOUND_HELP)
        if remote.private_ip():
            print("Helpers far away: on each, with Tailscale on, type  tlav worker --remote")


FAR_NOT_FOUND = """No helper computers answered. Check that on each one:
  1. Tailscale is on and signed in to the same account as this computer.
  2. Tlav is installed and shows the `tlav worker --remote` screen.
Still nothing? Add a helper by its name on your private network:  tlav cluster add office-pc"""


ALL_HERE = 5.0      # seconds to look for a new helper too, when all the known ones have answered


def _connect_helpers(args, far: bool = False):
    """Find the helper computers live (home network, and the private network when this PC is on
    one), show them as they join, and save the ones that accept work. Returns ({endpoint: worker}, notes)."""
    import time as _time
    interactive = sys.stdin.isatty() and ui.ON
    ui.heading("Connect your computers")
    if far:
        print("  On each helper computer: turn Tailscale on (same account), install Tlav and type "
              + ui.c(ui.BOLD, "tlav worker --remote") + ".")
        print("  They show up here by themselves, wherever they are.")
    else:
        print("  On each helper computer, install Tlav and type " + ui.c(ui.BOLD, "tlav worker") +
              ". They show up here by themselves.")
    if interactive:
        print(ui.c(ui.DIM, "  Press Enter when all your helpers are here."))
    print()
    saved = cluster.saved_workers()
    links = anim.Links([("this PC", "your private network" if far else "your network")], "listening").start()
    online, notes, lines = {}, [], {}            # endpoint -> worker; endpoint -> line index
    by_name, shown = {}, []                       # saved-but-offline helpers by computer name; labels shown
    names = [w.get("hostname") for w in saved]
    for w in saved:
        label = cluster.display_name(w, saved)
        i = links.add("this PC", label, "checking")
        shown.append(w.get("hostname"))
        lines[w["endpoint"]] = i
        lat = cluster.ping(w["endpoint"], tries=1)
        if lat is not None:
            w["latency_ms"] = round(lat, 2)
            online[w["endpoint"]] = w
            links.done(i, f"online · {_worker_summary(w)} · {lat:.1f} ms, {cluster.network_advice(lat, cluster.is_far(w['endpoint']))}")
        else:
            links.done(i, "saved, not answering yet (start `tlav worker` there)", ok=False)
            if w.get("hostname") and names.count(w["hostname"]) == 1:
                by_name[w["hostname"]] = i            # it may come back at a new address
    began = _time.time()
    deadline = began + (args.wait if interactive else args.timeout)
    tried = set()                                 # helpers already checked (firewalled ones aren't re-tried)
    first_seen = []                               # line index -> (computer name, port) of found helpers
    while True:
        for w in cluster.scan(timeout=1.2, token=args.token, port=args.discovery_port):
            cands = w.get("candidates") or [w["endpoint"]]
            if any(k in online or k in tried for k in cands):
                continue
            tried.update(cands)
            i = next((lines[k] for k in cands if k in lines), None)
            if i is None:
                i = by_name.pop(w.get("hostname"), None)
            if i is None:
                name = w.get("hostname") or w["endpoint"]
                port = w["endpoint"].rsplit(":", 1)[1]
                if name in shown:
                    # two helpers with the same computer name: show both ports so they can be told apart
                    for j, (n0, ep0) in enumerate(first_seen):
                        if n0 == name and ep0:
                            links.rename(j, f"{name} :{ep0}")
                    label = f"{name} :{port}"
                else:
                    label = name
                shown.append(name)
                i = links.add("this PC", label, "connecting")
                while len(first_seen) < i:
                    first_seen.append(("", ""))
                first_seen.append((name, port))
            for k in cands:
                lines[k] = i
            if _probe_worker(w, links, i, notes, args):
                online[w["endpoint"]] = w
        if not interactive or _time.time() > deadline:
            break
        here = set(online) | {w.get("hostname") for w in online.values()}
        if saved and _time.time() - began > ALL_HERE and all(w["endpoint"] in here or w.get("hostname") in here for w in saved):
            break                              # every helper of last time is here: no need to wait for an Enter
        if ui.enter_pressed():
            if os.name != "nt":
                links.cursor_moved()          # the terminal echoed the Enter as a new line
            break
    n = len(online)
    blocked = len(dict.fromkeys(notes)) - sum(1 for x in notes if "AI engine build" in x)
    summary = (f"{n} helper{'s' if n != 1 else ''} connected" if n
               else f"found {blocked}, but couldn't connect" if blocked else "no helpers answered")
    links.done(0, summary, ok=bool(n))
    links.finish()
    for note in dict.fromkeys(notes):
        print("\n  ! " + note)
    if online:
        names = {w.get("hostname") for w in online.values()}
        keep = [w for w in saved if w["endpoint"] not in online and w.get("hostname") not in names]
        cluster.save_workers(keep + list(online.values()))
    return online, notes


def cmd_cluster(args):
    if args.action == "connect":
        return cmd_cluster_connect(args)
    if args.action == "scan":
        print("Looking for Tlav workers on your network...\n")
        search = anim.Links([("this PC", "your network")], "searching").start()
        found = cluster.scan(timeout=args.timeout, token=args.token, port=args.discovery_port)
        search.finish(f"{len(found)} answered" if found else "nobody answered", ok=bool(found))
        if not found:
            print("\n" + cluster.NOT_FOUND_HELP)
            return
        links = anim.Links([("this PC", cluster.display_name(w, found)) for w in found], "connecting").start()
        saved, notes = [], []
        for i, w in enumerate(found):
            lat = cluster.reachable(w)
            w.pop("candidates", None)
            if lat is None:
                links.done(i, "found it, but its firewall blocks Tlav", ok=False)
                notes.append(f"{w.get('hostname', w['endpoint'])}: " + cluster.firewall_help(
                    (w.get("hardware") or {}).get("os_name"), int(w["endpoint"].rsplit(":", 1)[1]), args.discovery_port))
                continue
            w["latency_ms"] = lat
            hw = w.get("hardware") or {}
            links.done(i, f"{lat:.1f} ms, {cluster.network_advice(lat, cluster.is_far(w['endpoint']))} · {hw.get('ram_total_gb', 0):.0f} GB RAM, "
                          f"{hw.get('physical_cores', '?')} cores")
            saved.append(w)
            warn = cluster.engine_mismatch(w)
            if warn:
                notes.append(warn)
        links.finish()
        for n in notes:
            print("\n  ! " + n)
        others = [x for x in cluster.saved_workers() if x["endpoint"] not in {w["endpoint"] for w in saved}]
        cluster.save_workers(others + saved)
        if saved:
            print("\nSaved. Now: `tlav recommend --cluster` or `tlav setup --cluster`.")
    elif args.action == "add":
        if not args.address:
            sys.exit("Usage: tlav cluster add IP[:PORT]")
        link = anim.Links([("this PC", args.address)], "connecting").start()
        try:
            w = cluster.add_worker(args.address, token=args.token, port=args.discovery_port)
        except ConnectionError:
            link.finish("no answer", ok=False)
            raise
        link.finish(f"connected · {w['latency_ms']:.1f} ms, {cluster.network_advice(w['latency_ms'], cluster.is_far(w['endpoint']))}")
        print(f"\nAdded {w['hostname']} at {w['endpoint']}. Now: `tlav recommend --cluster` or `tlav setup --cluster`.")
        warn = cluster.engine_mismatch(w)
        if warn:
            print("  ! " + warn)
        if not w.get("hardware"):
            print("  (worker did not answer discovery; assuming 8 GB RAM. Open UDP 50053 for exact info.)")
    elif args.action == "remove":
        if not args.address:
            sys.exit("Usage: tlav cluster remove IP:PORT (or the computer's name; `tlav cluster list` shows them)")
        print("Removed." if cluster.remove_worker(args.address) else "No such worker. `tlav cluster list` shows them.")
    elif args.action == "clear":
        cluster.save_workers([])
        print("Cluster cleared.")
    else:
        workers = cluster.saved_workers()
        if not workers:
            print("No workers saved. Run `tlav worker` on other PCs, then `tlav cluster scan`.")
        if workers:
            links = anim.Links([("this PC", cluster.display_name(w, workers)) for w in workers], "checking").start()
            for i, w in enumerate(workers):
                lat = cluster.ping(w["endpoint"], tries=1)
                ram = (w.get("hardware") or {}).get("ram_total_gb", "?")
                if lat is not None:
                    links.done(i, f"online · {lat:.1f} ms · {w['endpoint']} · {ram} GB RAM")
                else:
                    links.done(i, f"not answering · {w['endpoint']} (offline, or busy running a model)", ok=False)
            links.finish()


def cmd_remote_key(args):
    k = remote.key(new=args.new)
    if args.new:
        print("New key made: links shared before stop working.")
        st = server.status()
        if st["running"] and config.load_state().get("server_keyed"):
            print("  The running chat still takes the old key until it restarts: `tlav stop`, then start it again.")
    print(f"Web chat key: {k}")
    ip = remote.private_ip()
    port = int((config.load_state().get("server_url") or f":{config.default_port()}").rsplit(":", 1)[1])
    if ip:
        print(f"From anywhere (private network):  {remote.chat_link(ip, port, k)}")
    print(f"From your home network:  {remote.chat_link(cluster.lan_ip(), port, k)}  (when started with --host 0.0.0.0)")


def cmd_service(args):
    role = "worker" if args.worker else "server"
    if role == "server":
        args.port = args.port or config.default_port()
    if args.action == "install":
        if role == "server" and not config.load_state().get("active"):
            sys.exit("Run `tlav setup --no-run` first so the service knows which model to start.")
        if args.remote:
            cluster.worker_host(None, True) if role == "worker" else chat_hosts("", True)   # on a private network?
        elif role == "server" and remote.is_public(args.host):
            sys.exit(friendly_error(RuntimeError(remote.CHAT_PUBLIC_HELP.format(host=args.host))))
        print(service.install(role, host=args.host, port=args.port, far=args.remote))
        if role == "server" and (args.remote or tuner.opened(args.host)):
            print("  The chat asks for its key from other devices; this link carries it:")
            _say_links("127.0.0.1," + (remote.private_ip() or "") if args.remote else args.host, args.port)
    else:
        print(service.uninstall(role))


# ------------------------------------------------------------------ compress / list

def cmd_compress(args):
    hw = hardware.detect()
    if args.file:
        src = _check_model_file(args.file)
        target = args.to or "Q4_K_M"
        if args.fit:
            info = gguf.read(str(src))
            model = info.to_model(src.stem)
            plan = planner.best_quant_for(model, hw, benchmark.cached_or_run()["effective_gbps"])
            if not plan:
                sys.exit("This model does not fit this machine even at Q3_K_M. Try a cluster.")
            target = plan.quant.name
            print(f"Least compression that fits this machine: {target} (~{plan.memory_gb:.1f} GB)")
    else:
        model = catalog.get(args.model)
        if args.exact or args.size:
            target = None
        elif args.fit or not args.to:
            plan = planner.best_quant_for(model, hw, benchmark.cached_or_run()["effective_gbps"])
            if not plan:
                sys.exit(f"{model.name} does not fit this machine even at Q3_K_M.")
            target = plan.quant.name
            print(f"Least compression that fits this machine: {target} (~{plan.memory_gb:.1f} GB)")
        else:
            target = args.to
        src = compress.fetch_source(model)
    if args.exact or args.size:
        node = planner.Node(hw, benchmark.cached_or_run()["effective_gbps"])
        m = gguf.read(str(src)).to_model(src.stem) if args.file else model
        fit = (args.size, None) if args.size else planner.fit_target(m, node, min_tps=2.5)
        if not fit:
            sys.exit("Not enough RAM for this model even at ~4 bits per weight. Try a cluster.")
        res = compress.compress_to_size(src, fit[0], hw.physical_cores, use_imatrix=not args.no_imatrix,
                                        verify=not args.no_verify)
        print(json.dumps(res, indent=2))
        return
    res = compress.compress(src, target, hw.physical_cores, verify=not args.no_verify,
                            tolerance_pct=args.tolerance, use_imatrix=not args.no_imatrix)
    if args.kv_check:
        res["kv_check"] = compress.kv_check(Path(res["path"]), hw.physical_cores)
    print(json.dumps(res, indent=2))


def _chat_models():
    """Downloaded chat models (not picture/voice/... models, not unfinished downloads)."""
    from . import remove
    return [f for f in remove.model_files() if not f.label and not f.unfinished
            and not f.path.name.lower().startswith("mmproj")]


def _catalog_model_for(filename: str, size_bytes: Optional[int] = None):
    """(catalog model, quant) when a downloaded file is one of Tlav's catalog models, else None.
    Any compression level works (Q6_K_L, Q4_K_L, IQ4_XS... as setup downloads them), not only the
    basic ones: with the file's size, its real bits per weight."""
    m = re.search(r"[-.](I?Q\d[A-Z0-9_]*|BF16|F16)\.gguf$", filename, re.I)
    if not m or "-tlav-llib-" in filename.lower():       # a model LLIB built from this one is a model of its own
        return None
    name = m.group(1).upper()
    for model in catalog.load():
        base = (model.repo or "").split("/")[-1]
        base = base[:-5] if base.lower().endswith("-gguf") else base
        # the whole name ("Qwen3-8B-abliterated-Q4_K_M.gguf" isn't Qwen3 8B); "-UD" marks unsloth's own mix
        if base and re.sub(r"-ud$", "", filename[:m.start()].lower()) == base.lower():
            q = catalog.QUANT_BY_NAME.get(name)
            if not q and size_bytes and catalog.retention_for(name) is not None:
                q = catalog.quant_from_file(size_bytes, model.params_b, name)
            return (model, q) if q else None
    return None


def _use_file(f, workers: Optional[List[dict]] = None) -> None:
    """Make this downloaded model the one `tlav` chats with (fitted to this computer, or across these helper
    computers), then start it."""
    if workers and not _plan_across(f, workers):
        sys.exit(_too_big_across(f, workers))         # never on this computer alone instead: that isn't what was asked
    if workers:
        up = {w["endpoint"] for w in workers}
        off = [w.get("hostname") or w["endpoint"] for w in cluster.saved_workers() if w["endpoint"] not in up]
        if off:
            print(ui.c(ui.DIM, f"  Not answering, so not used: {', '.join(off)} (start `tlav worker` there)"))
    st = config.load_state()
    before = {"active": st.get("active"), "mode": st.get("mode") or "chat"}
    plan = _activate_file(f, workers) if workers else _activate_file(f)
    if plan and plan.tight:
        ui.warn("It fits, but only just: close other programs on all these computers while you use it.")
    if not plan:
        print(f"  {f.name} doesn't fit this computer's memory comfortably; it may be slow or not start.")
    where = (f" across {len(plan.nodes)} computers" if plan and plan.is_cluster else
             " on this computer alone (it fits here, which is faster than splitting it)" if workers and plan else "")
    print(f"  {ui.c(ui.GREEN, '■')} Now using {ui.c(ui.BOLD, f.name)}{where}"
          + (f" · ~{plan.est_tps:.1f} tokens/s" if plan else ""))
    used = {n.endpoint for n in plan.nodes} if plan and workers else set()
    spare = [w.get("hostname") or w["endpoint"] for w in workers or [] if w["endpoint"] not in used] if used else []
    if plan and plan.fewer and workers:
        name = {w["endpoint"]: w.get("hostname") or w["endpoint"] for w in workers}
        more = [name.get(n.endpoint, n.endpoint) for n in plan.nodes[plan.fewer[0]:]]
        print(chat.dim(f"  {' and '.join(filter(None, [', '.join(more[:-1]), more[-1]]))} joined for a longer chat memory: "
                       f"{plan.ctx:,} tokens instead of {plan.fewer[1]:,}, at about the same speed."))
    if spare and plan.is_cluster:
        names = " and ".join(filter(None, [", ".join(spare[:-1]), spare[-1]]))
        print(chat.dim(f"  {names} {'stays' if len(spare) == 1 else 'stay'} free: the model has all it needs without {'it' if len(spare) == 1 else 'them'}, and each extra "
                       "computer adds a trip over the network for every word."))
    print(chat.dim("  Starting it (the first start can take a minute on old disks)..."))
    try:
        url = _start_active()
    except BaseException:                   # it can't start, or Ctrl+C: the model there was stays the one `tlav` opens
        old = (before["active"] or {}).get("path")
        if old and old != str(f.path) and os.path.exists(old):
            config.save_state(**before)
            print(f"\n  {Path(old).name} is your model again: type `tlav` to start it.")
        raise
    _open_where(url, _ask_where())


def _file_model(f):
    """(model, quant) for a downloaded file: Tlav's own record when it knows the model (real name, scores),
    else from the file's header. None when the file can't be read."""
    known = _catalog_model_for(f.path.name, f.size)
    if known:
        return known
    try:
        info = gguf.read(str(f.path))
    except (ValueError, OSError, EOFError, struct.error):
        return None
    model = info.to_model(f.path.stem)
    return model, catalog.quant_from_file(f.size, model.params_b)


def _plan_across(f, workers: List[dict]) -> Optional[planner.Plan]:
    """The fastest way to run this downloaded file on this PC and these helpers: this PC alone when it fits,
    else the fewest computers that hold it (the biggest helpers first). More computers than the model needs
    only add network hops: they don't make one model answer faster."""
    mq = _file_model(f)
    if not mq:
        return None
    hw = _local_hw()
    here = planner.Node(hw, benchmark.cached_or_run()["effective_gbps"])
    helpers = sorted(cluster.to_nodes(workers, refresh_latency=False), key=lambda n: -n.hw.ram_total_gb)
    best = None
    for n in range(len(helpers) + 1):
        plan = planner.evaluate_nodes(mq[0], mq[1], [here] + helpers[:n], kv=planner.DEFAULT_KV, on_disk=True)
        # one more computer: when it makes answers faster, or leaves room for a longer chat at about the same speed
        if plan and (best is None or plan.est_tps > best.est_tps * 1.05):
            best = plan
        elif plan and plan.ctx > best.ctx and plan.est_tps >= best.est_tps * 0.85:
            plan.fewer = best.fewer or (len(best.nodes), best.ctx)
            best = plan
    if not best and helpers:           # asked for by name: with nearly all the RAM of all of them, rather than not at all
        best = planner.evaluate_nodes(mq[0], mq[1], [here] + helpers, kv=planner.DEFAULT_KV, on_disk=True, tight=True)
        if best:
            best.tight = True
    return best


def _too_big_across(f, workers: List[dict]) -> str:
    """Why this model can't run on this PC and these helpers, in numbers, and what would help."""
    need = f.size / 1024 ** 3 + 0.4 * (len(workers) + 1)
    here = _local_hw()
    rows = [("this PC", here)] + [(w.get("hostname") or w["endpoint"], hardware.from_dict(w.get("hardware")) or hardware.simulated(8))
                                  for w in workers]
    each = ", ".join(f"{name} {planner.tight_ram_gb(hw):.0f}" for name, hw in rows)
    up = {w["endpoint"] for w in workers}
    off = [w.get("hostname") or w["endpoint"] for w in cluster.saved_workers() if w["endpoint"] not in up]
    return (f"{f.name} needs about {need:.0f} GB, and these computers can give it "
            f"{sum(planner.tight_ram_gb(hw) for _, hw in rows):.0f} GB ({each}). Nothing was changed.\n"
            + (f"Not answering: {', '.join(off)}. Start `tlav worker` there, then try again."
               if off else "Add another helper (`tlav worker` on it, then `tlav cluster`), or pick a smaller model."))


def _offer_helpers(f) -> Optional[List[dict]]:
    """`tlav use` without --cluster: the helper computers to run it with, when they help this model (it doesn't fit
    here, or is faster with them), they are on, and the person says yes. None: on this computer alone."""
    try:
        saved = cluster.saved_workers()
        plan = _plan_across(f, saved) if saved else None
        if not plan or not plan.is_cluster:
            return None                             # no helpers, or it runs best here
        if not sys.stdin.isatty():
            print(ui.c(ui.DIM, f"  With your helper computers too:  tlav use {f.path.stem} --cluster"))
            return None
        print(ui.c(ui.DIM, "  Looking for your helper computers..."))
        up = _awake_helpers()
        plan = _plan_across(f, up) if up else None
        if not plan or not plan.is_cluster:
            print("  Your helper computers don't answer, so it runs on this computer alone. To use them, start "
                  "`tlav worker` on each.")
            return None
        alone = _plan_across(f, [])
    except (OSError, ValueError, KeyError, TypeError):      # a damaged saved list never stops a switch
        return None
    n = len(plan.nodes) - 1
    print()
    k = _pick_one("Where should it run?", [
        (f"With {'a helper computer' if n == 1 else f'{n} helper computers'}", f"~{plan.est_tps:.1f} tokens/s", "recommended"),
        ("On this computer alone", f"~{alone.est_tps:.1f} tokens/s" if alone else "too big for its memory: very slow, or it won't start", "")])
    print()
    if k:
        _remember_across(f, False)
    return up if k == 0 else None


def _remember_across(f, yes: bool) -> None:
    """Which models were run with helpers: the chat's model menu, which can't ask, does the same again."""
    was = [p for p in config.load_state().get("across") or [] if p != str(f.path)]
    config.save_state(across=(was + [str(f.path)] if yes else was)[-20:])


def _usual_helpers(f) -> Optional[List[dict]]:
    """For the chat's model menu: the helpers this model was last run with, or needs to fit, when they are on."""
    try:
        saved = cluster.saved_workers()
        if not saved or not (str(f.path) in (config.load_state().get("across") or []) or not _plan_across(f, [])):
            return None
        plan = _plan_across(f, saved)
        return (_awake_helpers() or None) if plan and plan.is_cluster else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _activate_file(f, workers: Optional[List[dict]] = None):
    """Make this downloaded model the set-up one, with settings fitted to this computer (no printing,
    no starting: `tlav use` and the web chat's model menu both use it). Returns its plan, or None
    when it doesn't fit this computer's memory comfortably. workers: the helper computers it may use
    too (a cluster), when it doesn't fit, or runs faster, with them."""
    hw = _local_hw()
    node = planner.Node(hw, benchmark.cached_or_run()["effective_gbps"])
    plan = _plan_across(f, workers) if workers else None
    known = _catalog_model_for(f.path.name, f.size)   # one Tlav knows: its real name, scores and quality
    if known and not plan:
        plan = planner.evaluate_nodes(known[0], known[1], [node], kv=planner.DEFAULT_KV, on_disk=True)
    plan = plan or _plan_for_file(f.path, [node], planner.DEFAULT_KV)
    if plan:
        s = _with_tuned_threads(tuner.settings(plan, hw), f.path)
        p = plan.to_dict()
    else:
        s = {"threads": hw.physical_cores, "threads_batch": hw.logical_cores, "ctx": 2048, "batch": 256, "ubatch": 128,
             "mlock": False, "gpu_layers": 0, "kv": planner.DEFAULT_KV, "rpc": [], "tensor_split": []}
        p = {"model": f.path.stem, "quant": "", "memory_gb": round(f.size / 1024 ** 3, 2), "est_tps": 0}
    proj = next((e for e in f.extras if e.name.lower().startswith("mmproj")), None)
    if proj and not s.get("rpc"):
        s["mmproj"] = str(proj)                    # it keeps its picture part (not across a cluster: setup doesn't either)
    config.save_state(mode="chat", active={"path": str(f.path), "draft_path": None, "plan": p, "settings": s})
    if plan and plan.is_cluster:
        _remember_across(f, True)
    return plan


def _use_media_match(found, wanted: str) -> list:
    """Picture, video, voice and music models by name or id (case and -/_/space don't matter)."""
    norm = lambda t: t.lower().replace("_", "-").replace(" ", "-")
    exact = [m for m in found if norm(wanted) in (norm(m.name), norm(m.id))]
    return exact or [m for m in found if norm(wanted) in norm(m.name) or norm(wanted) in norm(m.id)]


def _use_media(m) -> None:
    """Open a downloaded picture/video/voice/music model, like `tlav make KIND` does with it."""
    config.save_state(studio={"id": m.id, "kind": m.kind}, mode="studio")
    _open_studio(m, config.default_port())


def cmd_use(args):
    """`tlav use`: switch to another downloaded model (chat, pictures, music...), or get a new one."""
    from . import remove, switcher
    files = _chat_models()
    workers = None
    if getattr(args, "cluster", False):
        workers = _awake_helpers()
        if not workers:
            sys.exit("No helper computer answers. Start `tlav worker` on each, then `tlav cluster` (or leave out --cluster).")
        if not args.name and not files:
            sys.exit("No chat model is downloaded yet: `tlav setup --cluster` picks one for these computers.")
    found = switcher.media_models()        # the picture, video, voice and music models whose files are all here
    active, _ = remove._active_paths()
    st = config.load_state()
    studio = media.by_id((st.get("studio") or {}).get("id") or "") if st.get("mode") == "studio" else None
    if args.name:
        if args.name.isdecimal() and len(files) < int(args.name) <= len(files) + len(found):
            return _use_media(found[int(args.name) - len(files) - 1])
        hit = remove.match(files, args.name)
        mhit = [] if hit else _use_media_match(found, args.name)
        if len(mhit) == 1:
            return _use_media(mhit[0])
        if len(hit) > 1 or len(mhit) > 1:
            names = [f.name for f in hit] or [m.name for m in mhit]
            sys.exit(f"'{args.name}' matches {len(names)} models ({', '.join(names)}). Use more of the name.")
        if not hit:
            sys.exit(f"No downloaded model matches '{args.name}'. `tlav use` lists them; `tlav models` shows every "
                     "model Tlav can get.")
        workers = workers or _offer_helpers(hit[0])
        return _use_file(hit[0], workers) if workers else _use_file(hit[0])
    ui.heading("Choose your model")
    if studio:
        print(f"  Right now `tlav` opens {studio.name} ({media.KINDS[studio.kind].label.lower()}). "
              "Pick a chat model to chat instead.")
        print()
    for i, f in enumerate(files, 1):
        now = ("  (last chat model)" if studio else "  (in use)") if str(f.path) == active else ""
        print(f"  {ui.c(ui.BOLD, str(i)):>4}  {f.name:<52} {remove.gb(f.size):>9}{ui.c(ui.ORANGE, now) if ui.ON else now}")
    for i, m in enumerate(found, len(files) + 1):
        now = "  (in use)" if studio and studio.id == m.id else ""
        what = f"{m.name} ({media.kind_of(m.kind).label.lower()})"
        print(f"  {ui.c(ui.BOLD, str(i)):>4}  {what:<52} {'':>9}{ui.c(ui.ORANGE, now) if ui.ON else now}")
    new = len(files) + len(found) + 1
    print(f"  {ui.c(ui.BOLD, str(new)):>4}  Get a new model (Tlav picks the best ones for this computer)")
    print()
    if not sys.stdin.isatty():
        print("  Switch with  tlav use NAME  (or its number), or get a new one with  tlav setup")
        return
    now = next((i for i, m in enumerate(found, len(files) + 1) if studio and studio.id == m.id), None)
    k = _ask_number(new, now or (new if not files else next((i for i, f in enumerate(files, 1) if str(f.path) == active), 1)))
    if k == new:
        print()
        sub = build_parser().parse_args(["setup"] + (["--cluster"] if workers else []))
        return sub.func(sub)
    if k > len(files):
        return _use_media(found[k - len(files) - 1])
    workers = workers or _offer_helpers(files[k - 1])
    _use_file(files[k - 1], workers) if workers else _use_file(files[k - 1])


def cmd_list(args):
    from . import remove
    files = remove.model_files()
    if not files:
        print("No models downloaded yet.")
        return
    for f in files:
        tag = remove.role(f)
        mark = "*" if tag == "in use" else " "
        extra = "  + picture part" if any(e.name.lower().startswith("mmproj") for e in f.extras) else ""
        note = f"  ({tag})" if tag and tag != "in use" else ""
        print(f"{mark} {f.name:<60} {f.size / 1024 ** 3:6.2f} GB{extra}{note}")


def cmd_skills(args):
    """`tlav skills`: ways of working for the chat (/writing, /code...): list, look at, write, add, remove."""
    import textwrap
    from . import skills
    a, what = args.action, args.what or ""
    try:
        if a == "list":
            rows = skills.all_skills()
            if args.json:
                return print(json.dumps(rows, indent=2, ensure_ascii=False))
            for own, title in ((False, "Come with Tlav"), (True, "Yours")):
                group = [s for s in rows if s["own"] == own]
                if group:
                    print(f"  {ui.c(ui.BOLD, title)}")
                for s in group:
                    print("    " + ui.c(ui.ORANGE, "/" + s["name"]))
                    print(textwrap.fill(s["description"], max(30, ui.width() - 2), initial_indent="      ", subsequent_indent="      "))
            print(ui.c(ui.DIM, "\n  In a chat, type one with your question:  /writing make this friendlier: ...\n"
                               "  Write your own:  tlav skills new      Add one:  tlav skills add FILE-OR-LINK"))
            return
        if a in ("show", "remove") and not what:
            sys.exit(f"Which skill?  tlav skills {a} NAME   (`tlav skills` lists them)")
        if a == "show":
            s = skills.get(what)
            if not s:
                sys.exit(f"There's no skill called {what}. `tlav skills` lists them.")
            return print(f"/{s['name']}: {s['description']}\n\n{s['text']}")
        if a == "remove":
            s = skills.get(what)
            if s and not s["own"]:
                sys.exit(f"/{s['name']} comes with Tlav, so it can't be removed.")
            if not s:
                sys.exit(f"There's no skill of yours called {what}. `tlav skills` lists them.")
            if not args.yes and not ui.ask(f"Remove your skill /{s['name']}?", default="n"):
                return
            skills.remove(s["name"])
            return print(f"  Removed /{s['name']}.")
        if a == "add":
            from . import online
            if not what:
                sys.exit("Which one?  tlav skills add FILE-OR-LINK   (a SKILL.md, or a GitHub link to one)")
            if "://" in what and online.allowed() is False:
                sys.exit(online.OFF.replace("/read and /search", "it"))
            pick = args.pick or ""
            while True:
                try:
                    s = skills.fetch(what, pick)
                    break
                except skills.Several as e:
                    if pick or args.yes or not sys.stdin.isatty():
                        sys.exit(f"{e}\n  Say which one:  tlav skills add {what} --pick NAME" if not args.pick else f"There's no {args.pick} in there. {e}")
                    for i, n in enumerate(e.names, 1):
                        print(f"  {i:>3}  {n}")
                    pick = e.names[_ask_number(len(e.names), 1) - 1]
            print(f"  From {s['source']}\n  {s['description']}\n")
            print("\n".join("  | " + ln for ln in s["text"].split("\n")))
            print("\n  That's everything the model would get. Only add a skill whose text you're fine with.")
            if skills.needs_more(s["text"]):
                print("  It mentions programs of its own: Tlav uses only the text above and never runs anything.")
            name = _skill_name(args.name or s["name"], ask=not args.yes)
            if not args.yes and not ui.ask(f"Add it as /{name}?", ended="n"):
                return print("  Nothing was added.")
            skills.save(name, s["description"], s["text"])
            return print(f"  Added. In a chat:  /{name} your question")
        # new
        if not sys.stdin.isatty():
            sys.exit("Writing one asks you questions: run it in a terminal, or write a file and use  tlav skills add FILE")
        name = _skill_name(args.name or what or input("  Its name (one word, like recipes): "), ask=True)
        about = input("  What is it for, in a few words: ").strip()
        print("  How should the model work? Write it like you'd tell a person. A line with just  end  finishes it.")
        lines = []
        while True:
            ln = input("  | ")
            if ln.strip().lower() == "end":
                break
            lines.append(ln)
        skills.save(name, about, "\n".join(lines))
        print(f"  Saved. In a chat:  /{name} your question")
    except (EOFError, KeyboardInterrupt):
        print("\n  Nothing was saved.")
    except (skills.SkillError, online_error()) as e:
        sys.exit(str(e))


def online_error():
    from . import online
    return online.OnlineError


def _skill_name(name: str, ask: bool) -> str:
    """A free name for a new skill, asked again until it can be used."""
    from . import skills
    while True:
        try:
            return skills.check_name(name)
        except skills.SkillError as e:
            if not ask or not sys.stdin.isatty():
                sys.exit(f"{e}\n  Name it yourself:  --name NAME")
            print(f"  {e}")
            name = input("  Another name: ")


def cmd_web(args):
    """`tlav web`: going online for /read and /search (on or off, the better tools, your own search service)."""
    from . import online
    a, name = args.action, (args.name or "").lower()
    if a in ("on", "off"):
        online.allow(a == "on")
        if a == "on":
            getting = online.install_in_background()
            print("  /read and /search may go online now. Your chat and files are never sent."
                  + (f"\n  Getting better web tools in the background ({online.TOOLS_SIZE}); both work meanwhile." if getting else ""))
        else:
            print("  Tlav won't go online for /read and /search.")
        return
    try:
        if a == "install":
            if online.tools_ready():
                return print("  The better web tools are here already.")
            online.install_tools(lambda t: print("  " + t[0].upper() + t[1:] + "..."))
            return print("  Done: /read uses trafilatura and /search uses ddgs.")
    except online.OnlineError as e:
        sys.exit(str(e))
    if a == "remove":
        return print("  Removed the web tools. /read and /search work without them (tlav web install brings them back)."
                     if online.remove_tools() else "  The web tools weren't installed.")
    if a in ("key", "searxng"):
        s = online.settings()
        if a == "key" and name not in ("brave", "tavily"):
            sys.exit("Which service?  tlav web key brave   or   tlav web key tavily   (it asks for the key)")
        which = "searxng" if a == "searxng" else name
        if a == "key":
            import getpass
            value = getpass.getpass(f"  Your {online.ENGINES[name]} key (it isn't shown while you type; empty cancels): ") \
                if sys.stdin.isatty() else sys.stdin.readline()
            value = value.strip()
        else:
            value = (args.name or "").strip()
            if not re.match(r"^https?://[^\s/]+", value):
                sys.exit("Give your SearXNG server's address:  tlav web searxng http://192.168.1.10:8888")
        if not value:
            sys.exit("Nothing changed.")
        if re.search(r"\s", value):
            sys.exit("That has a space or line break in it: paste only the " + ("key." if a == "key" else "address."))
        s.update({which: value, "engine": which})
        online.save_settings(s)
        return print(f"  /search uses {online.ENGINES[which]} now. Back to DuckDuckGo:  tlav web duckduckgo")
    if a == "duckduckgo":
        online.save_settings({})
        return print("  /search uses DuckDuckGo now (any saved key was deleted).")
    st = online.status()
    if args.json:
        return print(json.dumps(st, indent=2))
    on = {True: "on", False: "off (tlav web on allows it)", None: "asks you the first time"}[st["allowed"]]
    print(f"  Going online: {on}. Only /read and /search do; your chat and files are never sent.")
    print(f"  Search:       {st['engine']}" + (" (Wikipedia when it doesn't answer)" if online.engine() == "duckduckgo" else ""))
    print("  Web tools:    " + ("trafilatura and ddgs" if st["tools"] else "being installed" if st["installing"] else
                                "Tlav's own, in plain Python" + (f" ({st['tools_why']})" if not st["tools_fit"] else
                                                                "; `tlav web install` gets better ones")))
    print()
    print(ui.c(ui.DIM, "  Your own search service:  tlav web key brave · tlav web key tavily · tlav web searxng ADDRESS"))


def cmd_verify(args):
    """Check each downloaded model again against the checksum it was checked against when it arrived."""
    from . import verify
    sys.exit(verify.main(as_json=args.json))


# ------------------------------------------------------------------ remove / uninstall

def _pick_models(files, words):
    from . import remove
    chosen = []
    for w in words:
        hit = remove.match(files, w)
        if not hit:
            sys.exit(f"No downloaded model matches '{w}'. Type `tlav remove` to see them.")
        if len(hit) > 1:
            sys.exit(f"'{w}' matches {len(hit)} models ({', '.join(f.name for f in hit)}). "
                     "Use more of the name, or its number from `tlav remove`.")
        chosen += [f for f in hit if f not in chosen]
    return chosen


def cmd_remove(args):
    """Delete downloaded models to free disk space. Tlav itself stays installed."""
    from . import remove
    files = remove.model_files()
    if not files:
        print("No models downloaded. Nothing to delete.")
        return
    if args.all:
        chosen = files
    elif args.names:
        chosen = _pick_models(files, args.names)
    else:
        ui.heading("Your downloaded models")
        remove.describe(files)
        print()
        if not sys.stdin.isatty():
            print("Delete one with `tlav remove NAME` (or its number), or all of them with `tlav remove --all`.")
            print("To remove Tlav itself:  tlav uninstall")
            return
        print(ui.c(ui.DIM, "  (To remove Tlav itself instead:  tlav uninstall)"))
        try:
            ans = input("  Which ones should go? Numbers or names, 'all', or Enter to keep everything: ").strip()
        except EOFError:
            ans = ""
        if not ans:
            print("  Nothing deleted.")
            return
        chosen = files if ans.lower() == "all" else _pick_models(files, ans.replace(",", " ").split())
    total = sum(f.size for f in chosen)
    active, _ = remove._active_paths()
    in_use = any(str(f.path) == active for f in chosen)
    names = ", ".join(f.name for f in chosen) if len(chosen) <= 3 else f"{len(chosen)} models"
    print(f"  This deletes {names} and frees {remove.gb(total)}.")
    if in_use:
        print("  It's the model you chat with now: Tlav stops it, and sets up a new one next time you type `tlav`.")
    if not args.yes and not sys.stdin.isatty():
        sys.exit("  Nothing deleted. To delete without being asked, add --yes.")
    if not args.yes and not ui.ask("Delete?", default="y"):
        print("  Nothing deleted.")
        return
    was_running = in_use and server.status().get("running")
    freed = remove.delete_models(chosen)
    print(f"  Deleted. Freed {remove.gb(freed)}." + (" The model was stopped first." if was_running else ""))
    if in_use:
        print("  Type `tlav` when you want a model again.")


def cmd_uninstall(args):
    """Remove Tlav from this computer: models, AI engine, chats, settings, services and the program."""
    from . import remove
    if not remove._ours():
        sys.exit(f"{remove._home()} isn't Tlav's folder (TLAV_HOME points there), so nothing was removed. Unset TLAV_HOME, "
                 "or point it to the folder Tlav uses, and run this again.")
    items = [i for i in remove.plan() if not (args.keep_models and i[0] == "Models")]
    total = sum(i[2] for i in items)
    ui.heading("Remove Tlav from this computer")
    for label, _, size in items:
        print(f"  {label:<44} {remove.gb(size):>9}")
    print("  Startup services, if you set any up")
    print(f"  {'Total':<44} {remove.gb(total):>9}")
    print("  Python stays installed." + (" Your models are kept." if args.keep_models else ""))
    print()
    if not args.yes:
        if not sys.stdin.isatty():
            sys.exit("To remove Tlav without being asked, run `tlav uninstall --yes`.")
        if not ui.ask("Remove all of this?", default="n"):
            print("  Nothing removed.")
            return
    notes = remove.uninstall(keep_models=args.keep_models)
    print(f"  Tlav is removed. Freed {remove.gb(total)}.")
    for n in notes:
        print("  " + n)
    print("  Thanks for giving an old computer a new mind.")


# ------------------------------------------------------------------ parser

def _number(low: float, high: float, kind=float, what: str = "number"):
    """An argparse type that refuses nonsense (negative RAM, zero cores...) with a plain message."""
    def parse(v: str):
        try:
            x = kind(v)
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{v}' isn't a {what}") from None
        if not (low <= x <= high):
            raise argparse.ArgumentTypeError(f"{v} is out of range ({low:g} to {high:g})")
        return x
    return parse


class _KvChosen(argparse.Action):
    """--kv given on the command line: Tlav keeps that format instead of choosing one itself."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.kv_chosen = True


def _port(v: str) -> int:
    try:
        p = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{v}' isn't a port number (1 to 65535)") from None
    if not 1 <= p <= 65535:
        raise argparse.ArgumentTypeError("a port is a number from 1 to 65535")
    return p


HELP_SECTIONS = [
    ("Chat", [
        ("tlav", "start your model and chat (terminal or browser, you choose)"),
        ("tlav chat", "chat in this terminal"),
        ("tlav stop", "stop the model and free its memory"),
        ("tlav web", "going online for /read and /search in the chat: on, off, your own search service"),
        ("tlav status", "is it running, and how much memory it uses"),
        ("tlav port [NUMBER]", "the port the chat page uses: show it, or set your own"),
    ]),
    ("Make things (in your browser)", [
        ("tlav make pictures", "pictures from a description, or change your own"),
        ("tlav make video", "short video clips from a description"),
        ("tlav make voice", "read text aloud and save it"),
        ("tlav make listen", "write down what is said in a recording"),
        ("tlav make music", "songs from a style and lyrics"),
    ]),
    ("Models", [
        ("tlav use", "switch to another downloaded model, or get a new one"),
        ("tlav list", "the models on this computer"),
        ("tlav verify", "check your models are still exactly what Hugging Face published"),
        ("tlav models", "every model Tlav can get"),
        ("tlav setup --model ID", "get a specific one (ids from tlav models)"),
        ("tlav search NAME", "find any model on Hugging Face; get it with tlav setup --hf REPO"),
        ("tlav recommend", "the best models for this computer, and why"),
        ("tlav setup", "pick, download and set up the best model again"),
        ("tlav remove", "delete models you no longer need (lists them, you pick)"),
        ("tlav remove --all", "delete every model, keep Tlav"),
    ]),
    ("Updates", [
        ("tlav update", "update now (Tlav also updates itself when you open it)"),
        ("tlav whats-new", "what the recent updates added"),
    ]),
    ("Remove Tlav from this computer", [
        ("tlav uninstall", "remove Tlav, its models, chats and settings (asks first)"),
        ("tlav uninstall --keep-models", "remove Tlav but keep the downloaded models"),
    ]),
    ("Use several computers", [
        ("tlav worker", "on each helper computer: share it"),
        ("tlav cluster", "on the main computer: find the helpers and use them"),
    ]),
    ("Something wrong?", [
        ("tlav doctor", "what Tlav sees on this computer"),
        ("tlav --version", "which version you have"),
    ]),
]


def print_help() -> None:
    """The plain-language overview `tlav help` and `tlav --help` show."""
    w = max(len(c) for _, rows in HELP_SECTIONS for c, _ in rows) + 3
    print()
    print(f"  {ui.c(ui.BOLD, 'Tlav')} {__version__} · Old PCs. New minds.")
    for title, rows in HELP_SECTIONS:
        print()
        print("  " + ui.c(ui.ORANGE, "■") + " " + ui.c(ui.BOLD, title) if ui.ON else f"  {title}")
        for cmd, what in rows:
            print(f"    {cmd:<{w}}" + (ui.c(ui.DIM, what) if ui.ON else what))
    print()
    print("  " + (ui.c(ui.DIM, "Inside the chat, type /help for chat commands. Every command also has its own help,")
                  if ui.ON else "Inside the chat, type /help for chat commands. Every command also has its own help,"))
    print("  " + (ui.c(ui.DIM, "e.g.  tlav remove --help.   More: https://www.tlav.online") if ui.ON
                  else "e.g.  tlav remove --help.   More: https://www.tlav.online"))
    print()


def cmd_help(args):
    print_help()


class _Parser(argparse.ArgumentParser):
    """Friendly top level: `tlav --help` shows the plain overview; a mistyped command gets a suggestion."""

    def print_help(self, file=None):
        if self.prog == "tlav":
            print_help()
        else:
            super().print_help(file)

    def error(self, message):
        import difflib
        m = re.search(r"invalid choice: '([^']+)'", message)
        if self.prog == "tlav" and m:
            names = [c for _, rows in HELP_SECTIONS for c, _ in rows]
            words = sorted({n.split()[1] for n in names if len(n.split()) > 1 and not n.split()[1].startswith("-")}
                           | {"help", "open", "run", "models", "search", "bench", "compress", "service",
                              "delete", "erase", "uninstal", "deinstall", "unistall"})
            near = difflib.get_close_matches(m.group(1).lower(), words, n=1, cutoff=0.6)
            if near and near[0] in ("delete", "erase", "remove", "uninstal", "deinstall", "unistall"):
                hint = "To delete models:  tlav remove   To remove Tlav itself:  tlav uninstall   "
            else:
                hint = f"Did you mean  tlav {near[0]} ?  " if near else ""
            self.exit(2, f"tlav: there's no command '{m.group(1)}'. {hint}Type  tlav help  to see them all.\n")
        super().error(message)


def cmd_port(args):
    """Show the chat page's port, or set the one Tlav uses from now on."""
    st = config.load_state()
    url = st.get("server_url") or ""
    running = url if url and server.healthy(url) else None
    if args.number is None:
        print(f"  Tlav uses port {config.default_port()}" + (f" (running now at {running})" if running else "") + ".")
        print(ui.c(ui.DIM, "  Set your own: tlav port NUMBER   (for example tlav port 28765)"))
        return
    config.save_state(port=args.number)
    print(f"  Tlav will use port {args.number} from now on.")
    if running and not running.endswith(f":{args.number}"):
        print(ui.c(ui.DIM, f"  It's running at {running} now: type tlav stop, then tlav, to move it."))
    if args.number != 8080 and urlsplit_port(st.get("server_url")) == 8080:
        print(ui.c(ui.DIM, "  Your saved web chats belong to the old address; they're still there if you go back to it."))


def urlsplit_port(url) -> Optional[int]:
    from urllib.parse import urlsplit
    try:
        return urlsplit(url or "").port
    except ValueError:
        return None


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="tlav", description="Turn old PCs and laptops into local AI workstations.")
    p.add_argument("--version", action="version", version=f"tlav {__version__}")
    sub = p.add_subparsers(dest="cmd", parser_class=argparse.ArgumentParser)
    s = sub.add_parser("help", help="how to do everything: chat, models, updates, uninstall")
    s.set_defaults(func=cmd_help)

    def plan_opts(s, simulate=False):
        s.add_argument("--for", dest="purpose", type=_purpose_word, choices=list(planner.PURPOSES) + list(media.KINDS),
                       help="what the AI is for: everyday, fast, thinking, code, math, health, or pictures, video, voice, "
                            "listen, music (setup asks when not given)")
        s.add_argument("--task", choices=["chat", "code"], default="chat")
        s.add_argument("--min-tps", type=_number(0, 1000), default=None,
                       help="slowest acceptable tokens/second (default: depends on --for, usually 2.5)")
        s.add_argument("--aggressive", action="store_true", help="allow Q3_K_M compression to fit bigger models")
        s.add_argument("--max-quality", action="store_true",
                       help="only near-lossless compression (Q6_K/Q8_0, <0.5%% measured change)")
        s.add_argument("--kv", choices=["q8_0", "f16"], default=planner.DEFAULT_KV, action=_KvChosen,
                       help="context cache precision (q8_0 halves its memory; f16 reads prompts faster on a "
                            "processor, and Tlav uses it when there's room)")
        s.add_argument("--cluster", action="store_true", help="also use saved `tlav worker` computers")
        s.add_argument("--no-draft", action="store_true", help="disable speculative decoding")
        if not simulate:
            gp = s.add_mutually_exclusive_group()
            gp.add_argument("--use-gpu", action="store_true", help="use the graphics card without asking")
            gp.add_argument("--no-gpu", action="store_true", help="don't use the graphics card")
        if simulate:
            g = s.add_argument_group("simulate machines (repeat --ram for a cluster: --ram 16 --ram 16)")
            g.add_argument("--ram", type=_number(0.25, 4096, what="number of GB"), action="append", help="RAM in GB")
            g.add_argument("--cores", type=_number(1, 1024, int, "whole number"), default=4)
            g.add_argument("--simd", default="avx2", choices=["baseline", "avx", "avx2", "avx512f", "neon"])
            g.add_argument("--gpu", default="none", choices=["none", "vulkan", "cuda", "metal"])
            g.add_argument("--vram", type=_number(0, 1024, what="number of GB"), default=0.0)
            g.add_argument("--bandwidth", type=_number(0.1, 10000), help="usable GB/s (default 16, dual-channel DDR3)")

    def run_opts(s):
        s.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to use it from other devices on your network "
                       "(they need the link with its key, which Tlav prints)")
        s.add_argument("--remote", action="store_true",
                       help="use the chat from anywhere: your phone or laptop over your private network (Tailscale)")
        s.add_argument("--port", type=_port, default=config.default_port(), help="the port for the chat page (remembered; see tlav port)")
        s.add_argument("--no-browser", action="store_true")
        s.add_argument("--detach", action="store_true", help="run in the background")
        s.add_argument("--low-ram", action="store_true", help="smaller buffers, never lock memory")

    s = sub.add_parser("doctor", help="detect hardware and show what Tlav sees")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("bench", help="benchmark memory bandwidth (and real tokens/s with --real)")
    s.add_argument("--real", action="store_true", help="run llama-bench on a model and calibrate estimates")
    s.add_argument("--model", help="GGUF file for --real")
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("models", help="show the model catalog and compression levels")
    s.add_argument("--update", action="store_true", help="download the latest catalog")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("recommend", help="rank models for this machine, a cluster, or a simulated setup")
    plan_opts(s, simulate=True)
    s.add_argument("--top", type=_number(1, 500, int, "whole number"), default=5)
    s.add_argument("--json", action="store_true")
    s.add_argument("--offline", action="store_true", help="don't check real file sizes on Hugging Face")
    s.set_defaults(func=cmd_recommend)

    s = sub.add_parser("search", help="find GGUF models on Hugging Face that fit this machine")
    s.add_argument("query")
    plan_opts(s, simulate=True)
    s.add_argument("--top", type=_number(1, 500, int, "whole number"), default=10)
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("install-runtime", help="install llama.cpp tuned for this CPU")
    s.add_argument("--source", action="store_true", help="always build from source")
    s.add_argument("--prebuilt", action="store_true", help="only use prebuilt binaries")
    s.add_argument("--if-changed", action="store_true", help=argparse.SUPPRESS)
    s.set_defaults(func=cmd_install_runtime)

    s = sub.add_parser("web-helper", help=argparse.SUPPRESS)       # the web chat's model menu (switcher.py)
    s.add_argument("--port", type=_number(1, 65535, int, "port"), default=8970)
    s.add_argument("--host", default="127.0.0.1")
    s.set_defaults(func=lambda a: __import__("tlav.switcher").switcher.serve(a.port, a.host))

    s = sub.add_parser("update", aliases=["updates", "upgrade"], help="get the newest Tlav (it also tells you when one is out)")
    s.add_argument("-y", "--yes", action="store_true", help="don't ask before updating")
    s.set_defaults(func=cmd_update)

    s = sub.add_parser("setup", help="do everything: detect, benchmark, pick, compress, run")
    plan_opts(s)
    run_opts(s)
    src = s.add_mutually_exclusive_group()
    src.add_argument("--model", help="catalog id to force (see `tlav models`)")
    src.add_argument("--hf", help="any Hugging Face GGUF repo, e.g. bartowski/Qwen_Qwen3-8B-GGUF")
    s.add_argument("--quant", help="force a compression level, e.g. Q5_K_M")
    s.add_argument("--local-compress", action="store_true",
                   help="compress on this machine instead of downloading a pre-compressed file")
    s.add_argument("--kv-check", action="store_true", help="measure the context-cache quality impact first")
    s.add_argument("--no-pictures", dest="no_vision", action="store_true",
                   help="don't add the part that lets the chat model look at pictures")
    s.add_argument("--custom", action="store_true",
                   help="build a file sized exactly for this PC from the original weights (best quality, big download)")
    s.add_argument("--skip-bench", action="store_true")
    s.add_argument("--yes", "-y", action="store_true")
    s.add_argument("--no-run", action="store_true")
    s.add_argument("--web", action="store_true", help="open the browser chat without asking")
    s.add_argument("--details", action="store_true", help="show the full ranking table and every step's output")
    s.add_argument("--offline", action="store_true", help="pick from specs only, without checking file sizes online")
    s.set_defaults(func=cmd_setup)

    s = sub.add_parser("compress", help="compress (quantize) a model and verify its quality")
    srcg = s.add_mutually_exclusive_group(required=True)
    srcg.add_argument("--model", help="catalog id")
    srcg.add_argument("--file", help="your own .gguf file (F16/BF16/Q8_0)")
    s.add_argument("--to", choices=[q.name for q in catalog.QUANTS[1:]])
    s.add_argument("--fit", action="store_true", help="pick the least compression that fits this machine")
    s.add_argument("--exact", action="store_true",
                   help="build a file sized exactly for this PC's RAM (precision chosen per tensor)")
    s.add_argument("--size", type=_number(0.05, 4096, what="number of GB"), help="build a file of exactly this many GB")
    s.add_argument("--no-verify", action="store_true")
    s.add_argument("--no-imatrix", action="store_true", help="skip importance-matrix compression")
    s.add_argument("--kv-check", action="store_true", help="also test a compressed context cache")
    s.add_argument("--tolerance", type=_number(0, 100), default=3.0, help="max %% perplexity increase allowed")
    s.set_defaults(func=cmd_compress)

    s = sub.add_parser("run", help="start the local AI server + web chat")
    s.add_argument("--model", help="run a specific .gguf instead of the set-up one")
    s.add_argument("--cluster", action="store_true", help="use saved workers (with --model)")
    s.add_argument("--force-split", action="store_true",
                   help="with --cluster: split across machines even if the model fits here")
    s.add_argument("--kv", choices=["q8_0", "f16"], default=planner.DEFAULT_KV, action=_KvChosen)
    s.add_argument("--no-draft", action="store_true")
    s.add_argument("--foreground", action="store_true", help=argparse.SUPPRESS)  # default; used by services
    run_opts(s)
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("port", help="the port for the chat page: show it, or set your own (tlav port 28765)")
    s.add_argument("number", nargs="?", type=_port, help="the port to use from the next start")
    s.set_defaults(func=cmd_port)

    s = sub.add_parser("status", help="is Tlav running, with what, using how much memory")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("stop", help="stop a background server")
    s.set_defaults(func=cmd_stop)

    s = sub.add_parser("api", help="run models for your own apps, apart from your chat (JSON with --json)",
                       description="Models for your own apps: each runs on a port of its own (OpenAI-compatible API) "
                                   "under a name you choose, and leaves your chat model and its settings as they are. "
                                   "For programs: docs/API.md (states, JSON fields, error codes and exit codes).")
    s.add_argument("action", choices=["models", "preflight", "start", "status", "stop", "ask", "version", "resources",
                                      "refs", "advise"],
                   help="models (what can run), preflight MODEL (will it fit the free memory?), start MODEL, "
                        "status, stop, ask QUESTION, version (of this interface), resources (this computer, now), "
                        "refs FILE (check a references file), advise (model size and backend for this computer)")
    s.add_argument("target", nargs="?", help="start/preflight: a model (name from `tlav api models`, or a .gguf path); "
                                             "ask: the question; refs: the references file")
    s.add_argument("--name", help="the app's name for its model (default: app; status: every app when left out)")
    s.add_argument("--port", type=_port, help="start: the port (default: the first free one from 28800)")
    s.add_argument("--ctx", type=int, default=4096, help="start/preflight: context length in tokens (default 4096)")
    s.add_argument("--threads", type=int, help="start: processor threads (default: this computer's cores)")
    s.add_argument("--gpu-layers", type=int, help="start/preflight: layers on the graphics card (default: the engine decides)")
    s.add_argument("--host", default="127.0.0.1", help="start: the address to listen on (default: this computer only)")
    s.add_argument("--api-key", help="start: a key apps must send (Authorization: Bearer KEY); ask: the key to send")
    s.add_argument("--force", action="store_true", help="start: even when preflight says it won't fit")
    s.add_argument("--references", metavar="FILE", help="ask: reference records (JSON) to answer from, with source and date")
    s.add_argument("--system", help="ask: a system prompt")
    s.add_argument("--max-tokens", type=int, default=512, help="ask: longest answer (default 512)")
    s.add_argument("--wait", type=int, default=900, metavar="SECONDS",
                   help="start: how long to wait for the model to answer (default 900)")
    s.add_argument("--pin", metavar="FINGERPRINT", help="start: refuse unless the model file is this version "
                                                        "(fingerprints: tlav api models --details)")
    s.add_argument("--details", action="store_true", help="models: each one's compression, fingerprint and header facts")
    g = s.add_argument_group("advise: another computer instead of this one")
    g.add_argument("--ram", type=_number(0.25, 4096, what="number of GB"), help="its RAM in GB")
    g.add_argument("--cores", type=_number(1, 1024, int, "whole number"), help="its processor cores")
    g.add_argument("--graphics", choices=["none", "integrated", "discrete", "apple"],
                   help="its graphics: none, integrated (built into the processor), discrete (a card), apple")
    g.add_argument("--vram", type=_number(0, 512, what="number of GB"), default=0.0, help="a discrete card's memory in GB")
    g.add_argument("--bandwidth", type=_number(1, 2000, what="GB/s"), help="its memory speed in GB/s, if measured")
    s.add_argument("--json", action="store_true", help="only JSON, for programs")
    s.set_defaults(func=cmd_api)

    s = sub.add_parser("welcome", help=argparse.SUPPRESS)
    s.set_defaults(func=cmd_welcome)

    s = sub.add_parser("llib", help="build your own model from the strengths of others (Tlav LLIB)")
    s.add_argument("action", nargs="?", choices=["app", "build", "train", "check", "list", "hide", "show", "remove"],
                   help="app (the default: opens the LLIB app in your browser), build (merge models, in the terminal), "
                        "train (teach a model your examples), check (quiz models you have side by side), list, "
                        "hide or show LLIB in Tlav, or remove what LLIB installed")
    s.add_argument("--port", type=_port, help="app: the port for the LLIB app (default 8977)")
    s.add_argument("--models", action="store_true", help="remove: also delete the models LLIB built")
    s.add_argument("--skills", help="what it should be good at, e.g. medicine,maths (asked when left out)")
    s.add_argument("--family", help="the base model family, e.g. \"Qwen2.5 0.5B\" (LLIB suggests one when left out)")
    s.add_argument("--picks", help="build: the exact models, skill=owner/model pairs (with --family)")
    s.add_argument("--method", choices=["ties", "dare", "linear"], help="how to combine the models (default linear: averages what each model learned)")
    s.add_argument("--density", type=float, help="ties/dare: the share of each model's changes kept, 0.05-1 (default 0.5)")
    s.add_argument("--model", help="train: the model to teach (one LLIB built, a family name or a Hugging Face id)")
    s.add_argument("--data", help="train: what it learns from: a file or folder, chats, hf:owner/name or skill:medicine")
    s.add_argument("--examples", type=int, help="train: how many examples to read from a Hugging Face dataset (default 1000)")
    s.add_argument("--steps", type=int, help="train: training steps (default: two passes over the examples, 20-300, at most three passes for a small set)")
    s.add_argument("--lr", type=float, help="train: learning rate (default 0.0002)")
    s.add_argument("--fresh", action="store_true", help="train: start over instead of continuing a stopped run")
    s.add_argument("--cluster", action="store_true", help="train: use the computers running  tlav worker --train  too, if that's faster")
    s.add_argument("--helpers", help="train: helper addresses, e.g. 192.168.1.20,192.168.1.21 (else they're found on the network)")
    s.add_argument("--token", help="train: the shared word the helpers were started with")
    s.add_argument("--no-check", action="store_true", help="skip the before-and-after quiz")
    s.add_argument("--heldout", metavar="FILE",
                   help="build, train, check: your own prompts (JSON or JSON Lines, kept out of training), asked "
                        "before and after; answers side by side in a report, scored where a case has expect/avoid")
    s.add_argument("--score", metavar="REPORT",
                   help="check: score a held-out report's rubric checks by hand, one at a time (heldout-report.json)")
    s.add_argument("--gguf", action="append", metavar="MODEL",
                   help="check: a model to quiz (a .gguf file or a name from `tlav list`); give it twice to compare")
    s.add_argument("--keep", action="store_true", help="keep the merged folder and 16-bit file")
    s.add_argument("--clean", action="store_true", help="delete the downloaded original models")
    s.add_argument("--llama-source", metavar="PATH",
                   help="use a llama.cpp checkout you already have (the pinned version) instead of downloading it "
                        "(same as setting TLAV_LLAMA_SOURCE)")
    s.add_argument("-y", "--yes", action="store_true", help="don't ask, take the best options")
    s.set_defaults(func=cmd_llib)

    s = sub.add_parser("hands", help="let the AI do small jobs on this computer: tidy files, look things up on the web (Tlav Hands)")
    s.add_argument("action", nargs="?", choices=["open", "stop", "folders", "allow", "remove"],
                   help="open (the default: its page in your browser), stop (whatever it's doing, and close it), folders (where it may go), allow FOLDER (let it use one more), remove FOLDER (take that back)")
    s.add_argument("folder", nargs="?", help="for allow and remove: the folder")
    s.add_argument("--change", action="store_true", help="with allow: it may also change things there (without it: read only)")
    s.add_argument("--port", type=_port, help="the port for the Hands page (default 8979)")
    s.add_argument("--no-browser", action="store_true", help="don't open the page")
    s.add_argument("--quiet", action="store_true", help=argparse.SUPPRESS)        # started by the web chat's button
    s.set_defaults(func=cmd_hands)

    s = sub.add_parser("workflows", help="put steps together once, and this computer does them by itself (Tlav Workflows)")
    s.add_argument("action", nargs="?", choices=["open", "list", "run", "stop", "start-with-pc"],
                   help="open (the default: its page in your browser), list, run NAME, stop, or start-with-pc on/off")
    s.add_argument("name", nargs="?", help="which workflow (its name, or the beginning of it), or on/off")
    s.add_argument("--port", type=_port, help="the port for its page (default 8981)")
    s.add_argument("--no-browser", action="store_true", help="don't open the page")
    s.add_argument("--quiet", action="store_true", help=argparse.SUPPRESS)        # started by the web chat's button
    s.set_defaults(func=cmd_workflows)

    s = sub.add_parser("make", help="make pictures, videos, speech or music (opens in your browser)")
    s.add_argument("kind", choices=list(media.KINDS), help="pictures, video, voice, listen or music")
    s.add_argument("--again", action="store_true", help="pick and download a model again even if one is here")
    s.add_argument("--port", type=_port, default=config.default_port(), help="the port for the chat page (remembered; see tlav port)")
    s.add_argument("-y", "--yes", action="store_true", help="don't ask, install the best pick")
    s.set_defaults(func=cmd_make)

    s = sub.add_parser("open", help="start your model and choose terminal or web chat (what plain `tlav` does)")
    s.add_argument("--where", choices=["terminal", "web"], help="skip the question")
    s.add_argument("--port", type=_port, default=config.default_port(), help="the port for the chat page (remembered; see tlav port)")
    s.set_defaults(func=cmd_open)

    s = sub.add_parser("chat", help="the Tlav chat terminal (starts your model if needed)")
    s.add_argument("--url", help="chat with a model server somewhere else")
    s.add_argument("--model", help="chat with a specific .gguf file")
    s.add_argument("--system", help="system prompt")
    s.add_argument("--references", metavar="FILE",
                   help="reference records (JSON) from your own app, with source and date, for the model to answer from")
    s.add_argument("--think", choices=["on", "off"], help="model reasoning (default: on if this PC is fast)")
    s.add_argument("--port", type=_port, default=config.default_port(), help="the port for the chat page (remembered; see tlav port)")
    s.set_defaults(func=cmd_chat)

    s = sub.add_parser("worker", help="share this PC's RAM/CPU with a main Tlav computer (cluster)")
    s.add_argument("--host", help="interface to listen on (default: this PC's LAN address)")
    s.add_argument("--remote", action="store_true",
                   help="help a main computer that is far away, over your private network (Tailscale)")
    s.add_argument("--port", type=_port, default=cluster.RPC_PORT)
    s.add_argument("--discovery-port", type=_port, default=cluster.DISCOVERY_PORT)
    s.add_argument("--token", help="only answer scans that present this shared word")
    s.add_argument("--no-cache", action="store_true", help="don't keep received weights on disk")
    s.add_argument("--threads", type=_number(1, 1024, int, "whole number"))
    s.add_argument("--mem", type=_number(64, 4194304, int, "whole number"), help="limit shared memory, in MB")
    s.add_argument("--train", action="store_true", help="help another computer train a model (Tlav LLIB) instead")
    s.set_defaults(func=cmd_worker)

    s = sub.add_parser("pack", help="put Tlav, its AI engine and a model in one folder for a computer with no internet")
    s.add_argument("folder", help="where to put them (a USB stick, say)")
    s.add_argument("--model", help="which downloaded model (default: the one in use)")
    s.add_argument("--no-model", action="store_true", help="engine only, for a cluster helper")
    s.add_argument("--for", dest="target", choices=sorted(pack_targets()),
                   help="the engine for another kind of computer (default: one like this)")
    s.set_defaults(func=cmd_pack)

    s = sub.add_parser("unpack", help="set Tlav up from a pack folder, with no internet")
    s.add_argument("folder")
    s.set_defaults(func=cmd_unpack)

    s = sub.add_parser("cluster", help="manage the computers that work together")
    s.add_argument("action", choices=["connect", "scan", "add", "remove", "list", "clear"], nargs="?",
                   default="connect", help="connect (default): find helpers live and offer to use them")
    s.add_argument("address", nargs="?", help="IP[:PORT] for add/remove")
    s.add_argument("--token")
    s.add_argument("--timeout", type=_number(0.1, 600), default=2.0)
    s.add_argument("--wait", type=_number(0, 3600), default=90.0, help="connect: seconds to keep listening (Enter stops early)")
    s.add_argument("--discovery-port", type=_port, default=cluster.DISCOVERY_PORT)
    s.set_defaults(func=cmd_cluster)

    s = sub.add_parser("service", help="start Tlav automatically at login (always-on AI box)")
    s.add_argument("action", choices=["install", "uninstall"])
    s.add_argument("--worker", action="store_true", help="run as a cluster worker instead of the server")
    s.add_argument("--remote", action="store_true", help="reachable from far away over your private network (Tailscale)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=_port, help="the port for the chat page (remembered; see tlav port), or with --worker the helper's")
    s.set_defaults(func=cmd_service)

    s = sub.add_parser("whats-new", aliases=["news", "changes"], help="what the recent updates added")
    s.add_argument("--count", type=_number(1, 100, int, "whole number"), default=5, help="how many versions")
    s.add_argument("--since", help=argparse.SUPPRESS)       # used right after an update
    s.set_defaults(func=cmd_whats_new)

    s = sub.add_parser("remote-key", help="show the key that phones and other computers need for the web chat")
    s.add_argument("--new", action="store_true", help="make a new key: links shared before stop working")
    s.set_defaults(func=cmd_remote_key)

    s = sub.add_parser("use", aliases=["switch"], help="switch to another downloaded model (chat, pictures, music...), or get a new one")
    s.add_argument("name", nargs="?", help="part of the model's name, or its number from `tlav use`")
    s.add_argument("--cluster", action="store_true",
                   help="run it across your helper computers too (tlav worker), with no new download")
    s.set_defaults(func=cmd_use)

    s = sub.add_parser("list", help="list downloaded models")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("skills", aliases=["skill"], help="ways of working for the chat, like /writing: list, write, add from a link, remove")
    s.add_argument("action", nargs="?", default="list", choices=["list", "show", "new", "add", "remove"])
    s.add_argument("what", nargs="?", help="the skill's name; add: a file, a .zip or .skill package, or a link (GitHub too)")
    s.add_argument("--name", help="add, new: the name to use it by")
    s.add_argument("--pick", metavar="NAME", help="add: which one, when a link or package has several")
    s.add_argument("-y", "--yes", action="store_true", help="don't ask")
    s.add_argument("--json", action="store_true", help="the list as JSON")
    s.set_defaults(func=cmd_skills)

    s = sub.add_parser("web", help="going online for /read and /search in the chat: on or off, tools, search service",
                       description="Tlav's chat is offline. Only /read and /search go online, after you allow it once. "
                                   "status (the default), on, off, install or remove (better web tools in Tlav's own folder), "
                                   "key brave|tavily or searxng ADDRESS (your own search service), duckduckgo (back to the default).")
    s.add_argument("action", nargs="?", default="status",
                   choices=["status", "on", "off", "install", "remove", "key", "searxng", "duckduckgo"])
    s.add_argument("name", nargs="?", help="key: brave or tavily; searxng: your server's address")
    s.add_argument("--json", action="store_true", help="status as JSON")
    s.set_defaults(func=cmd_web)

    s = sub.add_parser("verify", help="check your downloaded models are still exactly the files Hugging Face published")
    s.add_argument("--json", action="store_true", help="the results as JSON")
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("remove", aliases=["delete", "rm"],
                       help="delete downloaded models to free disk space (Tlav stays installed)")
    s.add_argument("names", nargs="*", help="model file names, parts of them, or numbers from the list")
    s.add_argument("--all", action="store_true", help="delete every downloaded model")
    s.add_argument("-y", "--yes", action="store_true", help="don't ask before deleting")
    s.set_defaults(func=cmd_remove)

    s = sub.add_parser("uninstall", help="remove Tlav completely: models, AI engine, chats, settings and the program")
    s.add_argument("--keep-models", action="store_true", help="remove everything except the downloaded models")
    s.add_argument("-y", "--yes", action="store_true", help="don't ask first")
    s.set_defaults(func=cmd_uninstall)
    return p


def friendly_error(e: BaseException) -> str:
    """Plain words for the things that go wrong on real machines (no tracebacks)."""
    import errno
    import socket
    import urllib.error
    if runtime.blocked_by_windows(e):
        return runtime.blocked_message(e.filename if isinstance(e.filename, str) else None)
    if isinstance(e, urllib.error.HTTPError):
        mine = config.load_state().get("server_url") or "-"
        if e.code == 401 and str(e.filename or "").startswith(mine):     # (e.url breaks on Python 3.8 without a body)
            return "The AI engine asked for the chat's key and didn't accept Tlav's. Restart it: `tlav stop`, then `tlav`."
        at = re.match(r"https?://([^/:]+)", str(e.filename or ""))
        host = at.group(1) if at else ""
        if host and not re.search(r"(^|\.)(huggingface\.co|hf\.co)$", host) and "HF_ENDPOINT" not in os.environ:
            who = "GitHub" if "github" in host else host
            return (f"{who} is limiting how often this connection may ask. Wait a few minutes and run the same command again."
                    if e.code in (403, 429) else f"{who} doesn't have that file ({e.code}). Type `tlav update`, then try again."
                    if e.code == 404 else f"{who} answered with an error ({e.code}). Try again in a minute.")
        if e.code in (401, 403, 404):
            return ("Hugging Face doesn't have that (it may be misspelled, private, or need you to accept its "
                    "license on huggingface.co first).")
        if e.code == 429:
            return "Hugging Face is rate-limiting this connection. Wait a minute and run the same command again."
        return f"Hugging Face answered with an error ({e.code}). Try again in a minute."
    if isinstance(e, http.client.InvalidURL):
        return "That isn't a name Hugging Face can have (a space or an odd character in it). It looks like owner/model."
    if isinstance(e, (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionResetError, http.client.HTTPException)):
        return ("Can't reach the internet right now. Tlav only needs it to find and download models; "
                "everything else works offline. Check the connection and run the same command again: "
                "downloads continue where they stopped.")
    if isinstance(e, OSError) and e.errno == errno.ENOSPC:
        if e.strerror and e.strerror.startswith("Not enough disk space"):
            return e.strerror
        return "The disk is full. Free some space (or pick a smaller model) and run the same command again."
    if isinstance(e, OSError) and e.errno == errno.EFBIG:
        return ("This drive can't hold a file that big: USB sticks formatted as FAT32 stop at 4 GB a file. "
                "Format it as exFAT (that erases it), or pack a smaller model.")
    if isinstance(e, json.JSONDecodeError):
        return ("Got an answer Tlav couldn't read (often a Wi-Fi login page or a network filter in the way). "
                "Open any website to check you're online, then run the same command again.")
    if isinstance(e, KeyError):
        return str(e).strip("'\"")
    return str(e)


def _safe_console() -> None:
    """Never crash on a character the console can't show (e.g. '≥' on a Windows cp1252 pipe)."""
    for s in (sys.stdout, sys.stderr):
        enc = (getattr(s, "encoding", None) or "").lower().replace("-", "")
        if not enc or enc.startswith("utf") or not hasattr(s, "reconfigure"):
            continue
        try:
            # Piped or redirected output: write UTF-8, which other programs expect.
            # A real old console: keep its encoding and show '?' for what it can't draw.
            if s.isatty():
                s.reconfigure(errors="replace")
            else:
                s.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError, AttributeError):
            pass


# Commands that start Tlav for real: these check for a newer version first and update by themselves.
AUTO_UPDATE = {"open", "setup", "chat", "run", "worker", "cluster", "use", "switch"}


# ------------------------------------------------------------------ pictures, videos, speech, music

def _recommend_media(kind: str, hw, as_json: bool = False) -> None:
    if kind in media_find.PIPELINES:
        media_find.refresh_if_stale()
    budget = planner.system_ram_budget_gb(hw)
    options = media.ranked(kind, hw, budget)
    if as_json:
        print(json.dumps([{"id": m.id, "name": m.name, "download_gb": round(m.download_gb, 2), "ram_gb": m.ram_gb,
                           "seconds": round(media.first_seconds(m, hw))} for m in options], indent=2))
        return
    k = media.KINDS[kind]
    _say(f"For: {k.label.lower()} ({k.hint}). Memory for Tlav: {budget:.1f} GB.")
    print()
    if not options:
        print(f"No {k.label.lower()} model fits: the smallest needs {media.too_small(kind):.1f} GB of memory.")
        return
    for i, m in enumerate(options, 1):
        print(f"{i:<3}{m.name}")
        _say(f"   {m.download_gb:.1f} GB download · needs {m.ram_gb:.1f} GB · "
             f"{k.unit}: {media.say_time(media.first_seconds(m, hw))}", "   ")
        _say(f"   {m.about}", "   ")
    print()
    _say(f"Best pick: {options[0].name}  ->  `tlav make {kind}`")


_DECLINED = object()      # a "no" to the faster pick offered after the speed test


def _back_to_menu(args):
    """A "no" at the install question: back to "What would you like to do?" (when that was asked;
    with --model or --for the person chose already, so it just stops). After "pick again using the
    measured speed", a "no" keeps the model already here: starting setup again from there asked the
    same question forever (it can't ask anything else in that round)."""
    if getattr(args, "_rechecked", False):
        return _DECLINED
    if not getattr(args, "_asked", False):
        print(ui.c(ui.DIM, "  Nothing installed. Run `tlav` again any time."))
        return
    print(ui.c(ui.DIM, "  No problem. Choose again (Ctrl+C leaves; nothing was installed)."))
    print()
    first = getattr(args, "_first", {})
    args.purpose, args.media, args._again = None, None, True
    args.min_tps, args.task = first.get("min_tps"), first.get("task", "chat")
    return cmd_setup(args)


def _media_facts(m, kind, options, choices, secs, hw) -> None:
    """What is worth knowing about the picked model, before the download."""
    ui.detail(f"{m.name}: {m.about}")
    if not choices and len(options) > 1:
        ui.detail("also considered: " + ", ".join(f"{o.name} ({media.say_time(media.first_seconds(o, hw))})"
                                                  for o in options[1:3]))
    if secs > kind.patience:
        ui.detail(f"this computer is slow for this: it works, but {kind.unit} takes {media.say_time(secs)}")


def _setup_media(args, hw, show: bool) -> None:
    """Pick, download and start a model that makes pictures, videos, speech or music, then open its page."""
    kind = media.KINDS[args.media]
    budget = planner.system_ram_budget_gb(hw)
    page = screen.flow()
    keys = bool(page) and screen.has_keys() and not args.yes
    what = MENU[kind.key][0].lower()
    if page:
        page.stage("Model", f"Finding the best models for {what}", "The page to use them opens in your browser.")
    with ui.Step("Best model") as st:
        if kind.key in media_find.PIPELINES:      # what's on Hugging Face now (weekly; offline: the tested ones)
            media_find.refresh_if_stale(lambda text: st.status(text.strip()))
        st.status(f"choosing the best model to {kind.label.lower()} on this computer")
        options = media.ranked(kind.key, hw, budget)
        wanted = media.by_id(args.model) if getattr(args, "model", None) else None
        if wanted and wanted.kind == kind.key:
            options = [wanted] + [m for m in options if m is not wanted]
        choices = []
        if not options:
            st.fail(f"nothing fits: the smallest model to {kind.label.lower()} needs "
                    f"{media.too_small(kind.key, hw):.1f} GB of RAM, Tlav may use {budget:.1f} GB here"
                    + (" (beside what the graphics card holds)" if hw.uses_gpu else ""))
        else:
            m = options[0]
            secs = media.first_seconds(m, hw)
            choices = options[:3] if (sys.stdin.isatty() and not args.yes and not wanted and len(options) > 1) else []
            if choices:
                st.done(f"the {len(choices)} best for {MENU[kind.key][0].lower()} on this computer")
            else:
                st.done(f"{ui.c(ui.BOLD, m.name)} · {m.download_gb:.1f} GB · {kind.unit}: {media.say_time(secs)}")
    if not options:
        if getattr(args, "_asked", False):
            print()
            return _back_to_menu(args)
        print(ui.c(ui.DIM, "  Close other programs or add memory, then run `tlav` again."))
        return
    if choices:
        times = [media.first_seconds(o, hw) for o in choices]
        tags = _tags(times, False, "fastest")
        best = _tags([o.quality for o in choices], True, "best quality")
        tags = [t or b for t, b in zip(tags, best)]
        k = _pick_one("Which model?", [(o.name, f"{o.download_gb:>4.1f} GB · {kind.unit}: {media.say_time(t)}", tag)
                                       for o, t, tag in zip(choices, times, tags)])
        m, secs = choices[k], times[k]
        if page:
            page.stage("Model", m.name, "One moment: checking which of its files fit this computer.")
        else:
            print()
    with ui.Step("Best files") as st:
        st.status(f"reading {m.name}'s files on Hugging Face")
        best = media.resolve(m, hw, budget)
        if best is None:
            st.fail(f"{m.name} doesn't fit in the memory Tlav may use here ({budget:.1f} GB)")
            return _back_to_menu(args) if getattr(args, "_asked", False) else None
        newer = best.files[0].repo != m.files[0].repo
        parts = sorted({media.quant_of(f.path) for f in best.files if f.pattern} - {None}, key=media._rank)
        st.done((f"newer release found: {best.files[0].repo} · " if newer else "")
                + f"{best.download_gb:.1f} GB" + (f" · {', '.join(parts)}" if parts else ""))
        m = best
        secs = media.first_seconds(m, hw)
    with (ui.notes() if keys else contextlib.nullcontext()) as facts:
        _media_facts(m, kind, options, choices, secs, hw)
    print()
    if m.engine == "llama" and runtime.is_llamafile():
        # say it before a download that couldn't be used
        print(f"  This computer uses the universal AI engine (llamafile): it chats and reads pictures, but can't "
              f"{kind.label.lower()}.")
        return _back_to_menu(args) if getattr(args, "_asked", False) else None
    have = m.present()
    question = f"Install {m.name}?" + ("" if have else f" (about {m.download_gb:.1f} GB to download)")
    if keys and not args.yes:
        sure = screen.yes_no(f"Use {m.name}?" if have else f"Install {m.name}?", sub="It is already downloaded." if have else
                             f"About {m.download_gb:.1f} GB to download. It then works on this computer, without the internet.",
                             yes="Yes, use it" if have else "Yes, download it", no="No, go back", notes=facts)
    if not args.yes and not (sure if keys else ui.ask(question)):
        return _back_to_menu(args)
    if page:
        page.stage("Download", f"Setting up {m.name}", "This takes a few minutes, most of it the download. Ctrl+C stops it; "
                   "what is downloaded so far is kept.")
    else:
        print()
    with ui.Step("AI engine") as st:
        st.status("getting the engine for this model")
        runtime.STATUS = None if show else st.status
        try:
            with ui.quiet(show):
                if m.engine == "sd":
                    if not media.sd_ready(hw):
                        server.stop()       # building needs the memory the running model holds (and its file)
                    media.install_sd(hw)
                elif m.engine in engines.ENGINES:
                    engines.install(hw)
                elif not runtime.find("llama-server") or runtime.needs_gpu_engine(hw):
                    runtime.install(hw)     # (also when the card was turned on after a processor-only engine)
        finally:
            runtime.STATUS = None
        st.done("ready")
    with ui.Step("Model" if have else "Downloading") as st:
        progress = lambda d, total, spd: st.progress(d, total, spd)
        with ui.quiet(show):
            folder = media.download(m, progress)
        media.remember_choice(m)
        st.status("")
        size = sum(p.stat().st_size for p in folder.iterdir() if p.is_file()) / 1024 ** 3
        st.done(f"{len(m.files)} file{'s' if len(m.files) > 1 else ''} · {size:.2f} GB" + (" (already here)" if have else ""))
    config.save_state(studio={"id": m.id, "kind": kind.key}, mode="studio")
    if page:
        page.stage("Ready", f"{m.name} is set up")
        page.finished = True
        page.rows = [("Good for", MENU[kind.key][0]), ("Speed", f"{kind.unit}: {media.say_time(secs)}"),
                     ("Opens in", "your web browser")]
        page.draw()
        screen.end()
    if args.no_run:
        print()
        print("  " + ui.c(ui.GREEN, "■") + " Done. Type " + ui.c(ui.BOLD, "tlav") + " any time to open it in your browser.")
        return
    _open_studio(m, args.port, hw=hw)


def _start_studio(m, port: Optional[int] = None, host: str = "127.0.0.1", hw=None, say=None) -> str:
    port = port or config.default_port()
    """Start the model's engine with Tlav's page for it (stopping any other model first: one at a time
    keeps the memory free). Returns its address."""
    hw = hw or _local_hw()
    if m.engine == "llama" and runtime.is_llamafile():
        sys.exit("This computer uses the universal AI engine (llamafile), which chats and reads pictures but "
                 f"can't {media.KINDS[m.kind].label.lower()}. Chat works: type `tlav`.")
    if not m.present():
        sys.exit(f"{m.name}'s files are missing. Run `tlav make {m.kind}` to download them again.")
    server.stop()
    if m.engine == "sd" and not media.sd_ready(hw):
        # the graphics card was turned on after the engine was installed for the processor alone
        (say or print)("getting the picture engine that can use your graphics card")
        try:
            with ui.quiet():
                media.install_sd(hw)
        except (RuntimeError, ConnectionError, OSError) as e:
            if not media.find_sd():
                sys.exit(str(e))
            (say or print)("couldn't get it (" + str(e).splitlines()[0][:80] + "): using the processor")
    page = web.prepare_studio(dict(media.page_info(m, hw), switch=web.studio_switch()))
    exe = (media.find_sd() if m.engine == "sd" else engines.find(m.engine) if m.engine in engines.ENGINES
           else runtime.find("llama-server"))
    if not exe and m.engine in engines.ENGINES:
        try:
            engines.install(hw)            # after an update to Tlav: its newer build of the music engine
            exe = engines.find(m.engine)
        except (RuntimeError, ConnectionError, OSError) as e:
            sys.exit(str(e))
    if not exe:
        sys.exit("The engine for this model is missing. Run `tlav make " + m.kind + "` to install it again.")
    (m.folder() / "made").mkdir(exist_ok=True)
    if m.engine in engines.ENGINES:
        os.environ[engines.PAGE_ENV] = str(page)    # the music engines serve Tlav's page, not their own
        _after_music_crash(m, hw, say or print)
    args = media.engine_args(m, hw, page, host, port)
    try:
        server.start(args, detach=True, exe=exe, keep=m.engine == "sd")
    except server.EngineStopped as first:
        args = _studio_second_try(m, hw, page, host, port, exe, first, say)
    config.save_state(studio_running=m.id, studio_args=args)
    return config.load_state()["server_url"]


def _after_music_crash(m, hw, say) -> None:
    """A music engine can stop in the middle of a song (it holds the model on the graphics card and
    can't fall back to RAM). If it ran out of the card's memory last time, it runs on the processor
    from now on; and a card too small for the model is said plainly, with the quick alternative."""
    state = config.load_state()
    log = config.home() / "server.log"
    try:
        last = log.read_text(errors="ignore")[-20000:] if state.get("studio_running") == m.id else ""
    except OSError:
        last = ""
    keep = state.get("studio_processor") or []
    if media.on_card(m, hw) and m.id not in keep and server.ran_out_of_memory(last):
        config.save_state(studio_processor=keep + [m.id])
        say(f"  Last time the graphics card ran out of memory in the middle of a song, so {m.name} makes songs\n"
            "  on the processor from now on (slower). For quick songs on the card: `tlav make music --again`.")
    elif hw.uses_gpu and not media.on_card(m, hw):
        say(f"  {m.name} needs a graphics card with about {m.min_card_gb:.0f} GB; this one has {hw.gpu_vram_gb:.0f} GB, so it\n"
            "  makes songs on the processor (slow). For quick songs on this card: `tlav make music --again`\n"
            "  and pick ACE-Step 1.5 XL.")


def _studio_second_try(m, hw, page, host, port, exe, first, say) -> list:
    """The model stopped while starting. A file that arrived damaged is fetched again; a model the
    graphics card couldn't hold runs on the processor (kept for next time). Returns the args that worked."""
    say = say or (lambda text: None)
    say("checking the model files")
    bad = media.damaged(m)
    if bad:
        say("a model file was damaged: downloading it again")
        aside = [(m.local(f), m.local(f).with_name(m.local(f).name + ".damaged")) for f in bad]
        for f, old in aside:
            os.replace(f, old)                   # kept until the fresh one is here (no internet?)
        try:
            media.download(m, lambda d, total, spd: say(ui.bar_line("", d, total, spd).strip()))
        except BaseException:
            for f, old in aside:
                if not f.exists():
                    os.replace(old, f)
            raise
        for _, old in aside:
            old.unlink(missing_ok=True)
    elif m.engine in ("llama", "ace", "mm") and hw.uses_gpu and "--device" not in media.engine_args(m, hw, page, host, port):
        keep = config.load_state().get("studio_processor") or []
        config.save_state(studio_processor=keep + [m.id])
        say("the graphics card couldn't run it: starting it on the processor")
    elif m.engine == "sd" and hw.uses_gpu and "--offload-to-cpu" not in media.engine_args(m, hw, page, host, port):
        say("the graphics card is short of memory: keeping the model in RAM")
    else:
        raise first
    args = media.engine_args(m, hw, page, host, port)
    if m.engine == "sd" and hw.uses_gpu and "--offload-to-cpu" not in args and not bad:
        args.append("--offload-to-cpu")
    try:
        server.start(args, detach=True, exe=exe, keep=m.engine == "sd")
    except server.EngineStopped as second:
        if m.id in (config.load_state().get("studio_processor") or []) and not bad:
            config.save_state(studio_processor=[i for i in config.load_state()["studio_processor"] if i != m.id])
        raise server.EngineStopped(f"{second}\n  To use something else, type `tlav setup`.") from None
    return args


def _open_studio(m, port: Optional[int] = None, hw=None) -> None:
    port = port or config.default_port()
    if not m:
        sys.exit("That model isn't known to this version of Tlav. Run `tlav setup` to pick one.")
    hw = hw or _local_hw()
    st, state = server.status(), config.load_state()
    # reuse the running engine only when it runs this model with today's settings (after an update or
    # a change of graphics card it starts again)
    page = config.home() / "studio" / "index.html"

    def settled(args):          # the engine's settings, whatever free port it ended up on
        args = list(args or [])
        for opt in ("--port", "--listen-port"):
            if opt in args and args.index(opt) + 1 < len(args):
                args[args.index(opt) + 1] = "*"
        return args
    same = settled(state.get("studio_args")) == settled(media.engine_args(m, hw, page, "127.0.0.1", port))
    running = st["running"] and state.get("studio_running") == m.id and same
    note = None
    if not running:
        server.stop()                   # Tlav's own engines first (also ones it lost track of): then count
        note = _free_memory_note(m, hw)
    with ui.Step("Starting") as step:
        step.status("loading the model (the first time can take a minute)")
        if running:
            web.prepare_studio(dict(media.page_info(m, hw), switch=web.studio_switch()))   # the page may be newer
        url = st["url"] if running else _start_studio(m, port, hw=hw, say=step.status)
        step.done(f"{m.name} is running on this computer, offline")
    _tell_better_media(m, hw)
    if server.has_screen():
        server.open_browser(url)
        print(f"\n  Opened {url} in your browser ({media.KINDS[m.kind].label.lower()}).")
    else:
        print(f"\n  {m.name} is ready at {url} ({media.KINDS[m.kind].label.lower()}).")
        print("  " + server.no_screen_help(int(url.rsplit(":", 1)[1].split("/")[0]), chat=False))
    if config.load_state().get("active"):
        print("  To chat instead: `tlav chat` (then `tlav` opens the chat again).")
    if note:
        print(ui.c(ui.ORANGE, "  ! ") + note)
    print("  Tlav keeps running in the background: `tlav` brings you back, `tlav stop` frees its memory.")


def _free_memory_note(m, hw) -> Optional[str]:
    """With Tlav's own engines stopped, is enough memory free for this model? When other programs hold
    most of it, every picture fails whatever its size: say so at the start, in plain words."""
    try:
        total, free = hardware._ram()
    except Exception:  # noqa: BLE001 - only a hint
        return None
    need = media.ram_need(m, hw)          # the graphics card, when in use, holds part of it
    if free + 0.5 >= need:
        return None
    return (f"Only {free:.1f} GB of this computer's {total:.0f} GB of memory is free: other programs use the rest.\n"
            f"    {m.name} needs about {need:.1f} GB, so it may fail until some of them are closed "
            "(a browser with many tabs, games, other AI apps).")


def _tell_better_media(m, hw) -> None:
    """A better model of this kind suits this computer now (added by an update): say so, a few times."""
    try:
        best = media.better_than(m, hw, planner.system_ram_budget_gb(hw))
    except Exception:  # noqa: BLE001 - only a hint
        return
    if not best or not _hint_once(f"media:{best.id}"):
        return
    print(ui.c(ui.ORANGE, "  ✦ ") + f"A better model for this is available: {ui.c(ui.BOLD, best.name)} "
          f"({best.about}). Type `tlav make {m.kind} --again` to get it.")


def _hint_once(key: str, times: int = 3) -> bool:
    """Show a hint at most `times` times (then the person has seen it)."""
    seen = dict(config.load_state().get("hints_seen") or {})
    if seen.get(key, 0) >= times:
        return False
    seen[key] = seen.get(key, 0) + 1
    config.save_state(hints_seen=seen)
    return True


def _better_chat_model(wait: float = 0.0):
    """Once a week, look on Hugging Face for newly released models (in the background); when one is
    clearly better on this computer than the model in use, the next start says so. Never switches
    on its own. Returns the thread (tests wait for it)."""
    import threading
    st = config.load_state()
    active = st.get("active") or {}
    plan = active.get("plan") or {}
    if not plan.get("model") or (active.get("settings") or {}).get("rpc") \
            or time.time() - st.get("better_checked_at", 0) < discover.REFRESH_DAYS * 86400:
        return None

    def look():
        try:
            discover.refresh_if_stale(progress=lambda text: None)
            u = planner.use_purpose(st.get("purpose") or "everyday")
            plans = planner.candidates(_local_hw(), benchmark.cached_or_run()["effective_gbps"], task=u.task,
                                       min_tps=u.min_tps)
            best = plans[0] if plans else None
            offer = None
            seen = config.load_state().get("setup_best")
            if best and not seen:
                config.save_state(setup_best=best.model.id)   # set up by an older Tlav: today's best is the baseline
            elif best and best.model.id not in (plan["model"], seen) \
                    and best.quality >= float(plan.get("quality") or 0) + 3:
                offer = {"id": best.model.id, "name": best.model.name, "quality": round(best.quality),
                         "was": round(float(plan.get("quality") or 0)), "tps": round(best.est_tps, 1),
                         "for": plan["model"], "found": bool(best.model.estimated)}
            config.save_state(better_checked_at=time.time(), better_offer=offer)
        except Exception:  # noqa: BLE001 - offline or anything else: try again next time
            pass
    t = threading.Thread(target=look, daemon=True)
    t.start()
    if wait:
        t.join(wait)
    return t


def _tell_better_chat() -> None:
    st = config.load_state()
    offer = st.get("better_offer")
    plan = (st.get("active") or {}).get("plan") or {}
    if not offer or offer.get("for") != plan.get("model") or not _hint_once("chat:" + offer["id"]):
        return
    where = " (newly released on Hugging Face)" if offer.get("found") else ""
    say = ui.detail if ui.NOTES is not None else lambda t: print(ui.c(ui.ORANGE, "  ✦ ") + t)
    name = offer["name"] if ui.NOTES is not None else ui.c(ui.BOLD, offer["name"])
    say(f"A better model for this computer is out{where}: {name}, "
          f"quality {offer['quality']} vs {offer['was']}, about {offer['tps']:g} tokens/s here. "
          "Type `tlav setup` to switch; your chats are kept.")


def _tell_llib() -> None:
    """Tell people once that Tlav LLIB exists (not when they hid it, or already use it)."""
    st = config.load_state()
    if st.get("llib_hidden") or (config.home() / "llib").exists() or not _hint_once("llib", 1):
        return
    say = ui.detail if ui.NOTES is not None else lambda t: print(ui.c(ui.ORANGE, "  ✦ ") + t)
    name = "Tlav LLIB" if ui.NOTES is not None else ui.c(ui.BOLD, "Tlav LLIB")
    say(f"New: {name} builds your own model from others and teaches it "
          "your documents. Type `tlav llib` to start  (`tlav llib hide` keeps it out of sight).")


def cmd_llib(args):
    """`tlav llib`: build your own model from the strengths of others."""
    from .llib import flow
    if getattr(args, "llama_source", None):
        seed = Path(args.llama_source).expanduser()
        if not seed.is_dir():
            sys.exit(f"--llama-source: no folder at {seed}.")
        os.environ["TLAV_LLAMA_SOURCE"] = str(seed.resolve())   # the app and every step it starts see it too
    if args.action is None and args.clean:
        return flow.clean()
    if args.action is None:
        # options that say what to build: the terminal build, as before; otherwise the app
        args.action = "build" if (args.skills or args.picks or args.family or args.yes) else "app"
    if args.action == "app":
        from .llib import app
        try:
            return app.run(args.port or app.PORT)
        except RuntimeError as e:
            sys.exit(str(e))
    if args.action in ("hide", "show"):
        config.save_state(llib_hidden=args.action == "hide")
        return print("  LLIB is hidden: Tlav won't mention it anywhere. `tlav llib show` brings it back."
                     if args.action == "hide" else "  LLIB shows again (a line in the web chat's model menu).")
    if args.action == "remove":
        return flow.remove(models=args.models, ask=sys.stdin.isatty() and not args.yes)
    if args.clean:
        return flow.clean()
    if args.action == "list":
        return flow.list_made()
    if args.action == "check":
        try:
            return flow.compare(args)
        except RuntimeError as e:
            sys.exit(str(e))
    if args.action == "train":
        if args.steps is not None and not 1 <= args.steps <= 100000:
            sys.exit("--steps is the number of training steps: 1 or more.")
        try:
            return flow.train(args)
        except RuntimeError as e:
            sys.exit(str(e))
    if args.density is not None and not 0.05 <= args.density <= 1:
        sys.exit("--density is the share of each model's changes kept: between 0.05 and 1.")
    try:
        flow.run(args)
    except RuntimeError as e:
        sys.exit(str(e))


def cmd_hands(args):
    """`tlav hands`: the AI does small jobs on this computer, asking first."""
    from .hands import app
    if args.action == "stop":
        return print("  Hands stopped." if app.quit_running() else "  Hands wasn't running.")
    if args.action in ("folders", "allow", "remove"):
        from .hands import files, places
        how = lambda r: "read and change" if r["change"] else "read only"          # noqa: E731
        try:
            if args.action == "allow":
                r = places.add(args.folder or "", args.change)
                return print(f"  Hands may use {r['path']} now ({how(r)}). It calls it \"{r['name']}\".")
            if args.action == "remove":
                return print(f"  Hands may not use {places.remove(args.folder or '')['path']} any more.")
        except places.PlaceError as e:
            sys.exit(f"  {e}")
        for n, p in files.folders().items():
            print(f"  {n}: {p} (read and change)")
        for r in places.shown():
            print(f"  {r['name']}: {r['path']} ({how(r)}{'' if r['there'] else ', not connected now'})")
        return print("  Add one:  tlav hands allow FOLDER   (read only; with --change it may change things too)")
    if args.folder or args.change:
        sys.exit("  To let Hands use a folder:  tlav hands allow FOLDER")
    try:
        app.run(args.port or app.PORT, open_browser=not args.no_browser, quiet=args.quiet)
    except RuntimeError as e:
        sys.exit(str(e))


def cmd_workflows(args):
    """`tlav workflows`: steps put together once, done by this computer from then on."""
    from .flows import app, store
    if sys.stdout is None or sys.stderr is None:           # started with the computer, without a window
        sys.stdout = sys.stderr = open(config.home() / "service-flows.log", "w", encoding="utf-8", errors="replace", buffering=1)
    what = args.action or "open"
    if what == "stop":
        return print("  Workflows closed. What was running goes on next time." if app.quit_running() else "  Workflows wasn't running.")
    if what == "start-with-pc":
        want = (args.name or "").lower()
        if want not in ("on", "off"):
            print(f"  Workflows {'starts' if service.installed('flows') else 'does not start'} with this computer. Change it:  tlav workflows start-with-pc on  (or off)")
            return
        if want == "on":
            app.quit_running()                             # the one that starts with the computer takes over
        return print("  " + (service.install("flows") if want == "on" else service.uninstall("flows")))
    if what == "list":
        fs = store.flows()
        if not fs:
            return print("  No workflows yet. Make one with:  tlav workflows")
        for f in fs:
            print(f"  {'on ' if f['on'] else 'off'}  {f['name']}" + (f"   ({f['broken']})" if f.get("broken") else ""))
        if any(f["on"] for f in fs) and not app.running_at():
            print("\n  They only run while Workflows does. Start it with:  tlav workflows")
        return
    if what == "run":
        said = " ".join((args.name or "").split()).casefold()
        fs = [f for f in store.flows() if not f.get("broken")]
        hit = [f for f in fs if f["name"].casefold() == said] or [f for f in fs if said and f["name"].casefold().startswith(said)]
        if len(hit) != 1:
            sys.exit(("  Which one?  " if len(hit) > 1 else "  There's no workflow with that name.  ") + "tlav workflows run \"NAME\"" + "".join(f"\n    {f['name']}" for f in hit or fs))
        return _run_workflow(app, hit[0])
    try:
        sys.exit(app.run(args.port or app.PORT, open_browser=not args.no_browser, quiet=args.quiet))
    except RuntimeError as e:
        sys.exit(str(e))


def _run_workflow(app, flow: dict) -> None:
    """`tlav workflows run NAME`: do it now, and say how it went."""
    try:
        app.in_background()
        run = app.ask("start", {"id": flow["id"]})["run"]
        while True:
            r = app.ask(f"run?id={run}")
            if r["state"] not in ("queued", "running"):
                break
            time.sleep(.3)
    except RuntimeError as e:
        sys.exit(f"  {e}")
    says = {"right": "It worked, and it was checked.", "needs": f"It needs you: {r['words']}  Answer it on its page:  tlav workflows", "waiting": "It waits, and goes on by itself."}
    print("  " + (says.get(r["state"]) or r["words"]))
    if r["state"] in ("failed", "stopped"):
        sys.exit(1)


def cmd_make(args):
    """`tlav make pictures`: set up (or open) a model that makes things."""
    args.purpose = args.kind
    for k, v in (("yes", False), ("details", False), ("skip_bench", True), ("no_run", False), ("model", None),
                 ("hf", None), ("cluster", False), ("use_gpu", False), ("no_gpu", False)):
        if not hasattr(args, k):
            setattr(args, k, v)
    have = next((media.by_id(m.id) for m in media.all_models() if m.kind == args.kind and media.by_id(m.id).present()),
                None)
    if have and not args.again:
        config.save_state(studio={"id": have.id, "kind": have.kind}, mode="studio")
        return _open_studio(have, args.port)
    hw = _local_hw()
    if not screen.begin():
        ui.banner(f"Setting up a model to {media.KINDS[args.kind].label.lower()}.", animate=True)
    args.media = args.kind
    _setup_media(args, hw, False)


def _ssl_certificates() -> None:
    """Python from python.org on a Mac has no list of trusted certificates until its "Install
    Certificates" step runs, so every download failed ("can't reach the internet"). Use the list pip
    carries in that case."""
    import ssl
    if os.environ.get("SSL_CERT_FILE") or sys.platform != "darwin":
        return
    paths = ssl.get_default_verify_paths()
    if (paths.cafile and os.path.exists(paths.cafile)) or (paths.capath and os.path.isdir(paths.capath)
                                                            and os.listdir(paths.capath)):
        return
    try:
        from pip._vendor import certifi    # always there: Tlav's own environment has pip
        os.environ["SSL_CERT_FILE"] = certifi.where()
    except Exception:  # noqa: BLE001
        pass


def main(argv=None):
    _safe_console()
    _ssl_certificates()
    argv = sys.argv[1:] if argv is None else argv
    if not argv:  # just `tlav`: chat if a model is set up, otherwise set one up
        st = config.load_state()
        argv = ["open"] if (st.get("active") or st.get("studio")) else ["setup"]
    args = build_parser().parse_args(argv)
    if args.cmd in ("run", "open", "chat", "setup") and any(a == "--port" or a.startswith("--port=") for a in argv):
        config.save_state(port=args.port)      # a port you choose is remembered, like tlav port N
    try:
        planner.use_purpose(config.load_state().get("purpose"))    # the last "what is it for?" answer
    except Exception:  # noqa: BLE001 - an unreadable state file just means everyday chat
        pass
    if args.cmd not in ("worker", "service") and hasattr(args, "host") and hasattr(args, "remote"):
        try:
            args.host = chat_hosts(args.host, args.remote)
        except RuntimeError as e:
            sys.exit(friendly_error(e))
    if args.cmd in AUTO_UPDATE:
        from . import update
        update.auto_update(argv)       # newer version out? install it and restart with this same command
        update.announce()              # the first start of a new version shows what it changed
    try:
        args.func(args)
        sys.stdout.flush()           # what's still buffered goes now, where a closed pipe is caught below
    except KeyboardInterrupt:
        sys.exit(130)
    except OSError as e:
        if not _closed_pipe(e):
            _fail(e)
        # the output went to a program that stopped reading (`tlav models | head`): nothing to report,
        # and nothing left to write at exit (Python's last flush would fail and end with code 120)
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, sys.stdout.fileno())
        except (OSError, ValueError, AttributeError):
            try:
                sys.stdout = open(os.devnull, "w")
            except OSError:
                pass
        sys.exit(0)
    except (RuntimeError, ConnectionError, KeyError, ValueError, subprocess.SubprocessError, http.client.HTTPException) as e:
        _fail(e)


def _closed_pipe(e: OSError) -> bool:
    """Writing to a program that stopped reading: BrokenPipeError, or on Windows "Invalid argument"
    from stdout itself (checked by trying to write what's left)."""
    if isinstance(e, BrokenPipeError):
        return True
    if os.name != "nt" or e.errno != 22 or getattr(e, "filename", None):
        return False
    try:
        sys.stdout.flush()
    except OSError:
        return True
    return False


def _fail(e: BaseException) -> None:
    """An error a person can act on, in plain words (TLAV_DEBUG=1: the full traceback)."""
    if os.environ.get("TLAV_DEBUG"):
        raise e
    sys.exit(friendly_error(e))


if __name__ == "__main__":
    main()
