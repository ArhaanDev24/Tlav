"""`tlav llib`: the steps, asked one at a time (see __init__.py for what LLIB is)."""
import json
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

from .. import config, ui
from . import check, env, find
from . import QUANT, can_read, convert, fetch, get_access, load_token, made, merge, recipe_path, slug

SKILL_MENU = ["medicine", "maths", "code", "reasoning", "writing", "science", "law", "finance", "languages",
              "teaching", "chat", "tools"]


def ask_skills() -> List[str]:
    print("  What should your model be good at? Pick two or more (numbers or words, separated by commas):")
    for i, s in enumerate(SKILL_MENU, 1):
        print(f"  {ui.c(ui.BOLD, str(i)):>4}  {s}")
    print(ui.c(ui.DIM, "        or type any skill, e.g. \"chemistry, poetry\""))
    try:
        ans = input("  Skills: ").strip()
    except EOFError:
        ans = ""
    return parse_skills(ans)


def parse_skills(ans: str) -> List[str]:
    out = []
    for part in [p.strip() for p in ans.replace(";", ",").split(",") if p.strip()]:
        s = SKILL_MENU[int(part) - 1] if part.isdigit() and 1 <= int(part) <= len(SKILL_MENU) else part.lower()
        if s not in out:
            out.append(s)
    return out


def _free_gb(p: Path) -> float:
    return shutil.disk_usage(p).free / 1024 ** 3


def show_options(opts: list, skills: List[str], limit: int = 4) -> None:
    for i, o in enumerate(opts[:limit], 1):
        f = o["family"]
        lock = "  (needs a free Hugging Face account)" if f.gated else ""
        print(f"  {ui.c(ui.BOLD, str(i)):>4}  {f.name}{ui.c(ui.DIM, lock) if ui.ON else lock}")
        for s in skills:
            ps = o["picks"].get(s) or []
            what = f"{ps[0].id}" + (" (gated)" if ps[0].gated else "") if ps else "nothing found: train it in later"
            print(f"          {s:<10} {what}")


def choose(opts: list, skills: List[str], interactive: bool) -> Optional[dict]:
    if not opts:
        return None
    show_options(opts, skills)
    if not interactive:
        return opts[0]
    from ..cli import _ask_number
    k = _ask_number(min(4, len(opts)), 1)
    return opts[k - 1]


def compatible_picks(option: dict, skills: List[str], say=print) -> List[find.Pick]:
    """One pick per skill that really fits the family (checked from the configs), the next one if not."""
    fam = option["family"]
    base_cfg = find.config_of(fam.id)
    names = find.probe_names(base_cfg)
    chosen = []
    for s in skills:
        for p in (option["picks"].get(s) or [])[:6]:
            if can_read(p.id) is not None and not get_access(p.id):
                say(f"  Skipping {p.id}: no access.")
                continue
            why = find.why_not(base_cfg, find.config_of(p.id), p.id)
            if not why:
                try:
                    p.distance = find.distance(fam.id, p.id, names)
                    why = find.too_far_note(p.id, p.distance)
                except Exception as e:  # noqa: BLE001 - couldn't measure: it isn't risked
                    why = f"Couldn't measure {p.id} ({str(e)[:80]}); skipping it."
            if why:
                say("  " + why)
                continue
            if p.id not in [c.id for c in chosen]:
                chosen.append(p)
            break
    return chosen


def run(args) -> None:
    """The whole build: skills -> family -> downloads -> merge -> GGUF -> check -> use."""
    from .. import compress
    from ..cli import _local_hw, _use_file
    load_token()
    interactive = sys.stdin.isatty() and not getattr(args, "yes", False)
    ui.heading("Tlav LLIB: build your own model")
    print("  Combines models that are each good at one thing into one model that's good at all of them.")
    print(ui.c(ui.DIM, "  Only models built on the same base model can be combined; LLIB finds those for you."))
    print()
    skills = parse_skills(args.skills) if getattr(args, "skills", None) else (ask_skills() if interactive else [])
    if len(skills) < 1:
        sys.exit("Name at least one skill, e.g.  tlav llib --skills medicine,maths")
    hw = _local_hw()
    ram = hw.ram_total_gb
    fams = None
    if getattr(args, "family", None):
        want = args.family.lower().replace(" ", "").replace("-", "")
        fams = [f for f in find.FAMILIES if want in f.name.lower().replace(" ", "") or want in f.id.lower().replace("-", "")]
        if not fams:
            sys.exit(f"No family matches '{args.family}'. Families: " + ", ".join(f.name for f in find.FAMILIES))
    with ui.Step("Looking for models that can be combined") as st:  # (each pick is measured after)
        opts = find.options(skills, ram, families=fams)
        st.done(f"{len(opts)} famil{'y' if len(opts) == 1 else 'ies'}")
    if not opts:
        sys.exit("No models for these skills fit this computer. Try other words for the skills, or fewer of them.")
    print()
    opt = choose(opts, skills, interactive)
    fam = opt["family"]
    if fam.gated and not get_access(fam.id):
        sys.exit(f"{fam.name} needs access on Hugging Face. Run `tlav llib` again once you have it, or pick another family.")
    print("  Measuring how far each model moved from its base (a fine-tune moves a little; a model retrained")
    print("  from scratch can't be combined)...")
    picks = compatible_picks(opt, skills)
    if not picks:
        sys.exit("None of the models found for these skills can be combined with " + fam.name + ".")
    missing = [s for s in skills if s not in [p.skill for p in picks]]
    if missing:
        print(f"  No model for {', '.join(missing)} in {fam.name}; training on your own examples is coming to LLIB next.")
    need = find.disk_gb(fam.params_b, len(picks))
    free = _free_gb(env.folder())
    print()
    print(f"  Plan: {fam.name} + " + " + ".join(f"{p.id} ({p.skill}, {p.distance:.3f} apart)" if p.distance is not None
                                               else f"{p.id} ({p.skill})" for p in picks))
    print(f"  Needs about {need:.0f} GB of free disk while it works ({free:.0f} GB free); the finished model is "
          f"about {fam.params_b * 0.62:.1f} GB.")
    if free < need:
        sys.exit(f"Not enough free disk: about {need:.0f} GB needed, {free:.0f} GB free. Free some space, or pick a smaller family.")
    if interactive and not ui.ask("Build it?"):
        return
    from .. import runtime
    if not (runtime.find("llama-quantize") and runtime.find("llama-server")):
        with ui.Step("AI engine") as st:              # it compresses and checks the model LLIB makes
            st.status("getting the AI engine")
            with ui.quiet():
                runtime.install(hw)
            st.done("installed")
    py = env.ensure(say=lambda t: print("  " + t))
    base = fetch(fam.id, say=lambda t: print("  " + t))
    parts = [{"name": p.id, "path": str(fetch(p.id, say=lambda t: print("  " + t))), "weight": 1.0, "skill": p.skill}
             for p in picks]
    name = slug(f"{fam.name}-{'-'.join(p.skill for p in picks)}")
    work = env.folder() / "work" / name
    log = env.folder() / "build.log"
    log.write_text("")
    # linear (averaging what each model learned) is the default: measured on real fine-tunes, it kept
    # every skill, while TIES and DARE left one model's changes at full strength and broke the chat
    method = getattr(args, "method", None) or "linear"
    density = float(getattr(args, "density", None) or (1.0 if method == "linear" else 0.5))
    merge(py, base, parts, work, method, density, log)
    f16 = convert(py, work, work.parent / f"{name}-f16.gguf", log)
    out = config.models_dir() / f"{name}-tlav-llib-{QUANT}.gguf"
    threads = max(1, hw.physical_cores or 1)
    compress.quantize(f16, QUANT, threads, out=out)
    recipe = {"name": name, "family": fam.id, "parts": [{k: v for k, v in p.items() if k != "path"} for p in parts],
              "method": method, "density": density, "quant": QUANT, "made": time.strftime("%Y-%m-%d")}
    if not getattr(args, "no_check", False):
        quizzes = check.quiz_for(skills)
        base_gguf = work.parent / f"{slug(fam.name)}-base-f16.gguf"
        rows = []
        try:
            convert(py, base, base_gguf, log)
            base_q = compress.quantize(base_gguf, QUANT, threads, out=work.parent / f"{slug(fam.name)}-base-{QUANT}.gguf")
            for label, model in ((fam.name, base_q), ("your model", out)):
                with ui.Step(f"Checking {label}") as st:
                    res = check.score(model, quizzes, threads, on_question=lambda s, i, n: st.status(f"{s} {i}/{n}"))
                    st.done(", ".join(f"{k} {a}/{b}" for k, (a, b) in res.items()))
                rows.append((label, res))
            print()
            for ln in check.table(rows):
                print(ln)
            note = check.best_note(rows[0][1], rows[1][1])
            if note:
                print("  " + note)
            if broken(rows[0][1], rows[1][1]):
                print("  " + ui.c(ui.ORANGE, "It got much worse than the base model: these models don't combine well this way.") +
                      (" Try again with  --method linear  (the default), or pick other models." if method != "linear"
                       else " Try other models for these skills (tlav llib shows the next ones), or fewer skills at once."))
            recipe["check"] = {label: {k: list(v) for k, v in res.items()} for label, res in rows}
        except Exception as e:  # noqa: BLE001 - the model is made; only its check didn't run
            print(f"  The check didn't run ({str(e)[:160]}). The model is ready all the same.")
    recipe_path(out).write_text(json.dumps(recipe, indent=1))
    if not getattr(args, "keep", False):
        shutil.rmtree(work, ignore_errors=True)
        for g in work.parent.glob(f"{name}-f16.gguf"):
            g.unlink(missing_ok=True)
    print()
    print(f"  Your model is ready: {out.name}")
    print("  The downloaded originals stay in " + str(env.folder() / "models") + " for training; `tlav llib --clean` frees them.")
    from ..cli import _chat_models
    f = next((x for x in _chat_models() if x.path == out), None)
    if f and interactive and ui.ask("Chat with it now?"):
        _use_file(f)


def broken(before: dict, after: dict) -> bool:
    """The merged model lost most of what the base knew (general knowledge falls by half or more)."""
    b, a = before.get("general", (0, 0)), after.get("general", (0, 0))
    return bool(b[1]) and b[0] >= 2 and a[0] * 2 <= b[0]


def list_made() -> None:
    items = made()
    if not items:
        print("  LLIB hasn't built a model yet. Start with  tlav llib")
        return
    for d in items:
        parts = " + ".join(f"{p['name']} ({p.get('skill', '')})" for p in d.get("parts", []))
        print(f"  {d['file']}\n      {d.get('family', '')} + {parts}  ·  {d.get('method', '')}  ·  {d.get('made', '')}")


def clean() -> None:
    m = env.folder() / "models"
    if m.exists():
        gb = sum(f.stat().st_size for f in m.rglob("*") if f.is_file()) / 1024 ** 3
        shutil.rmtree(m, ignore_errors=True)
        print(f"  Freed {gb:.1f} GB of downloaded originals. Your built models stay.")
    else:
        print("  Nothing to free.")
