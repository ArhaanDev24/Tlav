"""`tlav llib`: the steps, asked one at a time (see __init__.py for what LLIB is)."""
import hashlib
import json
import math
import os
import re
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


def parse_picks(text: Optional[str]) -> List[tuple]:
    """--picks "maths=owner/model,code=owner/other" -> [(skill, repo)]."""
    out = []
    for part in [p.strip() for p in (text or "").split(",") if p.strip()]:
        skill, _, repo = part.partition("=")
        if not repo or "/" not in repo:
            sys.exit(f"--picks wants skill=owner/model pairs, e.g. maths=Edmon02/mathphd-plus-plus-0.5b (got '{part}').")
        out.append((skill.strip().lower(), repo.strip()))
    return out


def events_progress() -> None:
    """In the LLIB app, downloads report their progress as events too."""
    if not os.environ.get("TLAV_EVENTS"):
        return
    from .. import hub
    last = [0.0]

    def progress(done, total, speed):
        now = time.time()
        if now - last[0] > .5 or done >= total:
            last[0] = now
            ui.event("download", done=done, total=total, speed=speed)
    hub.PROGRESS = progress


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
        s = SKILL_MENU[int(part) - 1] if part.isdecimal() and 1 <= int(part) <= len(SKILL_MENU) else find.understand(part)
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
            what = (f"{ps[0].id}" + (" (gated)" if ps[0].gated else "")
                    + (f"  (no {s} model: the closest, made for {ps[0].via})" if ps[0].via else "")) if ps else \
                "nothing found: train it in later"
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
        unsure = ""
        for p in (option["picks"].get(s) or [])[:6]:
            if can_read(p.id) is not None and not get_access(p.id):
                say(f"  Skipping {p.id}: no access.")
                continue
            why = None
            try:
                why = find.why_not(base_cfg, find.config_of(p.id), p.id)
                if not why:
                    p.distance = find.distance(fam.id, p.id, names)
                    why = find.too_far_note(p.id, p.distance)
            except Exception as e:  # noqa: BLE001 - couldn't measure: it isn't risked
                why = f"Couldn't measure {p.id} ({str(e)[:80]}); skipping it."
                if isinstance(e, OSError) and getattr(e, "code", 0) not in (401, 403, 404):       # (asking again may work)
                    unsure = unsure or p.id
            if why:
                say("  " + why)
                continue
            if p.id not in [c.id for c in chosen]:
                chosen.append(p)
            break
        else:
            if unsure:            # not "no model for it": nobody asked for a model without this skill
                raise RuntimeError(f"Hugging Face didn't answer about {unsure}, the model for {s}. Nothing was built; run the "
                                   "same command again in a few minutes.")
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
    events_progress()
    heldout = load_heldout(args)            # read now: a mistake in the file shows before any download
    chosen = parse_picks(getattr(args, "picks", None))
    if chosen:
        skills = list(dict.fromkeys(s for s, _ in chosen))
    else:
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
    if chosen:                      # the models were picked already (the LLIB app): no search
        if not fams:
            sys.exit("With --picks, name the family too (--family).")
        opts = [{"family": fams[0], "covered": len(skills),
                 "picks": {s: [find.Pick(r, s) for sk, r in chosen if sk == s] for s in skills}}]
    else:
        with ui.Step("Looking for models that can be combined") as st:  # (each pick is measured after)
            opts, offline = find.search(skills, ram, families=fams)
            st.done(f"{len(opts)} famil{'y' if len(opts) == 1 else 'ies'}")
        if not opts and offline:
            sys.exit(find.OFFLINE)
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
        print(f"  No model for {', '.join(missing)} in {fam.name}: teach it afterwards with your own examples (tlav llib train).")
    need = find.disk_gb(fam.params_b, len(picks))
    free = _free_gb(env.folder())
    ui.event("plan", family=fam.name, family_id=fam.id, params_b=fam.params_b, need_gb=round(need, 1), free_gb=round(free, 1),
             picks=[{"id": p.id, "skill": p.skill, "distance": p.distance} for p in picks], missing=missing)
    print()
    print(f"  Plan: {fam.name} + " + " + ".join(f"{p.id} ({p.skill}, {p.distance:.3f} apart)" if p.distance is not None
                                               else f"{p.id} ({p.skill})" for p in picks))
    print(f"  Needs about {need:.0f} GB of free disk while it works ({free:.0f} GB free); the finished model is "
          f"about {fam.params_b * 0.62:.1f} GB.")
    if free < need:
        sys.exit(f"Not enough free disk: about {need:.0f} GB needed, {free:.0f} GB free. Free some space, or pick a smaller family.")
    first_time_note()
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
    # (method and density are read here already: a build with other models or another method keeps the earlier one)
    method = getattr(args, "method", None) or "linear"
    density = float(getattr(args, "density", None) or (1.0 if method == "linear" else 0.5))
    made_of = ([p.id for p in picks], method, density)
    name = own_name(slug(f"{fam.name}-{'-'.join(p.skill for p in picks)}"),
                    lambda r: ([p.get("name") for p in r.get("parts") or []], r.get("method"), r.get("density")) == made_of)
    work = env.folder() / "work" / name
    log = env.folder() / "build.log"
    log.write_text("")
    # linear (averaging what each model learned) is the default: measured on real fine-tunes, it kept
    # every skill, while TIES and DARE left one model's changes at full strength and broke the chat
    merge(py, base, parts, work, method, density, log)
    f16 = convert(py, work, work.parent / f"{name}-f16.gguf", log)
    threads = max(1, hw.physical_cores or 1)
    out = finished(f16, name, threads)
    recipe = {"name": name, "family": fam.id, "parts": [{k: v for k, v in p.items() if k != "path"} for p in parts],
              "method": method, "density": density, "quant": QUANT, "made": time.strftime("%Y-%m-%d")}
    if not getattr(args, "no_check", False):
        quizzes = check.quiz_for(skills)
        base_gguf = work.parent / f"{slug(fam.name)}-base-f16.gguf"
        try:
            convert(py, base, base_gguf, log)
            base_q = compress.quantize(base_gguf, QUANT, threads, out=work.parent / f"{slug(fam.name)}-base-{QUANT}.gguf")
            rows = check_models(((fam.name, base_q), ("your model", out)), quizzes, threads, heldout,
                                env.folder() / "checks" / name, lambda label: f"Checking {label}")
            if broken(rows[0][1], rows[1][1]):
                print("  " + ui.c(ui.ORANGE, "It got much worse than the base model: these models don't combine well this way.") +
                      (" Try again with  --method linear  (the default), or pick other models." if method != "linear"
                       else " Try other models for these skills (tlav llib shows the next ones), or fewer skills at once."))
            recipe["check"] = {label: {k: list(v) for k, v in res.items()} for label, res in rows}
            ui.event("quiz", rows=[[label, {k: list(v) for k, v in res.items()}] for label, res in rows])
        except Exception as e:  # noqa: BLE001 - the model is made; only its check didn't run
            print(f"  The check didn't run ({str(e)[:160]}). The model is ready all the same.")
    # the merged model stays as a folder too: training starts from it (tlav llib train)
    kept = built_dir(name)
    shutil.rmtree(kept, ignore_errors=True)
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(work), str(kept))
    recipe.update(folder=str(kept), params_b=fam.params_b, skills=skills)
    recipe_path(out).write_text(json.dumps(recipe, indent=1))
    for g in list(work.parent.glob(f"{name}-f16.gguf")) + list(work.parent.glob(f"{slug(fam.name)}-base-*.gguf")):
        g.unlink(missing_ok=True)
    print()
    ui.event("ready", file=out.name, name=name, kind="build")
    print(f"  Your model is ready: {out.name}")
    print(f"  Teach it your own examples any time:  tlav llib train --model {name}")
    print("  The downloaded originals stay in " + str(env.folder() / "models") + "; `tlav llib --clean` frees them.")
    if interactive and ui.ask("Teach it your own examples now (training)?", default="n"):
        args.model = name
        return train(args)
    from ..cli import _chat_models
    f = next((x for x in _chat_models() if x.path == out), None)
    if f and interactive and ui.ask("Chat with it now?"):
        _use_file(f)


def finished(f16: Path, name: str, threads: int) -> Path:
    """The compressed model in Tlav's list. Made beside an earlier model of the same name and then put in its
    place: compressing "to" a file that exists handed back that old model under the new recipe."""
    from .. import compress
    out = config.models_dir() / f"{name}-tlav-llib-{QUANT}.gguf"
    new = out.with_name(out.stem + ".new.partial.gguf")
    new.unlink(missing_ok=True)
    compress.quantize(f16, QUANT, threads, out=new)
    n = 1
    while True:
        try:
            os.replace(new, out)
            return out
        except PermissionError:               # Windows: the old one is loaded right now. Hours of work aren't lost for that
            n += 1
            if n > 20:
                raise
            out = config.models_dir() / f"{name}-{n}-tlav-llib-{QUANT}.gguf"


def own_name(base: str, same, unfinished=lambda name: "") -> str:
    """The name for what is made now. A finished model made from something else keeps its file (teaching a model new
    examples once replaced the one taught before, hours of work, without a word): this one becomes -2, -3...
    same(recipe): was that one made from the same things? Then this is a newer version of it, and takes its place.
    unfinished(name): "other" when something else is half done under that name (its progress is kept as well), "same"
    when this very thing is: it goes on there."""
    n = 1
    while True:
        name = base if n == 1 else f"{base}-{n}"
        out = config.models_dir() / f"{name}-tlav-llib-{QUANT}.gguf"
        n += 1
        half = unfinished(name)
        if half == "same":
            return name
        if half:
            continue
        if not out.exists():
            return name
        try:
            recipe = json.loads(recipe_path(out).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recipe = {}
        if isinstance(recipe, dict) and same(recipe):
            return name


def built_dir(name: str) -> Path:
    return env.folder() / "built" / name


# ---------------------------------------------------------------- training: teach a model your own examples

def pick_model(args, interactive: bool) -> dict:
    """What to train: a model LLIB built (its folder is kept), a family's base, or any model on
    Hugging Face by id. Returns {name, folder or repo, params_b, skills, gguf}."""
    built = [d for d in made() if d.get("folder") and Path(d["folder"]).is_dir()]
    want = getattr(args, "model", None)
    if not want and interactive:
        print("  Which model should learn?")
        rows = [(d["name"], d) for d in built] + [(f"{f.name} (the original, downloaded if needed)", f) for f in find.FAMILIES[:8]]
        for i, (label, _) in enumerate(rows, 1):
            print(f"  {ui.c(ui.BOLD, str(i)):>4}  {label}")
        from ..cli import _ask_number
        want = rows[_ask_number(len(rows), 1) - 1][1]
    if isinstance(want, dict):
        d = want
    elif isinstance(want, find.Family):
        return {"name": slug(want.name), "repo": want.id, "params_b": want.params_b, "skills": []}
    else:
        key = (want or "").lower().strip()
        if not key:
            sys.exit("Which model should learn?  tlav llib train --model NAME  (one from `tlav llib list`, a family like "
                     "\"Qwen2.5 0.5B\", or a Hugging Face id)")
        d = next((x for x in built if x["name"].lower() == key), None) or next((x for x in built if key and key in x["name"].lower()), None)
        if not d:
            fam = next((f for f in find.FAMILIES if key.replace(" ", "") in f.name.lower().replace(" ", "") or key == f.id.lower()), None)
            if fam:
                return {"name": slug(fam.name), "repo": fam.id, "params_b": fam.params_b, "skills": []}
            if "/" in (want or ""):
                return {"name": slug(want.split("/", 1)[1]), "repo": want, "params_b": None, "skills": []}
            sys.exit(f"No model called '{want}'. `tlav llib list` shows the ones LLIB built; a family name "
                     "(e.g. \"Qwen2.5 0.5B\") or a Hugging Face id works too.")
    gguf = config.models_dir() / d["file"] if d.get("file") else None
    return {"name": d["name"], "folder": d["folder"], "params_b": d.get("params_b"), "skills": d.get("skills") or [],
            "gguf": gguf if gguf and gguf.exists() else None}


def pick_data(args, skills: List[str], interactive: bool) -> tuple:
    """(examples, where they came from)."""
    from . import data
    src = getattr(args, "data", None)
    limit = int(getattr(args, "examples", None) or 1000)
    if not src and interactive:
        n_chats = len(list((config.home() / "chats").glob("*.json")))
        print("  What should it learn from?")
        print(f"  {ui.c(ui.BOLD, '1'):>4}  Your own files: a folder or file of documents (.txt, .md) or Q&A (.jsonl, .csv)")
        print(f"  {ui.c(ui.BOLD, '2'):>4}  A dataset LLIB finds on Hugging Face for a skill")
        print(f"  {ui.c(ui.BOLD, '3'):>4}  Your saved terminal chats ({n_chats} saved)")
        from ..cli import _ask_number
        k = _ask_number(3, 2 if not n_chats else 1)
        if k == 1:
            try:
                src = input("  Path to the file or folder: ").strip().strip('"').strip("'")
            except EOFError:
                src = ""
        elif k == 3:
            src = "chats"
        else:
            try:
                skill = input(f"  Which skill{' [' + skills[0] + ']' if skills else ''}: ").strip().lower() or (skills[0] if skills else "")
            except EOFError:
                skill = skills[0] if skills else ""
            src = "skill:" + skill
    if not src:
        sys.exit("Say what to learn from:  --data FOLDER, --data chats, --data hf:owner/name or --data skill:medicine")
    if src == "chats":
        ex = data.from_chats()
        return ex, "your saved chats"
    if src.startswith("skill:"):
        skill = src.split(":", 1)[1].strip() or (skills[0] if skills else "")
        found = data.find_datasets(skill)
        if not found:
            sys.exit(f"No openly licensed dataset found for {skill}. Use your own files:  --data FOLDER")
        print(f"  Openly licensed datasets for {skill} on Hugging Face:")
        for i, d in enumerate(found, 1):
            lic = f"  ({d['license']})" if d["license"] else ""
            print(f"  {ui.c(ui.BOLD, str(i)):>4}  {d['id']}{lic}")
        k = 1
        if interactive:
            from ..cli import _ask_number
            k = _ask_number(len(found), 1)
        src = "hf:" + found[k - 1]["id"]
    if src.startswith("hf:"):
        name = src[3:]
        with ui.Step(f"Reading {name}") as st:
            ex = data.from_hub(name, limit, say=lambda n, of: st.status(f"{min(n, of)} of {of} examples"))
            st.done(data.describe(ex))
        return ex, f"Hugging Face dataset {name} (first {len(ex)} examples)"
    p = Path(src).expanduser()
    if not p.exists():
        sys.exit(f"There's no file or folder at {p}.")
    ex = data.from_path(p)
    return ex, str(p)


def default_steps(n: int, accum: int = 4) -> int:
    """Two passes over the examples, at least 20 steps and at most 300 (an ordinary PC's evening), but never
    more than three passes: a pilot run took 20 steps on 7 examples (11 passes) and learned their wording,
    its own checks falling from 8/13 to 2/13."""
    two, three = math.ceil(2 * n / accum), math.ceil(3 * n / accum)
    return max(two, min(20, three, 300), 1) if two < 20 else min(300, two)


FEW_EXAMPLES = 50


def heldout_in_training(examples: List[dict], heldout: Optional[dict]) -> List[str]:
    """The held-out cases whose prompt also appears in the training examples: a check on them would
    measure memory, not learning."""
    if not heldout:
        return []
    norm = lambda t: re.sub(r"\s+", " ", str(t)).strip().lower()     # noqa: E731
    seen = set()
    for e in examples:
        for m in e.get("messages") or [e]:
            text = m.get("content") if isinstance(m, dict) else None
            for k in ("content", "prompt", "question", "instruction", "input", "text"):
                if text is None and isinstance(m, dict) and isinstance(m.get(k), str):
                    text = m[k]
            if isinstance(text, str) and len(text) > 20:
                seen.add(norm(text))
    hits = []
    for c in heldout.get("cases") or []:
        p = norm(c.get("prompt", ""))
        # (a short shared line, "You are a helpful assistant.", isn't the prompt: the part shared must be long)
        if len(p) > 20 and any(p == t or (len(p) > 60 and p in t) or (len(t) > 60 and t in p) for t in seen):
            hits.append(c["id"])
    return hits


def train_memory_gb(params_b: float) -> float:
    """Memory training needs: the weights (32-bit up to ~1B, 16-bit above), a third more while it
    learns, and the rest of the program."""
    per = 4 if params_b <= 1.2 else 2
    return params_b * per * 1.35 + 1.5


def _run_training(py: Path, job: Path, log: Path, steps: int, extra_env: Optional[dict] = None, helpers=None, token=None) -> int:
    """Run the training script with a progress line. Ctrl+C asks it to save where it is (it can take a
    moment) instead of throwing the work away."""
    import subprocess
    from .. import compress
    step = ui.Step("Teaching it your examples")
    began, first = time.time(), [None]
    with step, open(log, "a", encoding="utf-8", errors="replace") as lf:
        p = subprocess.Popen([str(py), str(Path(__file__).parent / "train_worker.py"), str(job)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             encoding="utf-8", errors="replace",
                             env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **(extra_env or {})))
        try:
            for ln in p.stdout:
                lf.write(ln)
                lf.flush()
                m = re.search(r"\[train\] (\d+)/(\d+) loss ([\d.]+)", ln)
                if m:
                    done, total = int(m.group(1)), int(m.group(2))
                    if first[0] is None:
                        first[0] = (done, time.time())
                    note = f"step {done} of {total} · loss {m.group(3)}"
                    ui.event("loss", step=done, of=total, loss=float(m.group(3)))
                    d0, t0 = first[0]
                    if done > d0:
                        note += f" · {compress.time_left((time.time() - t0) / (done - d0) * (total - done))} left"
                    step.status(note)
                elif "[train] resuming" in ln or "[train] the saved progress" in ln:
                    step.status(ln.strip()[8:])
            p.wait()
        except KeyboardInterrupt:
            step.status("saving where it is, so it can continue later…")
            if helpers:
                from . import cluster_train
                cluster_train.stop_all(helpers, token)
            try:
                p.wait(timeout=300)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                p.kill()
            step.fail("stopped")
            print("  Stopped. Run the same command again to continue from the last saved step.")
            sys.exit(130)              # (stopped, not failed: the app tells them apart)
        if p.returncode == 130:            # only the trainer got the Ctrl+C (this program was started in the background)
            step.fail("stopped")
            print("  Stopped. Run the same command again to continue from the last saved step.")
            sys.exit(130)
        if p.returncode:
            step.fail(f"failed (details in {log})")
            tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-4:]
            if helpers:
                from . import cluster_train
                cluster_train.stop_all(helpers, token)
                tail += ["The helpers said: " + "; ".join(cluster_train.statuses(helpers, token))]
                if any(re.search(r"Connection (closed|reset)|timed? ?out", t, re.I) for t in tail):
                    tail = ["One of the computers went away, or its network did."] + tail[-1:]
            if p.returncode == -9:             # killed from outside, with nothing to say itself
                tail = ["The system stopped it, most likely because the memory ran out: close other programs, or pick a smaller model."]
            if (job.parent / "checkpoint").exists():
                tail += ["Its progress is kept: run the same command again" + (" (with or without --cluster)" if helpers else "") + " to continue."]
            raise RuntimeError("Training didn't work. Details: " + str(log) + "\n  " + "\n  ".join(tail))
        step.done(f"{steps} steps in {compress.time_left(time.time() - began)}")
    return p.returncode


def train(args) -> None:
    """`tlav llib train`: teach a model your own examples, check it before and after, use it."""
    events_progress()
    from .. import compress, runtime
    from ..cli import _local_hw, _use_file
    from . import data
    load_token()
    heldout = load_heldout(args)            # read now: a mistake in the file shows before training
    interactive = sys.stdin.isatty() and not getattr(args, "yes", False)
    ui.heading("Tlav LLIB: teach a model your own examples")
    hw = _local_hw()
    m = pick_model(args, interactive)
    if not m["skills"] and getattr(args, "skills", None):
        m["skills"] = parse_skills(args.skills)
    examples, origin = pick_data(args, m["skills"], interactive)
    examples = [e for e in examples if e]
    if len(examples) < 5:
        sys.exit(f"Only {len(examples)} usable examples in {origin}: give it at least 5 (more is better, a few hundred is good).")
    if not m.get("folder"):
        m["folder"] = str(fetch(m["repo"], say=lambda t: print("  " + t)))
        if m.get("params_b") is None:
            size = sum(f.stat().st_size for f in Path(m["folder"]).glob("*.safetensors"))
            m["params_b"] = round(size / 2 / 1e9, 2)
    need, have = train_memory_gb(m["params_b"]), hw.ram_total_gb
    if need > have * 0.85:
        sys.exit(f"Training a {m['params_b']:g}B model needs about {need:.0f} GB of memory; this computer has {have:.0f} GB. "
                 "Pick a smaller model (Qwen2.5 0.5B or 1.5B train on 8 GB).")
    from ..apps import free_ram_gb
    free_now = free_ram_gb()[1]            # the memory free right now, not when setup looked
    if free_now and need > free_now * 0.9:
        print(ui.c(ui.ORANGE, "  Careful: ") + f"training needs about {need:.0f} GB and {free_now:.1f} GB is free right now. "
              "Other programs (a running chat model too: tlav stop) would be pushed out, and training gets much slower "
              "if the computer starts swapping. Close what you can first.")
        ui.event("preflight", level="tight", need_gb=round(need, 1), free_gb=free_now)
    overlap = heldout_in_training(examples, heldout)
    if overlap:
        sys.exit(f"These held-out prompts are also in the training examples: {', '.join(overlap)}. A check on them "
                 "would only show the model remembers them. Take them out of one file or the other.")
    accum = 4
    steps = int(getattr(args, "steps", None) or default_steps(len(examples), accum))
    if len(examples) < FEW_EXAMPLES:
        print(ui.c(ui.ORANGE, "  Careful: ") + f"{len(examples)} examples is very few. A model taught this few tends to copy "
              "their wording and can get worse at following what it's told, even while its loss drops. A few hundred "
              "varied examples work far better" + ("" if heldout else ", and --heldout FILE shows whether it helped") + ".")
    draft = data.save(examples, env.folder() / "examples.new.jsonl")
    examples_id = hashlib.sha256(draft.read_bytes()).hexdigest()[:16]

    def stopped_run(n: str) -> str:
        d = env.folder() / "train" / n
        if (d / "checkpoint.old").exists() and not (d / "checkpoint").exists():      # the power went out while saving
            (d / "checkpoint.old").rename(d / "checkpoint")
        try:
            was = json.loads((d / "job.json").read_text(encoding="utf-8")).get("examples_id")
        except (OSError, ValueError, AttributeError):
            return ""
        return "" if not (d / "checkpoint").exists() or was is None else "same" if was == examples_id else "other"
    name = own_name(slug(m["name"] + "-trained"), lambda r: r.get("examples_id") == examples_id, stopped_run)
    tdir = env.folder() / "train" / name
    tdir.mkdir(parents=True, exist_ok=True)
    os.replace(draft, tdir / "examples.jsonl")
    job = {"model": m["folder"], "data": str(tdir / "examples.jsonl"), "work": str(tdir), "out": str(built_dir(name)),
           "steps": steps, "accum": accum, "lr": float(getattr(args, "lr", None) or 2e-4), "rank": 16,
           "max_len": 512, "params_b": m["params_b"], "save_every": 25,
           "examples_id": examples_id}
    old = tdir / "job.json"
    if (tdir / "checkpoint").exists():
        why = other_run(old, job)
        if getattr(args, "fresh", False) or why:
            if why:
                print(f"  Starting over: {why} since the run that was stopped.")
            shutil.rmtree(tdir / "checkpoint", ignore_errors=True)
        else:
            print("  Continuing the training that was stopped before.")
    old.write_text(json.dumps(job, indent=1))
    print(f"  {m['name']} will learn from {data.describe(examples)} ({origin}), in {steps} steps.")
    print(ui.c(ui.DIM, "  It works on the processor; the time left shows once it's going. Ctrl+C stops it and keeps the progress."))
    first_time_note()
    if interactive and not ui.ask("Start?"):
        return
    if not (runtime.find("llama-quantize") and runtime.find("llama-server")):
        with ui.Step("AI engine") as st:
            with ui.quiet():
                runtime.install(hw)
            st.done("installed")
    py = env.ensure(say=lambda t: print("  " + t))
    log = env.folder() / "train.log"
    log.write_text("")
    extra, helpers, server = None, None, None
    token = getattr(args, "token", None)
    if getattr(args, "cluster", False) or getattr(args, "helpers", None):
        extra, helpers, server = plan_cluster(args, m, examples, job, tdir, accum, steps, token)
    try:
        _run_training(py, old, log, steps, extra, helpers, token)
    finally:
        if server:
            server.close()
    report = json.loads((tdir / "report.json").read_text()) if (tdir / "report.json").exists() else {}
    threads = max(1, hw.physical_cores or 1)
    f16 = convert(py, built_dir(name), tdir / f"{name}-f16.gguf", log)
    out = finished(f16, name, threads)
    f16.unlink(missing_ok=True)
    recipe = {"name": name, "trained_from": m["name"], "family": m.get("repo") or "", "parts": [], "method": "LoRA training",
              "training": dict(report, data=origin), "folder": str(built_dir(name)), "params_b": m["params_b"],
              "skills": m["skills"], "quant": QUANT, "made": time.strftime("%Y-%m-%d"), "examples_id": examples_id}
    if report.get("first_loss") is not None:
        print(f"  Loss (how wrong it was on your examples, lower is better): {report['first_loss']} at the start, "
              f"{report['last_loss']} at the end.")
    if not getattr(args, "no_check", False):
        # training also gets the following questions: a few examples most often break exactly that
        quizzes = check.quiz_for(m["skills"] or parse_skills(getattr(args, "skills", None) or ""), following=True)
        before = m.get("gguf")
        try:
            if not before:
                bf = convert(py, Path(m["folder"]), tdir / "before-f16.gguf", log)
                before = compress.quantize(bf, QUANT, threads, out=tdir / f"before-{QUANT}.gguf")
                bf.unlink(missing_ok=True)
            rows = check_models((("before", before), ("after", out)), quizzes, threads, heldout,
                                env.folder() / "checks" / name, lambda label: f"Checking it {label} training")
            if broken(rows[0][1], rows[1][1]):
                print("  " + ui.c(ui.ORANGE, "It forgot much of what it knew.") + " Train fewer steps (--steps), or on more varied examples.")
            recipe["check"] = {label: {k: list(v) for k, v in res.items()} for label, res in rows}
            ui.event("quiz", rows=[[label, {k: list(v) for k, v in res.items()}] for label, res in rows])
        except Exception as e:  # noqa: BLE001 - the model is made; only its check didn't run
            print(f"  The check didn't run ({str(e)[:160]}). The model is ready all the same.")
    recipe_path(out).write_text(json.dumps(recipe, indent=1))
    shutil.rmtree(tdir / "checkpoint", ignore_errors=True)
    print()
    ui.event("ready", file=out.name, name=name, kind="train", report=report)
    print(f"  Your trained model is ready: {out.name}")
    from ..cli import _chat_models
    f = next((x for x in _chat_models() if x.path == out), None)
    if f and interactive and ui.ask("Chat with it now?"):
        _use_file(f)


def other_run(old: Path, job: dict) -> str:
    """'' when the stopped run in this folder is the same as this one, so it can continue; else what changed."""
    try:
        was = json.loads(old.read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        return "its settings can't be read"
    if any(was.get(k) != job[k] for k in ("model", "steps", "accum", "lr", "rank", "max_len")):
        return "the settings changed"
    # (a run started by an older Tlav didn't note its examples: it may continue)
    return "the examples changed" if was.get("examples_id") not in (None, job["examples_id"]) else ""


def _when(seconds: float) -> str:
    from .. import compress
    return compress.time_left(seconds)


def plan_cluster(args, m: dict, examples: List[dict], job: dict, tdir: Path, accum: int, steps: int, token):
    """Measure the helpers and the network, say which finishes sooner, and start the helpers if the
    cluster does. Returns (extra environment for this PC's part, helpers, file server) or Nones."""
    from . import cluster_train as ct
    given = [h.strip() for h in (getattr(args, "helpers", None) or "").split(",") if h.strip()]
    with ui.Step("Looking for computers running  tlav worker --train") as st:
        found = ct.find_helpers(token, given or None)
        st.done(f"{len(found)} found")
    if not found:
        print("  None answered, so this PC trains alone. On each helper run:  tlav worker --train"
              + ("  --token YOUR-WORD" if token else "") + "   (same network)")
        return None, None, None
    mine = env.folder() / "venv" / ".tlav-ready"
    tag = mine.read_text().strip() if mine.exists() else ""
    measured = []
    with ui.Step("Measuring each computer and the network") as st:
        local = ct.bench()
        for h in found:
            st.status(h["hostname"])
            try:
                r = ct.measure(h, token)
            except Exception as e:  # noqa: BLE001 - one helper that doesn't answer doesn't stop the others
                why = ("its shared word is another one: give the same  --token  here as there" if getattr(e, "code", 0) == 403
                       else f"it didn't answer: {str(e)[:80]}")
                print(f"  Leaving out {h['hostname']}: {why}.")
                continue
            if r.get("tools") and tag and r["tools"] != tag:
                print(f"  {r['hostname']} has other LLIB tools ({r['tools']}, this PC {tag}): run  tlav update  there; leaving it out.")
                continue
            if r.get("state") in ("fetching", "training"):
                print(f"  {r['hostname']} is busy with another run; leaving it out.")
                continue
            measured.append(r)
        st.done(f"this PC {local:.0f} GFLOPS" + "".join(f" · {r['hostname']} {r['gflops']:.0f} GFLOPS, {r['mb_s']:.0f} MB/s"
                                                       for r in measured))
    if not measured:
        print("  So this PC trains alone.")
        return None, None, None
    cfg = json.loads((Path(m["folder"]) / "config.json").read_text(encoding="utf-8"))
    model_gb = sum(f.stat().st_size for f in Path(m["folder"]).glob("*.safetensors")) / 1024 ** 3
    est = ct.estimate(m["params_b"], ct.avg_tokens(examples), accum, steps, local, measured,
                      ct.lora_params(cfg, int(job.get("rank", 16))), model_gb)
    ui.event("cluster", alone=round(est["alone"]), together=round(est["together"]), network=round(est["exchange"] * steps),
             faster=est["faster"], helpers=[{k: r.get(k) for k in ("hostname", "gflops", "mb_s", "ms")} for r in measured],
             local_gflops=local)
    print(f"  This PC alone: {_when(est['alone'])}. These {1 + len(measured)} computers together: "
          f"{_when(est['together'])} (of which {_when(est['exchange'] * steps)} is the network).")
    if not est["faster"] and not os.environ.get("TLAV_FORCE_CLUSTER"):     # (the variable: for Tlav's own tests)
        print("  The cluster wouldn't be faster here (the network or the slowest computer holds it back), so this PC trains alone."
              + (" A wired connection helps most." if min(r["mb_s"] for r in measured) < 40 else ""))
        return None, None, None
    host = ct.lan_host()
    with ui.Step("Starting the helpers") as st:
        started = ct.launch(measured, token, job, Path(m["folder"]), tdir / "examples.jsonl", host)
        st.done(", ".join(r["hostname"] for r in measured) + " getting the model and the examples")
    return started["env"], measured, started["server"]


def load_heldout(args) -> Optional[dict]:
    """--heldout FILE: your own prompts for the before-and-after check (None without one)."""
    path = getattr(args, "heldout", None)
    if not path:
        return None
    if getattr(args, "no_check", False):
        sys.exit("--heldout runs with the before-and-after check: leave out --no-check.")
    try:
        return check.load_heldout(path)
    except RuntimeError as e:
        sys.exit(str(e))


def check_models(models, quizzes: dict, threads: int, heldout: Optional[dict], report_dir: Path,
                 step_label=lambda label: f"Checking {label}") -> list:
    """Ask each model the quiz (and your held-out prompts), print the comparison, write the held-out
    report. Returns [(label, {skill: (right, asked)})]."""
    rows, runs = [], []
    cases = heldout["cases"] if heldout else None
    for label, model in models:
        metrics: dict = {}
        with ui.Step(step_label(label)) as st:
            res, answers = check.run(Path(model), quizzes, threads, on_question=lambda s, i, n: st.status(f"{s} {i}/{n}"),
                                     cases=cases, metrics=metrics)
            scored = check.heldout_scores(cases, answers) if cases else None
            if scored:
                res["your prompts"] = scored
            st.done(", ".join(f"{k} {a}/{b}" for k, (a, b) in res.items()))
        rows.append((label, res))
        info = {"metrics": metrics, "model": {"path": str(model), "name": Path(model).stem}}
        if cases:
            try:
                from ..apps import describe
                info["model"] = describe(Path(model))
            except OSError:
                pass
        runs.append((label, answers, info))
    print()
    for ln in check.table(rows):
        print(ln)
    if len(rows) >= 2:
        note = check.best_note(rows[0][1], rows[1][1])
        if note:
            print("  " + note)
    if heldout:
        report = check.heldout_report(heldout, runs, report_dir)
        n = len(heldout["cases"])
        print(f"  Your {n} held-out prompt{'s' if n != 1 else ''}, every model's answer side by side: {report}")
        if not any("your prompts" in r for _, r in rows):
            print(ui.c(ui.DIM, "  (No case says what a right answer contains, so they're for you to score: add \"expect\" "
                               "and \"avoid\" patterns to a case for a score.)"))
        ui.event("heldout", report=str(report), cases=n)
    elif len(rows) >= 2 and check.cant_tell(rows[0][1], rows[1][1]):
        print("  " + check.CANT_TELL)
    return rows


def score_report(path: Path) -> None:
    """`tlav llib check --score REPORT`: the rubric checks a person scores, one at a time (y, n, or Enter to
    skip); asking again only what's left."""
    if not path.is_file():
        sys.exit(f"No report at {path}. Reports are in Tlav's llib/checks folder (heldout-report.json).")
    if not sys.stdin.isatty():
        sys.exit("Scoring by hand asks you questions: run it in a terminal.")

    def ask(cid, label, line, answer):
        print(f"\n  {ui.c(ui.BOLD, cid)} · {label}\n" + "\n".join("    " + ln for ln in (answer or "(empty)").splitlines()))
        while True:
            a = input(f"  Does it pass: {line}  [y/n, Enter skips] ").strip().lower()
            if a in ("y", "yes", "n", "no", ""):
                return None if not a else a.startswith("y")
    try:
        totals = check.score_by_hand(path, ask)
    except (ValueError, RuntimeError) as e:
        sys.exit(f"{path.name}: {e}")
    print()
    for label, (passed, marked) in totals.items():
        print(f"  {label}: {passed}/{marked} rubric checks passed")
    print(f"  Saved in {path} (rubric_marks, hand_scores) and its .md.")


def compare(args) -> None:
    """`tlav llib check --gguf A --gguf B`: the quiz and your held-out prompts on models you already have."""
    from ..cli import _chat_models, _local_hw
    from .. import remove
    if getattr(args, "score", None):
        return score_report(Path(args.score).expanduser())
    wanted = getattr(args, "gguf", None) or []
    if not wanted:
        sys.exit("Name the models to compare:  tlav llib check --gguf BASE --gguf TRAINED [--heldout FILE]"
                 "  (files, or names from `tlav list`)")
    heldout = load_heldout(args)
    files = _chat_models()
    models = []
    for w in wanted:
        p = Path(w).expanduser()
        if not p.is_file():
            hit = remove.match(files, w)
            if len(hit) != 1:
                sys.exit(f"No single model matches '{w}'" + (f" ({len(hit)} do)" if hit else "") +
                         ": give the .gguf file's path, or more of its name (`tlav list`).")
            p = hit[0].path
        label, n = p.stem if len(p.stem) <= 40 else p.stem[:19] + "…" + p.stem[-20:], 2   # both ends: names often differ in the last word
        while label in [x[0] for x in models]:
            label, n = f"{label.split(' (')[0]} ({n})", n + 1       # the report tells models apart by their label
        models.append((label, p))
    skills = parse_skills(getattr(args, "skills", None) or "")
    quizzes = check.quiz_for(skills, following=True)
    hw = _local_hw()
    ui.heading("Tlav LLIB: check models side by side")
    check_models(models, quizzes, max(1, hw.physical_cores or 1), heldout, env.folder() / "checks" / time.strftime("%Y%m%d-%H%M%S"))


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
        parts = " + ".join(f"{p.get('name', '?')} ({p.get('skill', '')})" for p in d.get("parts") or [])
        if d.get("trained_from"):
            t = d.get("training") or {}
            what = f"{d['trained_from']} taught {t.get('examples', '?')} examples from {t.get('data', '?')}"
        else:
            what = f"{d.get('family', '')} + {parts}"
        print(f"  {d['file']}\n      {what}  ·  {d.get('method', '')}  ·  {d.get('made', '')}")


def remove(models: bool = False, ask: bool = True) -> None:
    """`tlav llib remove`: take away everything LLIB installed (its tools, downloads, work folders);
    with models=True also the models it built. Tlav itself and its other models stay."""
    folder = env.folder()
    gb = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1024 ** 3
    built = [f for f in config.models_dir().glob("*-tlav-llib-*")]
    what = f"LLIB's tools and work ({gb:.1f} GB in {folder})"
    if models and built:
        what += f" and the {len([b for b in built if b.suffix == '.gguf'])} models it built"
    if ask and not ui.ask(f"Delete {what}?", default="n"):
        return
    shutil.rmtree(folder, ignore_errors=True)
    if models:
        from .. import remove as rm
        active, _ = rm._active_paths()
        for f in built:
            if str(f) != active:                         # never the model Tlav is using right now
                f.unlink(missing_ok=True)
    print(f"  Removed {what}. Tlav works as before" + ("" if models else "; the models LLIB built stay in your list") + ".")


def first_time_note() -> None:
    """Before LLIB installs anything: say it's optional and how to take it away again."""
    if not env.ready():
        print(ui.c(ui.DIM, "  LLIB is optional. The first time, it installs its own tools (PyTorch, about 1 GB) in its own folder;"))
        print(ui.c(ui.DIM, "  the rest of Tlav doesn't use them.  `tlav llib remove` takes them away,  `tlav llib hide`  hides LLIB."))


def clean() -> None:
    """Free the downloads and the folders kept for training; the models themselves (GGUF) stay."""
    gb = 0.0
    for sub in ("models", "built", "train", "work"):
        m = env.folder() / sub
        if m.exists():
            gb += sum(f.stat().st_size for f in m.rglob("*") if f.is_file()) / 1024 ** 3
            shutil.rmtree(m, ignore_errors=True)
    print(f"  Freed {gb:.1f} GB (downloaded originals and the folders kept for training). Your models stay and still chat;"
          " training one again downloads its original first." if gb else "  Nothing to free.")
