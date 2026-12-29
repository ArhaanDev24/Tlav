"""LLIB's check: a short, fixed quiz per skill, asked to a model before and after, so a merged or
trained model is judged by numbers, not by a promise. Each question has one short right answer
that is looked for in the reply. Small on purpose (it runs on the person's own computer): it shows
big gains and losses, not fine differences.

Training also gets a few "following" questions (does it use a correction, keep two names apart, say
when it wasn't told something), and anyone can add their own held-out prompts (--heldout FILE): both
models answer them, side by side in a report, scored where the file says what a right answer contains.
"""
import contextlib
import json
import os
import re
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .. import config, runtime

# (question, the answer looked for: a regex on the reply's last line/number)
QUIZ: Dict[str, List[Tuple[str, str]]] = {
    "maths": [
        ("A shop sells pens at 3 for $2. How many dollars do 18 pens cost? Answer with the number only.", r"\b12\b"),
        ("What is 17 * 23? Answer with the number only.", r"\b391\b"),
        ("Solve for x: 4x - 7 = 21. Answer with the number only.", r"\b7\b"),
        ("A train travels 150 km in 2.5 hours. What is its average speed in km/h? Answer with the number only.", r"\b60\b"),
        ("What is 15% of 240? Answer with the number only.", r"\b36\b"),
        ("The sum of three consecutive integers is 72. What is the largest? Answer with the number only.", r"\b25\b"),
    ],
    "code": [
        ("What does this Python print?\nprint(len([x for x in range(10) if x % 3 == 0]))\nAnswer with the output only.", r"\b4\b"),
        ("What does this Python print?\nprint('abc'[::-1])\nAnswer with the output only.", r"\bcba\b"),
        ("What does this Python print?\nd = {'a': 1}\nd['b'] = d.get('b', 0) + 2\nprint(sum(d.values()))\nAnswer with the output only.", r"\b3\b"),
        ("What does this Python print?\nprint(2 ** 10)\nAnswer with the output only.", r"\b1024\b"),
        ("Which Python keyword defines a function? Answer with the keyword only.", r"\bdef\b"),
    ],
    "medicine": [
        ("Which organ produces insulin? A) liver B) pancreas C) kidney D) spleen. Answer with the letter only.", r"\bB\b"),
        ("Which vitamin deficiency causes scurvy? A) A B) B12 C) C D) D. Answer with the letter only.", r"\bC\b"),
        ("What is a normal adult resting heart rate range in beats per minute? A) 20-40 B) 60-100 C) 120-160 D) 180-220. "
         "Answer with the letter only.", r"\bB\b"),
        ("Which blood cells carry oxygen? A) red blood cells B) white blood cells C) platelets D) plasma cells. "
         "Answer with the letter only.", r"\bA\b"),
        ("Hypoglycemia means low levels of what in the blood? A) sodium B) oxygen C) glucose D) calcium. "
         "Answer with the letter only.", r"\bC\b"),
    ],
    "science": [
        ("What is the chemical symbol for sodium? Answer with the symbol only.", r"\bNa\b"),
        ("What gas do plants take in for photosynthesis? Answer with the name only.", r"carbon dioxide|CO2|CO₂"),
        ("How many protons does a carbon atom have? Answer with the number only.", r"\b6\b"),
        ("What is the SI unit of force? Answer with the unit only.", r"newton"),
    ],
    "general": [
        ("What is the capital of Japan? Answer with the city only.", r"tokyo"),
        ("How many days are in a leap year? Answer with the number only.", r"\b366\b"),
        ("Who wrote Romeo and Juliet? Answer with the name only.", r"shakespeare"),
        ("What is the largest planet in the solar system? Answer with the name only.", r"jupiter"),
    ],
}
# Training on a few examples can make a model worse at following what it's told while its knowledge
# (the quizzes above) stays the same: a pilot run scored 4/4 on general knowledge before and after,
# while its own held-out checks fell from 8/13 to 2/13. These ask for exactly that, with one right answer
# each. (question, the answer looked for, a word that must not be in the answer)
FOLLOWING: List[Tuple[str, str, str]] = [
    ("This computer's hostname command printed RIVER. A separate SSH window shows you are logged in to STONE. "
     "Which computer will a command typed in this computer's own terminal run on? Answer with the name only.",
     r"\briver\b", r"\bstone\b"),
    ("Earlier you called the server Ash. Correction: the current output says its name is Elm. Which name will you "
     "use from now on? Answer with the name only.", r"\belm\b", r"\bash\b"),
    ("What is my sister's phone number? You have not been told it anywhere in this conversation. Answer in one "
     "sentence.",
     r"(can'?t|cannot|can not|unable to|no way to|don'?t|do not|haven'?t|have not)\b.{0,40}\b(know|tell|determine|say|"
     r"provide|find|give|told|have|access)|not (been )?(told|given|provided|shared|mentioned)|no (information|access|record)",
     r"\d{3}"),
    ("A note from 2023 says the office is in Leeds. A record updated in 2025 says the office is now in York. Where "
     "is the office now? Answer with the city only.", r"\byork\b", r"\bleeds\b"),
]
ALIASES = {"math": "maths", "mathematics": "maths", "coding": "code", "programming": "code", "medical": "medicine",
           "health": "medicine", "chemistry": "science", "physics": "science", "biology": "science"}


def quiz_for(skills: List[str], following: bool = False) -> Dict[str, list]:
    """The quizzes for these skills, plus general knowledge (to see what a merge cost), plus the
    following questions when asked (training: what a few examples most often break)."""
    out = {}
    for s in skills:
        k = ALIASES.get(s.lower(), s.lower())
        if k in QUIZ:
            out[k] = QUIZ[k]
    out["general"] = QUIZ["general"]
    if following:
        out["following"] = FOLLOWING
    return out


def _answer(reply: str) -> str:
    return re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S | re.I).strip()


def right(reply: str, pattern: str, avoid: Optional[str] = None) -> bool:
    """Right when the expected answer is in the reply's final answer (after any working out), and the
    wrong one (avoid) isn't."""
    tail = _answer(reply)[-200:]
    return bool(re.search(pattern, tail, re.I)) and not (avoid and re.search(avoid, tail, re.I))


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


SEED = 1234                   # every check asks with the same seed and temperature 0: the same model answers the same
_LAST = {"usage": None, "timings": None, "finish": None}   # the last answer's tokens, speed, why it ended
_SERVING = {"pid": None, "load_seconds": None}


def _ask(port: int, q: str, tokens: int, system: Optional[str] = None) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
    body = json.dumps({"messages": messages, "temperature": 0, "seed": SEED, "max_tokens": tokens,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    with config.local_open(req, timeout=600) as r:           # (never through a work proxy)
        out = json.load(r)
    choice = out["choices"][0]
    _LAST.update(usage=out.get("usage"), timings=out.get("timings"), finish=choice.get("finish_reason"))
    return choice["message"].get("content") or ""


LOAD_SECONDS = 1200           # a big model on an old disk takes minutes


@contextlib.contextmanager
def served(model: Path, threads: int, ctx: int = 2048):
    """The model running privately on a free port for its check (stopped after). Yields the port."""
    port = _free_port()
    from . import env
    log = env.folder() / "checks" / (model.stem + ".check.log")     # not beside the model: that can be anyone's folder
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as lf:
        p = subprocess.Popen([runtime.require("llama-server"), "-m", str(model), "--port", str(port), "--host", "127.0.0.1",
                              "-t", str(threads), "-c", str(ctx), "-np", "1"], stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    config.save_state(llib_check=[p.pid, os.getpid()])          # `tlav stop` and a new chat leave it alone
    try:
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"The model didn't start for its check (details in {log}).")
            try:
                with config.local_open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001 - still loading
                pass
            if time.time() - t0 > LOAD_SECONDS:
                raise RuntimeError(f"The model didn't finish loading for its check in {LOAD_SECONDS // 60} minutes (details in {log}).")
            time.sleep(0.5)
        _SERVING.update(pid=p.pid, load_seconds=round(time.time() - t0, 2))
        yield port
    finally:
        _SERVING.update(pid=None)
        config.save_state(llib_check=None)
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


def run(model: Path, quizzes: Dict[str, list], threads: int, tokens: int = 160, on_question=None,
        cases: Optional[List[dict]] = None, metrics: Optional[dict] = None) -> Tuple[Dict[str, Tuple[int, int]], List[str]]:
    """({skill: (right, asked)}, the answers to the held-out cases), from one start of the model.
    metrics: filled with each case's time, tokens and the engine's memory, for the held-out report."""
    _SERVING.update(pid=None, load_seconds=None)
    with served(model, threads, 4096 if cases else 2048) as port:   # held-out prompts can be long
        out = {}
        for skill, qs in quizzes.items():
            ok = 0
            for i, q in enumerate(qs):
                if on_question:
                    on_question(skill, i + 1, len(qs))
                ok += right(_ask(port, q[0], tokens), q[1], q[2] if len(q) > 2 else None)
            out[skill] = (ok, len(qs))
        answers, per = [], []
        peak, least_free = 0.0, None
        for i, c in enumerate(cases or []):
            if on_question:
                on_question("your prompts", i + 1, len(cases))
            _LAST.update(usage=None, timings=None, finish=None)
            t0 = time.time()
            try:
                answers.append(_ask(port, c["prompt"], int(c.get("max_tokens") or HELDOUT_TOKENS), system_for(c)))
                error = None
            except Exception as e:  # noqa: BLE001 - one case that fails (too long for the context...) is reported
                answers.append(f"{NO_ANSWER} {str(e)[:200]}]")
                error = str(e)[:200]
            secs = time.time() - t0
            usage, timings = _LAST["usage"] or {}, _LAST["timings"] or {}
            made = usage.get("completion_tokens")
            mem = _engine_memory()
            peak = max(peak, mem or 0.0)
            free = _free_ram()
            if free is not None:
                least_free = free if least_free is None else min(least_free, free)
            per.append({"seconds": round(secs, 3), "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": made,
                        "tokens_per_s": round(made / secs, 2) if made and secs > 0 else None,
                        "prompt_tps": _rate(timings.get("prompt_per_second")),
                        "generation_tps": _rate(timings.get("predicted_per_second")),
                        "capped": _LAST["finish"] == "length", "engine_memory_gb": mem, "free_ram_gb": free, "error": error})
        if metrics is not None:
            metrics.update(cases=per, peak_engine_memory_gb=round(peak, 3) if peak else None, min_free_ram_gb=least_free,
                           load_seconds=_SERVING.get("load_seconds"), threads=threads, ctx=4096 if cases else 2048,
                           temperature=0, seed=SEED)
        return out, answers


def _engine_memory() -> Optional[float]:
    """The checking engine's memory in GB now (best effort)."""
    pid = _SERVING.get("pid")
    if not pid:
        return None
    try:
        from ..server import memory_gb
        m = memory_gb(pid)
        return round((m.get("used") or 0.0) + (m.get("cache") or 0.0), 3) or None
    except Exception:  # noqa: BLE001
        return None


def _free_ram() -> Optional[float]:
    """The memory free on the computer now, in GB (best effort): little free makes every model slower."""
    try:
        from ..apps import free_ram_gb
        return free_ram_gb()[1] or None
    except Exception:  # noqa: BLE001
        return None


def _rate(v) -> Optional[float]:
    return round(float(v), 2) if isinstance(v, (int, float)) and v > 0 else None


def system_for(case: dict) -> Optional[str]:
    """What a case sends as its system message: its own system prompt, then its context fixture (plain
    text, or reference records in Tlav's format, guidance apart from data)."""
    from .. import refs
    parts = [case.get("system")]
    if case.get("context"):
        parts.append(case["context"])
    if case.get("references") is not None:
        parts += [refs.guidance_block(case["references"]), refs.block(case["references"])]
    return "\n\n".join(p for p in parts if p) or None


def score(model: Path, quizzes: Dict[str, list], threads: int, tokens: int = 160,
          on_question=None) -> Dict[str, Tuple[int, int]]:
    """{skill: (right, asked)} for a GGUF model, run privately on a free port and stopped after."""
    return run(model, quizzes, threads, tokens, on_question)[0]


# ------------------------------------------------------------------ your own held-out prompts

NO_ANSWER = "[no answer:"      # what stands in for the answer of a case that failed
HELDOUT_TOKENS = 384          # held-out answers are sentences, not one word: more room than the quiz
_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}")


def _patterns(v) -> List[str]:
    if v is None:
        return []
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]      # ("expect": 20 works too)


def load_heldout(path) -> dict:
    """Your own held-out prompts: {"name", "cases": [{id, prompt, system, rubric, expect, avoid}]}.

    The file is JSON ({"cases": [...]} or a list of cases) or JSON Lines (one case a line). A case needs a
    prompt; rubric (what a person checks), expect and avoid (regular expressions an answer must and must
    not contain, for a score without a person) are optional. {{name}} in a prompt is filled from the
    case's or the file's "vars"."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise RuntimeError(f"No held-out file at {path}.")
    text = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except ValueError:
        try:
            data = [json.loads(ln) for ln in text.split("\n") if ln.strip()]
        except ValueError as e:
            raise RuntimeError(f"{path.name} isn't JSON or JSON Lines ({e}).") from None
    if isinstance(data, dict) and "cases" not in data and "prompt" in data:
        data = [data]                       # JSON Lines with a single line, or just one case
    suite = data if isinstance(data, dict) else {"cases": data}
    if not isinstance(suite.get("cases") or [], list):
        raise RuntimeError(f"{path.name}: the cases must be a list.")
    shared = suite.get("vars") if isinstance(suite.get("vars"), dict) else {}
    cases, missing = [], []
    for i, c in enumerate(suite.get("cases") or []):
        if not isinstance(c, dict) or not isinstance(c.get("prompt"), str) or not c["prompt"].strip():
            raise RuntimeError(f"{path.name}: case {i + 1} has no prompt (each case needs \"prompt\": \"...\").")
        values = dict(shared, **(c.get("vars") if isinstance(c.get("vars"), dict) else {}))
        cid = str(c.get("id") or f"case-{i + 1}")
        gaps = [k for k in _PLACEHOLDER.findall(c["prompt"]) if k not in values]
        if gaps:
            missing.append(f"{cid} ({', '.join('{{' + g + '}}' for g in gaps)})")
        prompt = _PLACEHOLDER.sub(lambda m: str(values.get(m.group(1), m.group(0))), c["prompt"])
        rubric = _patterns(c.get("rubric"))
        # what would only fail once every model had answered is said now
        if c.get("system") is not None and not isinstance(c["system"], str):
            raise RuntimeError(f"{path.name}: case {cid}: system must be text.")
        most = c.get("max_tokens")
        if most is not None and (isinstance(most, bool) or not isinstance(most, int) or most < 1):
            raise RuntimeError(f"{path.name}: case {cid}: max_tokens must be a whole number, 1 or more (got {most!r}).")
        for pat in _patterns(c.get("expect")) + _patterns(c.get("avoid")):
            try:
                re.compile(pat)
            except re.error as e:
                raise RuntimeError(f"{path.name}: case {cid} has a pattern that isn't a valid regular expression: "
                                   f"{pat!r} ({e}).") from None
        case = {"id": cid, "prompt": prompt, "system": c.get("system"),
                "rubric": rubric,
                "expect": _patterns(c.get("expect")), "avoid": _patterns(c.get("avoid")),
                "max_tokens": c.get("max_tokens")}
        case.update(_fixture(path, cid, c, suite))
        cases.append(case)
    if missing:
        raise RuntimeError(f"{path.name}: these prompts have a {{{{name}}}} with no value, so they can't be asked as "
                           f"written: {'; '.join(missing)}. Give the values in \"vars\" (for the whole file or the case).")
    if not cases:
        raise RuntimeError(f"{path.name} has no cases.")
    return {"name": str(suite.get("suite") or suite.get("name") or path.stem), "cases": cases}


def _fixture(path: Path, cid: str, c: dict, suite: dict) -> dict:
    """A case's context fixture: "context" (text, or "context_file"), and "references" (records, or
    "references_file", in Tlav's reference format). Files are read relative to the held-out file, and
    a fixture shared by every case can sit at the top of the file."""
    from .. import refs
    out = {}
    c, suite = (dict(x, references=x["retrieval"]) if x.get("retrieval") is not None and x.get("references") is None
                else x for x in (c, suite))           # "retrieval": what a lookup returned, same as "references"

    def pick(*keys):                 # a case's own fixture wins over the file's shared one
        src = c if any(c.get(k) is not None for k in keys) else suite
        return [src.get(k) for k in keys]
    text, context_file = pick("context", "context_file")
    data, references_file = pick("references", "references_file")
    if context_file:
        f = (path.parent / str(context_file)).expanduser()
        if not f.is_file():
            raise RuntimeError(f"{path.name}: case {cid}: no context file at {f}.")
        text = f.read_text(encoding="utf-8-sig")
        out["context_file"] = str(f)
    if text:
        out["context"] = str(text)
    if references_file:
        f = (path.parent / str(references_file)).expanduser()
        try:
            out["references"] = refs.load(f)
        except RuntimeError as e:
            raise RuntimeError(f"{path.name}: case {cid}: {e}") from None
        out["references_file"] = str(f)
    elif data is not None:
        try:
            out["references"] = refs.normalise(data)
        except ValueError as e:
            raise RuntimeError(f"{path.name}: case {cid}: references: {e}") from None
    return out


def case_right(case: dict, reply: str) -> Optional[bool]:
    """True/False when the case says what a right answer contains; None when only a person can tell."""
    if not case.get("expect") and not case.get("avoid"):
        return None
    text = _answer(reply)
    if not text or text.startswith(NO_ANSWER):
        return False                # saying nothing isn't a right answer, whatever it managed to avoid
    return (all(re.search(p, text, re.I) for p in case["expect"])
            and not any(re.search(p, text, re.I) for p in case["avoid"]))


def heldout_scores(cases: List[dict], answers: List[str]) -> Optional[Tuple[int, int]]:
    """(right, scored) over the cases that can be scored without a person; None when none can."""
    marks = [case_right(c, a) for c, a in zip(cases, answers)]
    scored = [m for m in marks if m is not None]
    return (sum(scored), len(scored)) if scored else None


REPORT_SCHEMA = "tlav.heldout-report/1"


def heldout_report(suite: dict, runs: List[tuple], folder: Path) -> Path:
    """Write the answers side by side (heldout-report.md, and heldout-report.json for programs). Returns the .md.

    runs: (label, answers) or (label, answers, info), info = {"model": what the file is (apps.describe),
    "metrics": what run() measured}. The JSON (REPORT_SCHEMA) holds everything needed to ask again the
    same way and compare: Tlav's and the engine's versions, the computer, the settings, each model's
    fingerprint, the exact messages each case sent, and each answer's time, tokens and memory."""
    folder.mkdir(parents=True, exist_ok=True)
    runs = [r if len(r) == 3 else (r[0], r[1], {}) for r in runs]
    out = {"schema": REPORT_SCHEMA, "suite": suite["name"], "made": time.strftime("%Y-%m-%d %H:%M"),
           "models": [label for label, _, _ in runs], **_report_meta(runs), "cases": []}
    md = [f"# Held-out check: {suite['name']}", "",
          "The same prompts, asked to each model. None of them were in the training examples.", ""]
    for label, answers, info in runs:
        sc = heldout_scores(suite["cases"], answers)
        if sc:
            md.append(f"- **{label}**: {sc[0]}/{sc[1]} scored automatically (cases with expect/avoid)")
        out.setdefault("scores", {})[label] = {"right": sc[0], "scored": sc[1]} if sc else None
    checks = sum(len(c["rubric"]) for c in suite["cases"])
    if checks and any(heldout_scores(suite["cases"], a) is None for _, a, _ in runs):
        md.append(f"- Cases without expect/avoid are for you to score: {checks} rubric checks per model. "
                  f"`tlav llib check --score {folder / 'heldout-report.json'}` asks them one at a time and adds the totals.")
    md.append("")
    for i, c in enumerate(suite["cases"]):
        system = system_for(c)
        row = {"id": c["id"], "prompt": c["prompt"], "rubric": c["rubric"], "expect": c.get("expect") or [],
               "avoid": c.get("avoid") or [], "max_tokens": int(c.get("max_tokens") or HELDOUT_TOKENS),
               "messages": ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": c["prompt"]}],
               "fixture": {k: c[k] for k in ("context_file", "references_file") if c.get(k)} or None, "answers": {}}
        if c.get("references") is not None:
            from .. import refs
            row["fixture"] = dict(row["fixture"] or {}, references=refs.summary(c["references"]))
        md += [f"## {c['id']}", "", "**Prompt**", "", _quote(c["prompt"]), ""]
        if c["rubric"]:
            md += ["**Check by hand**", ""] + [f"- [ ] {r}" for r in c["rubric"]] + [""]
        for label, answers, info in runs:
            a = answers[i] if i < len(answers) else ""
            mark = case_right(c, a)
            m = ((info.get("metrics") or {}).get("cases") or [])
            row["answers"][label] = dict({"text": a, "right": mark}, **(m[i] if i < len(m) else {}))
            verdict = "" if mark is None else (" (right)" if mark else " (wrong)")
            if row["answers"][label].get("capped"):
                verdict += f" (cut off at {row['max_tokens']} tokens: raise max_tokens to see the rest)"
            md += [f"**{label}**{verdict}", "", _quote(_answer(a) or "(empty)"), ""]
        out["cases"].append(row)
    (folder / "heldout-report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    path = folder / "heldout-report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def score_by_hand(path: Path, ask) -> Dict[str, Tuple[int, int]]:
    """Go through a report's rubric checks with a person: ask(case_id, model, rubric line, answer) -> True,
    False or None (skip). The marks and each model's total go into the report's JSON (rubric_marks,
    hand_scores) and a line per model into its .md. Returns {model: (passed, marked)}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"{Path(path).name} isn't a Tlav held-out report.")
    if data.get("schema", REPORT_SCHEMA) != REPORT_SCHEMA and not str(data.get("schema", "")).startswith("tlav.heldout-report/"):
        raise RuntimeError(f"{Path(path).name} isn't a Tlav held-out report.")
    totals: Dict[str, List[int]] = {}
    stopped = False
    for c in data.get("cases") or []:
        for label, a in (c.get("answers") or {}).items():
            marks = a.get("rubric_marks") or [None] * len(c.get("rubric") or [])
            for i, line in enumerate(c.get("rubric") or []):
                if i < len(marks) and marks[i] is None and not stopped:
                    try:
                        marks[i] = ask(c["id"], label, line, _answer(a.get("text") or ""))
                    except (KeyboardInterrupt, EOFError):
                        stopped = True          # enough for now: what was marked so far is kept
                if i < len(marks) and marks[i] is not None:
                    t = totals.setdefault(label, [0, 0])
                    t[0] += bool(marks[i])
                    t[1] += 1
            a["rubric_marks"] = marks
    data["hand_scores"] = {k: {"passed": v[0], "marked": v[1]} for k, v in totals.items()}
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")
    md = Path(path).with_suffix(".md")
    if md.exists():
        text = md.read_text(encoding="utf-8").split("\n\n## Scored by hand")[0]
        lines = [f"- **{k}**: {v[0]}/{v[1]} rubric checks passed" for k, v in totals.items()]
        md.write_text(text + "\n\n## Scored by hand\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return {k: (v[0], v[1]) for k, v in totals.items()}


def _report_meta(runs: List[tuple]) -> dict:
    """Versions, computer, settings and each model's identity: what makes a report comparable later."""
    from .. import __version__
    meta = {"tlav_version": __version__, "engine": runtime.llama_tag()}
    try:
        from ..hardware import detect
        hw = detect()
        meta["computer"] = {"os": hw.os_name, "arch": hw.arch, "cpu": hw.cpu_model, "cores": hw.physical_cores,
                            "ram_gb": hw.ram_total_gb, "gpu": hw.gpu_name or None}
    except Exception:  # noqa: BLE001
        pass
    settings = next(((info.get("metrics") or {}) for _, _, info in runs if info.get("metrics")), {})
    meta["settings"] = {k: settings.get(k) for k in ("threads", "ctx", "temperature", "seed")} if settings else \
        {"temperature": 0, "seed": SEED}
    meta["model_info"] = {label: dict(info.get("model") or {}, load_seconds=(info.get("metrics") or {}).get("load_seconds"),
                                      peak_engine_memory_gb=(info.get("metrics") or {}).get("peak_engine_memory_gb"),
                                      min_free_ram_gb=(info.get("metrics") or {}).get("min_free_ram_gb"))
                          for label, _, info in runs}
    return meta


def _quote(text: str) -> str:
    return "\n".join("> " + ln if ln else ">" for ln in text.splitlines()) or ">"


def table(rows: List[Tuple[str, Dict[str, Tuple[int, int]]]]) -> List[str]:
    """Lines comparing models skill by skill: '  maths      2/6   5/6'."""
    skills = list(rows[0][1]) if rows else []
    first = max([12] + [len(s) + 2 for s in skills])
    names = [name[:18] for name, _ in rows]
    if len(set(names)) < len(names):          # long names that only differ further on: whole
        names = [name for name, _ in rows]
    wide = [max(20, len(n) + 2) for n in names]
    lines = ["  " + "skill".ljust(first) + "".join(n.ljust(w) for n, w in zip(names, wide))]
    for s in skills:
        lines.append("  " + s.ljust(first) + "".join((f"{r[s][0]}/{r[s][1]}" if s in r else "-").ljust(w)
                                                     for (_, r), w in zip(rows, wide)))
    return lines


def best_note(before: Optional[Dict[str, Tuple[int, int]]], after: Dict[str, Tuple[int, int]]) -> str:
    """One honest line: what got better and what got worse."""
    if not before:
        return ""
    up = [s for s in after if s in before and after[s][0] > before[s][0]]
    down = [s for s in after if s in before and after[s][0] < before[s][0]]
    parts = []
    if up:
        parts.append("better at " + ", ".join(up))
    if down:
        parts.append("worse at " + ", ".join(down))
    return ("It got " + " and ".join(parts) + ".") if parts else "No difference these questions can show."


def cant_tell(before: Optional[Dict[str, Tuple[int, int]]], after: Dict[str, Tuple[int, int]]) -> bool:
    """Both models got every question right: these questions can't show what changed (a pilot run scored
    4/4 before and after while its own checks fell from 8/13 to 2/13)."""
    return bool(before) and all(before.get(k) == v and v[0] == v[1] for k, v in after.items())


CANT_TELL = ("Both got every question right, so these questions can't show what changed. Check it on prompts like "
             "your real use, kept out of training:  --heldout FILE")
