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
import re
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .. import runtime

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


def _ask(port: int, q: str, tokens: int, system: Optional[str] = None) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
    body = json.dumps({"messages": messages, "temperature": 0, "max_tokens": tokens,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"].get("content") or ""


@contextlib.contextmanager
def served(model: Path, threads: int, ctx: int = 2048):
    """The model running privately on a free port for its check (stopped after). Yields the port."""
    port = _free_port()
    log = model.parent / (model.stem + ".check.log")
    with open(log, "w") as lf:
        p = subprocess.Popen([runtime.require("llama-server"), "-m", str(model), "--port", str(port), "--host", "127.0.0.1",
                              "-t", str(threads), "-c", str(ctx), "-np", "1"], stdout=lf, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            if p.poll() is not None:
                raise RuntimeError(f"The model didn't start for its check (details in {log}).")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001 - still loading
                time.sleep(0.5)
        yield port
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


def run(model: Path, quizzes: Dict[str, list], threads: int, tokens: int = 160, on_question=None,
        cases: Optional[List[dict]] = None) -> Tuple[Dict[str, Tuple[int, int]], List[str]]:
    """({skill: (right, asked)}, the answers to the held-out cases), from one start of the model."""
    with served(model, threads, 4096 if cases else 2048) as port:   # held-out prompts can be long
        out = {}
        for skill, qs in quizzes.items():
            ok = 0
            for i, q in enumerate(qs):
                if on_question:
                    on_question(skill, i + 1, len(qs))
                ok += right(_ask(port, q[0], tokens), q[1], q[2] if len(q) > 2 else None)
            out[skill] = (ok, len(qs))
        answers = []
        for i, c in enumerate(cases or []):
            if on_question:
                on_question("your prompts", i + 1, len(cases))
            try:
                answers.append(_ask(port, c["prompt"], int(c.get("max_tokens") or HELDOUT_TOKENS), c.get("system")))
            except Exception as e:  # noqa: BLE001 - one case that fails (too long for the context...) is reported
                answers.append(f"[no answer: {str(e)[:200]}]")
        return out, answers


def score(model: Path, quizzes: Dict[str, list], threads: int, tokens: int = 160,
          on_question=None) -> Dict[str, Tuple[int, int]]:
    """{skill: (right, asked)} for a GGUF model, run privately on a free port and stopped after."""
    return run(model, quizzes, threads, tokens, on_question)[0]


# ------------------------------------------------------------------ your own held-out prompts

HELDOUT_TOKENS = 384          # held-out answers are sentences, not one word: more room than the quiz
_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.-]+)\s*\}\}")


def _patterns(v) -> List[str]:
    if v is None:
        return []
    return [v] if isinstance(v, str) else [str(x) for x in v]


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
            data = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        except ValueError as e:
            raise RuntimeError(f"{path.name} isn't JSON or JSON Lines ({e}).") from None
    suite = data if isinstance(data, dict) else {"cases": data}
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
        rubric = c.get("rubric") or []
        for pat in _patterns(c.get("expect")) + _patterns(c.get("avoid")):
            try:
                re.compile(pat)
            except re.error as e:
                raise RuntimeError(f"{path.name}: case {cid} has a pattern that isn't a valid regular expression: "
                                   f"{pat!r} ({e}).") from None
        cases.append({"id": cid, "prompt": prompt, "system": c.get("system"),
                      "rubric": [rubric] if isinstance(rubric, str) else [str(r) for r in rubric],
                      "expect": _patterns(c.get("expect")), "avoid": _patterns(c.get("avoid")),
                      "max_tokens": c.get("max_tokens")})
    if missing:
        raise RuntimeError(f"{path.name}: these prompts have a {{{{name}}}} with no value, so they can't be asked as "
                           f"written: {'; '.join(missing)}. Give the values in \"vars\" (for the whole file or the case).")
    if not cases:
        raise RuntimeError(f"{path.name} has no cases.")
    return {"name": str(suite.get("suite") or suite.get("name") or path.stem), "cases": cases}


def case_right(case: dict, reply: str) -> Optional[bool]:
    """True/False when the case says what a right answer contains; None when only a person can tell."""
    if not case.get("expect") and not case.get("avoid"):
        return None
    text = _answer(reply)
    return (all(re.search(p, text, re.I) for p in case["expect"])
            and not any(re.search(p, text, re.I) for p in case["avoid"]))


def heldout_scores(cases: List[dict], answers: List[str]) -> Optional[Tuple[int, int]]:
    """(right, scored) over the cases that can be scored without a person; None when none can."""
    marks = [case_right(c, a) for c, a in zip(cases, answers)]
    scored = [m for m in marks if m is not None]
    return (sum(scored), len(scored)) if scored else None


def heldout_report(suite: dict, runs: List[Tuple[str, List[str]]], folder: Path) -> Path:
    """Write the answers side by side (heldout-report.md, and .json for programs). Returns the .md."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {"suite": suite["name"], "made": time.strftime("%Y-%m-%d %H:%M"), "models": [label for label, _ in runs],
           "cases": []}
    md = [f"# Held-out check: {suite['name']}", "",
          "The same prompts, asked to each model. None of them were in the training examples.", ""]
    for label, answers in runs:
        sc = heldout_scores(suite["cases"], answers)
        if sc:
            md.append(f"- **{label}**: {sc[0]}/{sc[1]} scored automatically (cases with expect/avoid)")
    md.append("")
    for i, c in enumerate(suite["cases"]):
        row = {"id": c["id"], "prompt": c["prompt"], "rubric": c["rubric"], "answers": {}}
        md += [f"## {c['id']}", "", "**Prompt**", "", _quote(c["prompt"]), ""]
        if c["rubric"]:
            md += ["**Check by hand**", ""] + [f"- [ ] {r}" for r in c["rubric"]] + [""]
        for label, answers in runs:
            a = answers[i] if i < len(answers) else ""
            mark = case_right(c, a)
            row["answers"][label] = {"text": a, "right": mark}
            verdict = "" if mark is None else (" (right)" if mark else " (wrong)")
            md += [f"**{label}**{verdict}", "", _quote(_answer(a) or "(empty)"), ""]
        out["cases"].append(row)
    (folder / "heldout-report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    path = folder / "heldout-report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def _quote(text: str) -> str:
    return "\n".join("> " + ln if ln else ">" for ln in text.splitlines()) or ">"


def table(rows: List[Tuple[str, Dict[str, Tuple[int, int]]]]) -> List[str]:
    """Lines comparing models skill by skill: '  maths      2/6   5/6'."""
    skills = list(rows[0][1]) if rows else []
    head = "  " + "skill".ljust(12) + "".join(name[:18].ljust(20) for name, _ in rows)
    lines = [head]
    for s in skills:
        lines.append("  " + s.ljust(12) + "".join(f"{r[s][0]}/{r[s][1]}".ljust(20) for _, r in rows if s in r))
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
