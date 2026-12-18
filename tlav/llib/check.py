"""LLIB's check: a short, fixed quiz per skill, asked to a model before and after, so a merged or
trained model is judged by numbers, not by a promise. Each question has one short right answer
that is looked for in the reply. Small on purpose (it runs on the person's own computer): it shows
big gains and losses, not fine differences.
"""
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
ALIASES = {"math": "maths", "mathematics": "maths", "coding": "code", "programming": "code", "medical": "medicine",
           "health": "medicine", "chemistry": "science", "physics": "science", "biology": "science"}


def quiz_for(skills: List[str]) -> Dict[str, List[Tuple[str, str]]]:
    """The quizzes for these skills, plus general knowledge (to see what a merge cost)."""
    out = {}
    for s in skills:
        k = ALIASES.get(s.lower(), s.lower())
        if k in QUIZ:
            out[k] = QUIZ[k]
    out["general"] = QUIZ["general"]
    return out


def right(reply: str, pattern: str) -> bool:
    """Right when the expected answer is in the reply's final answer (after any working out)."""
    text = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S | re.I).strip()
    tail = text[-200:]
    return bool(re.search(pattern, tail, re.I))


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _ask(port: int, q: str, tokens: int) -> str:
    body = json.dumps({"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": tokens,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"].get("content") or ""


def score(model: Path, quizzes: Dict[str, List[Tuple[str, str]]], threads: int, tokens: int = 160,
          on_question=None) -> Dict[str, Tuple[int, int]]:
    """{skill: (right, asked)} for a GGUF model, run privately on a free port and stopped after."""
    port = _free_port()
    log = model.parent / (model.stem + ".check.log")
    with open(log, "w") as lf:
        p = subprocess.Popen([runtime.require("llama-server"), "-m", str(model), "--port", str(port), "--host", "127.0.0.1",
                              "-t", str(threads), "-c", "2048", "-np", "1"], stdout=lf, stderr=subprocess.STDOUT)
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
        out = {}
        for skill, qs in quizzes.items():
            ok = 0
            for i, (q, pat) in enumerate(qs):
                if on_question:
                    on_question(skill, i + 1, len(qs))
                ok += right(_ask(port, q, tokens), pat)
            out[skill] = (ok, len(qs))
        return out
    finally:
        p.terminate()
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()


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
