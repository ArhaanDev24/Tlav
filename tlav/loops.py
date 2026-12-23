"""Noticing that a model is stuck repeating itself, while it writes.

Small models can fall into a loop: the same sentence, or the same ten list entries, until the answer's length limit.
`find` looks at what was written so far and says where the repeating started, so the chats can stop there and carry on
from just before it. It is strict on purpose: a chorus, a table, a times table or code with alike lines is not a loop.
The web chat has the same rules in JavaScript (tlav/web/index.html); tests/loops.json holds both to the same answers.
"""

import re
from typing import Optional

LOOK_BACK = 6000                 # letters at the end that are looked at
ASKED = re.compile(r"\brepeat|\brepetition|\b\d+ ?(?:times|copies|veces|fois|mal|volte|vezes|kali|kez|raz[ay]?|раза?|lần)\b|\b(?:ten|twenty|thirty|forty|fifty|sixty|hundred|thousand) times\b"
                   r"|\d ?(?:बार|次|遍|回|번|ครั้ง|مرة)|\bover and over\b|\btimes in a row\b|\bchant\b|\bmantra\b", re.I)
_LEAD = re.compile(r"^\s*(?:[-*+•]\s+|\(?\d{1,4}[.):]\s*|\|\s*\d{1,4}\s*\|)?\s*")


def _in_code(text: str) -> bool:
    return text.count("```") % 2 == 1


def _lines(text: str, base: int, code: bool) -> Optional[int]:
    """Whole lines going round: 21. Dog 22. Cat 23. Cow 24. Dog 25. Cat 26. Cow... (the numbers may go up)."""
    rows, at = [], base
    for raw in text.split("\n")[:-1]:                 # (the last line isn't finished yet)
        key = " ".join(_LEAD.sub("", raw).lower().split())
        at += len(raw) + 1
        if key:
            rows.append((key, at))
    keys = [k for k, _ in rows]
    n = len(keys)
    for size in range(1, min(40, n // 3) + 1):
        times = 6 if size == 1 else 4 if size < 4 else 3
        times += 4 if code else 0
        letters = sum(len(re.sub(r"[\W\d_]+", "", k)) for k in keys[-size:])
        if letters < 12 * size:                       # "1. True 2. True", a table's "Pass": alike by nature, up to a point
            times = max(times, -(-16 // size))
        if n < size * times:
            continue
        cycle = keys[-size:]
        if any(keys[-size * (t + 1):n - size * t] != cycle for t in range(1, times)):
            continue
        if letters < 2 * size:                        # rules, brackets, numbers: not words
            continue
        start = n - size * times
        while start >= size and keys[start - size:start] == cycle:
            start -= size
        while start > 0 and keys[start - 1] == keys[start - 1 + size]:           # it may have begun mid-cycle
            start -= 1
        return rows[start + size - 1][1]
    return None


def _run(text: str, base: int, code: bool) -> Optional[int]:
    """The same stretch of words again and again on one line, or over several."""
    n = len(text)
    need = 900 if code else 240
    for size in range(2, min(600, n // 3) + 1):
        if text[-1] != text[-1 - size] or text[-size:] != text[-2 * size:-size]:
            continue
        part = text[-size:]
        if len(re.sub(r"[\W\d_]+", "", part)) < max(2, size // 4):               # "-----", "0, 0, 0, ", a table's edge
            continue
        times = max(3, -(-need // size))
        if n < size * times or part * times != text[-size * times:]:
            continue
        start = n - size * times
        while start > 0 and text[start - 1] == text[start - 1 + size]:
            start -= 1
        return base + start + size
    return None


def find(text: str) -> Optional[int]:
    """Where to cut `text` when its end goes round in circles: after the first time round. None: it doesn't."""
    if len(text) < 120:
        return None
    base = max(0, len(text) - LOOK_BACK)
    tail, code = text[base:], _in_code(text)
    cuts = [c for c in (_lines(tail, base, code), _run(tail, base, code)) if c is not None]
    return min(cuts) if cuts else None


def asked_for(question: str) -> bool:
    """The person asked for a repetition ("write it 50 times"): then it isn't a fault."""
    return bool(ASKED.search(question or ""))


# From the place where it got stuck, and only from there, the model is asked to vary. Measured on 12 real loops of three
# small models: carrying on with the usual settings looped again in 8, the engine's own guard (DRY) at its usual
# strength in 7, this in none.
UNSTICK = {"temperature": 1.0, "dry_multiplier": 1.5, "dry_base": 1.75, "dry_allowed_length": 2, "dry_penalty_last_n": 2048,
           "repeat_penalty": 1.15, "repeat_last_n": 512}
TRIES = 2                        # stuck again after that: the answer ends there, clean
EVERY = 12                       # pieces between two looks
