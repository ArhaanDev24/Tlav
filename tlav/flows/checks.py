"""Is a result right? The checks a person can add to a step, in their own words."""

from typing import Any, Callable, List, Optional

from . import values

WHATS = {"full": "isn't empty", "number": "is a number", "date": "is a date", "words": "is one of these words", "rows": "has at least this many", "new": "is different from last time"}


class Said:
    """One check and what came out."""

    def __init__(self, ok: bool, words: str, value: str = "", suggest: Optional[List[str]] = None):
        self.ok, self.words, self.value, self.suggest = ok, words, value, suggest or []

    def row(self) -> dict:
        return dict({"ok": self.ok, "words": self.words, "value": self.value}, **({"suggest": self.suggest} if self.suggest else {}))


def problem(c: dict) -> Optional[str]:
    """Why a check can't be used as it's set up."""
    if not isinstance(c, dict) or c.get("what") not in WHATS or not isinstance(c.get("value"), str):
        return "A check isn't complete."
    if c["what"] == "words" and not [w for w in c.get("words") or [] if str(w).strip()]:
        return "A check has no words to compare with."
    for k in ("min", "max", "n"):
        if c.get(k) not in (None, "") and values.number(c[k]) is None:
            return "A check needs a number."
    return None


def one(c: dict, out: dict, names: Callable[[str], str], last: Callable[[str], Any]) -> Said:
    what, key = c["what"], c["value"]
    v, name = out.get(key), names(key)
    text = values.as_text(v).strip()

    def say(ok: bool, good: str, bad: str) -> Said:
        return Said(ok, f"{name} {good if ok else bad}", key)
    if what == "full":
        return say(bool(v) if isinstance(v, (list, dict)) else bool(text), "isn't empty", "is empty")
    if what == "number":
        got = values.numbers(v)
        if not got:
            return say(False, "", "isn't a number" if text else "is empty")
        lo, hi = values.number(c.get("min")), values.number(c.get("max"))
        inside = {(lo is None or x >= lo) and (hi is None or x <= hi) for x in got}
        if len(inside) > 1:
            return say(False, "", "can be read as two numbers")
        return say(inside.pop(), "is a number" + (" in the range" if lo is not None or hi is not None else ""), "is outside the range")
    if what == "date":
        return say(bool(values.dates(v)), "is a real date", "isn't a date" if text else "is empty")
    if what == "words":
        return say(values.plain(v) in {values.plain(w) for w in c["words"]}, "is one of the words", "isn't one of the words")
    if what == "rows":
        n = int(values.number(c.get("n")) or 1)
        have = len(v) if isinstance(v, (list, dict)) else (1 if text else 0)
        return say(have >= n, f"has {have}", f"has {have}, not {n}")
    before = last(key)
    return say(before is None or values.plain(before) != values.plain(v), "is new" if before is None else "is different from last time", "is the same as last time")


def all_of(cs: List[dict], out: dict, names: Callable[[str], str], last: Callable[[str], Any]) -> List[Said]:
    return [one(c, out, names, last) for c in cs or []]
