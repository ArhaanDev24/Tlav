"""Values that go from one step to the next, and what a person means by them (numbers and dates as people write them).

A setting is plain text, a number, or a list of parts: words, and values an earlier step gave
(`{"step": "s2", "value": "amount"}`). Nothing here is a formula, and nothing is ever run as code.
"""

import datetime
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, List, Optional, Set


def is_ref(x: Any) -> bool:
    return isinstance(x, dict) and isinstance(x.get("step"), str) and isinstance(x.get("value"), str)


def refs(setting: Any) -> List[dict]:
    """Every value of another step that a setting uses, however deep (a table's columns, say)."""
    if is_ref(setting):
        return [setting]
    if isinstance(setting, dict):
        return [r for v in setting.values() for r in refs(v)]
    if isinstance(setting, (list, tuple)):
        return [r for v in setting for r in refs(v)]
    return []


def as_text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float) and v == int(v) and abs(v) < 1e15:
        return str(int(v))
    if isinstance(v, dict):
        return ", ".join(f"{k}: {as_text(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return "\n".join(as_text(x) for x in v)
    return str(v)


def fill(setting: Any, look: Callable[[dict], Any]) -> Any:
    """The setting with the other steps' values in it. One value alone keeps its kind (a list stays a list)."""
    if is_ref(setting):
        return look(setting)
    if isinstance(setting, dict):
        return {k: fill(v, look) for k, v in setting.items()}
    if isinstance(setting, list):
        if any(is_ref(p) for p in setting) and all(isinstance(p, str) or is_ref(p) for p in setting):
            parts = [p for p in setting if p != ""]
            return look(parts[0]) if len(parts) == 1 else "".join(p if isinstance(p, str) else as_text(look(p)) for p in parts)
        return [fill(v, look) for v in setting]
    return setting


# ------------------------------------------------------------------ numbers

_NUM = re.compile(r"[-+\u2212(]?\s*\d(?:[\d.,'\u2019\u00a0\u202f\u2009 ]*\d)?")
_SIGNS = r"[€$£¥₹₽₺₩%\s.:]{0,6}"
_AROUND = re.compile("^" + _SIGNS + r"(?:[^\W\d_]{1,5})?" + _SIGNS + "$")       # what may stand beside a number: €, EUR, Rs., %, kWh


def _digits(s: str) -> str:
    """Digits of any script as 0-9 (٣, ३...)."""
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() and unicodedata.digit(c, None) is not None else c for c in s)


_GAP = r"[\s'\u2019\u00a0\u202f\u2009]"


def _read(num: str) -> Set[Decimal]:
    minus = num[0] in "-\u2212("
    s = num.lstrip("-+\u2212( ")
    if re.search(_GAP, s):                                # 1 842,00: the gaps must stand where thousands do
        if not re.match(r"^\d{1,3}(?:" + _GAP + r"\d{3})+(?:[.,]\d+)?$", s):
            return set()
        s = re.sub(_GAP, "", s)
    dots, commas = s.count("."), s.count(",")

    def grouped(t: str, sep: str) -> bool:
        g = t.split(sep)
        return 1 <= len(g[0]) <= 3 and g[0] != "0" and len(g[-1]) == 3 and all(len(x) in (2, 3) for x in g[1:-1])

    found: List[str] = []
    if dots and commas:
        dec = "." if s.rfind(".") > s.rfind(",") else ","
        sep = "," if dec == "." else "."
        whole, _, rest = s.rpartition(dec)
        if dec not in whole and grouped(whole, sep):
            found = [whole.replace(sep, "") + "." + rest]
    elif dots or commas:
        sep = "." if dots else ","
        if dots + commas > 1:
            found = [s.replace(sep, "")] if grouped(s, sep) else []
        else:
            found = [s.replace(sep, ".")]                 # 184.20 / 184,20
            if grouped(s, sep):
                found.append(s.replace(sep, ""))          # 1.842: one thousand, or one point eight? Both are possible
    else:
        found = [s]
    out = set()
    for f in found:
        try:
            out.add(-Decimal(f) if minus else Decimal(f))
        except InvalidOperation:
            pass
    return out


def numbers(v: Any) -> Set[Decimal]:
    """What number a text can mean. Empty: it isn't one. Two: it can be read in two ways (1.842)."""
    if isinstance(v, bool) or v is None:
        return set()
    if isinstance(v, (int, float, Decimal)):
        d = Decimal(str(v))
        return {d} if d.is_finite() else set()
    s = _digits(str(v)).strip()
    if len(s) > 80:
        return set()
    m = _NUM.search(s)
    if not m or not _AROUND.match(s[:m.start()]) or not _AROUND.match(s[m.end():].lstrip(")")):
        return set()
    return _read(m.group(0))


def number(v: Any) -> Optional[Decimal]:
    """The number, when there is only one way to read it."""
    got = numbers(v)
    return got.pop() if len(got) == 1 else None


def numbers_in(text: str) -> List[tuple]:
    """Every number in a text: (as written, what it can mean)."""
    out = []
    for m in re.finditer(r"(?<![\w.,])[-\u2212]?\d+(?:[.,'\u2019\u00a0\u202f\u2009 ]\d+)*", _digits(text)):
        raw = m.group(0)
        # "2026 184.20" is two numbers. "1 842,00" is one, and its end alone (842,00) must not count as found
        for part in [raw] if _read(raw) else re.split(r"[\u00a0\u202f\u2009 ]", raw):
            if part and _read(part):
                out.append((part, _read(part)))
    return out


# ------------------------------------------------------------------ dates

_MONTHS = {}
for _i, _names in enumerate((
        "january januar janvier enero gennaio janeiro januari jan ene gen", "february februar février fevrier febrero febbraio fevereiro februari feb fév fev",
        "march märz maerz mars marzo março marco maart mar mrz mär mrt", "april avril abril aprile apr avr abr", "may mai mayo maggio maio mei mag",
        "june juni juin junio giugno junho jun giu", "july juli juillet julio luglio julho jul juil lug", "august août aout agosto augustus aug ago",
        "september septembre septiembre settembre setembro sep sept set", "october oktober octobre octubre ottobre outubro oct okt ott out",
        "november novembre noviembre novembro nov", "december dezember décembre decembre diciembre dicembre dezembro dec dez déc dic"), 1):
    for _n in _names.split():
        _MONTHS[_n] = _i
_DATE = re.compile(r"(?P<y1>\d{4})\s?[-/.年]\s?(?P<m1>\d{1,2})\s?[-/.月]\s?(?P<d1>\d{1,2})(?!\d)"
                   r"|(?<!\d)(?P<a>\d{1,2})\s?(?P<sep>[-/.])\s?(?P<b>\d{1,2})\s?(?P=sep)\s?(?P<y2>\d{4}|\d{2})(?!\d)"
                   r"|(?<!\d)(?P<d3>\d{1,2})(?:st|nd|rd|th|er|º|°)?[.\s-]*(?:de\s+)?(?P<n3>[^\W\d_]{3,10})\.?[\s,-]*(?:de\s+)?(?P<y3>\d{4}|\d{2})(?!\d)"
                   r"|(?P<n4>[^\W\d_]{3,10})\.?\s+(?P<d4>\d{1,2})(?:st|nd|rd|th)?[\s,]+(?P<y4>\d{4})", re.I)


def _day(y: str, m: int, d: int) -> Set[datetime.date]:
    try:
        return {datetime.date(int(y) + (2000 if len(y) == 2 else 0), m, d)}
    except ValueError:
        return set()


def dates_in(text: str) -> List[tuple]:
    """Every date in a text: (as written, the days it can mean). 03/04/2026 can mean two."""
    out = []
    for m in _DATE.finditer(_digits(text)):
        g = m.groupdict()
        if g["y1"]:
            got = _day(g["y1"], int(g["m1"]), int(g["d1"]))
        elif g["a"]:
            a, b, y = int(g["a"]), int(g["b"]), g["y2"]
            got = _day(y, b, a) | (_day(y, a, b) if g["sep"] != "." else set())
        else:
            name, d, y = (g["n3"], g["d3"], g["y3"]) if g["n3"] else (g["n4"], g["d4"], g["y4"])
            month = _MONTHS.get(name.lower())
            got = _day(y, month, int(d)) if month else set()
        if got:
            out.append((m.group(0).strip(), got))
    return out


def dates(v: Any) -> Set[datetime.date]:
    """The days a text can mean, when it's a date and nothing more."""
    s = str(v or "").strip()
    got = dates_in(s) if len(s) <= 60 else []
    if len(got) != 1:
        return set()
    rest = _digits(s).replace(got[0][0], "", 1)
    return got[0][1] if len(re.sub(r"[\W\d_]|(?i:mon|tue|wed|thu|fri|sat|sun|day|t|z|am|pm|uhr)", "", rest)) <= 6 else set()


# ------------------------------------------------------------------ comparing

HOWS = {"is": "is", "not": "is not", "has": "contains", "hasnt": "doesn't contain", "over": "is over", "under": "is under",
        "before": "is before", "after": "is after", "empty": "is empty", "full": "isn't empty"}


class Unclear(ValueError):
    """It can be read in two ways, and the answer depends on which."""


def plain(v: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", as_text(v)).casefold().split())


def compare(a: Any, how: str, b: Any = None) -> bool:
    if how in ("empty", "full"):
        return (not a if isinstance(a, (list, dict)) else as_text(a).strip() == "") == (how == "empty")
    if how in ("has", "hasnt"):
        if not plain(b):
            raise ValueError("There's nothing to look for: the second value is empty.")
        return (any(plain(x) == plain(b) for x in a) if isinstance(a, list) else plain(b) in plain(a)) == (how == "has")
    if how in ("is", "not"):
        if plain(a) == plain(b):
            return how == "is"
        xs, ys = (numbers(a), numbers(b)) if numbers(a) and numbers(b) else (dates(a), dates(b))
        got = {x == y for x in xs for y in ys} or {False}
        if len(got) > 1:
            raise Unclear(f"\u201c{as_text(a)}\u201d can be read in two ways.")
        return got.pop() == (how == "is")
    days = how in ("before", "after")
    if how not in ("over", "under", "before", "after"):
        raise ValueError("Tlav doesn't know this comparison.")
    xs, ys = (dates(a), dates(b)) if days else (numbers(a), numbers(b))
    for v, got in ((a, xs), (b, ys)):
        if not got:
            raise ValueError(f"\u201c{as_text(v)[:60]}\u201d isn't a {'date' if days else 'number'}." if as_text(v).strip() else f"The {'date' if days else 'number'} is empty.")
    said = {(x > y) if how in ("over", "after") else (x < y) for x in xs for y in ys}
    if len(said) > 1:
        raise Unclear(f"\u201c{as_text(a if len(xs) > 1 else b)}\u201d can be read in two ways.")
    return said.pop()
