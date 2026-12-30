"""What starts a workflow by itself: the clock, a new file in a folder, a web page that changed.

`tick()` looks at all of them once. What was seen last is saved in the same moment as the run it started, so nothing
starts twice and nothing gets lost, also when the computer goes off in between.
"""

import datetime
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import store, values
from .checks import Said
from .engine import Engine, Plan, Refused
from .steps import KINDS, Done, Kind, field

GRACE = 600                     # so late (seconds) is still in time: a computer that was busy, or just woke up
QUIET = 3.0                     # a file must stay the same for so long before it counts as finished
UNFINISHED = re.compile(r"(?i)^(\.|~\$)|\.(part|partial|crdownload|download|tmp|opdownload|!ut|aria2|filepart)$")
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ------------------------------------------------------------------ the clock

def _hours(s: Any) -> Optional[Tuple[int, int]]:
    m = re.match(r"^\s*(\d{1,2})[:.](\d{2})\s*$", str(s or ""))
    return (int(m.group(1)), int(m.group(2))) if m and int(m.group(1)) < 24 and int(m.group(2)) < 60 else None


def slots(set_: dict, after: float, until: float, base: float = 0.0) -> List[float]:
    """Every moment in (after, until] when it should start, at most the last 400 days of them."""
    how = set_.get("how") or "day"
    if how == "every":
        step = int(values.number(set_.get("n")) or 0) * {"minutes": 60, "hours": 3600}[set_.get("unit") or "hours"]
        if step <= 0:
            return []
        first = max(int((after - base) // step) + 1, 1)
        last = int((until - base) // step)
        return [base + k * step for k in range(max(first, last - 1000), last + 1)]
    at = _hours(set_.get("at"))
    if not at:
        return []
    out, day = [], datetime.date.fromtimestamp(max(after, until - 400 * 86400)) - datetime.timedelta(1)
    end = datetime.date.fromtimestamp(until) + datetime.timedelta(1)
    days = {int(d) for d in set_.get("days") or [] if str(d).isdigit()}
    month_day = int(values.number(set_.get("day")) or 1)
    while day <= end:
        last_day = (day.replace(day=28) + datetime.timedelta(4)).replace(day=1) - datetime.timedelta(1)
        if how == "day" or how == "week" and day.weekday() in days or how == "month" and day.day == min(month_day, last_day.day):
            # the wall clock's time on that day, whatever summer time does (one that doesn't exist, 02:30, moves by an hour)
            t = time.mktime((day.year, day.month, day.day, at[0], at[1], 0, 0, 0, -1))
            if after < t <= until and (not out or t > out[-1]):
                out.append(t)
        day += datetime.timedelta(1)
    return out


def next_time(set_: dict, now: float, base: float = 0.0) -> Optional[float]:
    for span in (2 * 86400, 40 * 86400):
        got = slots(set_, now, now + span, base)
        if got:
            return got[0]
    return None


class Clock(Kind):
    id, group, name, icon, start = "clock", "Starts", "At a time", "clock", True
    about = "Starts at a time of the day, or again and again."
    fields = [field("how", "When", "choice", options=[["day", "Every day"], ["week", "On these days"], ["month", "Once a month"], ["every", "Again and again"]], default="day"),
              field("at", "At", "time", need=False, default="07:00"), field("days", "On", "days", need=False), field("day", "On day", "number", need=False, default=1),
              field("n", "Every", "number", need=False, default=1), field("unit", "In", "choice", need=False, options=[["minutes", "minutes"], ["hours", "hours"]], default="hours"),
              field("late", "If the computer was off", "choice", options=[["show", "Tell me"], ["run", "Do it when it's back"]], default="show")]
    gives = {"time": "the time", "day": "the date"}

    def problem(self, s):
        how = s.get("how") or "day"
        if how != "every" and not _hours(s.get("at", "07:00")):
            return "The time must look like 07:30."
        if how == "week" and not [d for d in s.get("days") or [] if str(d) in "0123456"]:
            return "Pick at least one day."
        if how == "month" and not 1 <= (values.number(s.get("day", 1)) or 0) <= 31:
            return "The day must be between 1 and 31."
        if how == "every":
            n = values.number(s.get("n", 1))
            if n is None or n != int(n) or not 1 <= n <= 1000 or (s.get("unit") == "minutes" and n < 5):
                return "The shortest is every 5 minutes, and it must be a whole number."
        return super().problem(s)

    def run(self, c, intent):
        t = c.given.get("at") if isinstance(c.given.get("at"), (int, float)) else c.began
        return Done({"time": time.strftime("%H:%M", time.localtime(t)), "day": time.strftime("%Y-%m-%d", time.localtime(t))}, said=[Said(True, "It's time" if c.now() - t < GRACE else "Done later")])


# ------------------------------------------------------------------ web pages

class PageChanged(Kind):
    id, group, name, icon, start, web = "page_changed", "Starts", "Page changes", "eye", True, True
    about = "Looks at a web page now and then, and starts when its text changed."
    files = ()
    fields = [field("url", "Web page", "text", help_="For example: https://example.com/jobs"), field("n", "Look every", "number", default=60, help_="In minutes, 15 at least."),
              field("part", "Only lines with these words", "text", need=False, help_="Good for pages that always change a little.")]
    gives = {"new": "what is new", "text": "the whole text", "url": "the address", "title": "its title"}

    def problem(self, s):
        from ..online import OnlineError, clean_url
        n = values.number(s.get("n", 60))
        if n is None or not 15 <= n <= 100000:
            return "Look every 15 minutes at the most."
        if isinstance(s.get("url"), str) and s["url"].strip():
            try:
                clean_url(s["url"])
            except OnlineError as e:
                return str(e)
        return super().problem(s)

    def run(self, c, intent):
        out = {k: values.as_text(c.given.get(k)) for k in self.gives}
        if not out["text"]:                       # pressed by hand: look at it now
            out = page(c.set, None)[1]
            out["new"] = out["text"]
        return Done(out, said=[Said(bool(out["new"].strip()), "Something is new" if out["new"].strip() else "Nothing new to show", "new")])


def page(set_: dict, before: Optional[List[str]]) -> Tuple[List[str], dict]:
    """The page's lines now, and what a run gets: the lines that weren't there before."""
    from .. import online
    got = online.read(values.as_text(set_.get("url")).strip())
    want = [w for w in values.plain(set_.get("part")).split(",") if w.strip()]
    lines = [" ".join(x.split()) for x in got["text"].splitlines() if x.strip()]
    if want:
        lines = [x for x in lines if any(w.strip() in values.plain(x) for w in want)]
    old = set(before or [])
    return lines, {"new": "\n".join(x for x in lines if x not in old)[:20000], "text": "\n".join(lines)[:200000], "url": got.get("url") or values.as_text(set_.get("url")), "title": got.get("title") or ""}


class Called(Kind):
    id, group, name, icon, start = "called", "Starts", "Another program", "plug", True
    about = "Starts when another program on this computer calls its address."
    files = ()
    fields: List[dict] = []
    gives = {"text": "what it sent"}

    def run(self, c, intent):
        return Done({"text": values.as_text(c.given.get("text"))}, said=[Said(True, "It was called")])


for _k in (Clock, PageChanged, Called):
    KINDS[_k.id] = _k()


# ------------------------------------------------------------------ looking

class Starts:
    def __init__(self, eng: Engine, now: Callable[[], float] = time.time):
        self.eng, self.now = eng, now
        self.growing: Dict[str, Dict[str, tuple]] = {}           # flow -> name -> (size, time changed, since when it's like this)
        self.notes: Dict[str, str] = {}                          # flow -> why it can't look right now
        self._flows: Dict[str, tuple] = {}

    def flows(self) -> List[dict]:
        """The ones that are switched on. A file is only read again when it changed."""
        out = []
        for p in store.folder().glob("*.json"):
            try:
                st = p.stat()
                key = (st.st_mtime_ns, st.st_size)
                if self._flows.get(p.stem, (None,))[0] != key:
                    self._flows[p.stem] = (key, store.load_flow(p.stem))
                f = self._flows[p.stem][1]
                if f["on"]:
                    out.append(f)
            except (OSError, store.StoreError):
                continue
        return out

    def _look_new(self, fid: str, start: dict) -> str:
        """A start that was changed begins anew: it's kept under its settings."""
        return start["kind"] + ":" + str(abs(hash_of(start["set"])))

    def switched_on(self, flow: dict) -> None:
        """From now on, not from before."""
        for s in flow["steps"]:
            if s["kind"] in ("clock", "new_file", "page_changed"):
                self.eng.runs.unsee(flow["id"])
        self._one(flow, self.now())

    def tick(self) -> None:
        now = self.now()
        for f in self.flows():
            try:
                self._one(f, now)
            except store.StoreError:
                raise
            except Exception as e:  # noqa: BLE001 - one odd workflow must not keep the others from starting
                self.notes[f["id"]] = f"It can't look right now ({str(e)[:200] or type(e).__name__})."

    def _one(self, f: dict, now: float) -> None:
        start = next((s for s in f["steps"] if KINDS.get(s["kind"]) and KINDS[s["kind"]].start), None)
        if not start or start["kind"] not in ("clock", "new_file", "page_changed"):
            self.notes.pop(f["id"], None)
            return
        what = self._look_new(f["id"], start)
        saw = self.eng.runs.seen(f["id"], what)
        was = json.loads(saw) if saw else None
        getattr(self, "_" + start["kind"])(f, start["set"], what, was, now)

    def _begin(self, f: dict, given: dict, what: str, saw: Any, cause: Optional[str] = None) -> bool:
        try:
            self.eng.begin(f, given, cause=cause, saw=(what, json.dumps(saw)))
            self.notes.pop(f["id"], None)
            return True
        except Refused as e:
            self.notes[f["id"]] = str(e)
            return False

    # the clock

    def _clock(self, f, s, what, was, now):
        self.notes.pop(f["id"], None)
        if not was or was["last"] > now + 86400:                        # new, or the clock was far in the future and is right again
            self.eng.runs.saw(f["id"], what, json.dumps({"last": now, "base": now}), now)
            return
        due = slots(s, was["last"], now, was["base"])
        if not due:
            return
        saw = {"last": due[-1], "base": was["base"]}
        if now - due[-1] <= GRACE or s.get("late") == "run":
            if not self._begin(f, {"at": due[-1]}, what, saw):
                self.eng.runs.saw(f["id"], what, json.dumps(saw), now)
        else:
            n, when = len(due), time.strftime("%A %H:%M", time.localtime(due[-1]))
            self.eng.missed(f, {"at": due[-1]}, f"The computer was off or asleep on {when}." + (f" {n} times were missed." if n > 1 else ""), (what, json.dumps(saw)))

    # folders

    def _new_file(self, f, s, what, was, now):
        d = Path(values.as_text(s.get("folder"))).expanduser()
        try:
            st = d.stat()
            here = {}
            types = {"." + t.strip().lstrip("*.").lower() for t in re.split(r"[,;\s]+", values.as_text(s.get("types"))) if t.strip()}
            with os.scandir(d) as it:
                for x in it:
                    if not UNFINISHED.search(x.name) and x.is_file() and (not types or os.path.splitext(x.name)[1].lower() in types):
                        i = x.stat()
                        here[x.name] = (i.st_size, round(i.st_mtime, 3))
        except OSError as e:
            self.notes[f["id"]] = f"Tlav can't look into {d} ({e.strerror or 'not there'}). " + \
                ("On a Mac, allow it in System Settings, Privacy & Security, Files and Folders." if isinstance(e, PermissionError) else "It goes on as soon as the folder is there.")
            return
        who = [st.st_dev, st.st_ino]
        if not was:                                                     # what is there already isn't new
            self.eng.runs.saw(f["id"], what, json.dumps({"who": who, "known": here}), now)
            self.notes.pop(f["id"], None)
            return
        known, grow = was["known"], self.growing.setdefault(f["id"], {})
        same = was["who"] == who
        if not same and not (set(known) & set(here)) and known:
            # the same path, but another folder: a drive that isn't connected leaves an empty one behind. Its files
            # aren't gone, and when it's back they aren't new
            if not here:
                return
        gone = [n for n in known if n not in here] if same else []
        changed = bool(gone) or not same
        for n in gone:
            del known[n]
        for n in list(grow):
            if n not in here:
                del grow[n]
        for n in sorted(here, key=lambda n: here[n][1]):
            if n in known:
                continue
            old = grow.get(n)
            if not old or old[:2] != here[n]:
                grow[n] = here[n] + (now,)
                continue
            if now - old[2] < QUIET or not _readable(d / n) or here[n][0] == 0 and now - old[2] < 60:
                continue
            known[n] = here[n]
            if self._begin(f, {"file": str(d / n)}, what, {"who": who, "known": known}, cause=str(d / n)):
                changed = False
                del grow[n]
            elif "limit" in self.notes[f["id"]]:                        # tomorrow is another day
                del known[n]
                return
            else:
                changed = True
        if changed:
            self.eng.runs.saw(f["id"], what, json.dumps({"who": who, "known": known}), now)

    # pages

    def _page_changed(self, f, s, what, was, now):
        from .. import online
        every = float(values.number(s.get("n", 60)) or 60) * 60
        if was and 0 <= now - was["at"] < every:
            return
        if online.allowed() is not True:
            self.notes[f["id"]] = online.OFF
            return
        try:
            lines, given = page(s, was["lines"] if was else None)
        except online.OnlineError as e:
            self.notes[f["id"]] = f"The page didn't open: {e}"
            if was:
                self.eng.runs.saw(f["id"], what, json.dumps(dict(was, at=now)), now)
            return
        saw = {"at": now, "lines": lines[:5000]}
        self.notes.pop(f["id"], None)
        if was and given["new"].strip():
            if not self._begin(f, given, what, saw):
                self.eng.runs.saw(f["id"], what, json.dumps(dict(was, at=now)), now)
        elif was and not lines and was["lines"]:                          # an empty page is an error page, not news
            self.eng.runs.saw(f["id"], what, json.dumps(dict(was, at=now)), now)
        else:
            self.eng.runs.saw(f["id"], what, json.dumps(saw), now)

    def next(self, flow: dict) -> Optional[float]:
        """When it starts next, if the clock starts it."""
        s = next((s for s in flow["steps"] if s["kind"] == "clock"), None)
        if not s or not flow["on"]:
            return None
        saw = self.eng.runs.seen(flow["id"], self._look_new(flow["id"], s))
        return next_time(s["set"], self.now(), json.loads(saw)["base"] if saw else self.now())


def hash_of(x: Any) -> int:
    import hashlib
    return int(hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:12], 16)


def _readable(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            f.read(1)
        return True
    except OSError:
        return False


def ready(flow: dict) -> List[dict]:
    return Plan(flow).problems()
