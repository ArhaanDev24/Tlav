"""What is kept: the workflows (one readable file each) and what every run did (a small database).

A run keeps the workflow as it was when it started, so changing a workflow never disturbs a run.
"""

import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import config, service

try:
    import sqlite3
except ImportError:                 # some small Python builds leave it out
    sqlite3 = None                  # type: ignore

KEEP = 200                          # finished runs kept for each workflow
ID = re.compile(r"^[a-z0-9]{4,20}$")
OPEN = ("queued", "running", "needs", "waiting")


class StoreError(RuntimeError):
    pass


def folder() -> Path:
    p = config.home() / "flows"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _swap_in(path: Path, text: str) -> None:
    """Whole or not at all, also when the power goes."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    service._write_private(tmp, text)
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:         # Windows: a virus scanner has it open for a moment
            if attempt == 19:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
            time.sleep(.05)


# ------------------------------------------------------------------ workflows

def new_id() -> str:
    return "w" + secrets.token_hex(4)


def clean(flow: Any) -> dict:
    """A workflow with everything it must have, whatever the file or the page gave."""
    try:                                     # only what JSON can hold, and no half characters
        flow = json.loads(json.dumps(flow, ensure_ascii=False, default=str).encode("utf-8", "replace"), parse_constant=lambda c: None)
    except (ValueError, RecursionError):
        raise StoreError("That isn't a workflow.") from None
    if not isinstance(flow, dict) or not isinstance(flow.get("steps"), list):
        raise StoreError("That isn't a workflow.")
    steps, seen = [], set()
    for s in flow["steps"][:200]:
        if not isinstance(s, dict) or not isinstance(s.get("kind"), str) or not re.match(r"^s\d{1,6}$", str(s.get("id"))) or s["id"] in seen:
            raise StoreError("A step in this workflow is damaged.")
        seen.add(s["id"])
        at = [float(s.get(k)) if isinstance(s.get(k), (int, float)) and abs(s[k]) < 1e6 else 0.0 for k in ("x", "y")]
        steps.append({"id": s["id"], "kind": s["kind"], "title": str(s.get("title") or "")[:80], "x": at[0], "y": at[1],
                      "set": s["set"] if isinstance(s.get("set"), dict) else {}, "checks": [c for c in s["checks"] if isinstance(c, dict)][:20] if isinstance(s.get("checks"), list) else []})
    wires = []
    for w in flow["wires"] if isinstance(flow.get("wires"), list) else []:
        one = {"from": str(w.get("from")), "to": str(w.get("to")), "way": str(w.get("way") or "")} if isinstance(w, dict) else {}
        if one.get("from") in seen and one.get("to") in seen and one not in wires:
            wires.append(one)
    fid = str(flow.get("id") or "")
    return {"id": fid if ID.match(fid) else new_id(), "name": " ".join(str(flow.get("name") or "").split())[:80] or "New workflow", "on": flow.get("on") is True,
            "steps": steps, "wires": wires, "limit": flow["limit"] if isinstance(flow.get("limit"), int) and 0 < flow["limit"] <= 100000 else 200,
            "made": flow.get("made") if isinstance(flow.get("made"), (int, float)) else time.time(), "changed": time.time()}


def flow_path(fid: str) -> Path:
    if not ID.match(fid or ""):
        raise StoreError("There's no workflow with that name.")
    return folder() / f"{fid}.json"


def save_flow(flow: dict) -> dict:
    flow = clean(flow)
    _swap_in(flow_path(flow["id"]), json.dumps(flow, indent=1, ensure_ascii=False))
    return flow


def load_flow(fid: str) -> dict:
    try:
        flow = json.loads(flow_path(fid).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise StoreError("This workflow isn't there any more.") from None
    except (OSError, ValueError, RecursionError):
        raise StoreError("This workflow's file is damaged.") from None
    changed = flow.get("changed") if isinstance(flow, dict) else None
    flow = clean(dict(flow, id=fid) if isinstance(flow, dict) else flow)
    if isinstance(changed, (int, float)):
        flow["changed"] = changed
    return flow


def flows() -> List[dict]:
    """All of them, the last changed first. A damaged file is told, not hidden."""
    out = []
    for p in folder().glob("*.json"):
        if ID.match(p.stem):
            try:
                out.append(load_flow(p.stem))
            except StoreError as e:
                out.append({"id": p.stem, "name": p.stem, "on": False, "steps": [], "wires": [], "changed": 0, "broken": str(e)})
    return sorted(out, key=lambda f: (-f["changed"], f["id"]))


# ------------------------------------------------------------------ keys (tokens of services)

def _keys_file() -> Path:
    return folder() / "keys"


def keys() -> Dict[str, str]:
    try:
        got = json.loads(_keys_file().read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in got.items()} if isinstance(got, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def save_key(name: str, value: Optional[str]) -> None:
    with config.file_lock("flows.lock"):
        all_ = keys()
        if value:
            all_[name] = value
        else:
            all_.pop(name, None)
        _swap_in(_keys_file(), json.dumps(all_))


# ------------------------------------------------------------------ runs

_TABLES = """
create table if not exists runs (id integer primary key autoincrement, flow text, name text, plan text, given text, trying integer default 0, depth integer default 0,
  state text, words text default '', made real, began real, ended real, until real);
create table if not exists results (run integer, step text, path text, state text, out text, ways text, intent text, checks text, question text, by text default '',
  words text default '', began real, ended real, primary key (run, step, path));
create table if not exists made (path text primary key, flow text, depth integer, at real);
create table if not exists seen (flow text, what text, value text, at real, primary key (flow, what));
create index if not exists runs_flow on runs (flow, id);
create index if not exists runs_state on runs (state);
"""


def _plain(a: Any) -> Any:
    """Names of files can hold bytes that are no text (on Linux). The database takes text only."""
    return a.encode("utf-8", "backslashreplace").decode() if isinstance(a, str) else a


def _json(text: Optional[str], other: Any) -> Any:
    try:
        return json.loads(text) if text else other
    except ValueError:
        return other


class Runs:
    """The runs and the result of each of their steps. Every write is on the disk before the call returns."""

    def __init__(self, path: Optional[Path] = None):
        if sqlite3 is None:
            raise StoreError("This Python has no SQLite, which Workflows needs to remember its runs. Install Python from python.org, then set Tlav up again.")
        self.path = path or folder() / "runs.db"
        self.lock = threading.RLock()
        try:
            self._open()
        except sqlite3.OperationalError as e:            # a full disk, no rights: nothing is wrong with the file
            raise StoreError(f"Tlav can't open its list of runs ({e}).") from None
        except sqlite3.DatabaseError:                    # damaged: put aside, never deleted
            self.db.close()
            os.replace(self.path, self.path.with_name(f"runs.damaged-{int(time.time())}.db"))
            self._open()
        try:
            os.chmod(self.path, 0o600)                   # it holds what was in the person's files
        except OSError:
            pass

    def _open(self) -> None:
        self.db = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("pragma synchronous=full")
        self.db.executescript(_TABLES)
        if self.db.execute("pragma quick_check(1)").fetchone()[0] != "ok":
            raise sqlite3.DatabaseError("damaged")

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def _do(self, sql: str, args: tuple = ()) -> "sqlite3.Cursor":
        return self._both([(sql, args)])[0]

    def _both(self, jobs: List[tuple]) -> list:
        with self.lock:
            try:
                with self.db:
                    return [self.db.execute(sql, tuple(_plain(a) for a in args)) for sql, args in jobs]
            except sqlite3.OperationalError as e:
                raise StoreError("The disk is full: Tlav can't save what the workflow did." if "full" in str(e) else f"Tlav can't save what the workflow did ({e}).") from None

    def _all(self, sql: str, args: tuple = ()) -> List["sqlite3.Row"]:
        with self.lock:
            return self.db.execute(sql, tuple(_plain(a) for a in args)).fetchall()

    # runs

    def begin(self, flow: dict, given: dict, trying: bool = False, depth: int = 0, now: Optional[float] = None, saw: Optional[tuple] = None, state: str = "queued", words: str = "") -> int:
        """`saw`: what the start saw last. Both are saved together, or neither."""
        plan = json.dumps({k: flow[k] for k in ("id", "name", "steps", "wires")})
        now = now or time.time()
        jobs = [("insert into runs (flow, name, plan, given, trying, depth, state, words, made, ended) values (?,?,?,?,?,?,?,?,?,?)",
                 (flow["id"], flow["name"], plan, json.dumps(given), int(trying), depth, state, words, now, None if state in OPEN else now))]
        if saw:
            jobs.append(("insert or replace into seen values (?,?,?,?)", (flow["id"],) + saw + (now,)))
        return int(self._both(jobs)[0].lastrowid)

    def replan(self, run: int, flow: dict) -> None:
        self._do("update runs set plan=? where id=?", (json.dumps({k: flow[k] for k in ("id", "name", "steps", "wires")}), run))

    def mark(self, run: int, state: str, words: str = "", until: Optional[float] = None, now: Optional[float] = None) -> None:
        now = now or time.time()
        self._do("update runs set state=?, words=?, until=?, began=coalesce(began, ?), ended=? where id=?", (state, words, until, now, None if state in OPEN else now, run))

    def run(self, run: int) -> Optional[dict]:
        got = self._all("select * from runs where id=?", (run,))
        return self._run(got[0]) if got else None

    @staticmethod
    def _run(r) -> dict:
        d = dict(r)
        d["plan"], d["given"], d["trying"] = _json(d["plan"], {"steps": [], "wires": []}), _json(d["given"], {}), bool(d["trying"])
        return d

    def next(self, now: Optional[float] = None) -> Optional[dict]:
        """The run to go on with: the oldest that waits for its turn, or one whose waiting time is over."""
        got = self._all("select * from runs where state='queued' or (state='waiting' and until<=?) order by id limit 1", (now or time.time(),))
        return self._run(got[0]) if got else None

    def wake_at(self) -> Optional[float]:
        return self._all("select min(until) from runs where state='waiting'")[0][0]

    def take_up(self) -> int:
        """After a crash or a power cut: what was running goes on."""
        return self._do("update runs set state='queued' where state='running'").rowcount

    def list(self, flow: Optional[str] = None, n: int = 20, before: Optional[int] = None) -> List[dict]:
        q, a = "select id, flow, name, trying, state, words, made, began, ended, until from runs where id<?", [before or 1 << 60]
        if flow:
            q, a = q + " and flow=?", a + [flow]
        return [dict(r) for r in self._all(q + " order by id desc limit ?", tuple(a + [n]))]

    def count_since(self, flow: str, when: float) -> int:
        return self._all("select count(*) from runs where flow=? and made>=? and trying=0", (flow, when))[0][0]

    def tidy(self, flow: str) -> None:
        old = [r[0] for r in self._all("select id from runs where flow=? and state not in ('queued','running','needs','waiting') order by id desc limit -1 offset ?", (flow, KEEP))]
        for i in old:
            self._do("delete from results where run=?", (i,))
            self._do("delete from runs where id=?", (i,))

    def forget(self, flow: str) -> None:
        with self.lock:
            self._do("delete from results where run in (select id from runs where flow=?)", (flow,))
            self._do("delete from runs where flow=?", (flow,))
            self._do("delete from seen where flow=?", (flow,))

    # what each step gave

    def results(self, run: int) -> Dict[tuple, dict]:
        out = {}
        for r in self._all("select * from results where run=? order by began, rowid", (run,)):
            d = dict(r)
            for k, other in (("out", {}), ("ways", [""]), ("intent", None), ("checks", []), ("question", None)):
                d[k] = _json(d[k], other)
            out[(d["step"], d["path"])] = d
        return out

    def save(self, run: int, step: str, path: str, state: str, out: Optional[dict] = None, ways: Optional[list] = None, intent: Optional[dict] = None, checks: Optional[list] = None,
             question: Optional[dict] = None, by: str = "", words: str = "", began: Optional[float] = None, ended: Optional[float] = None) -> dict:
        def j(x):
            return None if x is None else json.dumps(x, default=str)      # (a file name can hold bytes that are no text)
        self._do("insert or replace into results values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 (run, step, path, state, j(out), j(ways), j(intent), j(checks), j(question), by, words, began, ended))
        return {"run": run, "step": step, "path": path, "state": state, "out": out or {}, "ways": ways or [""], "intent": intent, "checks": checks or [], "question": question,
                "by": by, "words": words, "began": began, "ended": ended}

    def any_open(self) -> bool:
        return bool(self._all("select 1 from runs where state in ('queued','running','needs','waiting') limit 1"))

    def waiting_for_you(self) -> List[tuple]:
        """Every open question: (the run, the step's result with it)."""
        out = []
        for r in self._all("select id, flow, name, trying from runs where state='needs' order by id limit 50"):
            for res in self.results(r["id"]).values():
                if res["state"] == "needs" and res["question"]:
                    out.append((dict(r, trying=bool(r["trying"])), res))
        return out

    def drop(self, run: int, step: str, path: str) -> None:
        self._do("delete from results where run=? and step=? and path=?", (run, step, path))

    def last_out(self, flow: str, step: str, before: int) -> Optional[dict]:
        """What this step gave the last time it was right (for "different from last time")."""
        got = self._all("select r.out from results r join runs on runs.id=r.run where runs.flow=? and runs.id<? and r.step=? and r.state='right' and runs.trying=0 "
                        "order by runs.id desc limit 1", (flow, before, step))
        return _json(got[0][0], {}) if got else None

    # files Tlav made itself (a workflow must not start itself for ever), and what a start saw last

    def made_file(self, path: str, flow: str, depth: int, now: Optional[float] = None) -> None:
        self._do("insert or replace into made values (?,?,?,?)", (path, flow, depth, now or time.time()))
        self._do("delete from made where at<?", ((now or time.time()) - 7 * 86400,))

    def depth_of(self, path: str) -> int:
        got = self._all("select depth from made where path=?", (path,))
        return got[0][0] if got else -1

    def seen(self, flow: str, what: str) -> Optional[str]:
        got = self._all("select value from seen where flow=? and what=?", (flow, what))
        return got[0][0] if got else None

    def unsee(self, flow: str) -> None:
        self._do("delete from seen where flow=?", (flow,))

    def saw(self, flow: str, what: str, value: str, now: Optional[float] = None) -> None:
        self._do("insert or replace into seen values (?,?,?,?)", (flow, what, value, now or time.time()))
