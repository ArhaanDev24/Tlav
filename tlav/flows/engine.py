"""Runs the workflows: one step at a time, and every result is saved before the next step starts.

Going on after a power cut, after a question or after waiting is all the same: the board is walked again from the
start, and what already has a result isn't done twice.
"""

import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set

from . import ai, checks, engines, library, making, more, senses, steps, store, values, web  # noqa: F401 (ai, library, making, more, senses and web add their steps)
from .steps import KINDS, Again, Asks, Ctx, Done, StepError, Until

DEPTH = 5                       # a workflow that starts itself (or two that start each other) ends here
FINAL = ("right", "skipped")


class Refused(RuntimeError):
    """This run doesn't start, and why."""


# ------------------------------------------------------------------ the board

class Plan:
    """The steps in their order, and which of them belong to a "for each"."""

    def __init__(self, flow: dict, kinds: Optional[Dict[str, steps.Kind]] = None):
        self.kinds = kinds or KINDS
        self.steps = {s["id"]: s for s in flow["steps"]}
        self.wires = [w for w in flow["wires"] if w["from"] in self.steps and w["to"] in self.steps]
        self.into: Dict[str, List[dict]] = {i: [] for i in self.steps}
        self.out: Dict[str, List[dict]] = {i: [] for i in self.steps}
        for w in self.wires:
            self.into[w["to"]].append(w)
            self.out[w["from"]].append(w)
        self.order = self._order()
        self.body = {i: self._from([w["to"] for w in self.out[i] if w["way"] == "each"]) for i, s in self.steps.items() if s["kind"] == "each"}
        # the innermost "for each" a step belongs to
        self.owner: Dict[str, Optional[str]] = {}
        for i in self.steps:
            around = sorted((e for e, b in self.body.items() if i in b), key=lambda e: len(self.body[e]))
            self.owner[i] = around[0] if around else None

    def _order(self) -> List[str]:
        left, out = {i: len(w) for i, w in self.into.items()}, []
        ready = [i for i in self.steps if not left[i]]
        while ready:
            i = ready.pop(0)
            out.append(i)
            for w in self.out[i]:
                left[w["to"]] -= 1
                if not left[w["to"]]:
                    ready.append(w["to"])
        return out

    def _from(self, first: List[str]) -> Set[str]:
        seen, todo = set(), list(first)
        while todo:
            i = todo.pop()
            if i not in seen:
                seen.add(i)
                todo += [w["to"] for w in self.out[i]]
        return seen

    def before(self, i: str) -> Set[str]:
        seen, todo = set(), [w["from"] for w in self.into[i]]
        while todo:
            j = todo.pop()
            if j not in seen:
                seen.add(j)
                todo += [w["from"] for w in self.into[j]]
        return seen

    def title(self, i: str) -> str:
        s = self.steps[i]
        k = self.kinds.get(s["kind"])
        return s.get("title") or (k.name if k else s["kind"])

    def depth(self, i: str) -> int:
        n = 0
        while self.owner[i]:
            i, n = self.owner[i], n + 1
        return n

    def problems(self) -> List[dict]:
        """What must still be done before it can run: [{"step", "words"}]."""
        out: List[dict] = []

        def bad(i, words):
            out.append({"step": i, "words": words})
        known = {i: self.kinds.get(s["kind"]) for i, s in self.steps.items()}
        starts = [i for i, k in known.items() if k and k.start]
        if not starts:
            bad("", "It has no start yet. Put one of the \u201cStarts\u201d on the board.")
        for i in starts[1:]:
            bad(i, "A workflow has one start. Take this one away, or make a second workflow.")
        if len(self.order) < len(self.steps):
            for i in self.steps:
                if i not in self.order:
                    bad(i, "The wires go round in a circle here.")
            return out
        broken: Set[str] = set()
        for i in self.order:                                   # (a step's values are looked at after the step that gives them)
            s, k = self.steps[i], known[i]
            if not k:
                bad(i, "This Tlav doesn't know this kind of step. Is it from a newer version?")
                continue
            if k.start and self.into[i]:
                bad(i, "A start can't have a wire going in.")
            if not k.start and not self.into[i]:
                bad(i, "It isn't connected yet.")
            try:
                why = k.problem(s["set"])
                ways, _g = {w["id"] for w in k.ways(s["set"])}, k.gives_for(s["set"])
            except (TypeError, ValueError, AttributeError, KeyError, IndexError):       # changed by hand, or from a broken file
                bad(i, "One of its settings is damaged. Set it anew.")
                broken.add(i)
                continue
            if why:
                bad(i, why)
            if any(w["way"] not in ways for w in self.out[i]):
                bad(i, "One of its wires leaves from a way that isn't there any more.")
            earlier = self.before(i)
            for r in values.refs(s["set"]):
                j = r["step"]
                if j not in earlier:
                    bad(i, "It uses a value from a step that doesn't come before it.")
                    break
                if j in broken:
                    continue
                gives = known[j].gives_for(self.steps[j]["set"]) if known[j] else {}
                if r["value"] not in gives:
                    bad(i, f"It uses a value that \u201c{self.title(j)}\u201d doesn't give.")
                    break
                if self.owner[j] and self.owner[j] != self.owner[i] and i not in self.body[self.owner[j]] or \
                        s["kind"] and known[j].id == "each" and r["value"] in ("item", "number") and i not in self.body[j]:
                    bad(i, "It uses a value from inside a \u201cFor each one\u201d, but stands outside of it.")
                    break
            for c in s["checks"]:
                try:
                    why = checks.problem(c) or (None if c["value"] in k.gives_for(s["set"]) else "A check looks at a value this step doesn't give.")
                except (TypeError, ValueError, AttributeError):
                    why = "One of its checks is damaged. Set it anew."
                if why:
                    bad(i, why)
                    break
        for e, b in self.body.items():
            if b & self._from([w["to"] for w in self.out[e] if w["way"] == "after"]):
                bad(e, "\u201cEach one\u201d and \u201cafterwards\u201d lead to the same step. Give each its own.")
            for i in b:
                if any(w["from"] not in b and not (w["from"] == e and w["way"] == "each") for w in self.into[i]):
                    bad(i, "A wire goes into a \u201cFor each one\u201d from outside.")
        return out


# ------------------------------------------------------------------ one run

class Halt(Exception):
    def __init__(self, state: str, words: str = "", until: Optional[float] = None):
        super().__init__(words)
        self.state, self.words, self.until = state, words, until


class Run:
    def __init__(self, eng: "Engine", rec: dict):
        self.eng, self.rec, self.id = eng, rec, rec["id"]
        self.plan = Plan(rec["plan"], eng.kinds)
        self.res = eng.runs.results(self.id)
        self.ended = False
        self.needs = tuple(sorted({e for s in self.plan.steps.values() if s["kind"] in eng.kinds for e in eng.kinds[s["kind"]].engines(s["set"])}))

    # values

    def look(self, i: str, path: str) -> Callable[[dict], Any]:
        def get(r: dict) -> Any:
            j, key, p = r["step"], r["value"], path
            while True:
                got = self.res.get((j, p))
                if got and (key in got["out"] or not p):
                    break
                if not p:
                    break
                p = p.rpartition(".")[0]
            if not got or got["state"] != "right":
                raise StepError(f"\u201c{self.plan.title(j)}\u201d didn't run this time, so its value is missing.")
            if key not in got["out"]:
                raise StepError(f"\u201c{self.plan.title(j)}\u201d gave no such value.")
            v = got["out"][key]
            if key in self.plan.kinds[self.plan.steps[j]["kind"]].files and isinstance(v, str):
                return steps.File(v)
            if r.get("key"):
                v = v.get(r["key"]) if isinstance(v, dict) else None
                if v is None:
                    raise StepError(f"There's no column \u201c{r['key']}\u201d.")
            return v
        return get

    def _live(self, i: str, path: str) -> bool:
        """Does a wire that was really taken lead here?"""
        if self.plan.kinds[self.plan.steps[i]["kind"]].start:
            return True
        for w in self.plan.into[i]:
            inner = self.plan.owner[w["from"]] == self.plan.owner[i]
            got = self.res.get((w["from"], path if inner else path.rpartition(".")[0]))
            if got and got["state"] == "right" and w["way"] in got["ways"]:
                return True
        return False

    # walking

    def go(self) -> None:
        self._walk(None, "")

    def _walk(self, owner: Optional[str], path: str) -> None:
        for i in self.plan.order:
            if self.ended:
                return
            if self.plan.owner[i] != owner or not self._live(i, path):
                continue
            got = self.res.get((i, path))
            if not got or got["state"] not in FINAL:
                got = self._step(i, path, got)
            if got["state"] == "right" and self.plan.steps[i]["kind"] == "each":
                items = got["out"].get("items") or []
                for n, item in enumerate(items, 1):
                    p = f"{path}.{n}" if path else str(n)
                    # (where the inner steps find "this one": not saved, it's in the list already)
                    self.res[(i, p)] = {"state": "right", "out": {"item": item, "number": n, "count": len(items)}, "ways": ["each"]}
                    self._walk(i, p)
                    if self.ended:
                        return
            if got["state"] == "right" and "ended" in (got.get("words") or "") and self.plan.steps[i]["kind"] == "stop":
                self.ended = True

    def _save(self, i: str, path: str, state: str, **kw) -> dict:
        got = self.eng.runs.save(self.id, i, path, state, **kw)
        self.res[(i, path)] = got
        if state != "doing":
            self.eng.doing = self.eng.far = ""
        self.eng.tell({"what": "step", "run": self.id, "step": i, "path": path, "state": state})
        return got

    def _step(self, i: str, path: str, was: Optional[dict]) -> dict:
        eng, s = self.eng, self.plan.steps[i]
        if eng.stopping():
            raise Halt("queued")
        if eng.stopped(self.id):
            raise Halt("stopped", "You stopped it.")
        if was and was["state"] == "needs":
            raise Halt("needs", was["question"]["words"] if was["question"] else "")
        kind = eng.kinds.get(s["kind"])
        if not kind:
            raise Halt("failed", "This Tlav doesn't know one of the steps.")
        began = was["began"] if was and was["began"] else eng.now()
        ctx = None
        try:
            ctx = Ctx(steps.fill(kind, s["set"], self.look(i, path)), self.rec["given"], point=lambda n: eng.point(s["kind"] + ":" + n), now=eng.now, stopped=lambda: eng.stopped(self.id) or eng.stopping(),
                      made=lambda p: eng.runs.made_file(os.path.realpath(p), self.rec["flow"], self.rec["depth"], eng.now()), model=lambda what="chat": eng.model(what, began, lambda: eng.stopped(self.id) or eng.stopping(), self.needs), began=began, raw=s["set"], look=self.look(i, path),
                      has=eng.has, tell=lambda words: eng.say(words))
            done = None
            if was and was["state"] == "doing":
                done = kind.recover(ctx, was["intent"] or {})
            if done is None:
                intent = kind.prepare(ctx)
                if self.rec["trying"] and kind.acts and not (was and was["state"] in ("allowed", "waiting")):      # (waiting: for memory, after the yes)
                    raise Asks("try", kind.says(intent) + "?", [("yes", "Yes, do it"), ("skip", "Skip it"), ("stop", "Stop here")])
                eng.point("prepared")
                eng.doing = i
                if kind.acts:
                    self._save(i, path, "doing", intent=intent, began=began)
                else:
                    eng.tell({"what": "step", "run": self.id, "step": i, "path": path, "state": "doing"})
                eng.point("started")
                done = kind.run(ctx, intent)
            eng.point("done")
            return self._judge(i, path, kind, done, began)
        except Asks as a:
            self._save(i, path, "needs", out=a.out, question=a.question, began=began)
            raise Halt("needs", a.question["words"]) from None
        except Until as u:
            self._save(i, path, "waiting", began=began)
            raise Halt("waiting", u.words, until=u.when) from None
        except StepError as e:
            self._save(i, path, "failed", words=str(e), began=began, ended=eng.now(), question={"again": isinstance(e, Again)})
            raise Halt("failed", f"{self.plan.title(i)}: {e}") from None
        except (store.StoreError, Halt):
            raise
        except Exception as e:  # noqa: BLE001 - one odd file must not end the program, and must never look right
            if ctx is not None and ctx.stopped():
                raise Halt("queued" if eng.stopping() else "stopped", "" if eng.stopping() else "You stopped it.") from None
            words = f"Something unexpected went wrong ({type(e).__name__}: {str(e)[:160]})."
            self._save(i, path, "failed", words=words, began=began, ended=eng.now(), question={"again": True})
            raise Halt("failed", f"{self.plan.title(i)}: {words}") from None

    def _judge(self, i: str, path: str, kind: steps.Kind, done: Done, began: float) -> dict:
        """Right, or not: the step's own check first, then the ones the person added."""
        s = self.plan.steps[i]
        gives = kind.gives_for(s["set"])

        def last(key: str) -> Any:
            return (self.eng.runs.last_out(self.rec["flow"], i, self.id) or {}).get(key)
        said = done.said + checks.all_of(s["checks"], done.out, lambda k: (gives.get(k) or k).capitalize(), last)
        rows, wrong = [x.row() for x in said], [x for x in said if not x.ok]
        if not said:
            rows = [{"ok": True, "words": "Done", "value": ""}]
        if wrong:
            q = _check_question(done.out, [x.row() for x in wrong])
            self._save(i, path, "needs", out=done.out, ways=done.ways, checks=rows, question=q, began=began)
            raise Halt("needs", q["words"])
        got = self._save(i, path, "right", out=done.out, ways=done.ways, checks=rows, by="ai" if kind.ai and not kind.proven else "",
                         words="ended " + done.note if done.end else done.note, began=began, ended=self.eng.now())
        self.eng.point("saved")
        return got


def _check_question(out: dict, wrong: List[dict]) -> dict:
    """What to ask about the first wrong result. The other ones are asked after it, one by one."""
    w = wrong[0]
    key = w["value"]
    choices = ([("enter", "Type it")] if key and not isinstance(out.get(key), (list, dict)) else []) + [("use", "Use it anyway"), ("again", "Try again"), ("skip", "Skip it"), ("stop", "Stop this run")]
    return dict(Asks("check", w["words"] + ("?" if w["words"].endswith("Is that the one") else "."), choices, field=key, suggest=w.get("suggest")).question, left=wrong[1:])


# ------------------------------------------------------------------ the engine

class Engine:
    def __init__(self, runs: Optional[store.Runs] = None, kinds: Optional[Dict[str, steps.Kind]] = None, now: Callable[[], float] = time.time,
                 model: Optional[Callable] = None, tell: Callable[[dict], None] = lambda e: None, has: Optional[Callable] = None):
        self.lock_file = _only_one()
        try:
            self.runs = runs or store.Runs()
        except Exception:
            self._unlock()
            raise
        self.kinds, self.now, self.model, self.tell = kinds or KINDS, now, model or engines.Engines(now=now).get, tell
        self.has = has or engines.Engines(now=now).there
        self.far = ""                                     # how far that step is ("2:10 of 14:02")
        self.point: Callable[[str], None] = lambda name: None          # (the tests pull the plug here)
        self._end, self._bell, self._halt = threading.Event(), threading.Event(), set()
        self._mutex, self.at = threading.RLock(), None
        self.doing = ""                                   # the step of that run which is being done right now
        self.thread: Optional[threading.Thread] = None
        self.trouble = ""
        self.runs.take_up()

    def _unlock(self) -> None:
        if self.lock_file:
            self.lock_file.close()
            self.lock_file = None

    def say(self, words: str) -> None:
        if words == self.far:
            return
        self.far = words
        self.tell({"what": "far", "run": self.at, "words": words})

    def stopping(self) -> bool:
        return self._end.is_set()

    def stopped(self, run: int) -> bool:
        return run in self._halt

    # starting

    def begin(self, flow: dict, given: Optional[dict] = None, trying: bool = False, cause: Optional[str] = None, saw: Optional[tuple] = None) -> int:
        """Put a run in the line. `cause`: the file that started it. `saw`: what its start saw, saved in the same moment."""
        bad = Plan(flow, self.kinds).problems()
        if bad:
            raise Refused(bad[0]["words"])
        depth = self.runs.depth_of(os.path.realpath(cause)) + 1 if cause else 0
        if depth > DEPTH:
            raise Refused(f"\u201c{flow['name']}\u201d keeps starting itself with files it made. Let it write into another folder than the one it watches.")
        now = self.now()
        if not trying and self.runs.count_since(flow["id"], now - 86400) >= flow["limit"]:
            raise Refused(f"\u201c{flow['name']}\u201d ran {flow['limit']} times in one day, which is its limit. You can raise it in its settings.")
        run = self.runs.begin(flow, given or {}, trying, depth, now, saw)
        self.tell({"what": "run", "run": run, "flow": flow["id"], "state": "queued"})
        self._bell.set()
        return run

    def missed(self, flow: dict, given: dict, words: str, saw: tuple) -> int:
        """A time that passed while the computer was off: shown, and the person can still do it."""
        run = self.runs.begin(flow, given, now=self.now(), saw=saw, state="missed", words=words)
        self.tell({"what": "run", "run": run, "flow": flow["id"], "state": "missed"})
        return run

    # working

    def work(self) -> bool:
        """Go on with one run as far as it goes. False: nothing to do."""
        rec = self.runs.next(self.now())
        if not rec:
            return False
        with self._mutex:
            rec = self.runs.run(rec["id"])
            if not rec or rec["state"] not in ("queued", "waiting"):
                return True
            self.at = rec["id"]
            self.runs.mark(rec["id"], "running", now=self.now())
        self.tell({"what": "run", "run": rec["id"], "flow": rec["flow"], "state": "running"})
        state, words, until = "right", "", None
        try:
            run = Run(self, rec)
            run.go()
            words = next((r["words"][6:] for r in run.res.values() if (r.get("words") or "").startswith("ended ")), "")
        except Halt as h:
            state, words, until = h.state, h.words, h.until
        with self._mutex:
            if state not in ("right", "failed") and rec["id"] in self._halt:
                state, words, until = "stopped", "You stopped it.", None
            self.runs.mark(rec["id"], state, words, until, self.now())
            self._halt.discard(rec["id"])
            self.at, self.doing, self.far = None, "", ""
        self.tell({"what": "run", "run": rec["id"], "flow": rec["flow"], "state": state})
        if state not in store.OPEN:
            self.runs.tidy(rec["flow"])
        return True

    def work_all(self, most: int = 10000) -> None:
        for _ in range(most):
            if self.stopping() or not self.work():
                return

    def start(self) -> None:
        def loop():
            while not self.stopping():
                self._bell.clear()
                try:
                    busy = self.work()
                    self.trouble = ""
                except store.StoreError as e:          # a full disk: nothing more is done until it can be saved
                    self.trouble, busy = str(e), False
                    self.tell({"what": "trouble", "words": self.trouble})
                    try:
                        self.runs.take_up()
                    except store.StoreError:
                        pass
                    self.at = None
                    self._end.wait(20)
                if not busy:
                    wake = self.runs.wake_at()
                    self._bell.wait(min(30.0, max(.05, wake - self.now())) if wake else 30.0)
        self.thread = threading.Thread(target=loop, daemon=True, name="flows")
        self.thread.start()

    def close(self) -> None:
        """Stop after what is being done right now. The run goes on next time."""
        self._end.set()
        self._bell.set()
        if self.thread:
            self.thread.join(15)
        self.runs.close()
        self._unlock()

    # the person

    def stop(self, run: int) -> bool:
        with self._mutex:
            rec = self.runs.run(run)
            if not rec or rec["state"] not in store.OPEN:
                return False
            if self.at == run:
                self._halt.add(run)
            else:
                self.runs.mark(run, "stopped", "You stopped it.", now=self.now())
        self.tell({"what": "run", "run": run, "flow": rec["flow"], "state": "stopped"})
        return True

    def _as_it_is_now(self, rec: dict) -> None:
        """The person changed the workflow and wants to go on: with the new settings, if what is done already still fits."""
        try:
            f = store.load_flow(rec["flow"])
        except store.StoreError:
            return
        new = {s["id"]: s for s in f["steps"]}
        old = {s["id"]: s for s in rec["plan"]["steps"]}
        done = {i for (i, _p), r in self.runs.results(rec["id"]).items() if r["state"] in FINAL}
        if Plan(f, self.kinds).problems() or any(i not in new or new[i]["kind"] != old[i]["kind"] or
                                                 {(w["from"], w["way"]) for w in f["wires"] if w["to"] == i} != {(w["from"], w["way"]) for w in rec["plan"]["wires"] if w["to"] == i} for i in done if i in old):
            return
        self.runs.replan(rec["id"], f)

    def again(self, run: int) -> bool:
        """Go on with a run that failed, from the step that failed."""
        with self._mutex:
            rec = self.runs.run(run)
            if not rec or rec["state"] not in ("failed", "stopped", "missed"):
                return False
            for (i, path), r in self.runs.results(run).items():
                if r["state"] == "failed":
                    self.runs.drop(run, i, path)
            self._as_it_is_now(rec)
            self.runs.mark(run, "queued", now=self.now())
        self._bell.set()
        return True

    def answer(self, run: int, step: str, path: str, choice: str, value: Any = None) -> None:
        """The person's answer to a question of a step. ValueError: it can't be answered like this (any more)."""
        with self._mutex:
            rec, r = self.runs.run(run), self.runs.results(run).get((step, path))
            q = (r or {}).get("question")
            if not rec or rec["state"] != "needs" or not r or r["state"] != "needs" or not q:
                raise ValueError("This question was answered already.")
            if choice not in [c["id"] for c in q["choices"]]:
                raise ValueError("That isn't one of the answers.")
            now, out, rows = self.now(), r["out"], r["checks"]

            def right(out_, ways, words):
                left = [w for w in q.get("left") or [] if choice != "enter" or w["value"] != q["field"]]
                if left:
                    self.runs.save(run, step, path, "needs", out=out_, ways=ways, checks=rows + [{"ok": True, "words": words, "value": q["field"]}], question=_check_question(out_, left), began=r["began"])
                    return
                self.runs.save(run, step, path, "right", out=out_, ways=ways, checks=rows + [{"ok": True, "words": words, "value": ""}], by="you", began=r["began"], ended=now)
            if choice == "stop":
                self.runs.mark(run, "stopped", "You stopped it.", now=now)
                return
            if choice == "skip":
                self.runs.save(run, step, path, "skipped", checks=rows, by="you", began=r["began"], ended=now)
            elif choice == "again":
                self.runs.drop(run, step, path)
                self._as_it_is_now(rec)
            elif q["kind"] == "try":
                self.runs.save(run, step, path, "allowed", began=r["began"])
            elif q["kind"] in ("ask", "way"):
                right({"answer": choice, "_show": {"text": q["words"]}}, [choice], f"You said {choice}")
            elif choice == "enter":
                text = values.as_text(value).strip()[:4000]
                if not text:
                    raise ValueError("Type a value first.")
                right(dict(out, **{q["field"]: text}), r["ways"], "You gave this value")
            elif choice == "use":
                right(out, ["each", "after"] if q["kind"] == "many" else r["ways"], "You accepted it")
            elif choice == "done":
                right(out, r["ways"], "You looked: it's there")
            else:
                raise ValueError("That isn't one of the answers.")
            after = self.runs.results(run).get((step, path))
            if after and after["state"] == "needs":                 # one more thing to look at
                self.runs.mark(run, "needs", after["question"]["words"], now=now)
                return
            self.runs.mark(run, "queued", now=now)
        self._bell.set()


def _only_one():
    """Two programs working on the same runs would do things twice: the second one doesn't start."""
    f = open(store.folder() / "engine.lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise Refused("Tlav Workflows already runs on this computer.") from None
    return f
