"""Tlav Workflows: the core. Nothing is lost, nothing is done twice, and nothing wrong is called right."""

import json
import os
import subprocess
import sys
import time

import pytest

from tlav.flows import checks, engine, steps, store, values
from tlav.flows.values import compare, dates, number, numbers, numbers_in


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    for n in ("in", "out"):
        (tmp_path / n).mkdir()
    return tmp_path


class Pulled(BaseException):
    """The plug."""


def flow(steps_, wires, **kw):
    return store.clean(dict({"id": "wtest0001", "name": "Test", "on": True, "steps": [dict({"id": i, "kind": k, "set": s}, **(e[0] if e else {})) for i, k, s, *e in steps_],
                             "wires": [dict(zip(("from", "to", "way"), w)) for w in wires]}, **kw))


def val(step, value, key=None):
    return dict({"step": step, "value": value}, **({"key": key} if key else {}))


def finish(eng, run):
    eng.work_all()
    return eng.runs.run(run)


def close(eng):
    eng.runs.close()
    eng._unlock()


# ------------------------------------------------------------------ values

@pytest.mark.parametrize("text, means", [
    ("184.20 €", ["184.20"]), ("1.842,00", ["1842"]), ("1,842.00 EUR", ["1842"]), ("1 842,00 €", ["1842"]), ("1'234.50", ["1234.5"]), ("12,34,567.50", ["1234567.5"]),
    ("1.842", ["1842", "1.842"]), ("0.125", ["0.125"]), ("-5", ["-5"]), ("(12.00)", ["-12"]), ("Rs. 500", ["500"]), ("45 kWh", ["45"]), ("٣٤", ["34"]),
    ("5 apples in a box", []), ("abc", []), ("1.2.3", []), ("12 Dec 2026", []), ("2026-12-12", []), ("", []), ("1 84,20", []), ("9" * 90, []), ("€", [])])
def test_numbers_as_people_write_them(text, means):
    from decimal import Decimal
    assert numbers(text) == {Decimal(m) for m in means}


def test_a_piece_of_a_number_is_not_found_in_a_text():
    found = [w for w, _ in numbers_in("Bill 2026 184.20 € and 1 842,00 total")]
    assert "842,00" not in found and "1 842,00" in found and "184.20" in found


@pytest.mark.parametrize("text, n", [("12 December 2026", 1), ("12.12.2026", 1), ("03/04/2026", 2), ("Dezember 12, 2026", 1), ("1er janvier 2026", 1), ("2026/1/5", 1),
                                     ("31.02.2026", 0), ("3 de mayo de 2026", 1), ("2026年1月5日", 1), ("hello", 0), ("184.20", 0), ("", 0)])
def test_dates_as_people_write_them(text, n):
    assert len(dates(text)) == n


def test_comparing():
    assert compare("184.20 €", "over", 100) and not compare("99,99", "over", "100") and compare("1.842,00", "is", "1842") and compare(" Café ", "is", "café")
    assert compare("12.12.2026", "after", "2026-12-11") and compare("a bill", "has", "BILL") and compare("", "empty") and compare([], "empty") and compare(["Food", "Rent"], "has", "rent")
    with pytest.raises(values.Unclear):
        compare("1.842", "over", "100")
    for a, how, b in (("abc", "over", "5"), ("", "over", "5"), ("5", "over", ""), ("5", "before", "6"), ("x", "has", ""), ("x", "nonsense", "y")):
        with pytest.raises(ValueError):
            compare(a, how, b)


def test_one_value_keeps_its_kind_and_words_around_it_make_a_text():
    look = lambda r: [1, 2] if r["value"] == "l" else 5      # noqa: E731
    assert values.fill([val("s1", "l")], look) == [1, 2] and values.fill(["No. ", val("s1", "n")], look) == "No. 5" and values.fill(val("s1", "n"), look) == 5
    assert values.fill([{"name": "A", "value": [val("s1", "n"), " kg"]}], look) == [{"name": "A", "value": "5 kg"}]


def test_checks_never_say_yes_to_something_empty():
    say = lambda c, v, last=None: checks.one(c, {"a": v}, lambda k: "It", lambda k: last).ok       # noqa: E731
    for what in ("full", "number", "date", "words", "rows"):
        for v in ("", None, "  ", [], {}):
            assert not say({"what": what, "value": "a", "words": ["x"], "n": 1}, v), (what, v)
    assert say({"what": "number", "value": "a", "min": 1, "max": 200}, "184.20 €") and not say({"what": "number", "value": "a", "max": 100}, "184.20 €")
    assert not say({"what": "number", "value": "a", "max": 100}, "1.842")                        # it could be 1842
    assert say({"what": "words", "value": "a", "words": ["Bill", "Letter"]}, "bill ") and not say({"what": "words", "value": "a", "words": ["Bill"]}, "Billing")
    assert say({"what": "new", "value": "a"}, "b", "a") and not say({"what": "new", "value": "a"}, "A ", "a") and say({"what": "new", "value": "a"}, "a", None)


# ------------------------------------------------------------------ steps

def test_file_names_from_any_text_stay_in_the_folder(home):
    for bad in ("../../etc/passwd", "..\\..\\x", "/etc/passwd", "C:\\x", "a/b", "x\0y", "\u202egpj.exe", "con", "NUL.txt", "a" * 400 + ".pdf", "  . "):
        try:
            p = steps.inside(home / "in", bad)
        except steps.StepError:
            continue
        assert p.parent == home / "in" and len(p.name.encode()) <= 184 and "\0" not in p.name
    for empty in ("", "..", " . ", "\n"):
        with pytest.raises(steps.StepError):
            steps.file_name(empty)


@pytest.mark.skipif(os.name == "nt", reason="links need rights on Windows")
def test_a_link_that_leads_out_of_the_folder_is_refused(home):
    os.symlink(home / "out", home / "in" / "away")
    with pytest.raises(steps.StepError):
        steps.inside(home / "in", "away", "x.txt")


def ctx(**kw):
    return steps.Ctx(kw)


def go(kind, **kw):
    k, c = steps.KINDS[kind], ctx(**kw)
    return k.run(c, k.prepare(c))


def test_moving_never_overwrites_and_keeps_the_kind_of_file(home):
    (home / "out" / "a.pdf").write_text("old")
    (home / "in" / "a.pdf").write_text("new")
    got = go("move", file=str(home / "in" / "a.pdf"), folder=str(home / "out"))
    assert got.out["name"] == "a (2).pdf" and got.said[0].ok and (home / "out" / "a.pdf").read_text() == "old" and not (home / "in" / "a.pdf").exists()
    got = go("move", file=got.out["file"], folder=str(home / "out"), sub="2026: Bills", name="City Power", how="copy")
    assert got.out["name"] == "City Power.pdf" and got.out["folder"].endswith("2026- Bills") and (home / "out" / "a (2).pdf").exists()
    with pytest.raises(steps.StepError):
        go("move", file=str(home / "in" / "gone.pdf"), folder=str(home / "out"))


@pytest.mark.parametrize("head, sep, code", [("Name;Amount\r\nMüller;5\r\n", ";", "cp1252"), ("Name,Amount\nMüller,5", ",", "utf-8"), ("Name\tAmount\r\nMüller\t5\r\n", "\t", "utf-16"),
                                             ("sep=;\r\nName;Amount\r\nMüller;5\r\n", ";", "utf-8")])
def test_a_row_is_added_the_way_the_table_is_written(home, head, sep, code):
    t = home / "out" / "t.csv"
    t.write_bytes(head.encode(code))
    got = go("row", table=str(t), columns=[{"name": "amount", "value": "184,20"}, {"name": "Name", "value": "Größe & Co"}])
    text = t.read_bytes().decode(code)
    assert got.said[0].ok and got.out["number"] == 2 and text.startswith(head) and text.rstrip().splitlines()[-1] in (f"Größe & Co{sep}184,20", f'Größe & Co{sep}"184,20"')
    cols, rows = steps.rows_of(t)
    assert cols == ["Name", "Amount"] and rows[0]["Name"] == "Müller" and rows[1] == {"Name": "Größe & Co", "Amount": "184,20"}


def test_a_new_table_opens_in_excel_and_runs_nothing(home):
    t = home / "out" / "new.csv"
    for v in ("=cmd|'/c calc'!A1", "+49 30 1234 567 88", "-12.50", "@x", "line\nbreak"):
        assert go("row", table=str(t), columns=[{"name": "V", "value": v}, {"name": "W", "value": "a;b,\"c\""}]).said[0].ok
    raw = t.read_bytes()
    _cols, rows = steps.rows_of(t)
    assert raw.startswith(b"\xef\xbb\xbfV,W\r\n") and [r["V"][:2] for r in rows] == ["'=", "'+", "-1", "'@", "li"] and rows[0]["W"] == 'a;b,"c"' and len(rows) == 5


def test_a_table_without_that_column_or_that_isnt_one(home):
    t = home / "out" / "t.csv"
    t.write_text("A,B\n1,2\n")
    with pytest.raises(steps.StepError, match="no column"):
        go("row", table=str(t), columns=[{"name": "C", "value": "1"}])
    with pytest.raises(steps.StepError, match="empty"):
        go("row", table=str(t), columns=[{"name": "A", "value": ""}])
    (home / "out" / "x.xlsx").write_bytes(b"PK\3\4....")
    with pytest.raises(steps.StepError, match="CSV"):
        go("row", table=str(home / "out" / "x.xlsx"), columns=[{"name": "A", "value": "1"}])
    assert t.read_text() == "A,B\n1,2\n"


# ------------------------------------------------------------------ the board

def test_the_board_says_what_is_missing():
    def says(steps_, wires):
        return " ".join(p["words"] for p in engine.Plan(flow(steps_, wires)).problems())
    assert "no start" in says([], [])
    assert "one start" in says([("s1", "button", {}), ("s2", "button", {})], [])
    assert "isn't connected" in says([("s1", "button", {}), ("s2", "ask", {"text": "x"})], [])
    assert "circle" in says([("s1", "button", {}), ("s2", "ask", {"text": "x"}), ("s3", "ask", {"text": "x"})], [("s1", "s2"), ("s2", "s3", "yes"), ("s3", "s2", "yes")])
    assert "still empty" in says([("s1", "button", {}), ("s2", "ask", {})], [("s1", "s2")])
    assert "doesn't come before" in says([("s1", "button", {}), ("s2", "ask", {"text": [val("s3", "answer")]}), ("s3", "ask", {"text": "x"})], [("s1", "s2"), ("s1", "s3")])
    assert "doesn't give" in says([("s1", "button", {}), ("s2", "ask", {"text": [val("s1", "nope")]})], [("s1", "s2")])
    assert "way that isn't" in says([("s1", "button", {}), ("s2", "ask", {"text": "x"}), ("s3", "stop", {})], [("s1", "s2"), ("s2", "s3", "maybe")])
    assert "newer version" in says([("s1", "button", {}), ("s2", "hologram", {})], [("s1", "s2")])
    each = [("s1", "button", {}), ("s2", "each", {"list": [val("s1", "answer")]}), ("s3", "ask", {"text": [val("s2", "item")]})]
    assert says(each, [("s1", "s2"), ("s2", "s3", "each")]) == ""
    assert "outside of it" in says(each, [("s1", "s2"), ("s2", "s3", "after")])
    assert "same step" in says(each, [("s1", "s2"), ("s2", "s3", "after"), ("s2", "s3", "each")])
    assert "from outside" in says(each + [("s4", "ask", {"text": "x"})], [("s1", "s2"), ("s2", "s3", "each"), ("s1", "s4"), ("s4", "s3", "yes")])


def bills(home, trying=False):
    """A file comes in; big ones ask first; then a row and the file into its folder."""
    f = flow([("s1", "new_file", {"folder": str(home / "in")}), ("s2", "if", {"a": val("s1", "name"), "how": "has", "b": "bill"}),
              ("s3", "row", {"table": str(home / "out" / "bills.csv"), "columns": [{"name": "File", "value": [val("s1", "name")]}, {"name": "Say", "value": ["got ", val("s1", "name")]}]}),
              ("s4", "move", {"file": val("s1", "file"), "folder": str(home / "out"), "sub": "Bills"}), ("s5", "write", {"folder": str(home / "out"), "name": "log.txt", "how": "add", "text": ["did ", val("s4", "name")]}),
              ("s6", "write", {"folder": str(home / "out"), "name": "other.txt", "text": "not a bill"})],
             [("s1", "s2"), ("s2", "s3", "yes"), ("s3", "s4"), ("s4", "s5"), ("s2", "s6", "no")])
    (home / "in" / "bill 1.pdf").write_bytes(b"%PDF one")
    return f, {"file": str(home / "in" / "bill 1.pdf")}


def test_a_run_from_start_to_end(home):
    f, given = bills(home)
    e = engine.Engine()
    r = finish(e, e.begin(f, given))
    assert (r["state"], r["words"]) == ("right", "") and (home / "out" / "Bills" / "bill 1.pdf").read_bytes() == b"%PDF one" and not (home / "in" / "bill 1.pdf").exists()
    assert (home / "out" / "bills.csv").read_text("utf-8-sig") == "File,Say\nbill 1.pdf,got bill 1.pdf\n" and (home / "out" / "log.txt").read_text() == "did bill 1.pdf\n"
    res = e.runs.results(r["id"])
    assert ("s6", "") not in res and all(x["state"] == "right" and x["checks"] and all(c["ok"] for c in x["checks"]) for x in res.values())
    close(e)


def snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted((root).rglob("*")) if p.is_file() and "home" not in p.parts[len(root.parts):][:1]}


def everything(home):
    """Every kind of step that changes something, in a loop, with values from one to the next."""
    (home / "in" / "list.csv").write_text("Name,Sum\nÄnne,5\nBo,184.20\nCy,7\n", "utf-8")
    for n in ("Änne", "Bo", "Cy"):
        (home / "in" / f"{n}.txt").write_text("file of " + n, "utf-8")
    return flow([("s1", "button", {}), ("s2", "table", {"table": str(home / "in" / "list.csv")}), ("s3", "each", {"list": val("s2", "rows")}),
                 ("s4", "if", {"a": val("s3", "item", "Sum"), "how": "over", "b": "100"}),
                 ("s5", "move", {"file": [str(home / "in") + os.sep, val("s3", "item", "Name"), ".txt"], "folder": str(home / "out"), "sub": "big"}),
                 ("s6", "move", {"file": [str(home / "in") + os.sep, val("s3", "item", "Name"), ".txt"], "folder": str(home / "out"), "how": "copy", "name": [val("s3", "number")]}),
                 ("s7", "row", {"table": str(home / "out" / "sum.csv"), "columns": [{"name": "Who", "value": [val("s3", "item", "Name")]}, {"name": "No", "value": val("s3", "number")}]}),
                 ("s8", "write", {"folder": str(home / "out"), "name": "log.txt", "how": "add", "text": [val("s3", "item", "Name"), " done"]}),
                 ("s9", "write", {"folder": str(home / "out"), "name": "end.txt", "text": [val("s2", "count"), " rows"]})],
                [("s1", "s2"), ("s2", "s3"), ("s3", "s4", "each"), ("s4", "s5", "yes"), ("s4", "s6", "no"), ("s5", "s7"), ("s6", "s7"), ("s7", "s8"), ("s3", "s9", "after")])


def pull_at(n):
    """The plug goes at the n-th point."""
    left = [n]

    def point(_name):
        left[0] -= 1
        if left[0] == 0:
            raise Pulled()
    return point, left


def fresh(home):
    import shutil
    for d in ("in", "out", "home"):
        shutil.rmtree(home / d)
        (home / d).mkdir()


def test_the_plug_pulled_at_every_point_loses_and_repeats_nothing(home):
    f = everything(home)
    e = engine.Engine()
    seen = []
    e.point = seen.append
    r = finish(e, e.begin(f))
    assert r["state"] == "right", r["words"]
    want = snapshot(home)
    close(e)
    assert (home / "out" / "log.txt").read_text("utf-8") == "Änne done\nBo done\nCy done\n" and "out" + os.sep + "big" + os.sep + "Bo.txt" in want
    assert {"move:copied", "move:before", "row:half", "write:half", "prepared", "started", "done", "saved"} <= set(seen)
    for n in range(1, len(seen) + 1):
        fresh(home)
        f = everything(home)
        e = engine.Engine()
        run = e.begin(f)
        e.point, left = pull_at(n)
        with pytest.raises(Pulled):
            e.work_all()
        close(e)
        # and once more while it goes on
        e = engine.Engine()
        e.point, left = pull_at(1 + n % 3)
        try:
            e.work_all()
        except Pulled:
            pass
        close(e)
        e = engine.Engine()
        r = finish(e, run)
        assert r["state"] == "right", (n, seen[n - 1], r["words"])
        assert snapshot(home) == want, (n, seen[n - 1])
        close(e)


def test_a_really_killed_program_goes_on(home):
    """Not a made-up stop: the process is killed from outside, at random moments."""
    import random
    code = ("import sys,time; from tlav.flows import engine\ne = engine.Engine()\ne.point = lambda n: time.sleep(.004)\nprint('up', flush=True)\ne.work_all()\n")
    f = everything(home)
    e = engine.Engine()
    run = e.begin(f)
    close(e)
    rnd, kills = random.Random(5), 0
    for _ in range(40):
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        p.stdout.readline()
        try:
            p.wait(rnd.uniform(.01, .09))
            break
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            kills += 1
    e = engine.Engine()
    r = finish(e, run)
    assert r["state"] == "right", r["words"]
    assert kills >= 2 and (home / "out" / "log.txt").read_text("utf-8") == "Änne done\nBo done\nCy done\n" and len(steps.rows_of(home / "out" / "sum.csv")[1]) == 3
    assert sorted(p.name for p in (home / "out").rglob("*") if p.is_file()) == ["1.txt", "3.txt", "Bo.txt", "end.txt", "log.txt", "sum.csv"]
    close(e)


def test_cut_off_while_writing_and_someone_else_wrote_too(home):
    f, given = bills(home)
    e = engine.Engine()
    run = e.begin(f, given)

    def point(n):
        if n == "row:half":
            raise Pulled()
    e.point = point
    with pytest.raises(Pulled):
        e.work_all()
    close(e)
    with open(home / "out" / "bills.csv", "ab") as t:
        t.write(b"\r\nmine,mine\r\n")
    e = engine.Engine()
    r = finish(e, run)
    assert r["state"] == "needs" and "Please look" in r["words"]                  # it asks, and touches nothing
    e.answer(run, "s3", "", "done")
    assert finish(e, run)["state"] == "right"
    with pytest.raises(ValueError):
        e.answer(run, "s3", "", "done")
    close(e)


# ------------------------------------------------------------------ questions, trying, stopping

def test_trying_asks_before_anything_is_changed(home):
    f, given = bills(home)
    e = engine.Engine()
    run = e.begin(f, given, trying=True)
    before = snapshot(home)
    asked = []
    for _ in range(3):
        r = finish(e, run)
        assert r["state"] == "needs"
        step = next(k for k, x in e.runs.results(run).items() if x["state"] == "needs")
        asked.append(r["words"])
        assert _ or snapshot(home) == before
        e.answer(run, *step, "yes")
    assert finish(e, run)["state"] == "right" and "Add a row to bills.csv" in asked[0] and asked[1] == "Move bill 1.pdf into out/Bills?" and (home / "out" / "log.txt").exists()
    close(e)


def test_a_wrong_result_is_never_green(home):
    f = flow([("s1", "button", {}, {"checks": [{"what": "number", "value": "answer", "min": 1}]}), ("s2", "write", {"folder": str(home / "out"), "name": "n", "text": [val("s1", "answer")]})], [("s1", "s2")])
    e = engine.Engine()
    run = e.begin(f, {"answer": "lots"})
    r = finish(e, run)
    assert r["state"] == "needs" and not list((home / "out").iterdir())
    with pytest.raises(ValueError):
        e.answer(run, "s1", "", "enter", "  ")
    with pytest.raises(ValueError):
        e.answer(run, "s1", "", "nonsense")
    e.answer(run, "s1", "", "enter", "12")
    assert finish(e, run)["state"] == "right" and (home / "out" / "n.txt").read_text() == "12" and e.runs.results(run)[("s1", "")]["by"] == "you"
    run = e.begin(f, {"answer": ""})
    finish(e, run)
    e.answer(run, "s1", "", "skip")
    assert finish(e, run)["state"] == "right" and len(list((home / "out").iterdir())) == 1            # (what comes after a skipped step is skipped too)
    close(e)


def test_ask_me_wait_and_stop(home):
    now = [1000.0]
    f = flow([("s1", "button", {}), ("s2", "wait", {"n": 2, "unit": "hours"}), ("s3", "ask", {"text": "Go on?"}), ("s4", "write", {"folder": str(home / "out"), "name": "yes", "text": "y"}),
              ("s5", "stop", {"text": "You said no"})], [("s1", "s2"), ("s2", "s3"), ("s3", "s4", "yes"), ("s3", "s5", "no")])
    e = engine.Engine(now=lambda: now[0])
    a, b = e.begin(f), e.begin(f)
    assert finish(e, a)["state"] == "waiting" and e.runs.wake_at() == 1000 + 7200
    close(e)
    now[0] += 7100
    e = engine.Engine(now=lambda: now[0])
    assert finish(e, a)["state"] == "waiting"
    now[0] += 101
    assert finish(e, a)["state"] == "needs" and finish(e, b)["state"] == "needs"
    e.answer(a, "s3", "", "yes")
    e.answer(b, "s3", "", "no")
    e.work_all()
    assert e.runs.run(a)["state"] == "right" and (e.runs.run(b)["state"], e.runs.run(b)["words"]) == ("right", "You said no") and len(list((home / "out").iterdir())) == 1
    c = e.begin(f)
    e.work_all()
    assert e.stop(c) and not e.stop(c) and e.runs.run(c)["state"] == "stopped"
    close(e)


def test_a_failed_run_goes_on_from_there(home):
    f, given = bills(home)
    (home / "out" / "bills.csv").write_text("Other\n1\n")
    e = engine.Engine()
    run = e.begin(f, given)
    r = finish(e, run)
    assert r["state"] == "failed" and "no column" in r["words"] and (home / "in" / "bill 1.pdf").exists()
    (home / "out" / "bills.csv").unlink()
    assert e.again(run) and finish(e, run)["state"] == "right" and not e.again(run)
    close(e)


def test_going_on_uses_what_was_put_right(home):
    f, given = bills(home)
    (home / "out" / "bills.csv").write_text("Datei,Say\n")
    store.save_flow(f)
    e = engine.Engine()
    run = e.begin(f, given)
    assert finish(e, run)["state"] == "failed"
    f["steps"][2]["set"]["columns"][0]["name"] = "Datei"
    f["steps"][2]["checks"] = [{"what": "number", "value": "number", "min": 5}]
    store.save_flow(f)
    assert e.again(run) and finish(e, run)["state"] == "needs"
    f["steps"][2]["checks"] = []
    f["steps"][3]["set"]["sub"] = "Elsewhere"
    store.save_flow(f)
    e.answer(run, "s3", "", "use")
    assert finish(e, run)["state"] == "right" and (home / "out" / "Bills" / "bill 1.pdf").exists()          # an answer alone changes nothing
    assert (home / "out" / "bills.csv").read_text().splitlines()[1] == "bill 1.pdf,got bill 1.pdf"
    # a workflow that was built anew doesn't fit what is done already: the run stays as it was
    (home / "in" / "bill 2.pdf").write_bytes(b"x")
    (home / "out" / "bills.csv").write_text("Other\n")
    f["steps"][1] = {"id": "s2", "kind": "ask", "title": "", "x": 0, "y": 0, "set": {"text": "?"}, "checks": []}
    g, _ = bills(home)
    run = e.begin(g, {"file": str(home / "in" / "bill 2.pdf")})
    assert finish(e, run)["state"] == "failed"
    store.save_flow(f)
    assert e.again(run) and e.runs.run(run)["plan"]["steps"][1]["kind"] == "if"
    close(e)


def test_something_unexpected_is_told_and_never_right(home):
    class Odd(steps.Button):
        def run(self, c, i):
            raise ZeroDivisionError("oh")
    e = engine.Engine(kinds=dict(steps.KINDS, button=Odd()))
    r = finish(e, e.begin(flow([("s1", "button", {})], [])))
    assert r["state"] == "failed" and "ZeroDivisionError" in r["words"]
    close(e)


# ------------------------------------------------------------------ limits, storage

def test_a_workflow_that_feeds_itself_ends(home):
    f = flow([("s1", "new_file", {"folder": str(home / "in")}), ("s2", "write", {"folder": str(home / "in"), "name": "again", "text": "x"})], [("s1", "s2")])
    e = engine.Engine()
    (home / "in" / "a.txt").write_text("a")
    last, n = str(home / "in" / "a.txt"), 0
    with pytest.raises(engine.Refused, match="keeps starting itself"):
        while n < 50:
            run = e.begin(f, {"file": last}, cause=last)
            assert finish(e, run)["state"] == "right"
            last, n = e.runs.results(run)[("s2", "")]["out"]["file"], n + 1
    assert n == engine.DEPTH + 1
    f["limit"] = n + 1
    e.begin(f, {"file": str(home / "in" / "a.txt")})
    with pytest.raises(engine.Refused, match="limit"):
        e.begin(f, {"file": str(home / "in" / "a.txt")})
    close(e)


def test_only_one_engine_at_a_time_and_a_damaged_list_of_runs(home):
    e = engine.Engine()
    with pytest.raises(engine.Refused):
        engine.Engine()
    e.begin(flow([("s1", "button", {})], []))
    close(e)
    db = home / "home" / "flows" / "runs.db"
    db.write_bytes(b"not a database at all" * 100)
    e = engine.Engine()
    assert e.runs.list() == [] and list(db.parent.glob("runs.damaged-*.db"))                 # put aside, not deleted
    close(e)


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has file names that are no text")
def test_a_file_name_that_is_no_text(home):
    name = os.fsdecode(b"bill \xff\xfe.pdf")
    (home / "in" / name).write_bytes(b"x")
    f = flow([("s1", "new_file", {"folder": str(home / "in")}), ("s2", "move", {"file": val("s1", "file"), "folder": str(home / "out")})], [("s1", "s2")])
    e = engine.Engine()
    r = finish(e, e.begin(f, {"file": str(home / "in" / name)}, cause=str(home / "in" / name)))
    assert r["state"] == "right", r["words"]
    assert os.listdir(os.fsencode(home / "out")) == [b"bill \xff\xfe.pdf"] and json.dumps(r)
    close(e)


def test_broken_settings_are_told_and_never_crash(home):
    for kind in steps.KINDS:
        for x in steps.KINDS[kind].fields:
            for odd in (5, True, 1.5, "x", [None], [5], {}, {"a": 1}, [[]], "\ud800", None):
                f = flow([("s1", "button", {}), ("s2", kind, {x["id"]: odd}), ("s3", "ask", {"text": [val("s2", "text")]})], [("s1", "s2"), ("s2", "s3")])
                assert isinstance(engine.Plan(f).problems(), list)                 # no crash
                f["steps"][1]["checks"] = [{"what": odd if isinstance(odd, str) else "words", "value": "text", "words": odd, "min": odd}]
                assert isinstance(engine.Plan(f).problems(), list)
    for wires in (5, [5], [{"from": [], "to": {}}], [{"from": "s1"}], None):
        assert store.clean({"steps": [{"id": "s1", "kind": "button"}], "wires": wires})["wires"] == []


def test_workflow_files(home):
    f = store.save_flow(flow([("s1", "button", {}, {"x": 5, "y": float("nan")})], [("s1", "s9")]))
    assert store.load_flow(f["id"])["wires"] == [] and store.flows()[0]["name"] == "Test"
    (home / "home" / "flows" / "wbroken1.json").write_text("{", "utf-8")
    assert [x.get("broken") is not None for x in store.flows()] == [False, True]
    for bad in ("../x", "", "A" * 50):
        with pytest.raises(store.StoreError):
            store.load_flow(bad)
    for bad in ([], {}, {"steps": [5]}, {"steps": [{"id": "x", "kind": "button"}]}, {"steps": [{"id": "s1", "kind": "a"}, {"id": "s1", "kind": "a"}]}):
        with pytest.raises(store.StoreError):
            store.clean(bad)
    store.save_key("telegram", "123:abc")
    assert store.keys() == {"telegram": "123:abc"} and "123:abc" not in json.dumps(store.flows())
    if os.name != "nt":
        assert (home / "home" / "flows" / "keys").stat().st_mode & 0o77 == 0
    store.save_key("telegram", None)
    assert store.keys() == {}


def test_old_runs_go_and_open_ones_stay(home, monkeypatch):
    monkeypatch.setattr(store, "KEEP", 5)
    e = engine.Engine()
    f, g = flow([("s1", "button", {})], []), flow([("s1", "button", {}), ("s2", "ask", {"text": "?"})], [("s1", "s2")])
    first = e.begin(g)
    for _ in range(12):
        e.begin(f)
    e.work_all()
    assert len(e.runs.list(n=100)) == 6 and e.runs.run(first)["state"] == "needs"
    close(e)


def test_the_worker_in_its_own_thread(home):
    f, given = bills(home)
    told = []
    e = engine.Engine(tell=told.append)
    e.start()
    run = e.begin(f, given)
    for _ in range(200):
        if e.runs.run(run)["state"] == "right":
            break
        time.sleep(.02)
    assert e.runs.run(run)["state"] == "right" and [t["state"] for t in told if t["what"] == "run"] == ["queued", "running", "right"]
    t0 = time.time()
    e.close()
    assert time.time() - t0 < 5
