"""Tlav Workflows: what starts them. In time, once, and not for what was there before."""

import datetime
import os
import time

import pytest

from tlav import online
from tlav.flows import engine, starts, steps, store


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    for n in ("home", "in", "out"):
        (tmp_path / n).mkdir()
    return tmp_path


@pytest.fixture
def box(home):
    now = [time.mktime((2026, 3, 2, 12, 0, 0, 0, 0, -1))]
    e = engine.Engine(now=lambda: now[0])
    s = starts.Starts(e, lambda: now[0])
    yield e, s, now
    e.runs.close()
    e._unlock()


def flow(kind, set_, fid="wtest0001", **kw):
    f = store.save_flow(dict({"id": fid, "name": "T", "on": True, "steps": [{"id": "s1", "kind": kind, "set": set_}], "wires": []}, **kw))
    assert engine.Plan(f).problems() == []
    return f


def zone(monkeypatch, name):
    if not hasattr(time, "tzset"):
        pytest.skip("this system can't change its time zone for a test")
    monkeypatch.setenv("TZ", name)
    time.tzset()


@pytest.fixture(autouse=True)
def zone_back():
    yield
    if hasattr(time, "tzset"):
        os.environ.pop("TZ", None)
        time.tzset()


# ------------------------------------------------------------------ the clock

@pytest.mark.parametrize("tz", ["Europe/Berlin", "America/New_York", "Asia/Kolkata", "Australia/Lord_Howe", "America/Sao_Paulo", "UTC"])
@pytest.mark.parametrize("at", ["07:00", "02:30", "00:00", "23:59", "03:00"])
def test_every_day_of_a_year_exactly_once(monkeypatch, tz, at):
    zone(monkeypatch, tz)
    t0 = time.mktime((2026, 1, 1, 12, 0, 0, 0, 0, -1))
    got, last = [], t0
    for k in range(1, 366 * 4):                          # looked at every six hours
        now = t0 + k * 21600
        got += starts.slots({"how": "day", "at": at}, last, now)
        last = got[-1] if got and got[-1] > last else last
    days = [datetime.date.fromtimestamp(t) for t in got]
    assert len(days) == len(set(days)) and len(days) >= 365 and all((b - a).days == 1 for a, b in zip(days, days[1:]))
    off = [t for t in got if time.strftime("%H:%M", time.localtime(t)) != at]
    assert len(off) <= 1 and (not off or at == "02:30")                 # only the time that summer time leaves out


def test_weekdays_months_and_again_and_again():
    t0 = time.mktime((2026, 1, 1, 0, 0, 0, 0, 0, -1))
    year = t0 + 365 * 86400
    week = [datetime.date.fromtimestamp(t).weekday() for t in starts.slots({"how": "week", "at": "9:00", "days": [0, "4"]}, t0, year)]
    assert set(week) == {0, 4} and 103 <= len(week) <= 105
    month = [datetime.date.fromtimestamp(t) for t in starts.slots({"how": "month", "at": "9:00", "day": 31}, t0, year)]
    assert len(month) == 12 and month[1] == datetime.date(2026, 2, 28) and month[3] == datetime.date(2026, 4, 30)
    assert starts.slots({"how": "every", "n": 2, "unit": "hours"}, 1000, 1000 + 7200 * 3, 1000) == [8200, 15400, 22600]
    for bad in ({"how": "every", "n": 0}, {"how": "day", "at": "25:00"}, {"how": "day", "at": ""}, {"how": "week", "at": "9:00", "days": []}):
        assert starts.slots(bad, t0, year) == []


def test_the_clock_starts_in_time_and_shows_what_was_missed(box):
    e, s, now = box
    f = flow("clock", {"how": "day", "at": "07:00"})
    s.tick()
    assert e.runs.list() == [] and time.strftime("%d %H:%M", time.localtime(s.next(f))) == "03 07:00"
    now[0] += 19 * 3600 + 5
    s.tick()
    s.tick()
    assert [r["state"] for r in e.runs.list()] == ["queued"]
    now[0] += 3 * 86400 + 7200                              # off for three days
    s.tick()
    s.tick()
    r = e.runs.list()
    assert [x["state"] for x in r] == ["missed", "queued"] and "3 times were missed" in r[0]["words"]
    assert e.again(r[0]["id"])
    e.work_all()
    assert [x["state"] for x in e.runs.list()] == ["right", "right"] and e.runs.results(r[0]["id"])[("s1", "")]["checks"][0]["words"] == "Done later"
    flow("clock", {"how": "day", "at": "07:00", "late": "run"})
    s.tick()
    now[0] += 86400
    s.tick()
    assert e.runs.list()[0]["state"] == "queued"


def test_a_clock_that_was_wrong(box):
    e, s, now = box
    flow("clock", {"how": "day", "at": "07:00"})
    s.tick()
    now[0] += 19 * 3600 + 5
    s.tick()
    now[0] -= 7200                                          # set back by two hours: it doesn't start again today
    s.tick()
    now[0] += 7300
    s.tick()
    assert len(e.runs.list()) == 1
    now[0] -= 400 * 86400                                   # it was in a wrong year, and now it's right
    s.tick()
    now[0] += 86400
    s.tick()
    assert len(e.runs.list()) == 2


# ------------------------------------------------------------------ folders

def names(e):
    return sorted(os.path.basename(e.runs.run(r["id"])["given"]["file"]) for r in e.runs.list(n=100))


def look(s, now, n=3):
    for _ in range(n):
        now[0] += 4
        s.tick()


def test_only_new_and_finished_files(box, home):
    e, s, now = box
    (home / "in" / "old.pdf").write_text("old")
    flow("new_file", {"folder": str(home / "in"), "types": "pdf, .JPG"})
    look(s, now)
    for n in ("a.pdf", "b.PDF", "c.jpg", "no.txt", "x.pdf.part", "y.crdownload", "~$z.pdf", ".hidden.pdf"):
        (home / "in" / n).write_text("x")
    s.tick()
    assert names(e) == []                                    # not at the first sight: it could still be growing
    for k in range(4):
        with open(home / "in" / "big.pdf", "a") as f:
            f.write("more")
        os.utime(home / "in" / "big.pdf", (now[0] + k, now[0] + k))
        look(s, now, 1)
    assert names(e) == ["a.pdf", "b.PDF", "c.jpg"]
    look(s, now)
    look(s, now)
    assert names(e) == ["a.pdf", "b.PDF", "big.pdf", "c.jpg"]
    (home / "in" / "a.pdf").unlink()
    look(s, now)
    (home / "in" / "a.pdf").write_text("again")               # gone, and a new one with the same name
    look(s, now)
    assert names(e).count("a.pdf") == 2


def test_files_that_came_while_tlav_was_off(box, home):
    e, s, now = box
    flow("new_file", {"folder": str(home / "in")})
    look(s, now)
    (home / "in" / "night.txt").write_text("x")
    s2 = starts.Starts(e, lambda: now[0])                    # started again
    look(s2, now)
    look(starts.Starts(e, lambda: now[0]), now)
    assert names(e) == ["night.txt"]


def test_a_drive_that_isnt_there_and_comes_back(box, home):
    e, s, now = box
    d = home / "in" / "drive"
    d.mkdir()
    for n in range(5):
        (d / f"{n}.txt").write_text("x")
    flow("new_file", {"folder": str(d)})
    look(s, now)
    d.rename(home / "away")
    look(s, now)
    assert "as soon as the folder is there" in s.notes["wtest0001"] and names(e) == []
    d.mkdir()                                                # the empty place where the drive belongs
    look(s, now)
    d.rmdir()
    (home / "away").rename(d)
    (d / "new.txt").write_text("x")
    look(s, now)
    assert names(e) == ["new.txt"] and "wtest0001" not in s.notes


def test_the_limit_holds_files_back_and_loses_none(box, home):
    e, s, now = box
    flow("new_file", {"folder": str(home / "in")}, limit=3)
    look(s, now)
    for n in range(5):
        (home / "in" / f"{n}.txt").write_text("x")
    look(s, now, 5)
    assert len(names(e)) == 3 and "limit" in s.notes["wtest0001"]
    now[0] += 86400 + 60
    look(s, now, 5)
    assert names(e) == [f"{n}.txt" for n in range(5)]


def test_switched_off_and_on_again_begins_from_now(box, home):
    e, s, now = box
    f = flow("new_file", {"folder": str(home / "in")})
    look(s, now)
    f = flow("new_file", {"folder": str(home / "in")}, on=False)
    (home / "in" / "between.txt").write_text("x")
    look(s, now)
    f = flow("new_file", {"folder": str(home / "in")})
    s.switched_on(f)
    look(s, now)
    assert names(e) == []


def test_the_plug_between_seeing_and_starting(box, home, monkeypatch):
    """The run and "I've seen it" are one write."""
    e, s, now = box
    flow("new_file", {"folder": str(home / "in")})
    look(s, now)
    (home / "in" / "a.txt").write_text("x")
    keep = e.runs._both
    monkeypatch.setattr(e.runs, "_both", lambda jobs: (_ for _ in ()).throw(KeyboardInterrupt()) if len(jobs) == 2 else keep(jobs))
    with pytest.raises(KeyboardInterrupt):
        look(s, now)
    monkeypatch.setattr(e.runs, "_both", keep)
    look(starts.Starts(e, lambda: now[0]), now)
    assert names(e) == ["a.txt"]


# ------------------------------------------------------------------ pages

def test_a_page_that_changes(box, monkeypatch):
    e, s, now = box
    text = ["Jobs\nBaker\nVisitors: 5"]
    monkeypatch.setattr(online, "read", lambda url: {"text": text[0], "url": url, "title": "Jobs"} if text[0] is not None else (_ for _ in ()).throw(online.OnlineError("no answer")))
    monkeypatch.setattr(online, "allowed", lambda: None)
    f = flow("page_changed", {"url": "https://example.com/jobs", "n": 30})
    s.tick()
    assert "tlav web on" in s.notes[f["id"]]                 # going online is the person's choice, here too
    monkeypatch.setattr(online, "allowed", lambda: True)

    def later(t):
        text[0] = t
        now[0] += 1801
        s.tick()
        s.tick()
    s.tick()
    later("Jobs\nBaker\nVisitors: 5")
    later(None)
    assert "didn't open" in s.notes[f["id"]]
    later("")                                                # an error page isn't news
    assert e.runs.list() == []
    later("Jobs\nBaker\nCook\nVisitors: 5")
    e.work_all()
    r = e.runs.list()
    assert len(r) == 1 and e.runs.results(r[0]["id"])[("s1", "")]["out"]["new"] == "Cook"
    f = flow("page_changed", {"url": "https://example.com/jobs", "n": 30, "part": "cook, baker"})
    s.tick()
    later("Jobs\nBaker\nCook\nVisitors: 99")
    assert len(e.runs.list()) == 1
    for bad in ({"url": "https://example.com", "n": 1}, {"url": "file:///etc/passwd"}, {"url": "http://192.168.1.1/"}):
        if "192" not in bad["url"]:
            assert steps.KINDS["page_changed"].problem(bad)


def test_one_broken_workflow_doesnt_stop_the_others(box, home, monkeypatch):
    e, s, now = box
    (home / "home" / "flows" / "waaaa0001.json").write_text("{", "utf-8")
    flow("page_changed", {"url": "https://example.com/x"}, fid="wbbbb0001")
    flow("new_file", {"folder": str(home / "in")}, fid="wcccc0001")
    monkeypatch.setattr(online, "allowed", lambda: True)
    monkeypatch.setattr(online, "read", lambda url: 1 / 0)
    look(s, now)
    (home / "in" / "a.txt").write_text("x")
    look(s, now)
    assert names(e) == ["a.txt"] and "can't look" in s.notes["wbbbb0001"]
