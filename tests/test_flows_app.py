"""Tlav Workflows: the local page's server. For this computer's person, and nobody else."""

import http.client
import json
import re
import threading
import time

import pytest

from tlav.flows import app as A
from tlav.flows import examples, starts, steps, store
from tlav.flows.engine import Plan


@pytest.fixture
def up(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    for n in ("home", "in", "out"):
        (tmp_path / n).mkdir()
    a = A.App(0)
    srv = A._listen(a, 18990)
    a.engine.start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    a.root = tmp_path
    yield a
    srv.shutdown()
    srv.server_close()
    a.close()


def call(a, path, body=None, raw=None, **head):
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=30)
    h = {"X-Tlav-Key": a.key}
    h.update({k.replace("_", "-"): v for k, v in head.items()})
    data = raw if raw is not None else json.dumps(body).encode() if body is not None else None
    c.request("POST" if data is not None else "GET", path, data, {k: v for k, v in h.items() if v is not None})
    r = c.getresponse()
    text = r.read()
    c.close()
    try:
        return r.status, json.loads(text)
    except ValueError:
        return r.status, text.decode("utf-8", "replace")


def button(a, **kw):
    f = call(a, "/api/new", {})[1]
    f["steps"] = [{"id": "s1", "kind": "button", "set": {}}, {"id": "s2", "kind": "write", "set": {"folder": str(a.root / "out"), "name": "x", "text": "hi"}}]
    f["wires"] = [{"from": "s1", "to": "s2", "way": ""}]
    return call(a, "/api/save", {"flow": dict(f, **kw)})[1]


def test_only_the_page_itself_may_ask(up):
    f = button(up)
    for head in ({"X_Tlav_Key": None}, {"X_Tlav_Key": "x"}, {"Host": "evil.example"}, {"Host": "evil.example:80"}, {"Host": "["}, {"Origin": "https://evil.example"}, {"Origin": "null"}):
        for path, body in (("/api/state", None), ("/api/places?path=/", None), ("/api/flow?id=" + f["id"], None), ("/api/start", {"id": f["id"]}), ("/api/delete", {"id": f["id"]})):
            assert call(up, path, body, **head)[0] == 403, (head, path)
    assert call(up, "/", Host="evil.example")[0] == 403 and call(up, "/quit", {})[0] == 403 and call(up, "/quit", {}, X_Tlav_Token="x")[0] == 403
    assert call(up, "/api/state")[1]["flows"][0]["id"] == f["id"] and not list((up.root / "out").iterdir())


def test_the_page_itself(up):
    code, text = call(up, "/")
    assert code == 200 and up.key in text and "/*TLAV_FLOWS*/" not in text
    data = json.loads(re.search(r"const T = (\{.*?\}) \|\| ", text + "|| ").group(1)) if "} || " in text else json.loads(text.split("const T = ", 1)[1].split(" || {", 1)[0])
    assert {k["id"] for k in data["kinds"]} >= {"button", "new_file", "clock", "facts", "row", "if", "each"} and all(k["about"] and k["icon"] and k["group"] for k in data["kinds"])
    # nothing from elsewhere, and nothing old browsers choke on
    page = A.PAGE.read_text("utf-8")
    assert 'src="http' not in page and "url(http" not in page and "(?<" not in page and "@import" not in page
    icons = set(re.findall(r'(\w+): ?"[.X|]+"', page)) | set(re.findall(r'(\w+):"[.X|]+"', page))
    assert {k["icon"] for k in data["kinds"]} <= icons and {e["icon"] for e in examples.cards()} <= icons


def test_the_page_is_told_every_way_and_value():
    """The page once had its own copy of this, and new steps had ways there that nobody could connect."""
    cards = {k: v.card() for k, v in steps.KINDS.items()}
    for k, kind in steps.KINDS.items():
        for how in [None] + [o[0] for f in kind.fields if f["id"] == "how" for o in f["options"]]:
            c = cards[k]["by"].get(how) or cards[k]
            s = {} if how is None else {"how": how}
            assert c["ways"] == [[w["id"], w["name"]] for w in kind.ways(s)], (k, how)
            assert k == "service" or c["gives"] == kind.gives_for(s), (k, how)              # (there the person names the values)
    assert cards["docs"]["ways"] == cards["look_up"]["ways"] == [["found", "found"], ["none", "not found"]]
    assert cards["own"]["by"]["yesno"]["ways"] == [["yes", "yes"], ["no", "no"]] and cards["own"]["by"]["rows"]["gives"].keys() == {"rows", "count"}


def test_making_running_and_deleting(up):
    f = button(up)
    assert f["problems"] == [] and f["on"] is False
    run = call(up, "/api/start", {"id": f["id"]})[1]["run"]
    for _ in range(100):
        r = call(up, f"/api/run?id={run}")[1]
        if r["state"] == "right":
            break
        time.sleep(.03)
    assert r["state"] == "right" and [x["state"] for x in r["results"]] == ["right", "right"] and (up.root / "out" / "x.txt").read_text() == "hi" and "intent" in r["results"][1] and r["results"][1]["intent"] is None
    assert call(up, "/api/on", {"id": f["id"], "on": True})[1]["on"] is True
    bad = call(up, "/api/save", {"flow": dict(f, steps=f["steps"] + [{"id": "s3", "kind": "ask", "set": {}}])})[1]
    assert bad["on"] is False and bad["problems"]                                    # a broken one isn't left running
    code, why = call(up, "/api/on", {"id": f["id"], "on": True})
    assert code == 409 and why["error"]
    c = call(up, "/api/copy", {"id": f["id"]})[1]
    assert c["id"] != f["id"] and c["on"] is False and call(up, "/api/import", {"flow": dict(f, on=True)})[1]["on"] is False
    call(up, "/api/delete", {"id": f["id"]})
    assert call(up, "/api/flow?id=" + f["id"])[0] == 404 and len(call(up, "/api/state")[1]["flows"]) == 2 and (up.root / "out" / "x.txt").exists()


def test_a_run_says_which_step_is_being_done(up, monkeypatch):
    f = button(up)
    monkeypatch.setattr(steps.KINDS["write"], "run", lambda c, i, keep=steps.KINDS["write"].run: (time.sleep(.6), keep(c, i))[1])
    run = call(up, "/api/start", {"id": f["id"]})[1]["run"]
    seen = set()
    for _ in range(40):
        r = call(up, f"/api/run?id={run}")[1]
        seen.add((r["state"], r["doing"]))
        time.sleep(.03)
    assert ("running", "s2") in seen and r["state"] == "right" and r["doing"] == ""


def test_a_small_model_is_said(up, monkeypatch):
    from tlav.hands import app as H
    f = call(up, "/api/new", {"example": "bills"})[1]
    for row, want in (({"name": "Qwen3.5-2B-Q4_K_M"}, True), ({"name": "Qwen3.5-4B-Q4_K_M"}, False), (None, False)):
        monkeypatch.setattr(H, "which_model", lambda row=row: row)
        assert call(up, "/api/flow?id=" + f["id"])[1]["model"] == {"name": row["name"] if row else "", "small": want}
    assert "model" not in button(up)


def test_a_second_reader_is_offered(up, monkeypatch):
    f = button(up)
    f["steps"][1] = {"id": "s2", "kind": "scan", "set": {"file": str(up.root / "in" / "a.png")}}
    for has, missing, better in (((), ["scan"], None), (("scan",), [], "see"), (("see",), [], "scan"), (("scan", "see"), [], None)):
        monkeypatch.setattr(up.ais, "there", lambda k, has=has: k in has)
        got = call(up, "/api/save", {"flow": f})[1]
        assert (got["missing"], got.get("better")) == (missing, better)


def test_odd_requests(up):
    f = button(up)
    for path, raw in (("/api/save", b"{"), ("/api/save", b"[]"), ("/api/save", b'{"flow": 5}'), ("/api/answer", b'{"run": "x"}'), ("/api/answer", b'{"run": 99, "step": "s1", "choice": "yes"}'), ("/api/stop", b'{"run": 99}'),
                      ("/api/on", b'{"id": "../../x"}'), ("/api/delete", b'{"id": "../state"}'), ("/api/nothing", b"{}"), ("/nothing", b"{}"), ("/api/start", b'{"id": "wnone0000"}'), ("/api/new", b'{"example": "x"}'),
                      ("/api/save", b"[" * 100000)):
        code, got = call(up, path, raw=raw)
        assert code in (200, 400, 404, 409) and (code != 200 or path == "/api/stop"), (path, raw[:40], code, got)
    for path in ("/api/run?id=x", "/api/run?id=999", "/api/flow?id=../x", "/api/news?after=x", "/api/x", "/x"):
        assert call(up, path)[0] in (400, 404)
    assert call(up, "/api/state")[0] == 200 and call(up, "/api/flow?id=" + f["id"])[0] == 200


def test_another_program_starts_it(up):
    f = call(up, "/api/new", {})[1]
    f = call(up, "/api/save", {"flow": dict(f, steps=[{"id": "s1", "kind": "called", "set": {}}, {"id": "s2", "kind": "write", "set": {"folder": str(up.root / "out"), "name": "c", "text": [{"step": "s1", "value": "text"}]}}],
                                            wires=[{"from": "s1", "to": "s2", "way": ""}])})[1]
    path = f["call"].split(str(up.port), 1)[1]
    assert call(up, path, raw=b"hello", X_Tlav_Key=None)[0] == 409                                   # switched off
    call(up, "/api/on", {"id": f["id"], "on": True})
    for head in ({"Origin": "https://evil.example"}, {"Sec_Fetch_Site": "cross-site"}, {"Host": "evil.example"}):
        assert call(up, path, raw=b"x", **head)[0] == 403
    for k in range(1, 25):                                                                             # one letter wrong, anywhere
        wrong = path[:-k] + ("a" if path[-k] != "a" else "b") + (path[-k + 1:] if k > 1 else "")
        assert wrong != path and call(up, wrong, raw=b"x")[0] == 403
    assert call(up, "/call/", raw=b"x")[0] == 403 and call(up, f"/call/{f['id']}/", raw=b"x")[0] == 403
    assert call(up, path, raw="hällo".encode(), X_Tlav_Key=None)[0] == 200
    for _ in range(100):
        if (up.root / "out" / "c.txt").exists():
            break
        time.sleep(.03)
    time.sleep(.05)
    assert (up.root / "out" / "c.txt").read_text("utf-8") == "hällo"
    assert path.rsplit("/", 1)[1] not in json.dumps(store.load_flow(f["id"]))


def test_news_come_at_once(up):
    n = call(up, "/api/state")[1]["n"]
    got = {}
    t = threading.Thread(target=lambda: got.update(call(up, f"/api/news?after={n}")[1]))
    t.start()
    time.sleep(.1)
    f = button(up)
    call(up, "/api/start", {"id": f["id"]})
    t.join(5)
    assert got["events"] and got["events"][0]["what"] == "run"


def test_pictures_of_a_run_and_nothing_else(up):
    from tlav.flows import pictures
    f, png = button(up), pictures.png(3, 3, 8, 2, bytes(27))
    (up.root / "in" / "a.png").write_bytes(png)
    (up.root / "in" / "secret.png").write_bytes(png)
    run = call(up, "/api/start", {"id": f["id"]})[1]["run"]
    up.engine.runs.save(run, "s2", "7", "right", out={"_show": {"picture": str(up.root / "in" / "a.png")}, "file": str(up.root / "in" / "secret.png")})
    assert call(up, f"/api/media?run={run}&step=s2&path=7&what=picture")[0] == 200
    for q in ("step=s2&path=7&what=file", "step=s2&path=7&what=sound", "step=s2&path=7&what=" + str(up.root / "in" / "secret.png"), "step=s1&path=&what=picture", "step=&path=&what="):
        assert call(up, f"/api/media?run={run}&{q}")[0] == 404
    assert call(up, f"/api/media?run={run}&step=s2&path=7&what=picture", X_Tlav_Key="x")[0] == 403
    (up.root / "in" / "a.png").unlink()
    assert call(up, f"/api/media?run={run}&step=s2&path=7&what=picture")[0] == 404


def test_picking_folders(up):
    (up.root / "in" / "a.CSV").write_text("x")
    (up.root / "in" / ".hidden").mkdir()
    (up.root / "in" / "sub").mkdir()
    got = call(up, f"/api/places?path={up.root}/in&files=.csv")[1]
    assert got["folders"] == ["sub"] and got["files"] == ["a.CSV"] and got["up"] == str(up.root)
    assert call(up, "/api/places?path=/no/such/place")[1]["folders"] is not None


@pytest.mark.parametrize("name", list(examples.ALL))
def test_the_examples_only_need_their_places(name, tmp_path):
    f = store.clean(dict(examples.make(name)))
    words = [p["words"] for p in Plan(f).problems()]
    assert words and all("still empty" in w for w in words)
    for s in f["steps"]:
        for x in steps.KINDS[s["kind"]].fields:
            if x["type"] in ("folder", "table") and not s["set"].get(x["id"]):
                s["set"][x["id"]] = str(tmp_path / "x.csv")
            if x["id"] == "url":
                s["set"]["url"] = "https://example.com/"
    assert Plan(f).problems() == [] and starts.ready(f) == []


def test_long_things_are_short_on_the_page():
    out = A.short({"text": "x" * 9000, "rows": [{"a": "y" * 900}] * 90, "_show": {"text": "z" * 5000}})
    assert len(out["text"]) < 400 and len(out["rows"]) == 30 and len(out["_show"]["text"]) == 5000
