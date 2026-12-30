"""Tlav Workflows: the web and messages. Tried against stand-ins on this computer, never against the real services."""

import http.server
import json
import re
import threading

import pytest

from tlav import online
from tlav.flows import app as A
from tlav.flows import engine, steps, store, values, web

TOKEN = "123456789:" + "A" * 35


class Town:
    """All the services in one: what came in, and what to answer."""

    def __init__(self):
        self.got, self.says, self.updates = [], {}, []
        town = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.do_POST()

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                town.got.append((self.command, self.path, dict(self.headers), body))
                name = self.path.split("?")[0]
                if name.startswith("/bot"):
                    return self._telegram(name.rsplit("/", 1)[1], json.loads(body))
                say = town.says.get(name, (200, "text/plain", b"ok"))
                if say == "hang up":
                    self.close_connection = True
                    self.connection.close()
                    return
                self._send(*say)

            def _send(self, code, kind, data, **head):
                self.send_response(code)
                for k, v in dict({"Content-Type": kind, "Content-Length": str(len(data))}, **head).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def _telegram(self, what, body):
                if TOKEN not in self.path:
                    return self._send(401, "application/json", b'{"ok":false,"description":"Unauthorized"}')
                if what == "getMe":
                    out = {"username": "my_tlav_bot"}
                elif what == "getUpdates":
                    out = [u for u in town.updates if u["update_id"] >= body["offset"]]
                else:
                    out = {"message_id": len(town.got)}
                self._send(200, "application/json", json.dumps({"ok": True, "result": out}).encode())

        class S(http.server.ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, *a):
                pass
        self.srv = S(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def sent(self, what):
        return [json.loads(b) for _m, p, _h, b in self.got if p.endswith("/" + what)]


@pytest.fixture
def town(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    for n in ("home", "out"):
        (tmp_path / n).mkdir()
    t = Town()
    t.root = tmp_path
    monkeypatch.setattr(online, "_ALLOW_LOCAL", True)
    monkeypatch.setattr(online, "allowed", lambda: True)
    monkeypatch.setattr(web, "TELEGRAM", t.url)
    monkeypatch.setattr(web, "DISCORD", re.compile(re.escape(t.url) + "/discord"))
    for k, name in (("discord", "discord"), ("slack", "slack")):
        monkeypatch.setattr(type(steps.KINDS[k]), "ok", re.compile(re.escape(t.url) + "/" + name))
    yield t
    t.srv.shutdown()
    t.srv.server_close()


@pytest.fixture
def eng(town):
    e = engine.Engine()
    yield e
    e.runs.close()
    e._unlock()


def flow(kind, set_, start="button", start_set=None, **kw):
    return store.clean(dict({"id": "wtest0001", "name": "T", "on": True, "steps": [{"id": "s1", "kind": start, "set": start_set or {}}, {"id": "s2", "kind": kind, "set": set_}],
                             "wires": [{"from": "s1", "to": "s2", "way": ""}]}, **kw))


def go(eng, f, **given):
    run = eng.begin(f, given)
    eng.work_all()
    return eng.runs.run(run), eng.runs.results(run).get(("s2", ""))


ANSWER = {"step": "s1", "value": "answer"}


# ------------------------------------------------------------------ services

def test_a_service_and_its_values(town, eng):
    town.says["/rates"] = (200, "application/json", json.dumps({"date": "2026-12-30", "rates": {"USD": 1.09}, "list": [{"n": "a"}, {"n": "b"}]}).encode())
    f = flow("service", {"url": town.url + "/rates", "take": [{"name": "Rate", "path": "rates.USD"}, {"name": "Last", "path": "list[-1].n"}]})
    run, r = go(eng, f)
    assert run["state"] == "right" and r["out"]["Rate"] == 1.09 and r["out"]["Last"] == "b"
    f["steps"][1]["set"]["take"].append({"name": "Gone", "path": "rates.XXX"})
    run, r = go(eng, f)
    assert run["state"] == "needs" and "Gone isn't in the answer" in run["words"]                      # an empty value is never right
    town.says["/rates"] = (200, "text/html", b"<html>Please log in</html>")
    assert go(eng, f)[0]["state"] == "needs"
    for code, words in ((401, "doesn't accept the key"), (404, "said no"), (500, "right now"), (429, "right now")):
        town.says["/rates"] = (code, "text/plain", b"<b>why</b> not")
        run, _r = go(eng, f)
        assert run["state"] == "failed" and words in run["words"] and "why not" in run["words"]


def test_a_key_only_goes_to_its_address(town, eng):
    store.save_key("My key", "s3cret-value")
    town.says["/moved"] = (302, "text/plain", b"")
    town.says["/a"] = (200, "application/json", b"{}")
    f = flow("service", {"url": town.url + "/a", "key": "My key", "how": "post", "body": [{"name": "text", "value": ANSWER}]})
    assert "http://" in " ".join(p["words"] for p in engine.Plan(f).problems())                         # not over an open line
    f["steps"][1]["set"]["home"] = True
    run, r = go(eng, f, answer="h\u00e4llo")
    m, _p, head, body = town.got[-1]
    assert run["state"] == "right" and m == "POST" and head["Authorization"] == "Bearer s3cret-value" and json.loads(body) == {"text": "h\u00e4llo"} and len(head["Idempotency-Key"]) == 32
    f["steps"][1]["set"].update(header="X-Api-Key")
    go(eng, f, answer="x")
    assert town.got[-1][2]["X-Api-Key"] == "s3cret-value"
    everything = json.dumps([eng.runs.run(i) for i in (1, 2)], default=str) + json.dumps([list(eng.runs.results(i).values()) for i in (1, 2)], default=str) + json.dumps(f)
    assert "s3cret" not in everything
    n = len(town.got)
    f["steps"][1]["set"].update(url=town.url + "/moved", home=False)
    c = steps.Ctx(f["steps"][1]["set"])
    town.says["/moved"] = (302, "text/plain", b"")
    with pytest.raises(steps.StepError):
        steps.KINDS["service"].run(c, {"url": c.set["url"], "post": True, "id": "x"})
    assert len(town.got) == n + 1                                                                       # it didn't follow


def test_values_cant_choose_the_site(town, eng):
    P = steps.KINDS["service"].problem
    for bad in (ANSWER, [ANSWER, "/x"], ["https://", ANSWER], ["https://example.com", ANSWER], ["https://example.", ANSWER, "/"], ["example.com", ANSWER]):
        assert P({"url": bad}), bad
    for good in ("https://example.com", ["https://example.com/?q=", ANSWER], ["example.com/a/", ANSWER, "/b"]):
        assert P({"url": good}) is None, good
    town.says["/find/..%2F..%2Fadmin%3Fx%3D1%26y%23z"] = (200, "text/plain", b"fine")
    run, _r = go(eng, flow("service", {"url": [town.url + "/find/", ANSWER]}), answer="../../admin?x=1&y#z")
    assert run["state"] == "right" and town.got[-1][1] == "/find/..%2F..%2Fadmin%3Fx%3D1%26y%23z"        # it stays one part


def test_online_is_the_persons_choice(town, eng, monkeypatch):
    monkeypatch.setattr(online, "allowed", lambda: None)
    for kind, s in (("service", {"url": town.url + "/a"}), ("page", {"url": town.url + "/a"})):
        run, _r = go(eng, flow(kind, s))
        assert run["state"] == "failed" and "tlav web on" in run["words"]
    assert town.got == []


def test_no_answer_after_sending_asks_and_never_sends_again(town, eng):
    town.says["/order"] = "hang up"
    f = flow("service", {"url": town.url + "/order", "how": "post", "body": [{"name": "n", "value": "1"}]})
    run, r = go(eng, f)
    assert run["state"] == "needs" and "can't know if it arrived" in run["words"] and len(town.got) == 1
    eng.work_all()
    assert len(town.got) == 1
    eng.answer(run["id"], "s2", "", "done")
    eng.work_all()
    assert eng.runs.run(run["id"])["state"] == "right" and len(town.got) == 1
    town.srv.shutdown()
    town.srv.server_close()
    run, _r = go(eng, f)
    assert run["state"] == "failed" and "Couldn't reach" in run["words"]                               # it never left: simply try again


# ------------------------------------------------------------------ messages

class Pulled(BaseException):
    pass


@pytest.mark.parametrize("at", ["before", "sent", "started"])
def test_the_plug_while_a_message_is_sent(town, eng, at):
    store.save_key("Team", town.url + "/discord")
    run = eng.begin(flow("discord", {"text": "Hi", "key": "Team"}))

    def point(n):
        if n.endswith(at) and (at != "started" or eng.runs.results(run).get(("s2", ""))):
            raise Pulled()
    eng.point = point
    with pytest.raises(Pulled):
        eng.work_all()
    eng.point = lambda n: None
    eng.runs.take_up()
    eng.work_all()
    assert eng.runs.run(run)["state"] == "needs" and len(town.got) == (1 if at == "sent" else 0)       # it asks, whatever really happened


def test_discord_and_slack(town, eng):
    store.save_key("Team", town.url + "/discord")
    store.save_key("Work", town.url + "/slack")
    store.save_key("Else", "https://evil.example/x")
    run, r = go(eng, flow("discord", {"text": ["New: ", ANSWER], "key": "Team"}), answer="@everyone " + "x" * 3000)
    sent = json.loads(town.got[-1][3])
    assert run["state"] == "right" and sent["allowed_mentions"] == {"parse": []} and len(sent["content"]) <= 1900 and "shortened" in r["checks"][0]["words"]
    run, _r = go(eng, flow("slack", {"text": [ANSWER], "key": "Work"}), answer="<!channel> a & b")
    assert run["state"] == "right" and json.loads(town.got[-1][3]) == {"text": "&lt;!channel&gt; a &amp; b"}
    assert engine.Plan(flow("discord", {"text": "x", "key": "Else"})).problems() and engine.Plan(flow("slack", {"text": "x", "key": "Team"})).problems()
    town.says["/discord"] = (404, "application/json", b'{"message": "Unknown Webhook"}')
    run, _r = go(eng, flow("discord", {"text": "x", "key": "Team"}))
    assert run["state"] == "failed" and "Unknown Webhook" in run["words"] and town.url not in run["words"]
    run, r = go(eng, flow("discord", {"text": [ANSWER], "key": "Team"}), answer=" ")
    assert run["state"] == "failed" and "empty" in run["words"]


def test_real_addresses_are_known():
    # (built from parts: a scanner must not take them for real ones)
    assert re.match(r"^https://(?:[a-z]+\.)?discord(?:app)?\.com/api/webhooks/\d+/[\w-]+$", "https://discord.com/api/webhooks/" + "123/ab-C_d")
    assert web.SLACK.match("https://hooks.slack.com/services/" + "T0/B0/xyz") and not web.SLACK.match("https://hooks.slack.com.evil.example/services/T0/B0/xyz")


# ------------------------------------------------------------------ Telegram

def bot(eng, flows=(), told=None):
    return web.Bot(eng, lambda: list(flows), (told if told is not None else []).append)


def wrote(n, text, chat=77, kind="private"):
    return {"update_id": n, "message": {"text": text, "chat": {"id": chat, "type": kind}}}


def press(n, data, chat=77):
    return {"update_id": n, "callback_query": {"id": "q", "data": data, "message": {"message_id": 5, "chat": {"id": chat}}}}


def join(town, b):
    b.connect(TOKEN)
    town.updates = [wrote(1, b.code)]
    b.once(0)


def test_connecting_and_only_the_persons_chat(town, eng):
    told = []
    b = bot(eng, told=told)
    with pytest.raises(steps.StepError):
        b.connect("nonsense")
    with pytest.raises(steps.StepError, match="doesn't know this bot"):
        b.connect("987654321:" + "B" * 35)
    st = b.connect(TOKEN)
    assert st["bot"] == "my_tlav_bot" and re.match(r"^\d{6}$", st["code"]) and not st["connected"] and TOKEN not in json.dumps(st)
    town.updates = [wrote(1, "hello", 5), wrote(2, b.code, 6, "group")]
    b.once(0)
    assert not b.state()["connected"]
    town.updates.append(wrote(3, b.code, 77))
    b.once(0)
    assert b.state()["connected"] and store.keys()["telegram_chat"] == "77" and told == [{"what": "telegram"}]
    b.forget()
    assert not [k for k in store.keys() if k.startswith("telegram")]
    b.connect(TOKEN)
    town.updates = [wrote(n, f"{n:06d}", 9) for n in range(1, 9) if f"{n:06d}" != b.code]
    b.once(0)
    assert b.code == "" and "wrong codes" in b.trouble and not b.state()["connected"]


def test_a_message_starts_workflows_once(town, eng):
    f = flow("write", {"folder": str(town.root / "out"), "name": "n", "how": "add", "text": [{"step": "s1", "value": "text"}]}, start="telegram_start", start_set={"word": "note"})
    b = bot(eng, [f])
    join(town, b)
    town.updates += [wrote(2, "Note buy milk"), wrote(3, "something else"), wrote(4, "note from a stranger", 5)]
    b.once(0)
    b.once(0)
    bot(eng, [f]).once(0)                                    # started again
    eng.work_all()
    assert (town.root / "out" / "n.txt").read_text() == "buy milk\n" and len(eng.runs.list()) == 1


def test_questions_come_to_telegram_and_are_answered_there(town, eng):
    f = flow("ask", {"text": "Pay it?"}, checks=[])
    b = bot(eng, [f])
    join(town, b)
    a, c = eng.begin(f), eng.begin(f)
    t = eng.begin(f, trying=True)
    eng.work_all()
    b.once(0)
    b.once(0)
    asked = [m for m in town.sent("sendMessage") if "reply_markup" in m]
    assert len(asked) == 2 and "Pay it?" in asked[0]["text"] and asked[0]["chat_id"] == 77 and eng.runs.run(t)["state"] == "needs"
    yes, no = (x[0]["callback_data"] for x in asked[0]["reply_markup"]["inline_keyboard"])
    assert all(len(x[0]["callback_data"]) <= 64 for x in asked[0]["reply_markup"]["inline_keyboard"])
    town.updates += [press(2, yes, 5), press(3, "1|yes|c"), press(4, yes.replace("|c|", "|c|0")), press(5, "x")]           # a stranger, and nonsense
    b.once(0)
    assert eng.runs.run(a)["state"] == "needs"
    town.updates += [press(6, yes), press(7, no)]
    b.once(0)
    eng.work_all()
    assert eng.runs.run(a)["state"] == "right" and eng.runs.results(a)[("s2", "")]["out"]["answer"] == "yes" and eng.runs.run(c)["state"] == "needs"


def test_an_old_button_doesnt_answer_a_new_question(town, eng):
    f = flow("ask", {"text": "x"}, checks=[])
    f["steps"][0]["checks"] = [{"what": "number", "value": "answer"}, {"what": "number", "value": "time"}]
    b = bot(eng, [f])
    join(town, b)
    run = eng.begin(f, {"answer": "abc"})
    eng.work_all()
    b.once(0)
    first = [m for m in town.sent("sendMessage") if "reply_markup" in m][-1]["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
    town.updates += [press(2, first)]
    b.once(0)
    assert "Time" in eng.runs.results(run)[("s1", "")]["question"]["words"].capitalize() or "time" in eng.runs.results(run)[("s1", "")]["question"]["words"]
    town.updates += [press(3, first)]
    b.once(0)
    assert eng.runs.run(run)["state"] == "needs"


def test_sending_to_telegram(town, eng):
    f = flow("telegram", {"text": [ANSWER]})
    assert "isn't connected" in engine.Plan(f).problems()[0]["words"]
    join(town, bot(eng))
    run, _r = go(eng, f, answer="Hi <b>")
    assert run["state"] == "right" and town.sent("sendMessage")[-1] == {"chat_id": 77, "text": "Hi <b>", "link_preview_options": {"is_disabled": True}}
    store.save_key("telegram", "111111111:" + "C" * 35)
    run, _r = go(eng, f, answer="x")
    assert run["state"] == "failed" and "C" * 35 not in run["words"]


def test_a_quiet_bot_isnt_asked(town, eng):
    b = bot(eng)
    assert not b.needed()
    join(town, b)
    assert not b.needed()                                    # connected, but nothing waits and nothing listens
    eng.begin(flow("ask", {"text": "?"}))
    eng.work_all()
    assert b.needed()


# ------------------------------------------------------------------ the page's side

def test_keys_never_come_back_to_the_page(town):
    a = A.App(0)
    try:
        a.do("key", {"name": "Team", "value": town.url + "/discord"})
        a.do("key", {"name": "Bank", "value": "s3cret"})
        a.do("telegram", {"token": TOKEN})
        st = json.dumps(a.state())
        assert '"Team"' in st and '"Bank"' in st and "s3cret" not in st and "/discord" not in st and TOKEN not in st and a.bot.code in st
        for bad in ({"name": "", "value": "x"}, {"name": "telegram", "value": "x"}, {"name": "call:w", "value": "x"}, {"name": "a", "value": "x\ny"}):
            with pytest.raises(ValueError):
                a.do("key", bad)
        a.do("key", {"name": "Bank", "value": ""})
        assert "Bank" not in store.keys() and "telegram" in store.keys()
    finally:
        a.close()


def test_a_page(town, eng, monkeypatch):
    monkeypatch.setattr(online, "read", lambda u: {"text": "some words here", "title": "T", "url": u, "cut": False})
    run, r = go(eng, flow("page", {"url": "https://example.com/a"}))
    assert run["state"] == "right" and r["out"]["title"] == "T" and "3 words" in r["checks"][0]["words"]
    monkeypatch.setattr(online, "read", lambda u: {"text": "some words here", "title": "T", "url": u, "cut": True})
    assert go(eng, flow("page", {"url": "https://example.com/a"}))[0]["state"] == "needs"
    assert values.as_text(web.dig({"a": [{"b": None}]}, "a.0.b")) == ""
