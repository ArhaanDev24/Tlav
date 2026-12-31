"""Tlav Workflows: say it, and it builds itself. Whatever a small model answers, the board holds together, and nothing is guessed."""

import json
import random

import pytest

from tlav.flows import build, store
from tlav.flows.engine import KINDS, Plan
from tlav.flows.steps import Ctx, StepError

PLACES = {k: "/home/me/" + k for k in ("Downloads", "Documents", "Pictures", "Music")}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()


def step(do, what="", only_if="always"):
    return {"do": do, "what": what, "only_if": only_if}


class Fake:
    ctx, cut = 8192, False

    def __init__(self, plan, sets=None):
        self.plan, self.sets, self.asked = plan, sets or {}, []

    def ask(self, messages, stopped, temperature=0.0, extra=None):
        self.asked.append(messages)
        want = messages[1]["content"]
        if "Plan the workflow." in want:
            return json.dumps(dict({"name": "X", "start_what": "", "cant": []}, **self.plan))
        name = want.split("This step: \u201c")[1].split("\u201d")[0]
        kind = next(k for k in KINDS if KINDS[k].name == name)
        got = self.sets.get(kind, {})
        got = got.pop(0) if isinstance(got, list) else got
        props = extra["response_format"]["json_schema"]["schema"]["properties"]
        assert set(got) <= set(props), (kind, set(got), set(props))
        return json.dumps(dict({k: None for k in props}, **got))


def make(wish, start, steps, sets=None, **more):
    m = Fake(dict({"start": start, "steps": steps}, **more), sets)
    got = build.build(Ctx({}, model=lambda *a: m), wish, places=PLACES)
    f = got["flow"]
    assert f["on"] is False and all(build.is_open(p["words"]) for p in Plan(f).problems()), Plan(f).problems()
    return f, got["cant"], m


def kinds(f):
    return [s["kind"] for s in f["steps"]]


BILL = {"facts": [{"name": "sender", "what": "text", "hint": "who"}, {"name": "Amount", "what": "number", "hint": "total to pay"}]}


def test_a_bill_into_a_table():
    f, _c, _m = make("When a bill comes into my Downloads folder, put sender and amount into my table", "new_file", [step("scan"), step("facts"), step("write")], {"facts": BILL})
    assert kinds(f) == ["new_file", "facts", "row"]                                            # no extra reading; and a table is a table
    assert f["steps"][0]["set"]["folder"] == PLACES["Downloads"] and f["steps"][1]["set"]["source"] == {"step": "s1", "value": "file"}
    assert [(c["name"], c["value"]["value"]) for c in f["steps"][2]["set"]["columns"]] == [("Sender", "Sender"), ("Amount", "Amount"), ("File", "name")]
    assert any("Table" in p["words"] and p["step"] == "s3" for p in Plan(f).problems())        # which table: only the person knows


def test_asking_before_and_coming_together_again():
    f, _c, _m = make("If a bill is over 100, ask me, then add it to my table", "new_file", [step("facts"), step("if"), step("ask", "", "yes"), step("row")],
                     {"facts": BILL, "if": {"a": "Amount", "how": "over", "b": "100"}, "ask": {"text": "Add {Amount} from {sender} and {nothing}?"}})
    w = {(x["from"], x["to"], x["way"]) for x in f["wires"]}
    assert ("s3", "s4", "yes") in w and ("s4", "s5", "yes") in w
    assert f["steps"][3]["set"]["text"] == ["Add ", {"step": "s2", "value": "Amount"}, " from ", {"step": "s2", "value": "Sender"}, " and ", "nothing", "?"]
    assert f["steps"][2]["set"]["a"] == {"step": "s2", "value": "Amount"}


def test_groups_become_ways():
    for conds in (("Bill", "Letter"), ("bills", "letters"), ("always", "always")):
        f, _c, _m = make("Sort new files into bills and letters", "new_file", [step("sort"), step("move", "the bills", conds[0]), step("move", "the letters", conds[1])], {"sort": {"groups": ["Bill", "Letter"]}, "move": [{"sub": "Bills"}, {"sub": "Letters"}]})
        assert kinds(f) == ["new_file", "sort", "ways", "move", "move"]
        assert {(x["to"], x["way"]) for x in f["wires"] if x["from"] == "s3"} == {("s4", "Bill"), ("s5", "Letter")}, conds
        assert all(s["set"]["file"] == {"step": "s1", "value": "file"} for s in f["steps"][3:])


def test_a_list_goes_in_row_by_row():
    for steps in ([step("rows"), step("each"), step("row")], [step("rows"), step("row")]):
        f, _c, _m = make("Put every line of an invoice into my table", "new_file", steps, {"rows": {"what": "item", "columns": [{"name": "Item", "what": "text", "hint": ""}, {"name": "Price", "what": "number", "hint": ""}]}})
        assert kinds(f) == ["new_file", "rows", "each", "row"]
        assert f["steps"][3]["set"]["columns"] == [{"name": n, "value": {"step": "s3", "value": "item", "key": n}} for n in ("Item", "Price")]


def test_addresses_and_folders_are_never_guessed():
    f, _c, _m = make("Tell me on Telegram when the page of my gym changes", "page_changed", [step("telegram")])
    assert not f["steps"][0]["set"].get("url") and f["steps"][1]["set"]["text"]["value"] in ("new", "text")
    f, _c, _m = make("Read www.example.com/news every hour and write it down", "clock", [step("page"), step("write")], {"clock": {"how": "every", "n": 1, "unit": "hours"}, "write": {"name": "news.txt", "how": "add"}})
    assert f["steps"][1]["set"]["url"] == "https://www.example.com/news" and f["steps"][0]["set"]["how"] == "every" and "folder" not in f["steps"][2]["set"]
    f, _c, _m = make("Move new scans into my Documents folder", "new_file", [step("move", "into Documents")], {"move": {"how": "move"}})
    assert f["steps"][1]["set"]["folder"] == PLACES["Documents"] and not f["steps"][0]["set"].get("folder")


def test_steps_too_many_go():
    f, _c, _m = make("Tell me when https://a.example.com changes", "page_changed", [step("page"), step("telegram")])
    assert kinds(f) == ["page_changed", "telegram"]
    f, _c, _m = make("Tell me when the price on https://a.example.com changes", "clock", [step("page"), step("telegram")])
    assert kinds(f) == ["page_changed", "telegram"] and f["steps"][0]["set"]["url"] == "https://a.example.com"
    f, _c, _m = make("I type an idea and it paints it", "button", [step("ai_write"), step("make_picture")], {"button": {"ask": "What should I paint?"}, "make_picture": {"prompt": "the idea"}})
    assert kinds(f) == ["button", "make_picture"] and f["steps"][1]["set"]["prompt"] == {"step": "s1", "value": "answer"}
    f, _c, _m = make("Read me my new letters aloud", "new_file", [step("facts"), step("speak")])
    assert kinds(f) == ["new_file", "speak"] and f["steps"][1]["set"]["text"] == {"step": "s1", "value": "file"}
    f, _c, _m = make("I ask on Telegram, answer from my documents", "telegram_start", [step("page"), step("docs"), step("telegram")])
    assert kinds(f) == ["telegram_start", "docs", "telegram"]
    f, _c, _m = make("Sort letters. For complaints write a reply and save it", "new_file", [step("sort"), step("if", "is it a complaint"), step("ai_write", "a reply", "yes"), step("write")], {"sort": {"groups": ["Complaint", "Order"]}, "ai_write": {"order": "A polite reply"}})
    assert kinds(f) == ["new_file", "sort", "ways", "ai_write", "write"] and {(w["from"], w["to"], w["way"]) for w in f["wires"]} >= {("s3", "s4", "Complaint"), ("s4", "s5", "")}


def test_a_table_to_write_into_isnt_read():
    f, _c, _m = make("If a bill is over 200 ask me first, then add it to my table", "new_file", [step("facts"), step("if"), step("ask", "", "yes"), step("table")], {"facts": BILL, "if": {"a": "Amount", "how": "over", "b": "200"}, "ask": {"text": "OK?"}})
    assert kinds(f) == ["new_file", "facts", "if", "ask", "row"]
    f, _c, _m = make("Get all names from a document into a table", "new_file", [step("rows"), step("table"), step("each"), step("row")], {"rows": {"what": "name", "columns": [{"name": "Name", "what": "text", "hint": ""}]}})
    assert kinds(f) == ["new_file", "rows", "each", "row"]
    f, _c, _m = make("Read my table and send me every row on Telegram", "button", [step("table"), step("each"), step("telegram")])
    assert kinds(f) == ["button", "table", "each", "telegram"]
    f, _c, _m = make("Name new bills after the sender and the amount", "new_file", [step("facts"), step("write")], {"facts": BILL, "move": {"name": "{Sender} {Amount}", "how": "move"}})
    assert kinds(f) == ["new_file", "facts", "move"]
    f, _c, _m = make("On day 28 tell me on Slack to send the invoices", "clock", [step("telegram", "send the invoices")])
    assert kinds(f) == ["clock", "slack"] and f["steps"][1]["set"]["text"] == "send the invoices"
    f, _c, _m = make("Turn my voice memos into text files", "new_file", [step("listen")])
    assert kinds(f) == ["new_file", "listen", "write"]
    f, _c, _m = make("I send a topic on Telegram and get a short text back", "telegram_start", [step("telegram", "a short text about the topic")], {"ai_write": {"order": "A short text about the topic"}})
    assert kinds(f) == ["telegram_start", "ai_write", "telegram"] and f["steps"][2]["set"]["text"] == {"step": "s2", "value": "text"} and f["steps"][1]["set"]["source"]["step"] == "s1"


def test_what_cant_be_done_is_said():
    f, cant, _m = make("Write it down and mail it to my boss", "new_file", [step("listen"), step("write")], cant=["sending mail", ""])
    assert cant == ["sending mail"]
    f, cant, _m = make("When a recording comes, write it down and email it to my boss", "new_file", [step("listen"), step("write"), step("telegram")])
    assert kinds(f) == ["new_file", "listen", "write"] and cant == ["sending an email"]
    for wish, want in {"print the invoices and put them in my calendar": ["printing", "calendars"], "sort my email folder": [], "call me": ["phone calls"], "write down the email address": []}.items():
        assert build.cant_of(wish, []) == want, wish


def test_files_and_reminders_have_their_words():
    f, _c, _m = make("Every hour read https://news.example.org and write a summary into news.txt", "clock", [step("page"), step("summary")], {"write": {"name": "news.txt", "how": "add"}})
    assert kinds(f) == ["clock", "page", "summary", "write"] and f["steps"][3]["set"]["text"] == {"step": "s3", "value": "text"}
    f, _c, _m = make("On the first remind me on Telegram to pay the rent", "clock", [step("telegram", "pay the rent")])
    assert f["steps"][1]["set"]["text"] == "pay the rent"
    f, _c, _m = make("Rename new scans by date and sender", "new_file", [step("facts"), step("write"), step("move")], {"facts": BILL, "move": {"name": "{Sender} {Amount}", "how": "move"}})
    assert kinds(f) == ["new_file", "facts", "move"]


def test_folders_as_people_say_them():
    for wish, want in {"when it comes into my Downloads folder": ("Downloads", ""), "When a photo comes into my Pictures folder, put it in my table": ("Pictures", ""), "When a scan arrives, move it into my Documents folder": ("", "Documents"), "when a scan arrives copy it into my Documents folder": ("", "Documents"), "move it into my Music folder": ("", "Music"), "from Downloads into my Music folder": ("Downloads", "Music"), "a new photo in my Pictures folder": ("Pictures", ""),
                       "take pictures of documents": ("", ""), "nothing": ("", "")}.items():
        assert build.folders_said(wish, list(PLACES)) == want, wish
    for wish, want in {"see https://a.example/x?y=1.": "https://a.example/x?y=1", "write to ann@example.com": "", "read example.org": "https://example.org", "file.txt and 3.50": ""}.items():
        assert build.web_address(wish) == want, wish


def test_no_plan_no_board():
    for wish in ("", "hi", "     "):
        with pytest.raises(StepError, match="Say in a sentence"):
            build.build(Ctx({}, model=lambda *a: None), wish)
    with pytest.raises(StepError, match="no steps"):
        make("something with nothing", "button", [])


def test_nonsense_still_holds_together():
    """Any kinds in any order with any conditions: either a board without mistakes, or it says that it can't."""
    R, built = random.Random(7), 0
    some = list(build.STEPS)

    class Wild(Fake):
        def ask(self, messages, stopped, temperature=0.0, extra=None):
            if "Plan the workflow." in messages[1]["content"]:
                return super().ask(messages, stopped, temperature, extra)

            def any_(s):
                if "enum" in s:
                    return R.choice(s["enum"])
                t = s["type"]
                if isinstance(t, list):
                    return None if R.random() < .3 else any_(dict(s, type=t[0]))
                if t == "array":
                    return [any_(s["items"]) for _ in range(R.randrange(4))]
                if t == "object":
                    return {k: any_(v) for k, v in s["properties"].items()}
                return R.choice([-1, 0, 2, 2.5, 1e9]) if t == "number" else "07:30" if s.get("pattern") else R.choice(["", "x", "{File}", "{Amount} {Answer}", "{", "A", "a", "null", "\u00fc" * 30])
            return json.dumps(any_(extra["response_format"]["json_schema"]["schema"]))
    for _ in range(400):
        rows = [step(R.choice(some), R.choice(["", "bills", "into Documents"]), R.choice(["always", "always", "yes", "no", "Bill", "x"])) for _k in range(R.randrange(1, 9))]
        m = Wild({"start": R.choice(list(build.STARTS)), "steps": rows})
        try:
            f = build.build(Ctx({}, model=lambda *a: m), "Do something with my files in Downloads", places=PLACES)["flow"]
        except build.CantBuild:
            continue
        built += 1
        assert all(build.is_open(p["words"]) for p in Plan(f).problems())
        store.save_flow(f)
        spots = [(s["x"], s["y"]) for s in f["steps"]]
        assert len(set(spots)) == len(spots)                                                    # no card on top of another
    assert built > 300
