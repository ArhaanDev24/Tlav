"""Tlav Workflows: lists, translations, comparing, and the person's own instruction. Every way a small model gets them wrong."""

import json

import pytest

from tlav.flows import engine, more, steps, store  # noqa: F401 (engine: all steps)
from tlav.flows.steps import KINDS, Asks, Ctx

BILL = "City Power\nBill 2026-1425 of 12 December 2026\nElectricity, 412 kWh  140.08\nBasic charge  14.71\nMeter reading  9.90\nNet  164.69\nVAT 20%  32.94\nTo pay  197.63\n"
COLS = [{"name": "Item", "what": "text"}, {"name": "Price", "what": "number"}]
GOOD = [("Electricity, 412 kWh", "140.08"), ("Basic charge", "14.71"), ("Meter reading", "9.90")]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()


class Fake:
    ctx, cut = 8192, False

    def __init__(self, *says):
        self.says, self.asked = list(says), []

    def ask(self, messages, stopped, temperature=0.0, extra=None):
        self.asked.append(messages)
        s = self.says.pop(0) if len(self.says) > 1 else self.says[0]
        return s if isinstance(s, str) else json.dumps(s)


def run(kind, *says, **set_):
    m = Fake(*says)
    return KINDS[kind].run(Ctx(set_, model=lambda *a: m), {}), m


def rows(pairs):
    return {"rows": [{"c0": a, "c1": b} for a, b in pairs]}


def pull(text, pairs, *more_):
    return run("rows", rows(pairs), *more_, source=text, what="item on the bill", columns=COLS)


def test_a_list_that_adds_up_is_proven():
    got, m = pull(BILL, GOOD)
    assert all(x.ok for x in got.said) and "adds up to 164.69" in got.said[1].words and len(m.asked) == 1
    assert got.out["rows"][0] == {"Item": "Electricity, 412 kWh", "Price": "140.08"} and got.out["count"] == 3


@pytest.mark.parametrize("pairs,why", [
    (GOOD[:2], "Meter reading"),                                                       # one left out: the line that looks like it
    (GOOD + [("Delivery", "5.00")], "isn't in the text"),                              # one made up
    ([("Electricity, 412 kWh", "14.71"), GOOD[1], GOOD[2]], "don't stand together"),   # the price of another one
    (GOOD + [GOOD[1]], "twice"),                                                       # one doubled
    ([], "found nothing"),
])
def test_wrong_lists_are_never_right(pairs, why):
    got, _m = pull(BILL, pairs, {"count": len(pairs)})
    assert not got.said[0].ok and why in got.said[0].words, got.said[0].words


def test_items_that_stand_on_two_lines_each():
    text = "Coffee\n2.50\nCake\n3.10\nTea\n1.90"
    good = [("Coffee", "2.50"), ("Cake", "3.10"), ("Tea", "1.90")]
    assert pull(text, good, {"count": 3})[0].said[0].ok
    got, _m = pull(text, [("Coffee", "2.50"), ("Cake", "2.50"), ("Tea", "1.90")], {"count": 3})
    assert not got.said[0].ok and "don't stand together" in got.said[0].words


def test_without_a_sum_it_counts_again():
    text = "Guests: Ann Lee (vegan), Bo Chen (fish), Cid Ray (meat). Please set the table by six."
    names = {"rows": [{"c0": "Ann Lee", "c1": "vegan"}, {"c0": "Bo Chen", "c1": "fish"}, {"c0": "Cid Ray", "c1": "meat"}]}
    cols = [{"name": "Guest", "what": "text"}, {"name": "Food", "what": "text"}]
    got, m = run("rows", names, {"count": 3}, source=text, what="guest", columns=cols)
    assert got.said[0].ok and "counted twice" in got.said[0].words and len(m.asked) == 2
    got, _m = run("rows", names, {"count": 4}, source=text, what="guest", columns=cols)
    assert not got.said[0].ok


def test_the_same_line_twice_is_two_rows():
    text = "Coffee  2.50\nCoffee  2.50\nCake  3.00\nTotal  8.00"
    got, _m = pull(text, [("Coffee", "2.50"), ("Coffee", "2.50"), ("Cake", "3.00")])
    assert got.said[0].ok
    got, _m = pull(text, [("Coffee", "2.50"), ("Cake", "3.00")], {"count": 2})
    assert not got.said[0].ok                                       # (the second coffee is missing)


def test_long_lists_go_in_parts():
    lines = [f"Item {chr(65 + n // 26)}{chr(65 + n % 26)}, a usual thing with a long name  {n}.50" for n in range(150)]
    text = "\n".join(lines)
    parts = more.chunks(text)
    assert len(parts) > 1 and "".join(parts) == text and all(len(p) <= more.CHUNK for p in parts)
    says, n = [], 0
    for p in parts:
        k = len(p.splitlines())
        says.append(rows([(x.split("  ")[0], x.split("  ")[1]) for x in lines[n:n + k]]))
        n += k
    got, _m = run("rows", *says, {"count": 150}, source=text, what="item", columns=COLS)
    assert got.out["count"] == 150 and got.said[0].ok
    for t in ("x" * 20000, "word " * 5000, "\n" * 9000, ""):
        assert "".join(more.chunks(t)).split() == t.split() or "x" in t


def test_the_columns_must_make_sense():
    k = KINDS["rows"]
    assert k.problem({"source": "x", "what": "y", "columns": []}) and k.problem({"source": "x", "what": "y", "columns": [{"name": "A"}, {"name": "a "}]}) and k.problem({"source": "x", "what": "y", "columns": [{"name": ""}]})
    assert not k.problem({"source": "x", "what": "y", "columns": COLS})


# ------------------------------------------------------------------ translating

DE = "Guten Tag,\nam 12. März 2026 haben wir 1.250,50 EUR für drei Stühle bezahlt.\nBestellung 48213."
EN = "Hello,\non 12 March 2026 we paid 1,250.50 EUR for three chairs.\nOrder 48213."


def test_a_translation_keeps_every_number():
    got, m = run("translate", DE, source=EN, lang="German")
    assert got.said[0].ok and len(m.asked) == 1
    got, m = run("translate", DE.replace("1.250,50", "1.205,50"), DE, source=EN, lang="German")
    assert got.said[0].ok and len(m.asked) == 2 and "1,250.50" in m.asked[1][1]["content"]                   # asked again, with what was missing
    got, _m = run("translate", DE.replace("1.250,50", "1.205,50"), source=EN, lang="German")
    assert not got.said[0].ok and "1,250.50 isn't in the translation" in got.said[0].words
    got, _m = run("translate", DE.replace("12. März", "21. März"), source=EN, lang="German")
    assert not got.said[0].ok


@pytest.mark.parametrize("bad", ["", "Guten Tag.", EN * 6, "Und so weiter und so fort.\n" * 40])
def test_translations_that_cant_be_right(bad):
    got, _m = run("translate", bad, source=EN, lang="German")
    assert not got.said[0].ok


def test_dates_in_languages_with_other_months():
    assert more.lost("Due on 15 June 2026", "Termin: 15 czerwca 2026 r.") == []
    assert more.lost("Due on 15 June 2026", "Termin: 16 czerwca 2026 r.") == ["15 June 2026"]
    assert more.lost("Due on 15 June 2026", "F\u00e4llig am 15. Juli 2026") == ["15 June 2026"]           # a month that is known, and wrong
    assert more.lost("Due on 15 June 2026", "\u671f\u9650\u306f2026\u5e746\u670815\u65e5\u3067\u3059") == []


def test_the_frame_never_gets_into_an_answer():
    class Leaks(Fake):
        def ask(self, messages, stopped, temperature=0.0, extra=None):
            key = messages[1]["content"][:8]
            return key + "\n" + DE + "\n" + key.replace("[", "[/")
    m = Leaks("")
    assert KINDS["translate"].run(Ctx({"source": EN, "lang": "German"}, model=lambda *a: m), {}).out["text"] == DE


def test_small_numbers_may_become_words():
    assert more.lost("We need 3 chairs and 12 cups", "Wir brauchen drei St\u00fchle und zw\u00f6lf Tassen") == []
    assert more.lost("We need 13 chairs", "Wir brauchen drei St\u00fchle") == ["13"]
    assert more.lost("Call 0800 123 4567", "Rufen Sie 0800-1234567 an") == []


# ------------------------------------------------------------------ comparing

A = "Offer for Mr Lee\nPrice: 1,200.00 EUR\nDelivery in May 2026\nTwo years of guarantee"
B = "Offer for Mr Lee\nPrice: 1,350.00 EUR\nDelivery in May 2026\nOne year of guarantee"


def diff(*d):
    return {"differences": [{"about": a, "first": x, "second": y} for a, x, y in d]}


def test_differences_are_looked_up():
    got, m = run("compare", diff(("price", "1,200.00 EUR", "1,350.00 EUR"), ("guarantee", "Two years", "One year"), ("made up", "red", "blue"), ("the same", "May 2026", "May 2026")), a=A, b=B)
    assert got.ways == ["different"] and got.out["count"] == 2 and got.said[0].ok and "Offer for Mr Lee" not in m.asked[0][1]["content"]
    assert "\u201c1,200.00 EUR\u201d \u2192 \u201c1,350.00 EUR\u201d" in got.out["text"]


def test_a_changed_number_is_never_left_out():
    got, _m = run("compare", diff(("guarantee", "Two years", "One year")), a=A, b=B)
    assert "1,200.00" in got.out["text"] and "1,350.00" in got.out["text"]


def test_a_date_is_told_once():
    got, _m = run("compare", diff(("day", "5 June", "6 June")), a="Delivery on 5 June 2026 in York", b="Delivery on 6 June 2026 in York")
    assert got.out["count"] == 1


def test_the_same_needs_no_ai():
    got, m = run("compare", "never asked", a=A, b="  " + A.replace("\n", "\n\n"))
    assert got.ways == ["same"] and not m.asked
    got, _m = run("compare", diff(), a="Please come at noon", b="Come at noon, please")
    assert got.ways == ["same"] and not got.said[0].ok              # it says so, but the person looks


# ------------------------------------------------------------------ the own instruction

def own(how, *says, **more_):
    return run("own", *says, order="Is the customer angry?", source="I'm waiting for 14 days now!", how=how, **more_)


def test_yes_or_no_and_words_are_asked_twice():
    assert own("yesno", {"answer": "yes"})[0].ways == ["yes"]
    with pytest.raises(Asks):
        own("yesno", {"answer": "yes"}, {"answer": "no"})
    with pytest.raises(Asks):
        own("yesno", {"answer": "unclear"})
    got, m = own("words", {"answer": "angry"}, words=["angry", "happy"])
    assert got.said[0].ok and got.out["answer"] == "angry" and "happy, angry" in m.asked[1][1]["content"]
    got, _m = own("words", {"answer": "angry"}, {"answer": "happy"}, words=["angry", "happy"])
    assert not got.said[0].ok and got.said[0].suggest == ["angry", "happy"]


def test_numbers_and_dates():
    got, _m = own("number", {"answer": "14"})
    assert got.out["answer"] == "14" and got.said[0].ok and "stands in the text" in got.said[0].words
    got, _m = own("number", {"answer": "20"})
    assert got.said[0].ok and "can't prove" in got.said[0].words
    got, _m = own("number", {"answer": "14"}, {"answer": "15"})
    assert not got.said[0].ok and got.said[0].suggest == ["14", "15"]
    assert not own("date", {"answer": None})[0].said[0].ok and not own("number", {"answer": "many"})[0].said[0].ok


def test_a_list_and_a_text():
    got, _m = own("rows", {"rows": [{"c0": "14 days"}]}, {"count": 1}, columns=[{"name": "What", "what": "text"}])
    assert got.out == {"rows": [{"What": "14 days"}], "count": 1, "_show": {"rows": [{"What": "14 days"}]}} and got.said[0].ok
    assert own("text", "We are sorry.")[0].out["text"] == "We are sorry."
    k = KINDS["own"]
    assert k.problem({"order": "x", "how": "words", "words": ["a"]}) and k.problem({"order": "x", "how": "rows"}) and not k.problem({"order": "x"})
    assert set(k.gives_for({"how": "rows"})) == {"rows", "count"} and [w["id"] for w in k.ways({"how": "yesno"})] == ["yes", "no"]
