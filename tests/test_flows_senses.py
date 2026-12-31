"""Tlav Workflows: seeing and hearing. What a picture says must be read the same twice; silence says nothing."""

import array
import base64
import io
import json
import math
import random
import struct
import wave
import zlib
from pathlib import Path

import pytest

from tlav import pdf
from tlav.flows import ai, pictures, senses, steps  # noqa: F401 (ai: its steps)
from tlav.flows.steps import KINDS, Asks, Ctx, File, StepError

# 96 x 48, stored lying (as phones do) and upside down. Upright: red over green on the left, blue on the right
SIDE = ("/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/2wBDAQMDAwQD"
        "BAgEBAgQCwkLEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBD/wAARCABgADADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQID"
        "AAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW"
        "19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5"
        "OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD896/1TPhwoAKACgAoAKAC"
        "gAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKAPfa/wAOT/YsKACgD26vgj/nMCgAoA8Rr70/6MwoAKAPbq+CP+cwKACgDxGvvT/ozCgAoA9ur4I/5zAoAKAPEa+9P+jMKACgD26vgj/nMCgAoA8R"
        "r70/6MwoAKAPbq+CP+cwKACgDxGvvT/ozCgAoA9ur4I/5zAoAKAP/9k=")
UPSIDE = ("/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAMAAAAAAAD/2wBDAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBD/2wBDAQMDAwQD"
        "BAgEBAgQCwkLEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBD/wAARCAAwAGADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQID"
        "AAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW"
        "19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5"
        "OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD896/1TPhwoAKACgAoAKAP"
        "uuv+fw/lcKACgAoAKACgD4Ur/oDP6oCgAoAKACgAoA+66/5/D+VwoAKACgAoAKAPhSv+gM/qgKACgAoAKACgD7rr/n8P5XCgAoAKACgAoA+FK/6Az+qAoAKACgAoAKAPfa/w5P8AYsKACgAoAKACgDwKv9xj/HQKACgAoAKACgD32v8ADk/2"
        "LCgAoAKACgAoA8Cr/cY/x0CgAoAKACgAoA99r/Dk/wBiwoAKACgAoAKAP//Z")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    senses._READ.clear()
    return tmp_path


def pixels(data):
    """A small PNG as {(x, y): colour}, with nothing but Python."""
    w, h, bits, color = struct.unpack(">IIBB", data[16:26])
    assert bits == 8 and color in (2, 6, 0)
    n, raw, at = {2: 3, 6: 4, 0: 1}[color], b"", 8
    while at < len(data):
        k = struct.unpack(">I", data[at:at + 4])[0]
        raw += data[at + 8:at + 8 + k] if data[at + 4:at + 8] == b"IDAT" else b""
        at += k + 12
    raw, line, last, out = zlib.decompress(raw), w * n, bytes(w * n), {}
    for y in range(h):
        f, row = raw[y * (line + 1)], bytearray(raw[y * (line + 1) + 1:(y + 1) * (line + 1)])
        for i in range(line):
            a, b, c = row[i - n] if i >= n else 0, last[i], last[i - n] if i >= n else 0
            p = a + b - c
            best = min((abs(p - a), 0, a), (abs(p - b), 1, b), (abs(p - c), 2, c))[2]
            row[i] = (row[i] + (0, a, b, (a + b) // 2, best)[f]) & 255
        last = bytes(row)
        for x in range(w):
            out[x, y] = tuple(row[x * n:x * n + 3])
    return w, h, out


def color(c):
    return "red" if c[0] > 180 and c[2] < 90 else "blue" if c[2] > 180 and c[0] < 90 else "green" if c[1] > 140 and c[0] < 90 else str(c)


@pytest.mark.parametrize("tool", pictures.TOOLS, ids=lambda t: t.__name__)
@pytest.mark.parametrize("which", ["SIDE", "UPSIDE"])
def test_photos_are_turned_upright_and_cut(tool, which, tmp_path):
    p = tmp_path / "a photo.jpg"
    p.write_bytes(base64.b64decode(globals()[which]))
    about = pictures.look(p.read_bytes())
    assert about["turn"] == (6 if which == "SIDE" else 3)
    try:
        whole, part = tool(p, about, [pictures.WHOLE, (0.0, 0.5, 0.5, 1.0)], 192)
    except pictures.NoTool as e:
        pytest.skip(str(e)[:200])
    w, h, px = pixels(whole)
    assert (w, h) == (192, 96)
    assert [color(px[at]) for at in ((40, 20), (40, 76), (140, 20), (140, 76))] == ["red", "green", "blue", "blue"]
    w, h, px = pixels(part)
    assert (w, h) == (96, 48) and {color(px[x, y]) for x in range(8, 88, 8) for y in range(8, 40, 8)} == {"green"}


def test_without_any_tool_a_plain_picture_still_goes(tmp_path, monkeypatch):
    monkeypatch.setattr(pictures, "TOOLS", [])
    data = pictures.png(2, 2, 8, 2, bytes(12))
    (tmp_path / "a.png").write_bytes(data)
    assert pictures.cut(tmp_path / "a.png") == [data]
    (tmp_path / "b.jpg").write_bytes(base64.b64decode(SIDE))
    with pytest.raises(StepError, match="no program for it"):
        pictures.cut(tmp_path / "b.jpg")                       # lying on its side: better nothing than nonsense


@pytest.mark.parametrize("data,why", [(b"", "is empty"), (b"hello", "isn't a picture"), (b"\0\0\0\x18ftypheic" + bytes(50), "HEIC"), (b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", 60000, 60000) + bytes(9), "too many pixels")])
def test_files_that_are_no_pictures(data, why, tmp_path, monkeypatch):
    monkeypatch.setattr(pictures, "TOOLS", [])
    (tmp_path / "x.jpg").write_bytes(data)
    with pytest.raises(StepError, match=why):
        pictures.cut(tmp_path / "x.jpg")


def test_damaged_pictures_never_crash():
    R, good = random.Random(4), base64.b64decode(SIDE)
    for _ in range(3000):
        x = bytearray(good[:R.randrange(len(good))])
        for _k in range(R.randrange(4)):
            if x:
                x[R.randrange(len(x))] = R.randrange(256)
        pictures.look(bytes(x))
        pictures.fax(bytes(x), R.randrange(1, 200), R.randrange(0, 20))


# ------------------------------------------------------------------ scanned PDFs

FAX = "26a0d9ff2284fffffffc7ffe002002"


def a_pdf(what, data, more=b""):
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>", b"<< /Type /Page /Parent 2 0 R /Resources << /XObject << /I0 5 0 R >> >> /Contents 4 0 R >>",
            b"<< /Length 10 >>\nstream\nq /I0 Do Q\nendstream", b"<< /Type /XObject /Subtype /Image " + what + b" /Length %d >>\nstream\n" % len(data) + data + b"\nendstream"] + ([more] if more else [])
    return b"%PDF-1.5\n" + b"".join(b"%d 0 obj\n" % n + o + b"\nendobj\n" for n, o in enumerate(objs, 1)) + b"trailer << /Root 1 0 R >>\n%%EOF"


def test_fax_pages():
    rows = pictures.fax(bytes.fromhex(FAX), 40, 20)
    black = {(x, y) for y in range(20) for x in range(40) if rows[y * 5 + x // 8] >> (7 - x % 8) & 1}          # (stored the other way round)
    assert black == {(x, y) for x in range(8, 31) for y in range(5, 13)}


def test_the_pictures_in_a_scanned_pdf(tmp_path, monkeypatch):
    monkeypatch.setattr(pictures.shutil, "which", lambda n: None)
    gray = bytes((x * y) % 256 for y in range(300) for x in range(200))
    up = b"".join(b"\2" + bytes((gray[y * 200 + x] - (gray[(y - 1) * 200 + x] if y else 0)) & 255 for x in range(200)) for y in range(300))
    size = b"/Width 200 /Height 300 /BitsPerComponent 8 "
    for what, data in ((size + b"/ColorSpace /DeviceGray /Filter /FlateDecode", zlib.compress(gray)),
                       (size + b"/ColorSpace /DeviceGray /Decode [1 0] /Filter /FlateDecode", zlib.compress(bytes(255 - v for v in gray))),
                       (size + b"/ColorSpace /DeviceGray /Filter [/ASCIIHexDecode /FlateDecode]", zlib.compress(gray).hex().encode() + b">"),
                       (size + b"/ColorSpace /DeviceGray /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 200 >>", zlib.compress(up))):
        (tmp_path / "s.pdf").write_bytes(a_pdf(what, data))
        got = pictures.of_pdf(tmp_path / "s.pdf")
        assert len(got) == 1
        w, h, px = pixels(got[0])
        assert (w, h) == (200, 300) and all(px[x, y][0] == gray[y * 200 + x] for x in range(0, 200, 7) for y in range(0, 300, 11)), what
    jpeg = b"\xff\xd8\xff\xc0\0\x0b\x08\x01\x2c\0\xc8\x01\x01\x11\0" + bytes(50)
    (tmp_path / "s.pdf").write_bytes(a_pdf(size + b"/ColorSpace /DeviceGray /Filter /DCTDecode", jpeg))
    assert pictures.of_pdf(tmp_path / "s.pdf")[0].startswith(b"\xff\xd8")
    for what in (b"/Filter /JBIG2Decode", b"/Filter /JPXDecode", b"/Filter /DCTDecode"):
        (tmp_path / "s.pdf").write_bytes(a_pdf(size + b"/ColorSpace /DeviceGray " + what, b"xx"))
        with pytest.raises(StepError, match="can't open"):
            pictures.of_pdf(tmp_path / "s.pdf")
    (tmp_path / "s.pdf").write_bytes(b"nothing")
    with pytest.raises(StepError, match="damaged"):
        pictures.of_pdf(tmp_path / "s.pdf")
    with pytest.raises(pdf.Scanned):
        pdf.pdf_text(a_pdf(size + b"/ColorSpace /DeviceGray /Filter /FlateDecode", zlib.compress(gray)))


# ------------------------------------------------------------------ reading twice

class Eyes:
    """Models that say what they're told: {"scan": [...], "see": [...]}"""
    ctx, cut = 8192, False

    def __init__(self, says):
        self.says, self.asked, self.sure = says, [], []

    def of(self, kind):
        self.kind = kind
        return self

    def ask(self, messages, stopped, temperature=0.0, extra=None):
        self.asked.append((self.kind, messages))
        s = self.says[self.kind].pop(0) if len(self.says[self.kind]) > 1 else self.says[self.kind][0]
        self.sure = []
        if isinstance(s, list):
            self.sure = [{"token": t, "logprob": math.log(p)} for t, p in s]
            s = "".join(t for t, _p in s)
        return s


def ctx(m, has=("scan", "see"), **set_):
    return Ctx(set_, model=lambda kind="chat": m.of(kind), has=lambda k: k in has)


@pytest.fixture
def photo(tmp_path):
    (tmp_path / "bill.png").write_bytes(pictures.png(40, 40, 8, 2, bytes([200]) * 4800))
    return File(str(tmp_path / "bill.png"))


PAGE = "City Power\nBill date: 12 December 2026\nNet 153.50\nTo pay 184.20\nCustomer no. 48213"


def test_two_models_that_read_the_same_are_right(photo):
    m = Eyes({"scan": [PAGE], "see": [PAGE.replace("\n", "\n\n").replace("Bill date", "**Bill date**")]})
    got = KINDS["scan"].run(ctx(m, file=photo), {})
    assert all(x.ok for x in got.said) and "Two different" in got.said[0].words and got.out["text"] == PAGE and got.out["_show"]["picture"] == photo
    assert [k for k, _m in m.asked] == ["scan", "see"]


@pytest.mark.parametrize("a,b", [("184.20", "134.20"), ("184.20", "184.70"), ("12 December", "17 December"), ("48213", "48218")])
def test_a_digit_read_differently_is_asked(photo, a, b):
    m = Eyes({"scan": [PAGE], "see": [PAGE.replace(a, b)]})
    got = KINDS["scan"].run(ctx(m, file=photo), {})
    assert not got.said[0].ok and "read differently" in got.said[0].words


def test_one_model_reads_the_halves_the_second_time(photo):
    m = Eyes({"see": [PAGE, PAGE[:40], PAGE[30:]]})
    KINDS["scan"].run(ctx(m, has=("see",), file=photo), {})
    assert [k for k, _m in m.asked] == ["see"] * 3
    # and a digit it guessed is asked, even if it guessed the same twice
    senses._READ.clear()
    m = Eyes({"see": [[("City Power\nTo pay 18", 1.0), ("4", .5), (".20", .9)], "City Power\nTo pay 184.20", "To pay 184.20"]})
    got = KINDS["scan"].run(ctx(m, has=("see",), file=photo), {})
    assert not got.said[0].ok and "184.20" in got.said[0].words


def test_nothing_to_read_and_getting_stuck(photo):
    for says, why in ((["(no text)"], "no text"), (["the same line again\n" * 40], "stuck")):
        senses._READ.clear()
        got = KINDS["scan"].run(ctx(Eyes({"scan": says, "see": says}), file=photo), {})
        assert not got.said[0].ok and why in got.said[0].words


def test_a_scan_is_read_once_for_several_steps(photo):
    m = Eyes({"scan": [PAGE], "see": [PAGE], "chat": ["A bill."]})
    KINDS["summary"].run(ctx(m, source=photo, size="line"), {})
    KINDS["summary"].run(ctx(m, source=photo, size="short"), {})
    assert [k for k, _m in m.asked] == ["scan", "chat", "chat"]


FACTS = [{"name": "Amount", "what": "number", "hint": "total to pay"}]


def test_facts_from_a_photo_need_both_models(photo):
    m = Eyes({"scan": [PAGE], "see": ['{"v0": "184.20"}'], "chat": ['{"answer": "184.20"}']})
    got = KINDS["facts"].run(ctx(m, source=photo, facts=FACTS), {})
    assert got.said[0].ok and got.out["Amount"] == "184.20" and [k for k, _m in m.asked] == ["scan", "see", "chat"]
    senses._READ.clear()
    m = Eyes({"scan": [PAGE.replace("184.20", "134.20")], "see": ['{"v0": "184.20"}'], "chat": ['{"answer": "134.20"}']})
    got = KINDS["facts"].run(ctx(m, source=photo, facts=FACTS), {})
    assert not got.said[0].ok                                          # one of the two misread it: which one, only the person can say
    senses._READ.clear()
    m = Eyes({"scan": [PAGE, PAGE[:40], PAGE[40:].replace("184.20", "164.20")], "chat": ['{"v0": "184.20"}', '{"answer": "184.20"}']})
    got = KINDS["facts"].run(ctx(m, has=("scan",), source=photo, facts=FACTS), {})
    assert not got.said[0].ok and "read differently the second time" in got.said[0].words and "164.20" in got.said[0].suggest


def test_a_misread_digit_doesnt_hide_in_a_translation(photo):
    for second, ok in ((PAGE, True), (PAGE.replace("184.20", "134.20"), False)):
        senses._READ.clear()
        m = Eyes({"scan": [PAGE], "see": [second], "chat": [PAGE]})
        got = KINDS["translate"].run(ctx(m, source=photo, lang="English"), {})
        assert all(s.ok for s in got.said) is ok, got.said[0].words


def test_marks_around_the_text_go():
    t = senses.tidy("```markdown\n# Bill\n**Total**  5.00\n| A | B |\n|---|:-:|\n| Net | 3.00 |\n<table><tr><td>Tax</td><td>2.00</td></tr></table>\n```")
    assert t.split("\n") == ["Bill", "Total  5.00", "A  B", "Net  3.00", "Tax  2.00"]


# ------------------------------------------------------------------ looking

def test_yes_or_no_is_asked_twice(photo):
    for a, b, ok in (("yes", "yes", True), ("no", "no", True), ("yes", "no", False), ("can't tell", "can't tell", False)):
        m = Eyes({"see": [json.dumps({"answer": a}), json.dumps({"answer": b})]})
        c = ctx(m, file=photo, how="yesno", question="Is it a bill?")
        if ok:
            assert KINDS["look"].run(c, {}).ways == [a]
        else:
            with pytest.raises(Asks) as e:
                KINDS["look"].run(c, {})
            assert [x["id"] for x in e.value.question["choices"]] == ["yes", "no", "stop"]
    assert KINDS["look"].problem({"file": "x", "how": "yesno"}) and not KINDS["look"].problem({"file": "x", "how": "say"})
    assert "material" in m.asked[0][1][0]["content"][1]["text"]


# ------------------------------------------------------------------ listening

def talk(*parts):
    """Loud and quiet seconds: ("talk", 3), ("still", 1)"""
    R, xs = random.Random(2), array.array("h")
    for what, s in parts:
        n = int(s * senses.RATE)
        xs.extend(int(6000 * math.sin(i / 9) * (.6 + .4 * math.sin(i / 1500))) if what == "talk" else R.randrange(-15, 15) for i in range(n))
    return xs


def test_cut_only_where_nobody_speaks():
    xs = talk(("still", 2), ("talk", 20), ("still", .6), ("talk", 20), ("still", 5), ("talk", 10), ("still", 3))
    got = senses.pieces(xs)
    assert len(got) == 3 and [round(at) for at, _x in got] == [2, 23, 48]
    assert all(len(x) <= (senses.PIECE + 1) * senses.RATE for _at, x in got)
    long = senses.pieces(talk(("talk", 100)))                         # never a pause: nothing may get lost
    assert sum(len(x) for _at, x in long) >= 99 * senses.RATE
    assert senses.pieces(talk(("still", 30))) == [] and senses.pieces(array.array("h")) == []


def test_a_soft_voice_is_no_silence():
    xs = talk(("still", 2), ("talk", 9), ("still", 5))
    soft = array.array("h", [x // 130 if 2 * senses.RATE < i < 11 * senses.RATE else x for i, x in enumerate(xs)] + list(xs))
    got = senses.pieces(soft)
    assert [round(at) for at, _x in got] == [2, 18]
    assert senses.loud(senses.louder(got[0][1]), 20000, 60000) > 800 and senses.louder(got[1][1]) is got[1][1]


def test_in_strong_noise_nothing_is_skipped():
    R = random.Random(5)
    xs = array.array("h", [max(-32768, min(32767, int(R.gauss(0, 1200)) + x // 4)) for x in talk(("still", 4), ("talk", 5), ("still", 4))])
    assert sum(len(x) for _at, x in senses.pieces(xs)) == len(xs)


def wav(p, xs, rate=senses.RATE, channels=1):
    with wave.open(str(p), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(xs.tobytes())
    return File(str(p))


HEAD = [("language", 1.0), (" English", 1.0), ("<asr_text>", 1.0)]


def test_words_it_wasnt_sure_of_are_marked_and_noise_says_nothing(home):
    f = wav(home / "a.wav", talk(("talk", 3)))
    m = Eyes({"listen": [HEAD + [("Call", .99), (" Mister", .98), (" Sch", .9), ("moll", .3), (" at", 1.0), (" five", .95), (".", .4)]]})
    got = KINDS["listen"].run(ctx(m, file=f), {})
    assert got.out["text"] == "Call Mister Schmoll at five." and got.said[0].ok and "Not sure of: Schmoll" in got.said[0].words
    m = Eyes({"listen": [[("language", 1.0), (" Chinese", .5), ("<asr_text>", 1.0), ("\u4ed6", .03), ("\u60f3", .01), ("\uff0c", .2), ("\u4ed6", .1)]]})
    got = KINDS["listen"].run(ctx(m, file=f), {})
    assert got.out["text"] == "" and "no speech" in got.said[0].words
    m = Eyes({"listen": ["never asked"]})
    KINDS["listen"].run(ctx(m, file=wav(home / "s.wav", talk(("still", 9)))), {})
    assert not m.asked


def test_what_was_left_out_is_listened_to_again(home):
    f = wav(home / "a.wav", talk(("talk", 10), ("still", .6), ("talk", 10)))
    a, b = HEAD + [(f" word{chr(97 + n)}", .99) for n in range(12)], HEAD + [(f" Wort{chr(97 + n)}", .99) for n in range(12)]
    m = Eyes({"listen": [a, a, b]})
    got = KINDS["listen"].run(ctx(m, file=f), {})
    assert got.out["text"].count("word") == 12 and got.out["text"].count("Wort") == 12 and len(m.asked) == 3


def test_the_times_of_a_long_recording(home):
    f = wav(home / "a.wav", talk(("talk", 24), ("still", 1), ("talk", 24)))
    m = Eyes({"listen": [HEAD + [("One", .99), (" two", .99), (" three", .99), (" four", .99)] + [(f" more{chr(97 + n % 26)}{n}", .99) for n in range(30)]]})
    got = KINDS["listen"].run(ctx(m, file=f, times="yes"), {})
    assert got.out["text"] == "\n".join(f"[{at}] One two three four" + "".join(f" more{chr(97 + n % 26)}{n}" for n in range(30)) for at in ("0:00", "0:25"))


def test_other_kinds_of_sound_are_opened(home):
    xs = array.array("h", [int(8000 * math.sin(i / 20)) for i in range(44100) for _k in (0, 1)])
    f = Path(wav(home / "stereo.wav", xs, 44100, 2))
    try:
        got = senses.sound(f)
    except StepError:
        from tlav.hands.browser import installed
        assert not installed()
        pytest.skip("nothing here opens sounds")
    assert abs(len(got) - senses.RATE) < 400 and senses.loud(got, 2000, 14000) > 3000
    (home / "x.mp3").write_bytes(b"not a sound")
    with pytest.raises(StepError, match="can't open"):
        senses.sound(home / "x.mp3")


def test_a_summary_of_a_recording(home):
    f = wav(home / "memo.wav", talk(("talk", 3)))
    m = Eyes({"listen": [HEAD + [("Buy", .99), (" milk", .99), (" and", .99), (" bread", .99)]], "chat": ["Buy milk."]})
    KINDS["summary"].run(ctx(m, source=f, size="line"), {})
    assert "Buy milk and bread" in m.asked[1][1][1]["content"]


def test_facts_from_a_bad_recording_arent_taken(home):
    f = wav(home / "a.wav", talk(("talk", 3)))
    m = Eyes({"listen": [HEAD + [(f" w{chr(97 + n)}x", .48) for n in range(12)]], "chat": ["never"]})
    with pytest.raises(StepError, match="Recording to text"):
        KINDS["facts"].run(ctx(m, source=f, facts=FACTS), {})


def test_the_weakest_part_counts_for_a_word():
    got = senses.words_of([("language", 1.0), (" English", 1.0), ("<asr_text>Hel", 1.0), ("lo", .4), (" there", .9), (".", .1)])
    assert got == [("Hello", .4), (" there.", .9)]                     # (a full stop it wasn't sure of doesn't matter)


def test_numbers_with_a_guessed_digit():
    assert senses.unsure_numbers([("To pay ", 1.0), ("1", 1.0), ("8", .5), ("4.20", .9), (" on 3", .99)]) == ["184.20"]
