"""Tlav Workflows: reading aloud and painting, with engines that are only pretended. Killed at every point, nothing is made twice."""

import array
import base64
import functools
import io
import json
import math
import re
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tlav import media
from tlav.flows import engine, making, pictures, steps, store
from tlav.flows.engines import Tool
from tlav.flows.steps import KINDS, Again, Ctx, File, StepError


@functools.lru_cache(None)
def tone(secs, rate=24000, level=8000):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(array.array("h", [int(level * math.sin(i / 9)) for i in range(int(secs * rate))]).tobytes())
    return out.getvalue()


@functools.lru_cache(None)
def painting(w, h, plain=False):
    return pictures.png(w, h, 8, 2, bytes(3 * w * h) if plain else bytes((x * 7 + y * 13 + x * y) & 255 for y in range(h) for x in range(w) for _c in range(3)))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    for n in ("home", "in", "out"):
        (tmp_path / n).mkdir()

    class Lab:
        asked, jobs, secs, fail, plain, hang = [], [], None, [], False, False

        def tool(self, kind, *a):
            m = media.MediaModel("sd-turbo" if kind == "pictures" else "v", kind, "X", "sd", [], 1, 1, 1, "", defaults={"width": 512, "height": 512, "steps": 1}, can_edit=True, clone=True)
            return Tool(self.url, m)

        def ctx(self, **set_):
            return Ctx(set_, model=self.tool)
    lab = Lab()
    lab.asked, lab.jobs, lab.fail, lab.root = [], [], [], tmp_path

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body):
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            b = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            lab.asked.append((self.path, b))
            if lab.fail and lab.fail[0]:
                return self.send(500, lab.fail.pop(0).encode())
            if lab.fail:
                lab.fail.pop(0)
            if self.path == "/v1/audio/speech":
                return self.send(200, tone(lab.secs.pop(0) if lab.secs else len(b["input"]) / 14))
            if self.path.endswith("/cancel"):
                return self.send(200, b"{}")
            lab.jobs.append(b)
            self.send(200, json.dumps({"id": len(lab.jobs)}).encode())

        def do_GET(self):
            b = lab.jobs[-1]
            self.send(200, json.dumps({"status": "sampling", "progress": {"unit": "steps", "completed": 1, "total": 4}} if lab.hang else
                                      {"status": "completed", "result": {"images": [{"b64_json": base64.b64encode(painting(b["width"], b["height"], lab.plain)).decode()}]}}).encode())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    lab.url = f"http://127.0.0.1:{srv.server_port}"
    yield lab
    srv.shutdown()
    srv.server_close()


def do(k, c):
    kind = KINDS[k]
    return kind.run(c, kind.prepare(c))


LONG = "The first sentence is here. " * 40


def test_a_long_text_in_one_voice(lab):
    got = do("speak", lab.ctx(text=LONG, folder=str(lab.root / "out"), name="day"))
    assert got.said[0].ok and Path(got.out["file"]).name == "day.wav"
    parts = [b for p, b in lab.asked]
    assert len(parts) == 3 and "speaker_ref_b64" not in parts[0] and all(p["speaker_ref_b64"] == parts[1]["speaker_ref_b64"] for p in parts[1:])
    assert " ".join(p["input"] for p in parts) == LONG.strip()
    with wave.open(got.out["file"]) as w:
        assert abs(w.getnframes() / w.getframerate() - len(LONG) / 14) < 3


def test_a_document_is_read_aloud_by_its_words(lab):
    (lab.root / "in" / "letter.txt").write_text("Dear Ann, the garden is ready.")
    do("speak", lab.ctx(text=File(str(lab.root / "in" / "letter.txt")), folder=str(lab.root / "out")))
    assert lab.asked[0][1]["input"] == "Dear Ann, the garden is ready."


def test_a_voice_that_stumbles_is_asked_again(lab):
    lab.secs = [.1, 200, 3]
    assert do("speak", lab.ctx(text="This is a sentence of a usual length.", folder=str(lab.root / "out"))).said[0].ok and len(lab.asked) == 3
    lab.secs = [.1, .1, .1]
    with pytest.raises(Again, match="too short"):
        do("speak", lab.ctx(text="This is a sentence of a usual length.", folder=str(lab.root / "out")))
    assert [p.name for p in (lab.root / "out").iterdir()] == ["This is a sentence of a.wav"]            # nothing half done stays


def test_what_is_read_aloud():
    assert making.speakable("**Bold** and _this_\n---\n| a | b |\nsee https://www.example.com/a/b?c=1 now") .split() == "Bold and this a b see example.com now".split()
    for t in ("One. Two! Three?", "no end", "a\n\nb", LONG, "x" * 3000, "\u3053\u3093\u306b\u3061\u306f\u3002\u5143\u6c17\u3067\u3059\u304b\u3002"):
        got = making.parts_of(t)
        assert re.sub(r"[\s.]", "", "".join(got)) == re.sub(r"[\s.]", "", t) and all(len(p) <= 610 for p in got)
    assert making.parts_of("...") == []


def test_silence_isnt_speech():
    xs, r = making._samples(tone(3, level=20))
    assert making.plausible("a few words here", xs, r) == "it is silent"


def test_a_picture_and_its_size(lab):
    for shape, ok in (("square", lambda w, h: w == h), ("wide", lambda w, h: w > h), ("tall", lambda w, h: w < h)):
        got = do("make_picture", lab.ctx(prompt="A red bicycle", shape=shape, folder=str(lab.root / "out")))
        b = lab.jobs[-1]
        assert got.said[0].ok and ok(b["width"], b["height"]) and b["width"] % 64 == b["height"] % 64 == 0 and "init_image" not in b
    assert sorted(p.name for p in (lab.root / "out").iterdir()) == ["A red bicycle (2).png", "A red bicycle (3).png", "A red bicycle.png"]


def test_changing_a_picture(lab, monkeypatch):
    monkeypatch.setattr(pictures, "TOOLS", [])
    (lab.root / "in" / "a.png").write_bytes(painting(300, 200))
    c = lab.ctx(prompt="as a painting", much="little", folder=str(lab.root / "out"), **{"from": File(str(lab.root / "in" / "a.png"))})
    assert do("make_picture", c).said[0].ok
    b = lab.jobs[-1]
    assert b["strength"] == .35 and b["init_image"].startswith("data:image/png") and b["width"] > b["height"]


def test_too_little_memory_makes_it_smaller_and_a_blank_one_isnt_right(lab):
    lab.fail = ["ggml: failed to allocate memory", ""]
    got = do("make_picture", lab.ctx(prompt="x y", folder=str(lab.root / "out")))
    assert got.said[0].ok and [p for p, _b in lab.asked].count("/sdcpp/v1/img_gen") == 2 and lab.jobs[0]["width"] < 512
    lab.plain = True
    got = do("make_picture", lab.ctx(prompt="x y", folder=str(lab.root / "out")))
    assert not got.said[0].ok and "blank" in got.said[0].words
    lab.plain, lab.fail = False, ["no such sampler"]
    with pytest.raises(Again, match="no such sampler"):
        do("make_picture", lab.ctx(prompt="x y", folder=str(lab.root / "out")))


def test_stop_ends_it_and_leaves_nothing(lab):
    lab.hang = True
    c = lab.ctx(prompt="x y", folder=str(lab.root / "out"))
    asked = []
    c.stopped = lambda: asked.append(1) or len(asked) > 15
    with pytest.raises(StepError, match="Stopped"):
        do("make_picture", c)
    assert not list((lab.root / "out").iterdir()) and lab.asked[-1][0].endswith("/cancel")


class Pulled(BaseException):
    pass


@pytest.mark.parametrize("kind,set_", [("speak", {"text": "Good morning, this is a test."}), ("make_picture", {"prompt": "A red bicycle"})])
def test_the_plug_is_pulled_at_every_point(lab, kind, set_):
    seen, n = [], 0
    while True:
        out = lab.root / f"out{n}"
        out.mkdir()
        f = store.save_flow({"id": store.new_id(), "name": "x", "steps": [{"id": "s1", "kind": "button", "set": {}}, {"id": "s2", "kind": kind, "set": dict(set_, folder=str(out))}], "wires": [{"from": "s1", "to": "s2", "way": ""}]})
        eng = engine.Engine(model=lab.tool)
        count = [0]

        def point(name):
            count[0] += 1
            if count[0] == n + 1:
                seen.append(name)
                raise Pulled()
        eng.point = point
        run = eng.begin(f)
        try:
            eng.work_all()
            cut = False
        except Pulled:
            cut = True
        eng.close()
        if not cut:
            break
        eng = engine.Engine(model=lab.tool)
        eng.work_all()
        assert eng.runs.run(run)["state"] == "right", seen[-1]
        eng.close()
        assert len(list(out.iterdir())) == 1, (seen[-1], list(out.iterdir()))
        n += 1
    assert {kind + ":copied", kind + ":before"} <= set(seen) and n >= 6
