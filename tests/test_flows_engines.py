"""Tlav Workflows: which AI model is awake when, and what happens when there's no room for it."""

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from tlav import apps, config, media, runtime, server
from tlav.flows import engine, engines, steps, store
from tlav.flows.steps import Again, StepError, Until

GB = 1024 ** 3


class Computer:
    """A pretended one: its memory, and what runs on it."""

    def __init__(self, monkeypatch, free=8.0):
        self.free, self.sizes, self.did, self.chat, self.time = free, {}, [], None, 1000.0
        self.monkeypatch = monkeypatch
        monkeypatch.setattr(apps, "free_ram_gb", lambda: (16.0, round(self.free - sum(self.sizes.values()), 2)))
        monkeypatch.setattr(apps, "_load", lambda: dict(self.rows))
        monkeypatch.setattr(apps, "_save", lambda d: self.rows.update(d))
        monkeypatch.setattr(apps, "status", lambda n=None: [dict(self.rows.get(n) or {}, running=n in self.rows)])
        monkeypatch.setattr(apps, "stop", self.stop)
        monkeypatch.setattr(apps, "start", self.start)
        monkeypatch.setattr(apps, "launch", self.launch)
        monkeypatch.setattr(apps, "preflight", lambda p, ctx=4096: {"level": "too_big" if self.need(p) > 12 else "ok" if self.now_free() - self.need(p) > 1 else "tight", "ram_need_gb": self.need(p)})
        monkeypatch.setattr(server, "status", lambda: self.chat or {"running": False, "url": None})
        self.rows = {}
        models = config.models_dir()
        for name, _gb in (("Qwen3.5-4B-Q4_K_M", 3.4), ("Qwen3.5-9B-Q4_K_M", 6.6)):
            (models / (name + ".gguf")).write_bytes(b"GGUF" + b"\0" * (4000 if "9B" in name else 2000))
        config.save_state(active={"path": str(models / "Qwen3.5-4B-Q4_K_M.gguf")})
        self.models = models
        self.e = engines.Engines(self.did.append, now=lambda: self.time)

    def eyes(self, *which):
        for w in which:
            (self.models / f"mmproj-Qwen3.5-{w}-f16.gguf").write_bytes(b"GGUF" + b"\0" * 500)

    def helper(self, kind, name, gb):
        m = media.MediaModel(f"x-{kind}", kind, name, "llama", [media.File("model", "a/b", f"{kind}.gguf", gb * 1024), media.File("mmproj", "a/b", f"p-{kind}.gguf", 1)], 80, 10, gb, "")
        m.folder().mkdir(parents=True)
        for f in m.files:
            m.local(f).write_bytes(b"GGUF")
        media.CATALOG.append(m)
        self.monkeypatch.setattr(runtime, "find", lambda n: "/engine")

    @staticmethod
    def need(p):
        return 6.6 if "9B" in str(p) else 3.4

    def now_free(self):
        return apps.free_ram_gb()[1]

    def stop(self, n):
        self.did.append("stop " + n)
        self.sizes.pop(n, None)
        return bool(self.rows.pop(n, None))

    def start(self, path, name, ctx=0, more=None, stopped=None):
        self.did.append(f"start {name} {Path(path).stem[8:10]}{' eyes' if '--mmproj' in more else ''}")
        self.rows[name] = {"url": "http://127.0.0.1:1", "ctx": ctx, "path": str(path), "more": more}
        self.sizes[name] = self.need(path)
        return self.rows[name]

    def launch(self, name, exe, args, rec, ready, stopped=None):
        self.did.append("start " + name)
        self.rows[name] = dict(rec, url="http://127.0.0.1:2")
        self.sizes[name] = rec["need"]
        return self.rows[name]

    def steps(self):
        got, self.did[:] = [d for d in self.did if d.startswith(("start", "stop"))], []
        return got


@pytest.fixture
def pc(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    monkeypatch.setattr(media, "CATALOG", [])
    return Computer(monkeypatch)


def test_the_open_chat_is_used_and_never_closed(pc):
    pc.chat = {"running": True, "url": "http://127.0.0.1:7", "ctx": 8192}
    assert pc.e.get("chat").url.endswith(":7") and pc.steps() == []
    # it can't see: one of the own ones does, and the chat stays
    pc.eyes("4B")
    pc.monkeypatch.setattr(server, "get_json", lambda u: {"modalities": {"vision": False}})
    assert pc.e.get("see").url.endswith(":1") and pc.steps() == ["start tlav-flows 4B eyes"]
    pc.monkeypatch.setattr(server, "get_json", lambda u: {"modalities": {"vision": True}})
    assert pc.e.get("see").url.endswith(":7")


def test_one_model_reads_and_sees(pc):
    pc.eyes("4B")
    pc.e.get("chat", also=("chat", "see"))
    pc.e.get("see")
    pc.e.get("chat")
    assert pc.steps() == ["start tlav-flows 4B eyes"]


def test_a_model_that_only_reads_makes_place_for_one_that_sees(pc):
    pc.eyes("4B")
    pc.e.get("chat")
    pc.e.get("see")
    assert pc.steps() == ["start tlav-flows 4B", "stop tlav-flows", "start tlav-flows 4B eyes"]


def test_small_helpers_stay_when_there_is_room(pc):
    pc.helper("voice", "Voice", 0.8)
    pc.e.get("chat")
    pc.e.get("voice")
    pc.e.get("chat")
    pc.e.get("voice")
    assert pc.steps() == ["start tlav-flows 4B", "start tlav-flows-voice"]


def test_a_full_computer_has_one_at_a_time(pc):
    pc.free = 5.0
    pc.helper("voice", "Voice", 0.8)
    pc.e.get("chat")
    pc.e.get("voice")
    pc.e.get("chat")
    assert pc.steps() == ["start tlav-flows 4B", "stop tlav-flows", "start tlav-flows-voice", "stop tlav-flows-voice", "start tlav-flows 4B"]


def test_two_big_ones_never_run_together(pc):
    pc.free = 15.9
    pc.eyes("4B")
    pc.helper("pictures", "Painter", 6.0)
    pc.e.get("see")
    pc.e.get("pictures")
    assert pc.steps() == ["start tlav-flows 4B eyes", "stop tlav-flows", "start tlav-flows-pictures"]


def test_no_room_waits_and_says_why(pc):
    pc.eyes("4B")
    pc.free = 2.0
    with pytest.raises(Until) as u:
        pc.e.get("see", began=pc.time)
    assert "2.0 GB is free" in u.value.words and "Other programs" in u.value.words and u.value.when == pc.time + 60 and pc.steps() == []
    pc.chat = {"running": True, "url": "http://127.0.0.1:7", "ctx": 8192}
    pc.monkeypatch.setattr(server, "get_json", lambda u: None)
    with pytest.raises(Until) as u:
        pc.e.get("see", began=pc.time)
    assert "The chat is open" in u.value.words
    began, pc.time = pc.time, pc.time + engines.WAITS + 1
    with pytest.raises(Again, match="Close other programs"):
        pc.e.get("see", began=began)


def test_the_bigger_one_sees_only_when_it_fits(pc):
    pc.eyes("4B", "9B")
    config.save_state(active={"path": str(pc.models / "Qwen3.5-9B-Q4_K_M.gguf")})
    pc.e.get("see")
    assert pc.steps() == ["start tlav-flows 9B eyes"]
    pc.stop("tlav-flows")
    pc.free = 6.0
    pc.steps()
    pc.e.get("see")
    assert pc.steps() == ["start tlav-flows 4B eyes"]


def test_what_is_missing_is_said_not_downloaded(pc):
    for kind in ("see", "voice", "listen", "pictures"):
        assert not pc.e.there(kind)
        with pytest.raises(engines.Missing) as m:
            pc.e.get(kind)
        assert m.value.kind == kind and pc.steps() == [] and not pc.e.getting
    for f in pc.models.glob("*.gguf"):
        f.unlink()
    with pytest.raises(engines.Missing, match="tlav setup"):
        pc.e.get("chat")


def test_nobody_needs_them_they_go(pc):
    pc.helper("voice", "Voice", 0.8)
    pc.e.get("chat")
    pc.time += 300
    pc.e.get("voice")
    pc.steps()
    pc.time += 400
    pc.e.rest(busy=True)
    assert pc.steps() == []
    pc.e.rest()
    assert pc.steps() == ["stop tlav-flows"]
    pc.e.rest(force=True)
    assert pc.steps() == ["stop tlav-flows-voice"] and not pc.rows


def test_the_chat_was_opened_so_the_second_reader_goes(pc):
    pc.e.get("chat")
    pc.steps()
    pc.chat = {"running": True, "url": "http://127.0.0.1:7", "ctx": 8192}
    pc.e.rest()
    assert pc.steps() == ["stop tlav-flows"]


def test_left_over_engines_of_a_crash_are_found_again(pc):
    pc.e.get("chat")
    pc.steps()
    e = engines.Engines(now=lambda: pc.time)
    assert e.get("chat").url and pc.steps() == []          # used, not started twice
    e2 = engines.Engines(now=lambda: pc.time)
    e2.rest()
    assert pc.steps() == ["stop tlav-flows"]


def test_offers_are_honest(pc):
    media.CATALOG.append(media.MediaModel("huge", "pictures", "Huge", "sd", [media.File("model", "a/b", "h.gguf", 1)], 80, 10, 900.0, ""))
    assert pc.e.offer("chat") is None
    o = pc.e.offer("pictures")
    assert o["can"] is False and "900 GB" in o["words"]
    from tlav import hub
    pc.monkeypatch.setattr(hub, "checksum_records", lambda: {"models/Qwen3.5-4B-Q4_K_M.gguf": {"repo": "a/Q"}})
    pc.monkeypatch.setattr(hub, "list_files", lambda r: ["Q.gguf", "mmproj-Q-f16.gguf"])
    pc.monkeypatch.setattr(hub, "file_size", lambda r, f: int(.6 * GB))
    o = pc.e.offer("see")
    assert o["can"] and o["gb"] == .6 and o["file"] == "mmproj-Q-f16.gguf"

    def offline(r):
        raise OSError("no internet")
    pc.monkeypatch.setattr(hub, "list_files", offline)
    assert pc.e.offer("see")["can"] is False and "online" in pc.e.offer("see")["words"]


def test_downloads_one_at_a_time_and_a_failure_is_said(pc):
    go, told = threading.Event(), []
    pc.monkeypatch.setattr(pc.e, "offer", lambda kind: {"kind": kind, "can": True, "name": "X", "gb": .1})

    def slow(kind, o):
        go.wait(10)
        raise OSError(28, "No space left on device")
    pc.monkeypatch.setattr(pc.e, "_fetch", slow)
    assert pc.e.fetch("voice", lambda: told.append(1))["name"] == "X"
    with pytest.raises(StepError, match="One at a time"):
        pc.e.fetch("listen")
    go.set()
    for _ in range(100):
        if told:
            break
        time.sleep(.05)
    assert "disk is full" in pc.e.failed["voice"] and pc.e.getting is None


def test_the_helper_that_reads_scans_is_no_choice_in_the_chat(pc):
    from tlav import remove, switcher
    for m in media.HELPER_MODELS:
        m.folder().mkdir(parents=True)
        for f in m.files:
            m.local(f).write_bytes(b"GGUF")
    assert pc.e.there("scan") and switcher.media_models() == []
    assert any("MiniCPM-OCR (read scans)" == f.label for f in remove.model_files())           # but `tlav remove` can take it away
    assert set(media.KINDS).isdisjoint(media.HELPERS)


# ------------------------------------------------------------------ in a real run

class Speak(steps.Kind):
    id, group, name, acts, ai, engine = "t_speak", "Files", "Speak", True, True, "voice"
    done = 0

    def prepare(self, c):
        return {}

    def says(self, i):
        return "Speak"

    def run(self, c, i):
        c.model("voice")
        Speak.done += 1
        return steps.Done({}, said=[])


def test_a_run_waits_for_memory_then_goes_on_and_asks_only_once(pc):
    Speak.done = 0
    says, clock = [Until(1060, "No room for it."), "ok"], [1000.0]

    def model(kind, began, stopped, also):
        assert also == ("voice",) and began == 1000.0
        s = says.pop(0)
        if isinstance(s, Exception):
            raise s
        return s
    eng = engine.Engine(kinds=dict(steps.KINDS, t_speak=Speak()), now=lambda: clock[0], model=model)
    try:
        f = store.save_flow({"id": store.new_id(), "name": "x", "steps": [{"id": "s1", "kind": "button", "set": {}}, {"id": "s2", "kind": "t_speak", "set": {}}], "wires": [{"from": "s1", "to": "s2", "way": ""}]})
        run = eng.begin(f, trying=True)
        eng.work_all()
        assert eng.runs.run(run)["state"] == "needs"
        eng.answer(run, "s2", "", "yes")
        eng.work_all()
        r = eng.runs.run(run)
        assert r["state"] == "waiting" and r["words"] == "No room for it." and Speak.done == 0
        clock[0] = 1061.0
        eng.work_all()
        assert eng.runs.run(run)["state"] == "right" and Speak.done == 1
    finally:
        eng.close()


SLOW = '''#!{python}
import sys, time, socketserver
from http.server import BaseHTTPRequestHandler
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        ok = self.path == "/there"
        self.send_response(200 if ok else 503); self.end_headers(); self.wfile.write(b"{{}}" if ok else b"")
socketserver.TCPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--listen-port") + 1])), H).serve_forever()
'''


@pytest.mark.skipif(os.name == "nt", reason="the stand-in engine is a script with a #! line")
def test_a_real_engine_that_says_ready_elsewhere_and_one_stopped_while_it_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    exe = tmp_path / "sd-server"
    exe.write_text(SLOW.format(python=sys.executable))
    exe.chmod(0o755)
    config.home().mkdir(parents=True, exist_ok=True)

    def args(p):
        return ["--listen-port", str(p)]
    rec = {"model": "X", "path": "x", "health": "/there"}
    got = apps.launch("tlav-flows-pictures", str(exe), args, rec, lambda u: server.get_json(u + "/there") is not None, wait=30)
    try:
        assert got["running"] and got["pid"] in apps.pids()
    finally:
        assert apps.stop("tlav-flows-pictures")
    t = time.time()
    with pytest.raises(apps.ApiError, match="Stopped"):
        apps.launch("tlav-flows-pictures", str(exe), args, rec, lambda u: False, wait=60, stopped=lambda: time.time() - t > .5)
    assert not apps._load() and time.time() - t < 20
