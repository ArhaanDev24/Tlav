"""Tlav Hands: its page answers only this computer's own page, one job at a time; and the light really is on the screen."""
import http.client
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse

import pytest

from tlav import config, server
from tlav.hands import app as A
from tlav.hands import draw
from tlav.hands import files as F
from tlav.hands import loop as L


class Slow:
    """An AI that reads out a script, and can be stopped while it thinks."""
    ctx = 8192

    def __init__(self, *lines, wait=0.0):
        self.lines, self.wait = list(lines), wait

    def ask(self, messages, stopped, temperature=0.0):
        end = time.time() + self.wait
        while time.time() < end:
            time.sleep(.01)
            if stopped():
                raise L.Stopped()
        return "DO: " + (self.lines.pop(0) if self.lines else "done: ok")


class NoLight:
    def __init__(self, on_stop, on_answer):
        self.said, self.answer = [], on_answer

    def on(self):
        return True

    def show(self, **k):
        self.said.append(k)

    def close(self):
        pass


@pytest.fixture
def web(tmp_path, monkeypatch):
    d = tmp_path / "Downloads"
    d.mkdir()
    (d / "a.pdf").write_text("a")
    monkeypatch.setattr(A, "folders", lambda: {"Downloads": d})
    monkeypatch.setattr(F, "folders", lambda: {"Downloads": d})
    monkeypatch.setattr(F, "put_in_bin", lambda p, undo: (p.rename(tmp_path / p.name), undo.append(("bin", str(p), str(tmp_path / p.name)))))
    monkeypatch.setattr(A, "Light", NoLight)
    monkeypatch.setattr(A, "which_model", lambda: {"name": "Qwen3.5-4B"})
    app = A.App()
    app.model = Slow("move Downloads/a.pdf -> Downloads/b.pdf")
    monkeypatch.setattr(A, "engine_ready", lambda: app.model)
    srv = A._listen(app, 0)
    app.port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(path, body=None, **head):
        c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=10)
        h = dict({"X-Tlav-Key": app.key}, **{k.replace("_", "-"): v for k, v in head.items()})
        c.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        data = r.read()
        return r.status, json.loads(data) if r.getheader("Content-Type") == "application/json" else data.decode()
    app.call, app.dir = call, d
    yield app
    app.close()
    srv.shutdown()
    srv.server_close()


def wait_for(app, ev, seconds=40):
    end = time.time() + seconds
    while time.time() < end:
        got = [e for e in app.events if e["ev"] == ev]
        if got:
            return got[-1]
        time.sleep(.02)
    raise AssertionError(f"no '{ev}' in {app.events}")


def test_only_its_own_page_on_this_computer(web):
    port = web.port
    assert web.call("/api/state")[0] == 200
    assert web.call("/api/state", X_Tlav_Key="wrong")[0] == 403 and web.call("/api/state", X_Tlav_Key="é")[0] == 403
    assert web.call("/api/start", {"text": "x", "where": "files", "mode": "full"}, Origin="https://evil.test")[0] == 403
    assert web.call("/api/start", {"text": "x", "where": "files", "mode": "full"}, Origin=f"http://127.0.0.1:{port + 1}")[0] == 403     # another program's page here
    assert web.call("/", Host="evil.test")[0] == 403 and web.call("/", Host=f"127.0.0.1:{port}")[0] == 200
    assert web.key in web.call("/")[1] and not web.running() and web.events == []


def test_odd_requests(web):
    for body in ({"text": "", "where": "files", "mode": "ask"}, {"text": "x", "where": "moon", "mode": "ask"}, {"text": "x", "where": "files", "mode": "root"}, {}):
        assert web.call("/api/start", body)[0] == 409
    assert web.call("/api/start", [1])[0] == 400 and web.call("/api/nothing", {})[0] == 404 and web.call("/etc/passwd")[0] == 404
    assert web.call("/api/answer", {"no": 1, "reply": True})[0] == 409 and web.call("/api/stop", {})[0] == 200
    assert web.call("/api/show", {"folder": "/etc"})[1] == {"ok": False}


def test_the_web_needs_a_yes_first(web):
    config.save_state(online=None)
    assert "online" in web.call("/api/start", {"text": "x", "where": "web", "mode": "ask"})[1]["error"]


def test_a_whole_job_with_a_yes_the_light_and_undo(web):
    assert web.call("/api/start", {"text": "rename it", "where": "files", "mode": "ask"})[0] == 200
    card = wait_for(web, "ask")
    assert card["text"] == "Move a.pdf to Downloads/b.pdf?" and web.call("/api/start", {"text": "y", "where": "files", "mode": "ask"})[0] == 409
    assert web.call("/api/undo", {})[1].get("error") and (web.dir / "a.pdf").exists()
    assert web.call("/api/answer", {"no": card["no"], "reply": True})[0] == 200
    end = wait_for(web, "end")
    web.thread.join(5)
    assert end["end"] == "done" and end["undo"] and (web.dir / "b.pdf").exists()
    views = [e for e in web.events if e["ev"] == "view"]
    assert views[0]["kind"] == "folder" and views[-1]["title"] == "Downloads" and [r[0] for r in views[-1]["rows"]] == ["b.pdf"]
    assert next(e for e in web.events if e["ev"] == "step" and e["state"] == "now")["files"] == ["a.pdf"] and web.call("/api/view")[0] == 404
    states = [s["state"] for s in web.light.said]
    assert "wait" in states and "work" in states and states[-1] == "off"
    assert web.call("/api/undo", {})[1] == {"left": []} and (web.dir / "a.pdf").exists()
    log = (config.home() / "hands" / "log.jsonl").read_text()
    assert "rename it" in log and config.load_state()["hands_mode"] == "ask"


def test_yes_and_no_on_the_bar(web):
    web.call("/api/start", {"text": "rename it", "where": "files", "mode": "ask"})
    card = wait_for(web, "ask")
    said = next(s for s in web.light.said if s["state"] == "wait")
    assert said["question"] == "Move a.pdf to Downloads/b.pdf?" and "Downloads/a.pdf  ->  Downloads/b.pdf" in said["about"] and said["no"] == card["no"]
    web.light.answer(card["no"] + 5, True)                 # an old question's button does nothing
    assert web.job.waiting
    web.light.answer(card["no"], True)
    assert wait_for(web, "end")["end"] == "done" and (web.dir / "b.pdf").exists()


def test_full_control_isnt_remembered(web):
    config.save_state(hands_mode="auto")
    web.call("/api/start", {"text": "x", "where": "files", "mode": "full"})
    wait_for(web, "end")
    assert config.load_state()["hands_mode"] == "auto" and web.call("/api/state")[1]["mode"] == "auto"


def test_stop_from_the_page(web):
    web.model = Slow("list Downloads", wait=30)
    web.call("/api/start", {"text": "x", "where": "files", "mode": "auto"})
    wait_for(web, "thinking")
    t0 = time.time()
    web.call("/api/stop", {})
    assert wait_for(web, "end")["end"] == "stopped" and time.time() - t0 < 2


def test_nobody_can_see_it_so_it_stops(web, monkeypatch):
    monkeypatch.setattr(NoLight, "on", lambda self: False)
    web.model = Slow("list Downloads", wait=30)
    web.call("/api/start", {"text": "x", "where": "files", "mode": "auto"})
    wait_for(web, "thinking")
    web.looked = time.time() - 60
    assert wait_for(web, "end")["end"] == "stopped"


def test_no_model_says_what_to_do(web, monkeypatch):
    monkeypatch.setattr(A, "engine_ready", lambda: None)
    monkeypatch.setattr(A, "which_model", lambda: None)
    web.call("/api/start", {"text": "x", "where": "files", "mode": "auto"})
    assert "tlav setup" in wait_for(web, "end")["answer"]


def test_quit_needs_this_computers_secret(web):
    from tlav import switcher
    config.save_state(hands_port=web.port)
    assert web.call("/quit", {}, X_Tlav_Token="wrong")[0] == 403 and web.call("/api/state")[0] == 200
    assert web.call("/quit", {}, X_Tlav_Token=switcher.token())[0] == 200
    config.save_state(hands_port=None)


@pytest.mark.parametrize("name,small", [("Qwen3.5-0.8B-Q4", True), ("Llama-3.2-1B-Instruct", True), ("Qwen3.5-2B", True), ("Qwen3.5-4B-Q4_K_M", False), ("gemma-4-12b-it", False), ("Mystery", False),
                                        ("Qwen3-30B-A3B", False)])
def test_small_models(name, small):
    assert A.small(name) is small


def test_the_pictures():
    px = lambda p, x, y: tuple(p.data[(y * p.w + x) * 4:(y * p.w + x) * 4 + 4])
    for k in (1, 2, 3):
        top, bottom, left, right = draw.side(300, k), draw.side(300, k, far=True), draw.side(300, k, True), draw.side(300, k, True, True)
        n = draw.DEEP * k
        assert (top.w, top.h) == (300, n) and (right.w, right.h) == (n, 300)
        assert px(top, 9, 0)[3] == px(bottom, 9, n - 1)[3] == px(left, 0, 9)[3] == px(right, n - 1, 9)[3] > 140
        assert px(top, 9, n - 1)[3] == px(bottom, 9, 0)[3] == px(left, n - 1, 9)[3] == px(right, 0, 9)[3] == 0
        assert all(c[i] <= c[3] for c in (px(top, 0, y) for y in range(n)) for i in range(3))       # colours already mixed
        ask, at = draw.asks("Put ß.exe in the bin? " * 9, "x" * 200, k)
        assert ask.h == draw.ASK * k and set(at) == {"yes", "no", "stop"} and all(x >= 0 and x + w <= ask.w and y + h <= ask.h for x, y, w, h in at.values())
        bar, stop = draw.bar("Full control", "ß 日本 " * 60, "y" * 300, "step 12", k)
        assert bar.w == draw.BAR[0] * k and stop[0] + stop[2] < bar.w and len(bar.data) == bar.w * bar.h * 4 and px(bar, 0, 0)[3] < 40
        assert draw.hand(k).w == 48 * k and draw.label("x" * 44, k).w > 300 and draw.ring(3, k).w == 72 * k


SCREEN = r"""
import sys, time, json
from tlav.hands.light import Light
stops = []
l = Light(lambda: stops.append(1))
out = {"on": l.on(), "why": l.why}
def pixel():
    if sys.platform == "win32":
        import ctypes
        u, g = ctypes.windll.user32, ctypes.windll.gdi32
        u.GetDC.restype = ctypes.c_void_p; g.GetPixel.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]; g.GetPixel.restype = ctypes.c_uint32
        c = g.GetPixel(u.GetDC(None), 2, 2); return [c & 255, c >> 8 & 255, c >> 16 & 255]
    if sys.platform == "darwin":
        import subprocess, os, tempfile, struct, zlib
        f = os.path.join(tempfile.mkdtemp(), "s.bmp")
        subprocess.run(["screencapture", "-x", "-t", "bmp", f], timeout=20)
        if not os.path.exists(f): return None
        d = open(f, "rb").read(); at, w, h, bits = struct.unpack("<I", d[10:14])[0], *struct.unpack("<ii", d[18:26]), struct.unpack("<H", d[28:30])[0]
        row = (w * bits // 8 + 3) & ~3; y = 4 if h < 0 else abs(h) - 5; i = at + y * row + 4 * bits // 8
        return [d[i + 2], d[i + 1], d[i]]
    import ctypes
    x = ctypes.CDLL("libX11.so.6"); P = ctypes.c_void_p
    x.XOpenDisplay.restype = P; x.XDefaultRootWindow.argtypes = [P]; x.XDefaultRootWindow.restype = ctypes.c_ulong
    x.XGetImage.restype = P; x.XGetImage.argtypes = [P, ctypes.c_ulong, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint, ctypes.c_ulong, ctypes.c_int]
    x.XGetPixel.argtypes = [P, ctypes.c_int, ctypes.c_int]; x.XGetPixel.restype = ctypes.c_ulong
    d = x.XOpenDisplay(None); c = x.XGetPixel(x.XGetImage(d, x.XDefaultRootWindow(d), 2, 2, 1, 1, 0xFFFFFFFF, 2), 0, 0); return [c >> 16 & 255, c >> 8 & 255, c & 255]
if l.on():
    out["before"] = pixel()
    l.show(state="wait", mode="ask", job="Käse", step=1, label="Waiting for you"); time.sleep(1.3); out["lit"] = pixel()
    l.show(state="work", mode="auto", job="x", step=2, label="Tapping", at={"sx": 300, "sy": 200, "d": 1}); time.sleep(.7)
    l.show(state="off"); time.sleep(1.2); out["after"] = pixel(); out["alive"] = l.on()
    l.show(state="wait", mode="ask", job="x", step=1); time.sleep(1.2); out["again"] = pixel()
    l.p.stdin.close(); time.sleep(1); out["gone"] = pixel(); out["exit"] = l.p.poll()
print("RESULT" + json.dumps(out))
"""


def test_the_light_on_a_real_screen():
    cmd = [sys.executable, "-c", SCREEN]
    if sys.platform.startswith("linux"):
        if not shutil.which("xvfb-run"):
            pytest.skip("no pretend screen here")
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1280x800x24"] + cmd
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=90, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert "RESULT" in r.stdout, r.stderr[-2000:]
    got = json.loads(r.stdout.split("RESULT")[1])
    print(got)
    if not got["on"] and platform.system() == "Darwin" and "screen" in got["why"]:
        pytest.skip("this Mac has no screen")
    assert got["on"], got
    greener = lambda a, b: a and b and (a[1] - (a[0] + a[2]) / 2) - (b[1] - (b[0] + b[2]) / 2) > 25       # than before
    assert got["exit"] == 0 and got["alive"]
    if platform.system() == "Darwin" and not got["lit"]:
        return                                            # this Mac doesn't let programs look at the screen
    assert all(greener(got[x], got["before"]) for x in ("lit", "again")) and not any(greener(got[x], got["before"]) for x in ("after", "gone")), got


def test_no_screen_no_light():
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux only")
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    r = subprocess.run([sys.executable, "-m", "tlav.hands.light"], input="", capture_output=True, text=True, timeout=30, env=env)
    assert r.stdout.startswith("no: ") and r.returncode == 1


def test_the_chat_button_only_works_at_this_computer():
    page = open(os.path.join(os.path.dirname(A.__file__), "..", "web", "index.html"), encoding="utf-8").read()
    assert 'id="handsBtn" type="button" hidden' in page and '$("handsBtn").hidden = !j.here' in page
    assert server.has_screen() in (True, False)


DESK = r"""
import json, pathlib, sys, tempfile, time
sys.path.insert(0, ".")
from tlav.hands.desk import Desk
h = pathlib.Path(tempfile.mkdtemp()).resolve()
for n in ("From here", "To there"): (h / n).mkdir()
for n in ("a.txt", "b.txt", "K\u00e4se.txt"): (h / "From here" / n).write_text("x")
d = Desk().warm(); d.ready.wait(60); t = time.time(); out = {}
out["show"] = d.show(h / "From here"); out["right"] = d.show(h / "To there", True)
out["spots"] = [d.spot(h / "From here" / n) for n in ("a.txt", "b.txt", "K\u00e4se.txt")]
out["none"] = d.spot(h / "From here" / "gone.txt"); out["seconds"] = round(time.time() - t, 1); out["off"] = d.off; d.close(); print("RESULT" + json.dumps(out))
"""


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="needs a whole desktop: filmed and checked by hand")
def test_the_real_folder_windows():
    r = subprocess.run([sys.executable, "-c", DESK], capture_output=True, text=True, timeout=150, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert "RESULT" in r.stdout, r.stderr[-3000:]
    got = json.loads(r.stdout.split("RESULT")[1])
    print(got)
    if got["off"] or not got["show"]:
        pytest.skip(f"this computer has no folder windows to look at: {got}")       # (it goes on without them)
    assert got["right"]["sx"] > got["show"]["sx"]
    if sys.platform == "win32":
        a, b, c = got["spots"]
        assert a["sure"] and b["sure"] and c["sure"] and len({(s["sx"], s["sy"]) for s in got["spots"]}) == 3, got


def test_the_last_job(web):
    log = config.home() / "hands" / "log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n".join([json.dumps({"when": "x", "job": "old", "end": "done"}), json.dumps({"when": "x", "job": "new", "end": "stuck", "where": "web"}), "broken"]))
    st = web.call("/api/state")[1]
    assert st["last"] == {"job": "new", "where": "web"} and st["chat"] == ""
    log.unlink()
    assert web.call("/api/state")[1]["last"] is None


def test_folders_on_the_page_and_in_a_job(web, tmp_path, monkeypatch):
    from tlav.hands import places as P
    monkeypatch.setattr(P, "_system", lambda: [])
    monkeypatch.setattr(P.Path, "home", classmethod(lambda cls: cls(tmp_path / "me")))
    lab = tmp_path / "lab"
    lab.mkdir()
    (lab / "city47.py").write_text("x" * 20)
    assert web.call("/api/folders", X_Tlav_Key="no")[0] == 403 and web.call("/api/folders", {"do": "add", "path": str(lab)}, X_Tlav_Key="no")[0] == 403
    assert web.call("/api/folders")[1]["added"] == [] and lab.name in web.call("/api/places?path=" + urllib.parse.quote(str(tmp_path)))[1]["folders"]
    job = {"text": f"Read {lab / 'city47.py'} and tell me", "where": "files", "mode": "full"}
    assert web.call("/api/start", job) == (200, {"ok": False, "folders": [{"path": str(lab), "no": ""}]}) and not web.running()
    assert web.call("/api/folders", {"do": "add", "path": "nowhere"})[0] == 409 and web.call("/api/folders", {"do": "x", "path": str(lab)})[0] == 400
    code, got = web.call("/api/folders", {"do": "add", "path": str(lab)})
    assert code == 200 and got["added"] == [{"name": "lab", "path": str(lab), "change": False, "there": True}]
    web.model = Slow(f"read {lab / 'city47.py'}", f"write {lab / 'new.txt'}: hi", f"trash {lab / 'city47.py'}", "done: read it")
    assert web.call("/api/start", job) == (200, {"ok": True})
    end = wait_for(web, "end")
    assert end["end"] == "done" and os.listdir(lab) == ["city47.py"] and end["answer"].startswith("read it\n\nlab is read only")
    assert any("read only" in str(e.get("text")) for e in web.events) or "read only" in " ".join(web.job.done)
    web.model = Slow("trash lab/city47.py", "trash lab/city47.py", "trash lab/city47.py", "done: deleted")
    assert web.call("/api/start", {"text": "delete city47.py in lab", "where": "files", "mode": "full"}) == (200, {"ok": True})
    end = wait_for(web, "end")
    assert end["end"] == "stuck" and end["answer"].startswith("lab is read only") and os.listdir(lab) == ["city47.py"]          # the real reason, not "too hard"
    assert web.call("/api/folders", {"do": "remove", "path": str(lab)})[1]["added"] == []


def test_a_folder_is_taken_away_while_it_waits_for_a_yes(web, tmp_path, monkeypatch):
    from tlav.hands import places as P
    monkeypatch.setattr(P, "_system", lambda: [])
    monkeypatch.setattr(P.Path, "home", classmethod(lambda cls: cls(tmp_path / "me")))
    lab = tmp_path / "lab"
    lab.mkdir()
    P.add(str(lab), True)
    web.model = Slow("write lab/new.txt: hi", "done: ok", "done: ok")
    assert web.call("/api/start", {"text": "write a note", "where": "files", "mode": "ask"})[1] == {"ok": True}
    ask = wait_for(web, "ask")
    P.remove("lab")
    web.call("/api/answer", {"no": ask["no"], "reply": True})
    wait_for(web, "end")
    assert os.listdir(lab) == []
