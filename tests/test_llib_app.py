"""The LLIB app's local server: only its own page can use it, it runs only what the page may ask for,
one run at a time, and the page gets every event."""
import http.server
import json
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from tlav.llib import app


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    a = app.App()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), a.handler())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, body=None, key=a.key, origin=None, raw=None, headers=None):
        h = {"X-Tlav-Key": key}
        if origin:
            h["Origin"] = origin
        h.update(headers or {})
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        if body is not None:
            h["Content-Type"] = "application/json"
        r = urllib.request.Request(base + path, data=data, headers=h, method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    yield a, call, base
    a.job.stop()
    srv.shutdown()
    srv.server_close()


def test_the_page_carries_its_key_and_the_api_wants_it(server):
    a, call, base = server
    with urllib.request.urlopen(base + "/") as r:
        page = r.read().decode()
        assert a.key in page and "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]
    assert call("/api/events", key="")[0] == 403
    assert call("/api/events", key="wrong")[0] == 403
    assert call("/api/events", origin="https://evil.example")[0] == 403      # another website, even with the key
    assert call("/api/events", origin="http://127.0.0.1:8977")[0] == 200
    assert call("/nope")[0] == 404


def test_only_known_settings_reach_the_command_line(tmp_path):
    assert app.argv_for("build", {"family": "Qwen/Qwen2.5-0.5B-Instruct", "picks": "maths=a/b,code=c/d", "method": "ties",
                                  "density": .5, "no_check": True}) == [
        "--family", "Qwen/Qwen2.5-0.5B-Instruct", "--picks", "maths=a/b,code=c/d", "--method", "ties", "--density", "0.5", "--no-check"]
    assert "--method" not in app.argv_for("build", {"method": "rm -rf"})               # not one of the three: left out
    with pytest.raises(ValueError):
        app.argv_for("build", {"family": "--help"})                                   # an option smuggled in as a value
    with pytest.raises(ValueError):
        app.argv_for("build", {"picks": "maths=a/b; rm -rf ~"})
    with pytest.raises(ValueError):
        app.argv_for("train", {"data": "/no/such/folder"})
    with pytest.raises(ValueError):
        app.argv_for("shell", {})
    d = tmp_path / "mine"
    d.mkdir()
    argv = app.argv_for("train", {"model": "Qwen2.5 0.5B", "data": str(d), "steps": 10, "examples": "abc", "lr": 5,
                                  "cluster": True, "helpers": "192.168.1.5", "token": "word", "fresh": True})
    assert argv == ["--model", "Qwen2.5 0.5B", "--data", str(d), "--steps", "10", "--cluster", "--helpers", "192.168.1.5",
                    "--token", "word", "--fresh"]                                       # odd numbers are left out, not passed on
    assert app.argv_for("train", {"data": "hf:openai/gsm8k"})[:2] == ["--data", "hf:openai/gsm8k"]
    assert app.argv_for("train", {"data": "chats"}) == ["--data", "chats"]
    # real folders may have any name, as on Windows (C:\Users\Ana\notes (old)); the command has no shell
    odd = tmp_path / "notes (old) d'Ana"
    odd.mkdir()
    assert app.argv_for("train", {"data": str(odd)}) == ["--data", str(odd)]


def test_one_run_at_a_time_and_every_event_reaches_the_page(server, monkeypatch):
    a, call, _ = server
    script = ("import json,sys,time\n"
              "print('@@'+json.dumps({'ev':'step','label':'Merging the models'}),flush=True)\n"
              "print('\\x1b[32mplain line\\x1b[0m',flush=True)\n"
              "print('@@'+json.dumps({'ev':'loss','step':1,'of':2,'loss':1.5}),flush=True)\n"
              "time.sleep(1.5)\n")
    real = __import__("subprocess").Popen

    def fake(cmd, **kw):
        return real([sys.executable, "-c", script], **kw)
    monkeypatch.setattr(app.subprocess, "Popen", fake)
    st, body = call("/api/run", {"action": "build", "args": {"family": "x/y", "picks": "maths=a/b"}})
    assert st == 200
    st, body = call("/api/run", {"action": "build", "args": {}})
    assert st == 409 and b"already running" in body
    for _ in range(50):
        evs = json.loads(call("/api/events?after=-1")[1])
        if not evs["running"]:
            break
        time.sleep(.1)
    kinds = [e["ev"] for e in evs["events"]]
    assert kinds[0] == "begin" and "step" in kinds and "loss" in kinds and kinds[-1] == "end"
    assert {"ev": "log", "text": "plain line"} in [{k: e[k] for k in ("ev", "text")} for e in evs["events"] if e["ev"] == "log"]
    after = evs["events"][2]["id"]
    assert all(e["id"] > after for e in json.loads(call(f"/api/events?after={after}")[1])["events"])
    assert call("/api/run", {"action": "build", "args": {"family": "--x"}})[0] == 400


@pytest.mark.skipif(sys.platform == "win32", reason="Windows gets Ctrl+Break (SIGBREAK), which the trainer handles the same way")
def test_stop_asks_politely_so_training_keeps_its_place(server, monkeypatch):
    a, call, _ = server
    script = ("import signal,sys,time\n"
              "signal.signal(signal.SIGINT, lambda *x: (print('saved where it was',flush=True), sys.exit(130)))\n"
              "print('running',flush=True)\n"
              "time.sleep(20)\n")
    real = __import__("subprocess").Popen
    monkeypatch.setattr(app.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, "-c", script], **kw))
    assert call("/api/run", {"action": "build", "args": {}})[0] == 200
    time.sleep(.8)
    assert call("/api/stop", {})[0] == 200
    for _ in range(60):
        evs = json.loads(call("/api/events?after=-1")[1])
        if not evs["running"]:
            break
        time.sleep(.1)
    texts = [e.get("text") for e in evs["events"]]
    assert "saved where it was" in texts and evs["events"][-1] == dict(evs["events"][-1], ev="end", code=130)


def test_uploads_land_in_their_own_folder_with_a_plain_name(server):
    a, call, _ = server
    st, body = call("/api/upload?name=..%2F..%2Fnotes.md", raw=b"# hi\n", headers={"Content-Type": "application/octet-stream"})
    out = json.loads(body)
    assert st == 200 and out["name"] == "notes.md"
    assert (a.uploads / "notes.md").read_bytes() == b"# hi\n" and str(a.uploads) == out["folder"]
    assert call("/api/upload?name=.hidden", raw=b"x")[0] == 400
    assert call("/api/upload?name=", raw=b"x")[0] == 400


def test_settings_tokens_and_models(server, tmp_path):
    a, call, _ = server
    assert call("/api/hf_token", {"token": "hello"})[0] == 400
    assert call("/api/hf_token", {"token": "hf_" + "a" * 30})[0] == 200
    assert (tmp_path / "llib" / "hf_token").read_text().strip() == "hf_" + "a" * 30
    assert call("/api/hidden", {"hidden": True})[0] == 200
    from tlav import config
    assert config.load_state()["llib_hidden"] is True
    st, body = call("/api/delete", {"file": "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"})
    assert st == 400 and b"not a model LLIB built" in body                    # Tlav's own models aren't the app's to delete
    st, body = call("/api/use", {"file": "x-tlav-llib-Q4_K_M.gguf"})
    assert st == 400 and b"isn't here" in body
    built = config.models_dir() / "Qwen2.5-0.5B-maths-tlav-llib-Q4_K_M.gguf"
    built.write_bytes(b"GGUF" + bytes(64))
    built.with_suffix(".llib.json").write_text(json.dumps({"name": "Qwen2.5-0.5B-maths", "parts": []}))
    st, body = call("/api/delete", {"file": built.name})
    assert st == 200 and not built.exists() and not built.with_suffix(".llib.json").exists()


def test_state_describes_the_computer_and_the_models(server, tmp_path):
    a, call, _ = server
    st, body = call("/api/state")
    s = json.loads(body)
    assert st == 200 and s["hw"]["ram_gb"] > 0 and "maths" in s["skills"] and s["made"] == []
    assert any(f["name"] == "Qwen2.5 0.5B" for f in s["families"]) and s["ready"] is False


def test_tlav_llib_alone_opens_the_app(monkeypatch):
    from tlav import cli
    opened = []
    monkeypatch.setattr(app, "run", lambda port=None: opened.append(port))
    cli.main(["llib"])
    cli.main(["llib", "app", "--port", "9100"])
    assert opened == [app.PORT, 9100]
    # --clean on its own cleans up; it doesn't open the app
    from tlav.llib import flow
    cleaned = []
    monkeypatch.setattr(flow, "clean", lambda: cleaned.append(1))
    cli.main(["llib", "--clean"])
    assert cleaned == [1] and opened == [app.PORT, 9100]


def test_a_finished_run_counts_as_running_until_its_last_lines_are_in(monkeypatch):
    # the page stops asking once "running" is false: the last events ("ready", "end") must be in by then
    job = app.Job()

    class Done:
        def poll(self):
            return 0
    job.proc, job.done = Done(), False
    assert job.running()
    job.done = True
    assert not job.running()


def _raw(base, text: bytes) -> bytes:
    import socket
    s = socket.create_connection(("127.0.0.1", int(base.rsplit(":", 1)[1])), timeout=5)
    s.sendall(text)
    s.shutdown(socket.SHUT_WR)
    out = b""
    while True:
        b = s.recv(65536)
        if not b:
            return out
        out += b


def test_a_website_that_points_its_own_name_here_gets_nothing(server):
    a, call, base = server
    for path in ("/", "/api/state"):
        got = _raw(base, f"GET {path} HTTP/1.1\r\nHost: evil.example:8977\r\nX-Tlav-Key: {a.key}\r\nConnection: close\r\n\r\n".encode())
        assert b" 403 " in got.split(b"\r\n")[0] and (path != "/" or a.key.encode() not in got)
    assert b" 200 " in _raw(base, b"GET / HTTP/1.1\r\nHost: localhost:8977\r\nConnection: close\r\n\r\n").split(b"\r\n")[0]


def test_odd_lengths_and_half_files_are_answered_not_hung_on(server):
    a, call, base = server
    head = f"Host: 127.0.0.1\r\nX-Tlav-Key: {a.key}\r\nConnection: close\r\n"
    for n in ("-5", "abc"):
        for path in ("/api/run", "/api/upload?name=a.txt"):
            assert b" 400 " in _raw(base, f"POST {path} HTTP/1.1\r\n{head}Content-Length: {n}\r\n\r\n".encode()).split(b"\r\n")[0]
    got = _raw(base, f"POST /api/upload?name=half.txt HTTP/1.1\r\n{head}Content-Length: 100\r\n\r\nonly this".encode())
    assert b"only part of the file" in got and not (a.uploads / "half.txt").exists()
    for junk in (b"[]", b"null", b'"x"', b'{"action": 5, "args": []}'):
        assert call("/api/run", raw=junk)[0] in (400, 500)


def test_two_quick_clicks_start_one_run(monkeypatch):
    began = []

    class Slow:
        def __init__(self, *a, **k):
            time.sleep(0.05)
            began.append(1)
            self.stdout, self.pid = iter(()), 1

        def poll(self):
            return None

        def wait(self, *a):
            time.sleep(1)
            return 0
    monkeypatch.setattr(app.subprocess, "Popen", Slow)
    job, said = app.Job(), []
    ts = [threading.Thread(target=lambda: said.append(job.start("train", []))) for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(began) == 1 and sum(1 for s in said if s is None) == 1
