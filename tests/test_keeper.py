"""The picture engine is kept running: when it dies in the middle of a picture (the system stopped it
for using too much memory), Tlav's keeper starts it again, so the page can try once more."""

import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from tlav import config, keeper, server

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in engine is a script with a #! line")

# A stand-in for sd-server: counts its starts, answers like the engine, and exits with the code
# given for that start ("-" means keep running).
ENGINE = r'''#!{py}
import http.server, os, sys, time
count = os.path.join(os.path.dirname(os.path.abspath(__file__)), "starts")
n = int(open(count).read()) + 1 if os.path.exists(count) else 1
open(count, "w").write(str(n))
plan = {plan!r}.split(",")
todo = plan[min(n, len(plan)) - 1]
print("engine start", n, flush=True)
if todo == "A":                                  # stops on one of its own checks (not memory)
    time.sleep(1.0)
    print(r"D:\a\sd\src\model/diffusion/z_image.hpp:867: GGML_ASSERT(txt->ne[1] + img->ne[1] == pe->ne[3]) failed",
          flush=True)
    sys.exit(134)
if todo != "-":
    time.sleep(1.0)
    sys.exit(int(todo))
port = int(sys.argv[sys.argv.index("--listen-port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{{}}")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    yield tmp_path / "home"
    st = config.load_state()
    for pid in (st.get("keeper_pid"), st.get("server_pid"), keeper_pid_file(tmp_path / "home")):
        if pid and server.pid_alive(pid):
            os.kill(pid, signal.SIGKILL)


def keeper_pid_file(h):
    try:
        return int((h / keeper.PID_FILE).read_text())
    except (OSError, ValueError):
        return None


def engine(tmp_path, plan):
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    exe = d / "sd-server"
    exe.write_text(ENGINE.format(py=sys.executable, plan=plan))
    exe.chmod(0o755)
    return exe


def starts(tmp_path):
    try:
        return int((tmp_path / "bin" / "starts").read_text())
    except (OSError, ValueError):
        return 0                                    # not written yet (or being written)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def until(check, seconds=20):
    t0 = time.time()
    while time.time() - t0 < seconds:
        if check():
            return True
        time.sleep(0.1)
    return False


def keeper_proc(exe, home):
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(keeper.__file__))))
    return subprocess.Popen([sys.executable, "-m", "tlav.keeper", str(home / "server.log"), str(exe),
                             "--listen-port", str(free_port())], env=env)


def test_an_engine_that_dies_is_started_again(tmp_path, home):
    exe = engine(tmp_path, "1,9,-")                 # dies twice (once like a memory kill), then keeps running
    k = keeper_proc(exe, home)
    config.save_state(keeper_pid=k.pid)            # Tlav took it on (it had started properly)
    assert until(lambda: starts(tmp_path) == 3)
    assert until(lambda: config.load_state().get("server_pid") == keeper_pid_file(home))
    assert server.pid_alive(config.load_state()["server_pid"]) and k.poll() is None
    crash = config.load_state()["studio_crash"]
    assert crash["code"] == 9
    # the third engine may count its start a moment before its first line reaches the log
    assert until(lambda: (home / "server.log").read_text().count("engine start") == 3)
    assert "Tlav started it again" in (home / "server.log").read_text()     # the old lines are kept
    # `tlav stop` ends the keeper first, so nothing starts the engine again
    engine_pid = config.load_state()["server_pid"]
    assert server.stop()
    assert until(lambda: k.poll() is not None) and until(lambda: not server.pid_alive(engine_pid))
    time.sleep(3)
    assert starts(tmp_path) == 3


def test_it_gives_up_on_an_engine_that_keeps_dying(tmp_path, home, monkeypatch):
    exe = engine(tmp_path, "1")
    k = keeper_proc(exe, home)
    config.save_state(keeper_pid=k.pid)
    assert until(lambda: k.poll() is not None, 40)
    assert starts(tmp_path) == keeper.LIMIT + 1
    assert config.load_state().get("server_pid") is None
    assert "gave up" in (home / "server.log").read_text()


def test_an_engine_that_fails_to_start_is_not_restarted(tmp_path, home):
    exe = engine(tmp_path, "7")
    k = keeper_proc(exe, home)                      # not taken on yet: still starting
    assert until(lambda: k.poll() is not None)
    assert starts(tmp_path) == 1
    assert (home / keeper.EXIT_FILE).read_text() == "7"


def test_start_with_the_keeper_and_recover_from_a_kill(tmp_path, home):
    exe = engine(tmp_path, "-")
    port = free_port()
    server.start(["--listen-ip", "127.0.0.1", "--listen-port", str(port)], detach=True, exe=str(exe), keep=True)
    st = config.load_state()
    first = st["server_pid"]
    assert first and st["keeper_pid"] and first != st["keeper_pid"]
    assert server.is_engine(first) and server.status()["running"]
    os.kill(first, signal.SIGKILL)                  # what the system does when memory runs out
    assert until(lambda: config.load_state().get("server_pid") not in (None, first))
    assert until(lambda: server.healthy(st["server_url"]), 60), (home / "server.log").read_text()[-2000:]
    assert config.load_state()["studio_crash"]["memory"] is True
    assert server.stop()
    assert until(lambda: not server.pid_alive(st["keeper_pid"]))
    assert not server.healthy(st["server_url"])


def test_a_failed_start_through_the_keeper_says_why(tmp_path, home):
    exe = engine(tmp_path, "-9")
    with pytest.raises(server.EngineStopped):
        server.start(["--listen-ip", "127.0.0.1", "--listen-port", str(free_port())], detach=True,
                     exe=str(exe), keep=True)
    assert starts(tmp_path) == 1


def test_it_waits_for_the_port_before_starting_again():
    # after a crash macOS and Windows can keep the port closed for a while: an engine started too
    # soon stops at once
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    port = s.getsockname()[1]
    calls = []

    def sleep(_):
        calls.append(1)
        if len(calls) == 3:
            s.close()

    keeper.wait_for_port(["sd-server", "--listen-ip", "127.0.0.1", "--listen-port", str(port)], sleep)
    assert len(calls) == 3 and keeper.port_free("127.0.0.1", port)
    assert keeper._address(["x", "--host", "0.0.0.0,10.0.0.2", "--port", "9000"]) == ("127.0.0.1", 9000)


def test_the_page_learns_why_the_engine_stopped(tmp_path, home):
    # a crash on one of the engine's own checks is not memory: the page must not shrink the picture
    # and blame memory (a Z-Image picture given a picture to change did exactly that)
    from tlav import web
    page = web.prepare_studio({"kind": "pictures", "id": "z-image-turbo"})
    exe = engine(tmp_path, "A,9,-")
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(keeper.__file__))))
    k = subprocess.Popen([sys.executable, "-m", "tlav.keeper", str(home / "server.log"), str(exe),
                          "--serve-html-path", str(page), "--listen-port", str(free_port())], env=env)
    config.save_state(keeper_pid=k.pid)
    assert until(lambda: starts(tmp_path) == 2)
    note = config.load_state()["studio_crash"]
    assert note["memory"] is False and "z_image.hpp:867" in note["text"] and "D:\\a" not in note["text"]
    assert '"memory": false' in page.read_text() and "own checks" in page.read_text()
    assert until(lambda: starts(tmp_path) == 3)        # the second time the system stopped it: memory
    assert until(lambda: '"memory": true' in page.read_text())
    server.stop()
    assert until(lambda: k.poll() is not None)


def test_crash_reasons_in_plain_words():
    r = server.crash_reason("sampling started\nsrc/model/diffusion/z_image.hpp:867: GGML_ASSERT(x) failed", 134)
    assert r["memory"] is False and "own checks" in r["text"]
    assert server.crash_reason("ggml_vulkan: Device memory allocation of size 9 failed", 1)["memory"] is True
    assert server.crash_reason("", -9)["memory"] is True
    assert server.crash_reason("", -11) == {"memory": False, "text": "it crashed (segmentation fault)"}
    assert server.crash_reason("", 5)["memory"] is False


def test_the_crash_note_survives_odd_text(tmp_path):
    from tlav import web
    page = tmp_path / "p.html"
    page.write_text('<script id="crash" type="application/json">null</script>')
    assert web.note_crash(page, {"text": "</script><b>x", "memory": False})
    assert "</script><b>" not in page.read_text() and page.read_text().count("</script>") == 1
    page.write_text("<html>an older page</html>")
    assert not web.note_crash(page, {"text": "x"})


class _Proc:
    def __init__(self):
        self.code = None
        self.killed = False

    def poll(self):
        return self.code

    def kill(self):
        self.killed = True
        self.code = -9

    def wait(self):
        return self.code


def test_a_stuck_engine_is_ended_so_it_starts_again():
    clock = [0.0]
    answers = iter([True] + [False] * 100)
    proc = _Proc()
    code, stuck = keeper.watch(proc, ["x", "--listen-port", "1"], sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                               now=lambda: clock[0], ask=lambda cmd: next(answers), hang=60)
    assert stuck and proc.killed and code == -9
    assert 60 <= clock[0] <= 75


def test_an_engine_that_never_answered_yet_is_left_alone():
    clock = [0.0]
    proc = _Proc()

    def sleep(s):
        clock[0] += s
        if clock[0] > 500:
            proc.code = 0            # it ends on its own later
    code, stuck = keeper.watch(proc, ["x"], sleep=sleep, now=lambda: clock[0], ask=lambda cmd: False, hang=60)
    assert not stuck and not proc.killed and code == 0


def test_a_busy_engine_that_still_answers_is_left_alone():
    clock = [0.0]
    proc = _Proc()

    def sleep(s):
        clock[0] += s
        if clock[0] > 1000:
            proc.code = 0
    code, stuck = keeper.watch(proc, ["x"], sleep=sleep, now=lambda: clock[0], ask=lambda cmd: True, hang=60)
    assert not stuck and code == 0
