"""Tlav Workflows: its commands, starting with the computer, updates, and taking it away again."""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tlav import cli, config, remove, service
from tlav.flows import app as A
from tlav.flows import store

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    for n in ("home", "out"):
        (tmp_path / n).mkdir()
    yield tmp_path
    A.quit_running()


def note(home, name="Write a note", kind="button"):
    return store.save_flow({"name": name, "steps": [{"id": "s1", "kind": kind, "set": {}}, {"id": "s2", "kind": "write", "set": {"folder": str(home / "out"), "name": "n", "text": "hi"}}],
                            "wires": [{"from": "s1", "to": "s2", "way": ""}]})


def says(capsys, *argv):
    code = 0
    try:
        cli.main(["workflows", *argv])
    except SystemExit as e:
        code = e.code or 0
    got = capsys.readouterr()
    return code, got.out + got.err


def test_the_commands(home, capsys):
    assert "No workflows yet" in says(capsys, "list")[1] and "wasn't running" in says(capsys, "stop")[1]
    note(home)
    note(home, "Write a letter")
    out = says(capsys, "list")[1]
    assert "off  Write a note" in out and "off  Write a letter" in out
    code, out = says(capsys, "run", "write a")
    assert "Which one?" in str(code) and "Write a letter" in str(code)
    code, out = says(capsys, "run", "nothing")
    assert "no workflow with that name" in str(code)
    code, out = says(capsys, "run", "write a note")                      # starts Workflows by itself, and waits for the end
    assert code == 0 and "It worked, and it was checked." in out and (home / "out" / "n.txt").read_text() == "hi"
    port = A.running_at()
    assert port and A.in_background() == f"http://127.0.0.1:{port}/"     # not a second one
    with pytest.raises(RuntimeError, match="isn't there any more"):
        A.ask("flow?id=wnone00000")
    assert "closed" in says(capsys, "stop")[1] and A.running_at() is None and not config.load_state().get("flows_port")


def test_tlav_stop_closes_it_too(home, capsys, monkeypatch):
    A.in_background()
    cli.main(["stop"])
    assert "Tlav Workflows is closed too" in capsys.readouterr().out and A.running_at() is None


def test_after_an_update_the_new_one_takes_over(home):
    A.after_update()
    assert A.running_at() is None                                        # it wasn't running: it isn't started
    A.in_background()
    with open(home / "home" / "flows" / "runs.db", "rb") as f:
        assert f.read(6) == b"SQLite"
    A.after_update()
    for _ in range(400):
        if A.running_at():
            break
        time.sleep(.1)
    assert A.running_at(), (home / "home" / "flows.log").read_text()


def test_a_start_waits_for_the_one_that_is_closing(home):
    from tlav.flows import engine
    e = engine.Engine()                                                  # holds the lock for a moment more
    threading.Timer(1.5, lambda: (e.runs.close(), e._unlock())).start()
    assert A.in_background().startswith("http://127.0.0.1:")


def test_it_ends_by_itself_when_nobody_needs_it(home):
    a = A.App(0)
    try:
        assert not a.idle()
        a.page_seen -= 2000
        assert a.idle()
        f = note(home, kind="called")
        store.save_flow(dict(f, on=True))
        assert not a.idle()                                              # a workflow is switched on
        store.save_flow(dict(f, on=False))
        a.engine.begin(f)
        assert not a.idle()                                              # a run is under way
    finally:
        a.close()


def test_what_starts_with_the_computer(monkeypatch, tmp_path):
    cmd = service._command("flows", None, None)
    assert cmd[1:] == ["-m", "tlav", "workflows", "--no-browser"]
    assert "ExecStart=" in service.systemd_unit("flows", cmd) and "com.tlav.flows" in service.launchd_plist("flows", cmd, tmp_path)
    assert "workflows --no-browser" in service.windows_task_xml(cmd)
    if sys.platform.startswith("linux"):
        monkeypatch.setenv("HOME", str(tmp_path))
        ran = []
        monkeypatch.setattr(subprocess, "run", lambda c, **k: ran.append(c) or subprocess.CompletedProcess(c, 0, "", ""))
        assert not service.installed("flows")
        service.install("flows", start=False)                            # from the page: from the next login on, not a second one now
        assert service.installed("flows") and not any("restart" in c for c in ran)
        service.uninstall("flows", stop=False)
        assert not service.installed("flows") and not any("--now" in c for c in ran)
        ran.clear()
        service.install("flows")
        assert any("restart" in c for c in ran)
        assert "Workflows isn't set" in (service.uninstall("flows") and service.uninstall("flows"))


def test_uninstall_knows_its_files(home):
    for n in ("flows", "flows.log", "service-flows.log"):
        assert n in remove.OWN_ENTRIES
    note(home)
    groups = remove.plan()
    assert any("your workflows" in g[0] for g in groups)


@pytest.mark.skipif(os.name == "nt", reason="read from /proc")
@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="read from /proc")
def test_it_uses_next_to_nothing_while_it_waits(home):
    """Many old computers have little memory and one slow core to spare."""
    f = note(home, kind="new_file")
    (home / "in").mkdir()
    for n in range(300):
        (home / "in" / f"{n}.txt").write_text("x")
    f["steps"][0]["set"]["folder"] = str(home / "in")
    store.save_flow(dict(f, on=True))
    A.in_background()
    pid = next(int(p.name) for p in Path("/proc").iterdir() if p.name.isdigit() and _cmd(p).endswith("workflows --no-browser --quiet") and str(home) in _env(p))

    def used():
        t = (Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1]).split()
        return (int(t[11]) + int(t[12])) / os.sysconf("SC_CLK_TCK")
    time.sleep(2)
    a = used()
    time.sleep(10)
    cpu = (used() - a) / 10
    mb = int(next(x for x in Path(f"/proc/{pid}/status").read_text().splitlines() if x.startswith("VmRSS")).split()[1]) / 1024
    print(f"waiting: {cpu:.2%} of one core, {mb:.0f} MB")
    assert cpu < .03 and mb < 90


def _cmd(p):
    try:
        return (p / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
    except OSError:
        return ""


def _env(p):
    try:
        return (p / "environ").read_bytes().decode("utf-8", "replace")
    except OSError:
        return ""


def test_the_chats_button(home, monkeypatch):
    """It starts Workflows and leads there. Only for whoever sits at this computer."""
    import http.client
    import json
    from http.server import ThreadingHTTPServer

    from tlav import switcher
    page = (Path(A.__file__).resolve().parent.parent / "web" / "index.html").read_text("utf-8")
    assert 'id="flowsBtn" type="button" hidden' in page and '$("flowsBtn").hidden = !j.here' in page and '["flowsBtn", "flows"]' in page
    H = switcher.make_handler(switcher.Switch())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def press(**head):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=60)
        c.request("POST", "/flows", b"{}", dict({"X-Tlav-Token": switcher.token(), "Content-Type": "application/json"}, **head))
        r = c.getresponse()
        return r.status, json.loads(r.read())
    try:
        assert press(**{"X-Tlav-Token": "x"})[0] == 403 and press(Origin="https://evil.example")[0] == 403 and A.running_at() is None
        code, got = press()
        assert code == 200 and got["url"] == f"http://127.0.0.1:{A.running_at()}/"
        monkeypatch.setattr(H, "_remote", lambda self: True)
        monkeypatch.setattr(H, "_allowed", lambda self: True)
        code, got = press()
        assert code == 403 and "at the computer running Tlav" in got["error"]
    finally:
        srv.shutdown()
        srv.server_close()
