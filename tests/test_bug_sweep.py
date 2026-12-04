"""A full bug sweep (0.9.3): each test is a bug that was found and fixed."""
import builtins
import os
import subprocess
import sys

import pytest

from tlav import chat, cluster, remove, server


def test_uninstall_takes_the_windows_tlav_cmd_too(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tlav.cmd").write_text("@python -m tlav %*")
    assert "bin" in remove.OWN_ENTRIES
    listed = [p for _, paths, _ in remove.plan() for p in paths]
    assert tmp_path / "bin" in listed
    monkeypatch.setattr(remove, "_remove_services", lambda: [])
    remove.uninstall()
    assert not (tmp_path / "bin").exists()


def test_a_start_that_never_gets_ready_doesnt_leave_the_engine_loading(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))

    class Proc:
        pid = 4242

        def poll(self):
            return None
    ended = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: Proc())
    monkeypatch.setattr(server, "healthy", lambda url: False)
    monkeypatch.setattr(server, "_end", lambda pid: ended.append(pid))
    try:
        server.start(["--port", "18799"], exe="llama-server", timeout=0)
    except RuntimeError as e:
        assert "ready in time" in str(e)
    else:
        raise AssertionError("should have failed")
    assert ended == [4242]


@pytest.mark.skipif(os.name == "nt", reason="Windows doesn't look for lost engines this way")
def test_lost_engines_are_found_in_a_folder_with_spaces(tmp_path, monkeypatch):
    home = tmp_path / "John Smith" / ".tlav"
    home.mkdir(parents=True)
    monkeypatch.setenv("TLAV_HOME", str(home))
    ps = (f"  101 {home}/runtime/prebuilt/llama-server -m x.gguf --port 8080\n"
          "  102 /usr/bin/llama-server --port 9000\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, ps, ""))
    assert server._strays() == [101]


def test_piped_chat_lines_are_each_their_own_message(monkeypatch):
    lines = iter(["What is 2+2?", "/help", "/exit"])
    monkeypatch.setattr(builtins, "input", lambda *a: next(lines))
    monkeypatch.setattr(chat, "_more_waiting", lambda *a: True)        # piped: everything is "waiting"
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    c = chat.Chat.__new__(chat.Chat)
    assert c.read() == "What is 2+2?"
    assert c.read() == "/help"


def test_discovery_ignores_replies_with_a_bad_port(monkeypatch):
    import json
    good = json.dumps({"magic": cluster.MAGIC, "type": "worker", "rpc_host": "10.0.0.2", "rpc_port": 50052}).encode()
    bad = json.dumps({"magic": cluster.MAGIC, "type": "worker", "rpc_host": "10.0.0.3", "rpc_port": "x"}).encode()
    replies = [(bad, ("10.0.0.3", 1)), (good, ("10.0.0.2", 1))]

    class Sock:
        def setsockopt(self, *a): pass
        def settimeout(self, *a): pass
        def sendto(self, *a): pass
        def close(self): pass

        def recvfrom(self, n):
            if replies:
                return replies.pop(0)
            raise cluster.socket.timeout()
    monkeypatch.setattr(cluster.socket, "socket", lambda *a: Sock())
    found = cluster.scan(timeout=0.3)
    assert [w["endpoint"] for w in found] == ["10.0.0.2:50052"]
