"""Regression tests for the third whole-codebase bug hunt (0.12.5)."""

import pytest  # noqa: F401

from tlav import chat


LONG_START = ("Intro sentence about things and stuff without a full stop " * 25 + "\n\n"
              + "\n\n".join(f"Paragraph {i} about budget numbers and revenue {i * 7}. " * 8 for i in range(200)))


def test_squeeze_never_returns_more_than_the_budget():
    # a first passage longer than the budget was always kept: 1000+ characters for a 400-character budget
    for q in ("revenue 700", ""):
        text, kept = chat.squeeze(LONG_START, q, 400)
        assert len(text) <= 400 and 0 < kept < 1
    assert len(chat.squeeze("x" * 5000, "", 400)[0]) <= 400


# ------------------------------------------------------------------ Windows UDP "connection reset"

class _ResetThenReply:
    """A UDP socket as Windows behaves: a receive fails with "connection reset" after a message went
    to a computer with nothing listening, then the real reply arrives."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    def setsockopt(self, *a):
        pass

    def settimeout(self, t):
        pass

    def bind(self, addr):
        pass

    def sendto(self, data, addr):
        self.sent.append((data, addr))

    def recvfrom(self, n):
        import socket
        if not self.replies:
            raise socket.timeout()
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def close(self):
        pass


def test_scan_survives_a_connection_reset(monkeypatch):
    import json
    from tlav import cluster
    reply = json.dumps({"magic": cluster.MAGIC, "type": "worker", "hostname": "box", "rpc_host": "10.0.0.5",
                        "rpc_port": 50052}).encode()
    fake = _ResetThenReply([ConnectionResetError(10054, "reset"), (reply, ("10.0.0.5", 50053))])
    monkeypatch.setattr(cluster.socket, "socket", lambda *a, **k: fake)
    found = cluster.scan(timeout=0.3, targets=["10.0.0.5"])
    assert [w["endpoint"] for w in found] == ["10.0.0.5:50052"]


def test_worker_keeps_answering_after_a_connection_reset(monkeypatch):
    import json
    import time
    from tlav import cluster
    query = cluster.make_query(None)
    fake = _ResetThenReply([ConnectionResetError(10054, "reset"), (query, ("10.0.0.9", 40000))])
    monkeypatch.setattr(cluster.socket, "socket", lambda *a, **k: fake)
    r = cluster.DiscoveryResponder({"hostname": "box", "rpc_host": "10.0.0.5", "rpc_port": 50052})
    r.start()
    deadline = time.time() + 3
    while not fake.sent and time.time() < deadline:
        time.sleep(0.02)
    r._stop.set()
    r.join(2)
    assert fake.sent and json.loads(fake.sent[0][0])["type"] == "worker"


def test_command_output_is_decoded_without_failing():
    # Windows prints in the console's code page (German "ausgeführt" has a byte cp1252 can't read):
    # strict decoding raised an error inside pid_alive, status, hardware detection...
    import pathlib
    import re
    for f in pathlib.Path(__file__).parent.parent.joinpath("tlav").glob("*.py"):
        for call in re.findall(r"subprocess\.\w+\([^)]*text=True[^)]*\)", f.read_text(encoding="utf-8"), re.S):
            assert "errors=" in call, f"{f.name}: {call[:80]}"


def test_state_with_wrong_types_counts_as_not_set(monkeypatch, tmp_path):
    # a hand-edited or damaged state.json crashed `tlav status`, `tlav use`, `tlav chat`...
    import json
    from tlav import config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    (tmp_path / "state.json").write_text(json.dumps({
        "active": {"path": 3}, "hardware": 5, "server_pid": "abc", "server_url": 5, "purpose": ["x"],
        "studio": {"id": 7}, "cluster": [1, {"endpoint": "10.0.0.5:50052"}], "notes_seen": "0.12.4",
        "switch_pid": True}))
    st = config.load_state()
    assert "active" not in st and "hardware" not in st and "server_pid" not in st and "studio" not in st
    assert "purpose" not in st and "server_url" not in st and "switch_pid" not in st
    assert st["cluster"] == [{"endpoint": "10.0.0.5:50052"}] and st["notes_seen"] == "0.12.4"


def test_output_into_a_closed_pipe_ends_quietly():
    # `tlav whats-new | head` printed "[Errno 32] Broken pipe"
    import subprocess
    import sys
    p = subprocess.Popen([sys.executable, "-m", "tlav", "whats-new", "--count", "20"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p.stdout.read(10)
    p.stdout.close()
    err = p.stderr.read().decode()
    assert p.wait(30) == 0 and "Broken pipe" not in err
