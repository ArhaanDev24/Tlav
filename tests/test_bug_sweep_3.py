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
    r._halt.set()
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


def test_a_model_the_graphics_card_cannot_take_must_fit_the_ram(monkeypatch):
    # a card too small for even one layer added its memory to the budget, though everything went to RAM
    from tlav import catalog, planner
    monkeypatch.setattr(planner, "gpu_layers_fit", lambda *a: 0)     # layers bigger than the card
    from tlav.hardware import Hardware
    q = catalog.QUANT_BY_NAME["Q4_K_M"]
    models = catalog.load()
    for ram in range(4, 65, 2):
        hw = Hardware(os_name="Linux", os_version="x", arch="x86_64", cpu_model="x", physical_cores=8,
                      logical_cores=16, ram_total_gb=ram, gpu="cuda", gpu_name="GeForce GTX 1050", gpu_vram_gb=4.0,
                      gpu_offload=True, disk_free_gb=900)
        assert hw.uses_gpu
        sys_budget = planner.system_ram_budget_gb(hw)
        for plan in filter(None, (planner.evaluate(m, q, hw, 40.0) for m in models)):
            assert plan.memory_gb <= sys_budget + 1e-6, (ram, plan.model.id)


def test_a_backslash_at_the_end_of_a_maths_line_does_not_end_the_chat():
    # "$$x\<newline>$$" or a trailing "\" raised AttributeError inside the stream: the terminal chat quit
    from tlav import texmath
    assert texmath.render("$$x\\\n$$").strip() == "x"
    st = texmath.Stream()
    out = "".join(st.feed(ch) for ch in "Here: $$a+b\\") + st.flush()
    assert "a" in out


def test_uninstall_knows_every_file_tlav_writes_in_its_folder():
    # the macOS service logs were left behind (and a custom TLAV_HOME was never removed)
    import pathlib
    import re
    from tlav import remove
    src = "".join(f.read_text(encoding="utf-8") for f in pathlib.Path(remove.__file__).parent.glob("*.py"))
    written = set(re.findall(r'home\(\) / "([^"/]+)"', src)) | {f"service-{r}.log" for r in ("server", "worker")}
    written -= {".tlav", ".local"}                      # the folder itself; the launcher link outside it
    assert written <= set(remove.OWN_ENTRIES) | {".updating"}, written - set(remove.OWN_ENTRIES)


def test_every_setting_tlav_saves_survives_loading(monkeypatch, tmp_path):
    # the damaged-state check took the speed calibration (a number) for a dict and dropped it
    from tlav import config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    real = {"active": {"path": "/m/x.gguf", "draft_path": None, "plan": {"model": "x"}, "settings": {"ctx": 4096}},
            "hardware": {"ram_total_gb": 32}, "studio": {"id": "sd", "kind": "image"}, "media_choice": {"sd": {}},
            "hints_seen": {"media:x": 1}, "benchmark": {"effective_gbps": 20.0}, "calibration": 0.85,
            "cluster": [{"endpoint": "10.0.0.5:50052"}], "studio_processor": ["sd"], "studio_args": ["--port", "1"],
            "server_rpc": [], "server_pid": 123, "switch_pid": 456, "switch_port": 8970,
            "server_url": "http://127.0.0.1:8080", "server_host": "127.0.0.1", "purpose": "everyday", "mode": "chat",
            "notes_seen": "0.12.5", "web_token": "t", "studio_running": "sd", "runtime_bin": "/r/bin",
            "setup_best": "x", "server_keyed": False}
    config.save_state(**real)
    assert config.load_state() == real
    config.save_state(calibration=1)
    assert config.load_state()["calibration"] == 1


def test_a_model_restarted_mid_chat_comes_back_where_it_ran(monkeypatch, tmp_path):
    # it came back on 127.0.0.1:8080: a chat opened to phones (--remote) or on another port lost them
    from tlav import chat, cli, config, server
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    config.save_state(active={"path": "/m/x.gguf", "settings": {}}, server_url="http://127.0.0.1:8091",
                      server_host="127.0.0.1,100.64.0.7")
    calls = []
    monkeypatch.setattr(server, "stop", lambda: True)
    monkeypatch.setattr(cli, "_start_active", lambda port=8080, host="127.0.0.1": calls.append((port, host)) or "u")
    monkeypatch.setattr(cli, "_chat_url", lambda: "http://127.0.0.1:8091")
    got = {}

    class FakeChat:
        def __init__(self, url, info, system=None, think=None, restart=None, switch=None):
            got["restart"] = restart

        def loop(self):
            pass
    monkeypatch.setattr(chat, "Chat", FakeChat)
    cli._open_chat("http://127.0.0.1:8091", info={"model": "x"})
    got["restart"]()
    assert calls == [(8091, "127.0.0.1,100.64.0.7")]
