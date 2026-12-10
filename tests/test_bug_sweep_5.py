"""Regression tests for the fifth bug hunt (0.12.14), and what the LinkedIn comments pointed at."""

import argparse

import pytest  # noqa: F401

from tlav import catalog, cli, finder, planner
from tlav.hardware import Hardware


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    # the hint checks real files on Hugging Face like `--for fast` does: here, the estimates stand in
    monkeypatch.setattr(finder, "refine", lambda plans, *a, **k: [finder.Checked(p, p) for p in plans])


def _old_pc(ram=16):
    return Hardware(os_name="Linux", os_version="x", arch="x86_64", cpu_model="x", physical_cores=4,
                    logical_cores=4, ram_total_gb=ram, disk_free_gb=900)


def _args(**kw):
    return argparse.Namespace(**dict(dict(purpose="everyday", max_quality=False, aggressive=False, kv=None), **kw))


def test_a_slow_pick_names_the_fast_option():
    # "3.4 tokens/s is unusable": setup picked a 9B at ~3 tokens/s and never said `--for fast` exists
    nodes = [planner.Node(_old_pc(), 16.3)]
    planner.use_purpose("everyday")
    plan = planner.candidates(nodes[0].hw, nodes[0].gbps, min_tps=2.5)[0]
    assert plan.est_tps < 5
    hint = cli._fast_hint(plan, 3.0, nodes, _args())
    assert hint and "tlav setup --for fast" in hint and plan.model.name not in hint
    fast_tps = float(hint.split("(~")[1].split(" ")[0])
    assert fast_tps >= 1.5 * 3.0
    assert planner.purpose().key == "everyday"          # the ranking is left as it was


def test_no_fast_hint_when_it_is_already_quick_or_fast_was_asked():
    nodes = [planner.Node(_old_pc(), 16.3)]
    plan = planner.candidates(nodes[0].hw, nodes[0].gbps, min_tps=2.5)[0]
    assert cli._fast_hint(plan, 8.0, nodes, _args()) is None
    assert cli._fast_hint(plan, 3.0, nodes, _args(purpose="fast")) is None
    assert cli._fast_hint(plan, 3.0, [], _args()) is None


def test_no_fast_hint_when_nothing_is_clearly_faster(monkeypatch):
    nodes = [planner.Node(_old_pc(), 16.3)]
    plan = planner.candidates(nodes[0].hw, nodes[0].gbps, min_tps=2.5)[0]
    monkeypatch.setattr(planner, "candidates", lambda *a, **k: [plan])
    assert cli._fast_hint(plan, 3.0, nodes, _args()) is None
    assert catalog.load()                                  # untouched


def test_no_fast_hint_offline(monkeypatch):
    nodes = [planner.Node(_old_pc(), 16.3)]
    plan = planner.candidates(nodes[0].hw, nodes[0].gbps, min_tps=2.5)[0]
    monkeypatch.setattr(finder, "refine", lambda plans, *a, **k: [finder.Checked(None, p, "could not check") for p in plans])
    assert cli._fast_hint(plan, 3.0, nodes, _args()) is None


def test_a_zero_memory_speed_does_not_crash_the_picks():
    # a saved benchmark of 0 GB/s (damaged state file) made every pick divide by zero
    hw = _old_pc(8)
    assert planner.candidates(hw, 0.0) is not None
    assert planner.candidates(hw, None) is not None


def test_a_container_memory_limit_counts(monkeypatch):
    # in Docker with --memory 4g, /proc/meminfo shows the whole host (64 GB): Tlav planned a model for
    # 64 GB and the container was killed while loading it
    from tlav import hardware
    assert hardware.parse_cgroup_limit("max") is None                          # v2, no limit
    assert hardware.parse_cgroup_limit("9223372036854771712") is None          # v1, no limit
    assert hardware.parse_cgroup_limit("4294967296\n", "1073741824") == (4.0, 1.0)
    assert hardware.parse_cgroup_limit("") is None and hardware.parse_cgroup_limit("garbage") is None
    if hardware.platform.system() != "Linux":
        return
    monkeypatch.setattr(hardware, "parse_meminfo", lambda text: (64.0, 60.0))
    monkeypatch.setattr(hardware, "_cgroup_limit", lambda: (4.0, 1.0))
    assert hardware._ram() == (4.0, 3.0)
    monkeypatch.setattr(hardware, "_cgroup_limit", lambda: None)
    assert hardware._ram() == (64.0, 60.0)


def _fake_worker(replies):
    import json
    import socket
    import threading
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))

    def serve():
        data, addr = s.recvfrom(65536)
        for r in replies:
            s.sendto(json.dumps(dict(r, magic="tlav-cluster-v1", type="worker")).encode(), addr)
        s.close()
    threading.Thread(target=serve, daemon=True).start()
    return s.getsockname()[1]


def test_scan_never_sends_work_to_the_internet_and_survives_odd_replies(monkeypatch):
    # a reply advertising an internet address was saved as a helper (the engine's link isn't
    # encrypted), and a reply with a text RAM size crashed `tlav cluster scan` while printing it
    from tlav import cluster, remote
    monkeypatch.setattr(remote, "peers", lambda: [])
    port = _fake_worker([{"rpc_host": "8.8.8.8", "rpc_port": 50052, "hostname": "box", "gbps": "fast",
                          "hardware": {"ram_total_gb": "lots", "physical_cores": 4, "os_name": "Linux",
                                       "cpu_flags": ["avx2", 3]}}])
    found = cluster.scan(timeout=1.0, port=port, targets=["127.0.0.1"])
    assert len(found) == 1
    w = found[0]
    assert all("8.8.8.8" not in c for c in w["candidates"]) and w["endpoint"].startswith("127.0.0.1:")
    assert w["gbps"] is None and w["hardware"] == {"physical_cores": 4, "os_name": "Linux"}
    assert f"{w['hardware'].get('ram_total_gb', 0):.0f}" == "0"
    hw = cluster.hardware.from_dict(w["hardware"])
    assert hw.physical_cores == 4 and hw.ram_total_gb == 0.0         # unknown RAM: it gets no layers

    port = _fake_worker([{"rpc_host": "127.0.0.1", "rpc_port": 50052, "hardware": [1, 2], "hostname": 7}])
    w = cluster.scan(timeout=1.0, port=port, targets=["127.0.0.1"])[0]
    assert w["hardware"] is None and "hostname" not in w


def test_a_proxy_setting_does_not_hide_the_engine(monkeypatch):
    # with HTTP_PROXY set (work computers), every call to Tlav's own engine on 127.0.0.1 went to the
    # proxy: setup waited 15 minutes and then said the engine "did not become ready"
    import http.server
    import threading
    from tlav import server

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    for k in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.setenv(k, "http://127.0.0.1:9")            # nothing listens there
    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(k, raising=False)
    try:
        assert server.healthy(url)
        assert server.get_json(url + "/props") == {"ok": True}
    finally:
        srv.shutdown()
