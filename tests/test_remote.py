"""Computers far apart (over a private network), the web chat from other devices, and the bugs
found in the cluster sweep."""
import os
import socket
from types import SimpleNamespace

import pytest

from tlav import catalog, cli, cluster, config, hardware, planner, remote, server, service, tuner

STATUS = {   # `tailscale status --json`, trimmed to what Tlav reads
    "BackendState": "Running",
    "Self": {"HostName": "home-pc", "TailscaleIPs": ["100.101.1.2", "fd7a:115c:a1e0::1"]},
    "Peer": {
        "k1": {"HostName": "office-pc", "TailscaleIPs": ["100.88.7.3"], "Online": True},
        "k2": {"HostName": "old-laptop", "TailscaleIPs": ["100.77.1.9"], "Online": False},
        "k3": {"HostName": "phone", "TailscaleIPs": ["fd7a:115c:a1e0::9"], "Online": True},
    },
}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    remote._peers_cache.update(at=0.0, peers=[])
    return tmp_path


def test_this_pcs_private_address_comes_from_tailscale():
    assert remote.private_ip(STATUS) == "100.101.1.2"


def test_without_tailscale_a_phone_providers_100_64_address_isnt_taken_for_it(monkeypatch):
    monkeypatch.setattr(remote, "_route_ip", lambda: "192.168.1.5")
    assert remote.private_ip({}) is None
    monkeypatch.setattr(remote, "_route_ip", lambda: "100.70.0.4")       # carrier-grade NAT, no Tailscale

    def refuse(*a, **k):
        raise OSError("no route")
    monkeypatch.setattr(remote.socket, "create_connection", refuse)
    assert remote.private_ip({}) is None


def test_only_online_peers_with_an_address_are_asked(monkeypatch):
    monkeypatch.setattr(remote, "status", lambda: STATUS)
    assert remote.peers() == [{"hostname": "office-pc", "ip": "100.88.7.3"}]


def test_internet_addresses_are_refused():
    for public in ("8.8.8.8", "1.1.1.1"):
        assert remote.is_public(public)
    for fine in ("0.0.0.0", "127.0.0.1", "192.168.1.20", "10.0.0.2", "172.16.4.4", "100.88.7.3", "localhost"):
        assert not remote.is_public(fine), fine
    with pytest.raises(RuntimeError, match="internet address"):
        cluster.worker_host("8.8.8.8")
    with pytest.raises(RuntimeError, match="internet address"):
        cli.chat_hosts("127.0.0.1,8.8.8.8")


def test_far_worker_needs_a_private_network(monkeypatch):
    monkeypatch.setattr(remote, "private_ip", lambda st=None: None)
    with pytest.raises(RuntimeError, match="Tailscale"):
        cluster.worker_host(None, far=True)
    monkeypatch.setattr(remote, "private_ip", lambda st=None: "100.101.1.2")
    assert cluster.worker_host(None, far=True) == "100.101.1.2"
    assert cli.chat_hosts("127.0.0.1", far=True) == "127.0.0.1,100.101.1.2"   # this PC keeps its own address


def test_scan_asks_each_private_network_computer_directly(monkeypatch):
    # a private network carries no broadcast: a worker reachable only by its own address is found
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    info = {"hostname": "office-pc", "rpc_host": "127.0.0.7", "rpc_port": 50052, "hardware": None, "gbps": 9.0}
    try:
        r = cluster.DiscoveryResponder(info, port=port, bind="127.0.0.7")
    except OSError:
        pytest.skip("this system has only 127.0.0.1 on its loopback (macOS)")
    r.start()
    try:
        monkeypatch.setattr(remote, "peers", lambda max_age=30.0: [])
        assert cluster.scan(timeout=0.6, port=port) == []
        monkeypatch.setattr(remote, "peers", lambda max_age=30.0: [{"hostname": "office-pc", "ip": "127.0.0.7"}])
        found = cluster.scan(timeout=0.8, port=port)
        assert [w["hostname"] for w in found] == ["office-pc"]
    finally:
        r.stop()


def test_distance_sets_a_speed_ceiling():
    # measured with the pinned engine: about one round trip per word for each helper
    assert planner.RPC_ROUNDTRIPS_PER_TOKEN < 2
    assert 18 < cluster.ceiling_tps(40) < 22
    assert "wired" in cluster.network_advice(0.4)
    assert "Ethernet" in cluster.network_advice(20)
    far = cluster.network_advice(70, far=True)
    assert "far away" in far and "tokens/s" in far
    assert cluster.is_far("100.88.7.3:50052") and not cluster.is_far("192.168.1.20:50052")


def test_a_far_helper_still_makes_a_big_model_possible():
    hw = hardware.simulated(16)
    near = planner.Node(hardware.simulated(32), 16.0, endpoint="192.168.1.20:50052", latency_ms=0.5)
    far = planner.Node(hardware.simulated(32), 16.0, endpoint="100.88.7.3:50052", latency_ms=60)
    m = catalog.get("qwen3-30b-a3b")
    q = catalog.QUANT_BY_NAME["Q4_K_M"]
    p_near = planner.evaluate_nodes(m, q, [planner.Node(hw, 16.0), near])
    p_far = planner.evaluate_nodes(m, q, [planner.Node(hw, 16.0), far])
    assert p_near and p_far and p_far.est_tps < p_near.est_tps
    assert p_far.est_tps > 3          # slower, but a chat: the old 4-trip guess said ~4x less


def test_chat_opened_to_other_devices_asks_for_a_key(home):
    s = {"ctx": 4096, "threads": 4, "threads_batch": 4, "batch": 512, "ubatch": 256}
    local = tuner.server_args("m.gguf", s, host="127.0.0.1", help_text="--api-key-file --api-key")
    assert "--api-key-file" not in local and "--api-key" not in local
    for host in ("0.0.0.0", "127.0.0.1,100.101.1.2"):
        args = tuner.server_args("m.gguf", s, host=host, help_text="--api-key-file --api-key")
        f = args[args.index("--api-key-file") + 1]
        assert open(f).read().strip() == remote.key()
        if os.name != "nt":
            assert os.stat(f).st_mode & 0o077 == 0           # only this user can read it
    old = tuner.server_args("m.gguf", s, host="0.0.0.0", help_text="--api-key")   # an engine without the file option
    assert old[old.index("--api-key") + 1] == remote.key()
    k = remote.key()
    assert remote.key() == k and remote.key(new=True) != k          # kept, until a new one is asked for


def test_the_engines_own_refusal_isnt_blamed_on_hugging_face(home):
    import urllib.error
    config.save_state(server_url="http://127.0.0.1:8080")
    mine = urllib.error.HTTPError("http://127.0.0.1:8080/v1/chat/completions", 401, "x", {}, None)
    assert "chat's key" in cli.friendly_error(mine)
    assert "misspelled" in cli.friendly_error(urllib.error.HTTPError("https://huggingface.co/x", 401, "x", {}, None))


def test_tlav_sends_the_key_itself(home):
    k = remote.key()
    config.save_state(server_keyed=True)
    assert server.headers({"Content-Type": "application/json"}) == {"Content-Type": "application/json",
                                                                    "Authorization": "Bearer " + k}
    assert server.browser_url("http://127.0.0.1:8080") == f"http://127.0.0.1:8080/#key={k}"
    config.save_state(server_keyed=False)
    assert server.headers() == {} and server.browser_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080"


def test_switching_models_keeps_the_chat_reachable(home, monkeypatch):
    from tlav import switcher
    config.save_state(server_url="http://127.0.0.1:8090", server_host="127.0.0.1,100.101.1.2", active={"path": "a"})
    seen = []
    monkeypatch.setattr(cli, "_activate_file", lambda f: None)
    monkeypatch.setattr(cli, "_start_active", lambda port, host="127.0.0.1": seen.append((port, host)))
    switcher.Switch()._run(SimpleNamespace(), "b")
    assert seen == [(8090, "127.0.0.1,100.101.1.2")]


def test_service_from_far_looks_up_the_address_at_each_start():
    assert service._command("worker", "0.0.0.0", 8080, far=True)[-2:] == ["worker", "--remote"]
    cmd = service._command("server", "0.0.0.0", 8080, far=True)
    assert "--remote" in cmd and "--host" not in cmd


# ------------------------------------------------------------------ bugs from the sweep

def test_compressed_chat_memory_only_where_the_engine_takes_it():
    # stories15M: heads 48 wide; the engine refuses q8_0 there ("block size 32 does not divide 48")
    m = catalog.get("qwen3-4b")
    odd = type(m)(**{**m.__dict__, "head_dim": 48})
    assert planner.kv_for(odd, "q8_0") == "f16" and planner.kv_for(m, "q8_0") == "q8_0"
    p = planner.evaluate_nodes(odd, catalog.QUANT_BY_NAME["Q4_K_M"], [planner.Node(hardware.simulated(16), 16.0)])
    assert p.kv == "f16"


def test_uninstall_removes_what_a_helper_kept(home):
    from tlav import remove
    (home / "worker_cache").mkdir()
    (home / "worker_cache" / "part").write_bytes(b"x" * 10)
    remote.key()
    labels = [label for label, paths, size in remove.plan()]
    assert any("cluster helper" in label for label in labels)
    assert "worker_cache" in remove.OWN_ENTRIES and "chat_key" in remove.OWN_ENTRIES
    assert str(cluster.cache_dir()).startswith(str(home))


# ------------------------------------------------------------------ setup asks about combining computers

def _answers(monkeypatch, *said):
    it = iter(said)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))


def test_setup_question_no_keeps_this_computer(monkeypatch):
    _answers(monkeypatch, "")                          # Enter: no (the default)
    monkeypatch.setattr(cli, "_connect_helpers", lambda *a, **k: pytest.fail("shouldn't look for helpers"))
    assert cli._ask_cluster(SimpleNamespace()) is False


def test_setup_question_own_cluster_finds_helpers_on_the_home_network(monkeypatch):
    _answers(monkeypatch, "y", "1")
    seen = {}
    monkeypatch.setattr(cli, "_connect_helpers", lambda opts, far=False: (seen.update(far=far) or
                                                                         ({"1.2.3.4:50052": {}}, [])))
    assert cli._ask_cluster(SimpleNamespace()) is True and seen["far"] is False


def test_setup_question_tailscale_waits_for_it_and_can_be_skipped(monkeypatch):
    monkeypatch.setattr(remote, "private_ip", lambda st=None: None)
    _answers(monkeypatch, "y", "2", "n", "", "skip")     # yes, Tailscale, don't open the page, not yet, skip
    monkeypatch.setattr(cli, "_connect_helpers", lambda *a, **k: pytest.fail("not without Tailscale"))
    assert cli._ask_cluster(SimpleNamespace()) is False


def test_setup_question_tailscale_on_finds_far_helpers(monkeypatch):
    monkeypatch.setattr(remote, "private_ip", lambda st=None: "100.101.1.2")
    _answers(monkeypatch, "y", "2")
    seen = {}
    monkeypatch.setattr(cli, "_connect_helpers", lambda opts, far=False: (seen.update(far=far) or ({}, [])))
    assert cli._ask_cluster(SimpleNamespace()) is False and seen["far"] is True     # none joined: carries on alone


class _Stop(Exception):
    pass


def _drive_setup(monkeypatch, argv, *said):
    """Run `tlav setup` as in a terminal, up to the model choice; returns whether it asked about clusters."""
    asked = []
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli.hardware, "detect", lambda: hardware.simulated(16))
    monkeypatch.setattr(cli.benchmark, "cached_or_run", lambda *a, **k: {"effective_gbps": 16.0})
    monkeypatch.setattr(cli.benchmark, "quick_benchmark", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_decide_gpu", lambda hw, args: None)
    monkeypatch.setattr(cli, "_ask_cluster", lambda args: asked.append(True) or False)
    monkeypatch.setattr(cli, "_quick_helpers", lambda *a, **k: [])
    monkeypatch.setattr(cli, "_setup_media", lambda *a, **k: None)

    def stop(*a, **k):
        raise _Stop
    monkeypatch.setattr(cli, "_resolve_plan", stop)
    _answers(monkeypatch, *said)
    args = cli.build_parser().parse_args(["setup", "--skip-bench"] + argv)
    try:
        args.func(args)
    except (_Stop, SystemExit):         # (--cluster with no helpers saved stops before the pick)
        pass
    return bool(asked)


def test_setup_asks_about_combining_computers_for_a_chat(monkeypatch):
    assert _drive_setup(monkeypatch, [], "1")                          # everyday chat
    assert _drive_setup(monkeypatch, ["--for", "thinking"])            # purpose given: still asked


def test_setup_doesnt_ask_where_it_cant_be_answered_or_doesnt_apply(monkeypatch):
    assert not _drive_setup(monkeypatch, ["--yes"])                                   # no questions at all
    assert not _drive_setup(monkeypatch, [], str(len(planner.PURPOSES) + 1))         # pictures: one computer
    assert not _drive_setup(monkeypatch, ["--cluster"], "1")                          # already decided


def test_cluster_add_refuses_bad_and_public_addresses(monkeypatch):
    from tlav import cluster
    monkeypatch.setattr(cluster, "scan", lambda **k: pytest.fail("not contacted"))
    for bad in (":::", "1.2.3.4:99999", "1.2.3.4:abc", "a b"):
        with pytest.raises(ValueError, match="isn't an address"):
            cluster.add_worker(bad)
    with pytest.raises(ValueError, match="open internet"):
        cluster.add_worker("8.8.8.8")
