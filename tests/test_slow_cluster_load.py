"""A cluster's first load sends the model's layers over the network, which over Wi-Fi can take longer
than the usual wait (a field report: a 25 GB model, stopped at 15 minutes while still sending). Tlav
keeps waiting while the load moves, stops a stuck one, and says it was the network."""
import sys
import time

import pytest

from tlav import config, server


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(server, "healthy", lambda url: False)       # never ready: still loading
    monkeypatch.setattr(server, "STALL", 1.0)
    return [sys.executable, "-c", "import time; time.sleep(60)"]


def run(engine, monkeypatch, progress, timeout=1, longest=0):
    t0 = time.time()
    monkeypatch.setattr(server, "_io_bytes", lambda pid: progress(time.time() - t0))
    with pytest.raises(server.SlowLoad):
        _start(engine, timeout, longest)
    return time.time() - t0


def _start(engine, timeout, longest):
    return server.start(engine[1:], exe=engine[0], timeout=timeout, longest=longest)


def test_a_load_that_keeps_moving_gets_the_longer_wait(engine, monkeypatch):
    waited = run(engine, monkeypatch, lambda t: int(t * 1000), timeout=1, longest=4)
    assert 3.5 < waited < 6, waited


def test_a_load_that_stops_moving_is_given_up_after_the_quiet_spell(engine, monkeypatch):
    # moves for 2 s, then nothing: stops about STALL (1 s) later, well before `longest`
    waited = run(engine, monkeypatch, lambda t: int(min(t, 2) * 1000), timeout=1, longest=30)
    assert 2.5 < waited < 5, waited


def test_without_a_longer_wait_nothing_changes(engine, monkeypatch):
    waited = run(engine, monkeypatch, lambda t: int(t * 1000), timeout=1, longest=0)
    assert waited < 2.5, waited


def test_where_progress_cant_be_seen_it_waits_the_longer_time(engine, monkeypatch):
    waited = run(engine, monkeypatch, lambda t: None, timeout=1, longest=3)
    assert 2.5 < waited < 5, waited


def test_the_engine_is_stopped_and_forgotten_after_giving_up(engine, monkeypatch):
    run(engine, monkeypatch, lambda t: 0, timeout=1)
    assert config.load_state().get("server_pid") is None


def test_the_cluster_message_names_the_network_not_the_builds():
    import inspect
    from tlav import cli
    src = inspect.getsource(cli)
    i = src.index("except server.SlowLoad as e:")
    block = src[i:src.index("except RuntimeError as e:", i)]
    assert "cable and start again" in block and "later starts are quick" in block and "Wi-Fi" in block
    assert i < src.index('"on each so they match."'), "a slow load is caught before the builds advice"


def test_a_loading_engine_is_known_while_it_loads(engine, monkeypatch):
    """A picture model can take minutes to load: while it does, Tlav knows an engine is starting (the
    model menu's helper stays for the picture page's way back to chat), and forgets it afterwards."""
    seen = []
    monkeypatch.setattr(server, "_io_bytes", lambda pid: seen.append(config.load_state().get("server_starting")) or 0)
    with pytest.raises(server.SlowLoad):
        _start(engine, 1, 3)
    assert seen and all(seen)                                       # the loading engine's number
    assert config.load_state().get("server_starting") is None       # gone once it gave up
