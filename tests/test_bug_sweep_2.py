"""The second full bug sweep (0.11.0): each test is a bug that was found and fixed."""
import threading
import time
from http.server import ThreadingHTTPServer

from tlav import config, switcher


def test_switcher_reads_the_engine_port_from_any_address(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    for url, port in [("http://127.0.0.1:8081/", 8081), ("http://127.0.0.1:8082", 8082), ("", config.NEW_PORT), ("garbage:x", config.NEW_PORT)]:
        config.save_state(server_url=url)
        assert switcher.engine_port() == port


def test_switch_with_a_bad_address_doesnt_hang_the_page(tmp_path, monkeypatch):
    """A trailing slash in the saved address used to crash the switch thread, leaving the page 'loading' forever."""
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    config.save_state(server_url="http://127.0.0.1:8080/", active=None)
    from tlav import cli
    monkeypatch.setattr(cli, "_activate_file", lambda f: None)
    started = []
    monkeypatch.setattr(cli, "_start_active", lambda port=8080, host="127.0.0.1": started.append(port))
    sw = switcher.Switch()
    sw.state = {"state": "loading"}
    sw._run(type("F", (), {"path": "x"})(), "X")
    assert sw.state["state"] == "ready" and started == [8080]


def test_a_negative_length_doesnt_block_the_helper(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    config.save_state(server_url="http://127.0.0.1:8080")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), switcher.make_handler(switcher.Switch()))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    import socket
    s = socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=5)
    s.sendall(b"POST /switch HTTP/1.1\r\nHost: x\r\nX-Tlav-Token: " + switcher.token().encode()
              + b"\r\nContent-Length: -5\r\n\r\n")
    t0 = time.time()
    reply = s.recv(4096)
    assert time.time() - t0 < 3 and b"HTTP/1." in reply
    s.close(); httpd.shutdown()


def test_uninstall_takes_the_found_media_models_list():
    from tlav import remove
    assert "media_models.json" in remove.OWN_ENTRIES


def test_per_layer_head_counts_dont_break_a_model():
    """Some new models store head counts per layer (an array, skipped when reading): reading them crashed
    the weekly search for new models."""
    from tlav import gguf
    info = gguf.GGUFInfo(arch="x", name="x", n_params=1, metadata={"x.attention.head_count_kv": None,
                                                                   "x.attention.head_count": None,
                                                                   "x.embedding_length": 2048})
    assert info.kv_heads == 1 and info.head_dim == 2048
    info.metadata["x.attention.head_count"] = 16
    assert info.kv_heads == 16 and info.head_dim == 128


def test_one_odd_model_never_stops_the_search(monkeypatch):
    from tlav import discover
    monkeypatch.setattr(discover, "_measure", lambda e: (_ for _ in ()).throw(TypeError("odd header")))
    assert discover.measure({"repo": "a/b"}) is None
