"""The web chat's model menu: the helper that switches models for the page."""
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tlav import cli, config, remove, switcher

_REAL_ENSURE = switcher.ensure      # tests otherwise never start the real helper


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    models = tmp_path / "models"
    models.mkdir()
    for n in ("Alpha-Q4_K_M.gguf", "Beta-Q4_K_M.gguf"):
        (models / n).write_bytes(b"GGUF" + b"\0" * 2048)
    (models / "media").mkdir()
    (models / "media" / "sd-turbo").mkdir()                  # a picture model: not in the menu
    config.save_state(active={"path": str(models / "Alpha-Q4_K_M.gguf"), "settings": {}},
                      server_url="http://127.0.0.1:8080")
    monkeypatch.setattr(cli, "_local_hw", lambda: type("HW", (), {"ram_total_gb": 16})())
    return tmp_path


@pytest.fixture
def helper(home):
    sw = switcher.Switch()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), switcher.make_handler(sw))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield sw, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def call(url, method="GET", body=None, token=True, origin="http://127.0.0.1:8080"):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None)
    if token:
        req.add_header("X-Tlav-Token", switcher.token())
    if origin:
        req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.load(r), r.headers
    except urllib.error.HTTPError as e:
        return e.code, json.load(e), e.headers


def test_the_page_still_gets_in_when_the_engine_moved_to_another_port(helper):
    _, url = helper            # a picture engine took 8081: the chat page on 8080 asks how the switch went
    assert call(url + "/switch", origin="http://127.0.0.1:8081")[0] == 200
    assert call(url + "/switch", origin="http://127.0.0.1:8081", token=False)[0] == 403
    assert call(url + "/switch", origin="http://192.168.1.20:8080")[0] == 403   # not on this computer


def test_only_tlavs_own_page_gets_in(helper):
    _, url = helper
    assert call(url + "/models", token=False)[0] == 403
    assert call(url + "/models", origin="https://evil.example")[0] == 403
    code, body, headers = call(url + "/models")
    assert code == 200 and headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:8080"
    pre = urllib.request.Request(url + "/switch", method="OPTIONS", headers={"Origin": "https://evil.example"})
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(pre, timeout=5)


def test_the_menu_lists_chat_models_then_the_complete_media_models(helper):
    _, url = helper            # sd-turbo's folder is empty: its files aren't here, so it isn't listed
    rows = call(url + "/models")[1]["models"]
    assert [(m["kind"], m["name"], m["active"]) for m in rows] == [("chat", "Alpha-Q4_K_M", True),
                                                                    ("chat", "Beta-Q4_K_M", False)]


def test_only_downloaded_chat_models_can_be_chosen(helper):
    _, url = helper
    code, body, _ = call(url + "/switch", "POST", {"path": "/etc/passwd"})
    assert code == 409 and "isn't on this computer" in body["error"]


def wait_done(sw):
    for _ in range(100):
        if not sw.busy():
            return sw.state
        time.sleep(0.05)
    raise AssertionError("still loading")


def test_switching_starts_the_new_model_on_the_same_port(helper, home, monkeypatch):
    sw, url = helper
    started = []
    monkeypatch.setattr(cli, "_activate_file", lambda f: config.save_state(active={"path": str(f.path), "settings": {}}))
    monkeypatch.setattr(cli, "_start_active", lambda port=8080, host="127.0.0.1": started.append(port))
    beta = str(home / "models" / "Beta-Q4_K_M.gguf")
    assert call(url + "/switch", "POST", {"path": beta})[0] == 200
    assert wait_done(sw)["state"] == "ready"
    assert started == [8080]
    assert config.load_state()["active"]["path"] == beta
    assert call(url + "/switch")[1]["message"] == "Now chatting with Beta-Q4_K_M."


def test_a_model_that_wont_start_gives_back_the_one_you_had(helper, home, monkeypatch):
    sw, url = helper
    alpha = str(home / "models" / "Alpha-Q4_K_M.gguf")
    runs = []

    def start(port=8080, host="127.0.0.1"):
        runs.append(config.load_state()["active"]["path"])
        if len(runs) == 1:
            raise RuntimeError("there wasn't enough free memory")
    monkeypatch.setattr(cli, "_activate_file", lambda f: config.save_state(active={"path": str(f.path), "settings": {}}))
    monkeypatch.setattr(cli, "_start_active", start)
    call(url + "/switch", "POST", {"path": str(home / "models" / "Beta-Q4_K_M.gguf")})
    st = wait_done(sw)
    assert st["state"] == "failed" and "enough free memory" in st["message"] and "is back" in st["message"]
    assert runs[-1] == alpha and config.load_state()["active"]["path"] == alpha


def test_the_menu_shows_with_one_model_but_not_with_none(home, monkeypatch):
    monkeypatch.setattr(switcher, "ensure", lambda host=None: {"port": 8970, "token": "t"})
    (home / "models" / "Beta-Q4_K_M.gguf").unlink()
    assert switcher.page_info() == {"port": 8970, "token": "t"}      # one model: it offers to get more
    (home / "models" / "Alpha-Q4_K_M.gguf").unlink()
    assert switcher.page_info() is None


def test_tlav_use_still_switches_in_the_terminal(home, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_activate_file", lambda f: seen.append(f.path.name))
    monkeypatch.setattr(cli, "_start_active", lambda *a, **k: "http://127.0.0.1:8080")
    monkeypatch.setattr(cli, "_ask_where", lambda: "web")
    monkeypatch.setattr(cli.server, "open_browser", lambda url: None)
    f = next(m for m in cli._chat_models() if m.path.name.startswith("Beta"))
    cli._use_file(f)
    assert seen == ["Beta-Q4_K_M.gguf"]


def test_uninstall_knows_the_helpers_log():
    assert "switcher.log" in remove.OWN_ENTRIES


def test_the_page_gets_the_helper_through_tlav_json(home, monkeypatch):
    from tlav import web
    monkeypatch.setattr(switcher, "ensure", lambda host=None: {"port": 8970, "token": "t"})
    out = web.prepare({"model": "Alpha"})
    assert json.loads((Path(out) / "tlav.json").read_text())["switch"] == {"port": 8970, "token": "t"}


class FakeMedia:
    id, kind, name = "sd-turbo", "pictures", "SD-Turbo"


def test_picking_a_picture_model_opens_its_page(helper, home, monkeypatch):
    sw, url = helper
    monkeypatch.setattr(switcher, "media_models", lambda: [FakeMedia()])
    started = []
    monkeypatch.setattr(cli, "_start_studio", lambda m, port=None, *a, **k: started.append((m.id, port)) or
                        "http://127.0.0.1:8080")
    assert call(url + "/switch", "POST", {"media": "sd-turbo"})[0] == 200
    st = wait_done(sw)
    assert st["state"] == "ready" and st["open"] and st["url"] == "http://127.0.0.1:8080"
    assert started == [("sd-turbo", 8080)]
    assert config.load_state()["mode"] == "studio" and config.load_state()["studio"]["id"] == "sd-turbo"
    assert call(url + "/switch", "POST", {"media": "nope"})[0] == 409


def test_from_the_picture_page_back_to_a_chat_model(helper, home, monkeypatch):
    sw, url = helper
    config.save_state(studio_running="sd-turbo")
    monkeypatch.setattr(cli, "_activate_file", lambda f: config.save_state(active={"path": str(f.path), "settings": {}}))
    monkeypatch.setattr(cli, "_start_active", lambda port=8080, host="127.0.0.1": config.save_state(studio_running=None))
    rows = call(url + "/models")[1]["models"]
    assert not any(m["active"] for m in rows)          # the chat model isn't the one running now
    call(url + "/switch", "POST", {"path": str(home / "models" / "Alpha-Q4_K_M.gguf")})
    st = wait_done(sw)
    assert st["state"] == "ready" and st["open"]       # the page moves from the picture page to the chat


@pytest.fixture
def keyed_helper(home, monkeypatch):
    from tlav import remote
    sw = switcher.Switch()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), switcher.make_handler(sw, "0.0.0.0"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield sw, f"http://127.0.0.1:{httpd.server_address[1]}", remote.key()
    httpd.shutdown()


def keyed_call(url, key=None, origin="http://192.168.1.20:8080", token=False, method="GET", body=None, host=None):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None)
    from urllib.parse import urlsplit
    o = urlsplit(origin)
    # as a phone sends it: the page and the helper are reached at the same address, other ports
    req.add_header("Host", host or ((o.hostname or "127.0.0.1") + ":8970"))
    if key:
        req.add_header("Authorization", "Bearer " + key)
    if token:
        req.add_header("X-Tlav-Token", switcher.token())
    req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.load(r), r.headers
    except urllib.error.HTTPError as e:
        return e.code, json.load(e), e.headers


def test_opened_to_other_devices_the_menu_asks_for_the_chats_key(keyed_helper):
    _, url, key = keyed_helper
    assert keyed_call(url + "/models")[0] == 403
    assert keyed_call(url + "/models", key="wrong-key-123456789")[0] == 403
    code, body, headers = keyed_call(url + "/models", key=key)
    assert code == 200 and headers["Access-Control-Allow-Origin"] == "http://192.168.1.20:8080"
    assert keyed_call(url + "/models", key=key, origin="https://evil.example", host="192.168.1.20:8970")[0] == 403
    # a page on port 80 (no port in its address) on the same computer gets in
    assert keyed_call(url + "/models", key=key, origin="http://192.168.1.20", host="192.168.1.20:8970")[0] == 200
    assert keyed_call(url + "/models", token=True, origin="http://127.0.0.1:8080")[0] == 200  # this computer


def test_the_pages_secret_never_works_from_another_device(home, monkeypatch):
    monkeypatch.setattr(switcher, "media_models", lambda: [FakeMedia()])
    monkeypatch.setattr(FakeMedia, "folder", lambda self: Path("/nonexistent"), raising=False)
    sw = switcher.Switch()
    H = switcher.make_handler(sw, "0.0.0.0")

    class FromPhone(H):
        def _remote(self):
            return True
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FromPhone)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}"
        assert keyed_call(url + "/models", token=True, origin="http://127.0.0.1:8080")[0] == 403
        from tlav import remote
        with_key = keyed_call(url + "/models", key=remote.key())
        assert with_key[0] == 200 and all(m.get("here_only") for m in with_key[1]["models"] if m["kind"] != "chat")
    finally:
        httpd.shutdown()


def test_picture_models_refuse_a_phone(home, monkeypatch):
    monkeypatch.setattr(switcher, "media_models", lambda: [FakeMedia()])
    err = switcher.Switch().begin(media_id="sd-turbo", remote=True)
    assert err and "only on the computer running Tlav" in err


def test_tlav_json_keeps_the_secret_out_when_others_can_read_it(home, monkeypatch):
    monkeypatch.setattr(switcher, "_alive", lambda st: True)
    config.save_state(switch_port=8970, switch_host="0.0.0.0")
    assert switcher.info() == {"port": 8970, "key": True}
    config.save_state(switch_host="127.0.0.1")
    assert switcher.info()["token"] == switcher.token()


def test_where_the_helper_listens():
    assert switcher.bind_host("127.0.0.1") == "127.0.0.1"
    assert switcher.bind_host(None) == "127.0.0.1"
    assert switcher.bind_host("0.0.0.0") == "0.0.0.0"
    assert switcher.bind_host("192.168.1.5") == "192.168.1.5"
    assert switcher.bind_host("127.0.0.1,192.168.1.5") == "0.0.0.0"
    assert switcher.bind_host("my-pc.local") == "0.0.0.0"


def test_models_tlav_knows_are_listed_by_their_real_name(home):
    (home / "models" / "Qwen_Qwen3.5-4B-Q6_K_L.gguf").write_bytes(b"GGUF" + b"\0" * 4096)
    names = [m["name"] for m in switcher.models()]
    assert "Qwen3.5 4B · Q6_K_L" in names and "Alpha-Q4_K_M" in names


def _serve_in_thread(port):
    t = threading.Thread(target=switcher.serve, args=(port, "127.0.0.1"), daemon=True)
    t.start()
    for _ in range(100):
        if switcher._answers(port):
            return t
        time.sleep(0.05)
    raise AssertionError("the helper didn't start")


def test_on_windows_the_helper_keeps_running_though_its_number_differs(home, monkeypatch):
    """Python in a virtual environment on Windows is a launcher with the real Python as its child: the
    number Tlav saved was the launcher's, the helper saw another and stopped after 5 seconds, so the web
    chat's menu showed only the model in use ("NetworkError")."""
    from tlav import server
    monkeypatch.setattr(switcher, "WATCH_EVERY", 0.1)
    monkeypatch.setattr(server, "pid_alive", lambda pid: True)        # a chat model runs
    port = server.pick_port("127.0.0.1", 18970)
    t = _serve_in_thread(port)
    assert config.load_state()["switch_pid"] == os.getpid()           # its own number, once it listens
    config.save_state(switch_pid=os.getpid() + 12345)                 # the launcher's, saved by ensure()
    time.sleep(0.6)
    assert t.is_alive() and switcher._answers(port)
    # a newer helper (another port) takes over: this one ends
    config.save_state(switch_port=port + 1)
    t.join(3)
    assert not t.is_alive()


def test_the_helper_stays_while_a_picture_model_loads(home, monkeypatch):
    """`tlav make pictures` with a big model: the chat stopped, the picture engine loads for minutes. The
    helper left after a minute without a running engine, and the picture page had no way back to chat."""
    from tlav import server
    monkeypatch.setattr(switcher, "WATCH_EVERY", 0.1)
    monkeypatch.setattr(switcher, "IDLE_EXIT", 0.3)
    loading = {"pid": 4242}
    monkeypatch.setattr(server, "pid_alive", lambda pid: pid is not None and pid == loading["pid"])
    config.save_state(server_pid=None, server_starting=4242)
    port = server.pick_port("127.0.0.1", 18990)
    t = _serve_in_thread(port)
    time.sleep(1.0)
    assert t.is_alive() and switcher._answers(port)                 # still here while it loads
    config.save_state(server_starting=None)                          # nothing runs any more
    t.join(3)
    assert not t.is_alive()


def test_a_helper_slow_to_start_still_gives_the_page_its_address(home, monkeypatch):
    from tlav import server
    class Slow:
        pid = 777
        def poll(self):
            return None
    monkeypatch.setattr(switcher, "START_WAIT", 0)
    monkeypatch.setattr(switcher.subprocess, "Popen", lambda *a, **k: Slow())
    monkeypatch.setattr(switcher, "_alive", lambda st: False)
    monkeypatch.setattr(server, "pick_port", lambda host, port: 8977)
    got = _REAL_ENSURE("127.0.0.1")
    assert got == {"port": 8977, "token": switcher.token()}
