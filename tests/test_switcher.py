"""The web chat's model menu: the helper that switches models for the page."""
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tlav import cli, config, remove, switcher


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


def test_only_tlavs_own_page_gets_in(helper):
    _, url = helper
    assert call(url + "/models", token=False)[0] == 403
    assert call(url + "/models", origin="https://evil.example")[0] == 403
    code, body, headers = call(url + "/models")
    assert code == 200 and headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:8080"
    pre = urllib.request.Request(url + "/switch", method="OPTIONS", headers={"Origin": "https://evil.example"})
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(pre, timeout=5)


def test_the_menu_lists_only_chat_models(helper):
    _, url = helper
    names = [(m["name"], m["active"]) for m in call(url + "/models")[1]["models"]]
    assert names == [("Alpha-Q4_K_M", True), ("Beta-Q4_K_M", False)]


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


def test_one_model_means_no_menu(home):
    (home / "models" / "Beta-Q4_K_M.gguf").unlink()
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
    monkeypatch.setattr(switcher, "ensure", lambda: {"port": 8970, "token": "t"})
    out = web.prepare({"model": "Alpha"})
    assert json.loads((Path(out) / "tlav.json").read_text())["switch"] == {"port": 8970, "token": "t"}
