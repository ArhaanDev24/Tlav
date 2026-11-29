"""The web chat page: works offline and can attach files."""

import json
import re

from tlav import web


def _page():
    return web.PAGE.read_text(encoding="utf-8")


def test_page_loads_nothing_from_the_internet():
    page = _page()
    # no scripts, styles, fonts or images from other sites: the chat must work with no internet
    assert not re.search(r"""(src|href)\s*=\s*["']https?://""", page)
    assert "@import" not in page
    assert not re.search(r"""fetch\(\s*["']https?://""", page)


def test_page_can_attach_files():
    page = _page()
    assert 'id="attach"' in page and 'type="file"' in page
    for reader in ("pdfText", "docxText", "pptxText", "readFile"):
        assert f"const {reader} =" in page
    assert 'addEventListener("drop"' in page and 'addEventListener("paste"' in page


def test_page_has_one_script_block():
    page = _page()
    assert page.count("<script>") == 1 and page.count("</script>") == 1


def test_prepare_writes_page_and_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    out = web.prepare({"model": "Qwen3.5 9B", "quant": "Q4_K_M", "ctx": 8192})
    assert (out / "index.html").read_text(encoding="utf-8") == _page()
    data = json.loads((out / "tlav.json").read_text())
    assert data["model"] == "Qwen3.5 9B" and data["ctx"] == 8192 and data["where"] == "this computer"


def test_an_engine_that_could_not_take_its_port_is_recognised(tmp_path, monkeypatch):
    from tlav import config, server
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    log = config.home() / "server.log"
    log.write_text("0.00.004 E srv  start: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8080\n")
    assert server._port_taken(1.0)
    log.write_text("[I] loading...\n[I] listening on: http://127.0.0.1:8080 --- main.cpp:164\n")
    assert server._port_taken(2.0) and not server._port_taken(60.0)      # quiet exit right after "listening"
    log.write_text("error: failed to load model\n")
    assert not server._port_taken(1.0)


def test_stop_also_ends_engines_tlav_lost_track_of_but_nothing_else(tmp_path, monkeypatch):
    import os
    import subprocess
    from tlav import config, server
    if os.name == "nt":
        return
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    home = str(config.home())
    ps = (f"  101 {home}/runtime/sd/bin/sd-server --listen-port 8080\n"
          f"  102 {home}/runtime/bin/llama-server -m x.gguf\n"
          f"  103 /usr/local/bin/llama-server -m someone-elses.gguf\n"
          f"  104 {home}/runtime/bin/rpc-server -p 50052\n"
          f"  105 python3 -m tlav chat\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, ps, ""))
    assert server._strays() == [101, 102]
    assert server._strays(skip=101) == [102]
