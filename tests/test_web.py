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
