"""The website shows the latest release (run scripts/site_sync.py after adding one)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _sync():
    spec = importlib.util.spec_from_file_location("site_sync", ROOT / "scripts" / "site_sync.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_site_shows_the_latest_release():
    mod = _sync()
    page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    releases = json.loads((ROOT / "tlav" / "data" / "whats_new.json").read_text(encoding="utf-8"))
    assert mod.render(page, releases) == page, "run: python3 scripts/site_sync.py"


def test_render_fills_every_place():
    mod = _sync()
    page = ("<!--alive-->x<!--/alive--> <!--alive-foot-->y<!--/alive-foot--> Updated to Tlav <i>0.1</i> "
            "<!--news--><!--/news-->")
    out = mod.render(page, [{"version": "9.9.9", "date": "2027-01-02",
                             "changes": [{"type": "Fixed", "text": "Use `tlav <x>` now."}] * 4}])
    assert 'data-updated="2027-01-02"' in out and "version 9.9.9" in out and "<i>9.9.9</i>" in out
    assert out.count("<li>") == 3 and "<code>tlav &lt;x&gt;</code>" in out


def test_see_it_for_real_panels_keep_their_class():
    """The "See it for real" recordings hide and show by the .run class; another part of the page
    must not take that class over (it once renamed the picture panel and left it showing)."""
    import re as _re
    from pathlib import Path as _P
    index = (_P(__file__).resolve().parents[1] / "site" / "index.html").read_text(encoding="utf-8")
    for pid in ("see-web", "see-term", "see-pic"):
        m = _re.search(r'<div class="([^"]*)" id="%s"' % pid, index)
        assert m and "run" in m.group(1).split(), pid
