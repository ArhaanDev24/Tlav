"""Write Tlav's latest version, its date and the newest changes into the website (site/index.html),
and the installers' checksums into SHA256SUMS.

The site has no build step: run this after adding a release to tlav/data/whats_new.json, and after any
change to install.sh or install.ps1. tests/test_site_sync.py and tests/test_checksums.py fail while
either is behind.
"""
import hashlib
import html
import sys
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
PAGE = ROOT / "site" / "index.html"
NEWS = ROOT / "tlav" / "data" / "whats_new.json"
SUMS = ROOT / "SHA256SUMS"
INSTALLERS = ("install.sh", "install.ps1")


def checksums() -> str:
    """sha256sum's own format, so `sha256sum -c` (and `shasum -a 256 -c`) read it."""
    return "".join(f"{hashlib.sha256((ROOT / n).read_bytes()).hexdigest()}  {n}\n" for n in INSTALLERS)


def render(page: str, releases: list) -> str:
    top = releases[0]
    v, date = html.escape(top["version"]), html.escape(top["date"])
    page = re.sub(r"<!--alive-->.*?<!--/alive-->",
                  f'<!--alive--><span>Tlav <b>{v}</b></span><span data-updated="{date}">updated {date}</span><!--/alive-->',
                  page, flags=re.S)
    page = re.sub(r"<!--alive-foot-->.*?<!--/alive-foot-->", f"<!--alive-foot-->version {v}<!--/alive-foot-->", page, flags=re.S)
    page = re.sub(r"Updated to Tlav <i>[^<]*</i>", f"Updated to Tlav <i>{v}</i>", page)
    items, seen = [], 0
    for r in releases:
        for c in r["changes"]:
            if seen == 3:
                break
            text = re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(c["text"]))
            items.append(f"<li><b>{html.escape(r['version'])}</b> · {text}</li>")
            seen += 1
    news = "<ul>" + "".join(items) + "</ul>"
    return re.sub(r"<!--news-->.*?<!--/news-->", lambda _m: f"<!--news-->{news}<!--/news-->", page, flags=re.S)


def main() -> int:
    page = PAGE.read_text(encoding="utf-8")
    new = render(page, json.loads(NEWS.read_text(encoding="utf-8")))
    if new != page:
        PAGE.write_text(new, encoding="utf-8")
        print("site updated")
    else:
        print("site already up to date")
    import docs_build                       # the docs page, built from docs/GUIDE.md, docs/API.md, SECURITY.md
    docs_build.main()
    sums = checksums()
    if not SUMS.exists() or SUMS.read_text(encoding="utf-8") != sums:
        SUMS.write_bytes(sums.encode())
        print("SHA256SUMS updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
