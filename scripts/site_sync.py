"""Write Tlav's latest version, its date and the newest changes into the website (site/index.html).

The site has no build step: run this after adding a release to tlav/data/whats_new.json.
tests/test_site_sync.py fails while the page is behind.
"""
import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "site" / "index.html"
NEWS = ROOT / "tlav" / "data" / "whats_new.json"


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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
