"""The docs page (tlav.online/docs) is built from the repository's own docs and stays current with them."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import docs_build  # noqa: E402


def test_the_docs_page_is_current():
    assert (ROOT / "site" / "docs.html").read_text(encoding="utf-8") == docs_build.build(), (
        "site/docs.html is behind the docs: run  python scripts/site_sync.py")


def test_every_section_of_the_docs_is_on_the_page_and_in_the_contents():
    page = docs_build.build()
    toc = page[page.index('id="tocList"'):page.index("</aside>")]
    for src, _title, prefix in docs_build.SOURCES:
        for h in re.findall(r"^## (.+)$", (ROOT / src).read_text(encoding="utf-8"), re.M):
            a = prefix + docs_build.slug(h)
            assert f'id="{a}"' in page and f'href="#{a}"' in toc, (src, h)


def test_every_link_on_the_page_leads_somewhere():
    page = docs_build.build()
    ids = set(re.findall(r'id="([^"]+)"', page))
    html = re.sub(r"<script>.*?</script>", "", page, flags=re.S)
    for h in re.findall(r'href="#([^"]+)"', html):
        assert h in ids, h
    for h in re.findall(r'href="(/[^"#]*)', html):
        assert h in ("/", "/docs", "/llib") or (ROOT / "site" / h.lstrip("/")).exists(), h
    for v in re.findall(r'<video src="([^"]+)"', html):
        assert (ROOT / "site" / v.lstrip("/")).exists(), v
    assert not re.search(r"\]\(|\*\*", re.sub(r"<pre>.*?</pre>|<code>.*?</code>", "", html, flags=re.S))


def test_markdown_pieces_render():
    d = docs_build.Doc("docs/GUIDE.md", "Guide", "")
    out = d.render("## A *b* `c|d`\n\n- one\n  more\n  ```\n  x = 1\n  ```\n- two\n\n| a | b |\n|---|---|\n| `x \\| y` | [API](API.md#errors) |\n")
    assert '<h2 id="a-b-cd">' in out and "<em>b</em>" in out
    assert "<li>one more<div class=\"code\"><pre><code>x = 1</code></pre>" in out
    assert '<a href="#api-errors">API</a>' in out and "<code>x \\| y</code>" not in out
    assert docs_build.Doc("docs/GUIDE.md", "", "").href("../README.md") == docs_build.REPO + "#readme"
    assert docs_build.Doc("SECURITY.md", "", "security-").href("SHA256SUMS") == docs_build.REPO + "/blob/main/SHA256SUMS"


def test_the_site_links_to_the_docs():
    index = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    nav = re.search(r'<nav class="links".*?</nav>', index).group(0)
    assert 'href="/docs"' in nav and 'id="mobileMenu"' in index
    menu = re.search(r'<div class="mobile-menu".*?</div>', index).group(0)
    assert 'href="/docs"' in menu
    assert "https://www.tlav.online/docs" in (ROOT / "site" / "sitemap.xml").read_text()
    # the sections taken out of the menu are still on the page
    for sec in ("see", "how", "try", "new", "make"):
        assert f'id="{sec}"' in index


def test_site_sync_builds_it():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "site_sync.py")], capture_output=True, text=True)
    assert r.returncode == 0 and "docs page" in r.stdout
