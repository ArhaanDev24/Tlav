"""Build the website's docs page (site/docs.html, served at tlav.online/docs) from the repository's own
documentation: docs/GUIDE.md, docs/LLIB.md, docs/API.md and SECURITY.md. The page is never edited by hand.

scripts/site_sync.py runs this, and tests/test_docs_page.py fails while the page is behind the docs.
Only the Markdown these files use is understood: headings, paragraphs, lists, tables, code blocks,
<details>, and inline code, bold, italics and links.
"""
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "site" / "docs.html"
REPO = "https://github.com/ArhaanDev24/Tlav"
# (file, title in the contents, id prefix for its headings)
SOURCES = [
    ("docs/GUIDE.md", "Guide", ""),
    ("docs/LLIB.md", "Tlav LLIB", "llib-"),
    ("docs/API.md", "App interface", "api-"),
    ("SECURITY.md", "Security", "security-"),
]
COPY_SVG = ('<svg class="px" viewBox="0 0 8 8" aria-hidden="true"><path fill="currentColor" '
            'd="M2 0h6v6H7V1H2zM0 2h5v6H0zm1 1v4h3V3z"/></svg>')


def slug(text: str) -> str:
    """GitHub's heading ids: lower case, punctuation dropped, spaces to hyphens."""
    s = re.sub(r"<[^>]+>", "", text).lower()
    s = re.sub(r"[^\w\- ]", "", s, flags=re.U)
    return s.strip().replace(" ", "-")


class Doc:
    def __init__(self, src: str, title: str, prefix: str):
        self.src, self.title, self.prefix = src, title, prefix
        self.folder = str(Path(src).parent).replace("\\", "/")
        self.folder = "" if self.folder == "." else self.folder
        self.used = set()
        self.toc = []               # (level, id, text)

    def anchor(self, text: str) -> str:
        base = self.prefix + slug(text)
        a, n = base, 1
        while a in self.used:
            a, n = f"{base}-{n}", n + 1
        self.used.add(a)
        return a

    # ---------------------------------------------------------------- links

    def href(self, url: str) -> str:
        if re.match(r"^[a-z]+:", url):
            return url
        if url.startswith("#"):
            return "#" + self.prefix + url[1:]
        path, _, frag = url.partition("#")
        full = str(Path(self.folder, path)) if self.folder else path
        full = re.sub(r"(^|/)[^/]+/\.\./", r"\1", full.replace("\\", "/"))
        for src, _title, prefix in SOURCES:
            if full == src:                              # another file on this page
                return "#" + (prefix + frag if frag else (prefix.rstrip("-") or "guide"))
        if full == "README.md":
            return REPO + ("#" + frag if frag else "#readme")
        return f"{REPO}/blob/main/{full}" + ("#" + frag if frag else "")

    # ---------------------------------------------------------------- inline

    def inline(self, text: str) -> str:
        codes = []

        def keep(m):
            codes.append(f"<code>{html.escape(m.group(1))}</code>")
            return f"\x00{len(codes) - 1}\x00"
        text = re.sub(r"`([^`]+)`", keep, text)
        text = html.escape(text, quote=False)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", text)

        def link(m):
            label, url = m.group(1), html.unescape(m.group(2))
            url = self.href(url)
            ext = url.startswith("http")
            attrs = ' target="_blank" rel="noopener"' if ext else ""
            return f'<a href="{html.escape(url)}"{attrs}>{label}</a>'
        text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, text)
        return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], text)

    # ---------------------------------------------------------------- blocks

    def render(self, md: str) -> str:
        lines = md.replace("\r\n", "\n").split("\n")
        out, i = [], 0
        para = []

        def flush():
            if para:
                out.append("<p>" + self.inline(" ".join(s.strip() for s in para)) + "</p>")
                para.clear()

        while i < len(lines):
            line = lines[i]
            st = line.strip()
            if not st:
                flush()
                i += 1
                continue
            m = re.match(r"^(#{1,4})\s+(.*)$", line)
            if m:
                flush()
                level, text = len(m.group(1)), m.group(2).strip()
                if level == 1:                       # the file's own title: the contents name it
                    i += 1
                    continue
                a = self.anchor(text)
                self.toc.append((level, a, text))
                out.append(f'<h{level} id="{a}"><a class="hl" href="#{a}">{self.inline(text)}</a></h{level}>')
                i += 1
                continue
            if st.startswith("```"):
                flush()
                lang = st[3:].strip()
                body = []
                i += 1
                while i < len(lines) and not lines[i].strip().startswith("```"):
                    body.append(lines[i])
                    i += 1
                i += 1
                code = html.escape("\n".join(body))
                out.append(f'<div class="code"{f" data-lang={chr(34)}{html.escape(lang)}{chr(34)}" if lang else ""}>'
                           f'<pre><code>{code}</code></pre>'
                           f'<button class="copy" type="button">Copy</button></div>')
                continue
            if st.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
                flush()
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    rows.append(lines[i].strip())
                    i += 1
                cells = lambda r: [c.strip() for c in re.split(r"(?<!\\)\|", r.strip("|"))]
                head, body = cells(rows[0]), [cells(r) for r in rows[2:]]
                t = ["<div class=\"table\"><table><thead><tr>"]
                t += [f"<th>{self.inline(c)}</th>" for c in head]
                t.append("</tr></thead><tbody>")
                for r in body:
                    t.append("<tr>" + "".join(f"<td>{self.inline(c.replace(chr(92) + '|', '|'))}</td>" for c in r) + "</tr>")
                t.append("</tbody></table></div>")
                out.append("".join(t))
                continue
            m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
            if m and not m.group(1):
                flush()
                ordered = m.group(2)[0].isdigit()
                items = []
                while i < len(lines):
                    m2 = re.match(r"^([-*]|\d+\.)\s+(.*)$", lines[i])
                    if m2:
                        items.append([m2.group(2)])
                    elif lines[i].startswith(("  ", "\t")) and lines[i].strip() and items:
                        if lines[i].strip().startswith("```"):          # a code block inside the item
                            items[-1].append(lines[i].strip())
                            i += 1
                            while i < len(lines) and not lines[i].strip().startswith("```"):
                                items[-1].append(lines[i][2:] if lines[i].startswith("  ") else lines[i])
                                i += 1
                            items[-1].append("```")
                        else:
                            items[-1].append(lines[i].strip())
                    else:
                        break
                    i += 1
                tag = "ol" if ordered else "ul"
                out.append(f"<{tag}>" + "".join(f"<li>{self.item(it)}</li>" for it in items) + f"</{tag}>")
                continue
            if st == "<details>":
                flush()
                out.append("<details>")
                i += 1
                continue
            m = re.match(r"^<summary>(.*)</summary>$", st)
            if m:
                out.append(f"<summary>{self.inline(m.group(1))}</summary>")
                i += 1
                continue
            if st == "</details>":
                flush()
                out.append("</details>")
                i += 1
                continue
            if st.startswith("<p") and "<img" in "".join(lines[i:i + 3]):
                flush()                               # a centred picture with a caption
                block = []
                while i < len(lines):
                    block.append(lines[i])
                    i += 1
                    if "</p>" in block[-1]:
                        break
                b = "\n".join(block)
                src = re.search(r'src="([^"]+)"', b).group(1)
                alt = (re.search(r'alt="([^"]*)"', b) or re.search("()", "")).group(1)
                cap = re.search(r"<sub>(.*?)</sub>", b, re.S)
                video = self.media(src)
                fig = (f'<video src="{video}" muted loop playsinline preload="none" aria-label="{html.escape(alt)}"></video>'
                       if video else f'<img src="{html.escape(self.href(src))}" alt="{html.escape(alt)}" loading="lazy">')
                out.append(f"<figure>{fig}" + (f"<figcaption>{self.inline(cap.group(1).strip())}</figcaption>" if cap else "")
                           + "</figure>")
                continue
            para.append(line)
            i += 1
        flush()
        return "\n".join(out)

    def item(self, lines: list) -> str:
        if not any(x.startswith("```") for x in lines):
            return self.inline(" ".join(lines))
        k = next(n for n, x in enumerate(lines) if x.startswith("```"))
        return self.inline(" ".join(lines[:k])) + self.render("\n".join(lines[k:]))

    def media(self, src: str) -> str:
        """A docs GIF that the site keeps as a small video (site/media/docs-NAME.mp4)."""
        name = Path(src).stem
        if (ROOT / "site" / "media" / f"docs-{name}.mp4").exists():
            return f"/media/docs-{name}.mp4"
        return ""


def build() -> str:
    parts, groups = [], []
    for src, title, prefix in SOURCES:
        d = Doc(src, title, prefix)
        body = d.render((ROOT / src).read_text(encoding="utf-8"))
        top = prefix.rstrip("-") or "guide"
        parts.append(f'<article class="doc" id="{top}" data-doc="{html.escape(title)}">'
                     f'<p class="kicker"><span class="sq" aria-hidden="true"></span>{html.escape(title)}</p>\n{body}\n</article>')
        groups.append((title, top, [(a, t) for lvl, a, t in d.toc if lvl == 2]))
    toc = []
    for title, top, items in groups:
        toc.append(f'<li class="grp"><a href="#{top}">{html.escape(title)}</a><ul>'
                   + "".join(f'<li><a href="#{a}">{Doc("", "", "").inline(t)}</a></li>' for a, t in items)
                   + "</ul></li>")
    version = re.search(r'__version__ = "([^"]+)"', (ROOT / "tlav" / "__init__.py").read_text()).group(1)
    return (TEMPLATE.replace("{{TOC}}", "".join(toc)).replace("{{BODY}}", "\n".join(parts))
            .replace("{{VERSION}}", html.escape(version)))


def main() -> int:
    page = build()
    if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != page:
        PAGE.write_text(page, encoding="utf-8")
        print("docs page updated")
    else:
        print("docs page already up to date")
    return 0


TEMPLATE = (Path(__file__).resolve().parent / "docs_template.html").read_text(encoding="utf-8")

if __name__ == "__main__":
    raise SystemExit(main())
