"""Run by the web tools' own Python (online.py), never by Tlav's: trafilatura and ddgs live there.

One job as JSON on stdin, one JSON answer on stdout. It gets a page Tlav already fetched and checked;
only the search goes online itself, to DuckDuckGo.
"""
import json
import os
import sys


def main() -> None:
    job = json.loads(sys.stdin.buffer.read() or b"{}")
    out = None
    if job.get("do") == "ping":
        import ddgs  # noqa: F401
        import trafilatura  # noqa: F401
        out = {"ok": True}
    elif job.get("do") == "extract":
        import trafilatura
        text = trafilatura.extract(job["html"], url=job.get("url"), output_format="markdown", include_comments=False,
                                   include_tables=True, include_links=False, include_images=False, with_metadata=False) or ""
        out = {"text": text}         # (its dates are guesses: Tlav uses only a date the page itself states)
    elif job.get("do") == "search":
        from ddgs import DDGS
        ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        rows = DDGS(proxy=proxy or None, timeout=12, verify=ca if ca and os.path.exists(ca) else True).text(
            job["q"], max_results=int(job.get("n") or 8), backend="duckduckgo")
        out = {"results": [{"url": r.get("href") or "", "title": r.get("title") or "", "snippet": r.get("body") or ""} for r in rows]}
    sys.stdout.buffer.write(json.dumps(out).encode())


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - Tlav's plain way does it then
        sys.stdout.buffer.write(b"null")
