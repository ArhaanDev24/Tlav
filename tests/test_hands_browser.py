"""Tlav Hands in a real browser (Chrome, Edge or Chromium), on pages made here. Skipped where there's none."""
import http.server
import json
import os
import re
import threading
import time
import urllib.parse

import pytest

from tlav.hands import browser as B
from tlav.hands.rules import secret

if not B.installed():
    if os.path.exists("/opt/pw-browsers/chromium"):
        os.environ["TLAV_HANDS_BROWSER"] = "/opt/pw-browsers/chromium"
pytestmark = pytest.mark.skipif(not B.installed(), reason="no browser on this computer")

PAGES = {
    "/": """<title>Home</title><nav><a href="/two">Second page</a> <a href="/new" target="_blank">New window</a></nav><h1>Hello</h1>
        <div style="display:none">invisible words</div><p>One <b>two</b> three</p>
        <button onclick="out.textContent=confirm('Really delete?')?'deleted':'kept'">Delete it</button><button onclick="alert('Just so you know')">Tell me</button><p id="out"></p>
        <div role="button" tabindex="0" onclick="out.textContent='div pressed'">Fancy</div><button disabled>Off</button>
        <div onclick="1"><a href="/two">Inside a card</a></div><x-box></x-box>
        <script>customElements.define('x-box',class extends HTMLElement{connectedCallback(){this.attachShadow({mode:'open'}).innerHTML='<button>In the shadow</button>';
          this.shadowRoot.querySelector('button').onclick=()=>out.textContent='shadow pressed'}})</script>""",
    "/two": "<title>Two</title><p>The second page</p>",
    "/new": "<title>New</title><p>A window of its own</p>",
    "/form": """<title>Form</title><form method="post" action="/sent"><label>Your name <input name="name" value="old"></label><label>Topic <select name="topic"><option>General<option>Repairs</select></label>
        <label><input type="checkbox" name="news" checked> Newsletter</label><label>When <input type="date" name="day"></label><label>Password <input type="password" name="pw" value="hunter2"></label>
        <label>Card number <input name="card" value="4111111111111111"></label><textarea name="text" aria-label="Message"></textarea><button>Send</button></form>
        <form action="/find" role="search"><input name="q" placeholder="Search here"><button>Go</button></form>
        <input id="react"><p id="seen"></p><script>react.addEventListener('input',e=>seen.textContent='seen '+e.target.value)</script>""",
    "/long": "<title>Long</title>" + "".join(f"<p>Line {i} of a very long page with some words in it</p>" for i in range(400)) + "<a href='/two'>The end</a>",
    "/rows": """<title>Rows</title><nav><ul><li><a href="/a">Menu one</a></li><li><a href="/b">Menu two</a></li></ul></nav><table><tr><th>From</th><th>Subject</th></tr><tr><td>City Library</td><td><a href="/m3">Book due</a></td><td>May 2</td></tr>
        <tr><td>Anna</td><td><a href="/m4">Dinner</a></td><td>May 3</td></tr></table><ul><li><a href="/k">Kettle</a> <span>34.50</span> <ul><li><a href="/k2">Small kettle</a> 20.00</li></ul></li></ul><p>End</p>""",
    "/cover": """<title>Cover</title><button>Behind</button><p>Words behind</p><div style="position:fixed;inset:0;background:#fff"><p>We use cookies</p><button onclick="this.parentNode.remove()">Reject all</button></div>""",
}


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    got = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            u = urllib.parse.urlsplit(self.path)
            body = PAGES.get(u.path, f"<title>Other</title><p>{u.path} {u.query}</p>").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"<!doctype html>" + body)

        def do_POST(self):
            got.append(dict(urllib.parse.parse_qsl(self.rfile.read(int(self.headers["Content-Length"])).decode(), keep_blank_values=True)))
            self.path = "/two"
            self.do_GET()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    b = B.Browser(headless=True, profile=tmp_path_factory.mktemp("profile"))
    b.base, b.got = f"http://127.0.0.1:{srv.server_address[1]}", got
    yield b
    b.close()
    srv.shutdown()


def n(b, name):
    b.look()
    got = b.named(name)
    assert len(got) == 1, (name, [i["name"] for i in b.last["items"]])
    return got[0]["n"]


def test_the_list(web):
    web.open(web.base + "/")
    text = web.look()
    assert "invisible" not in text and "One two three" in text and '"Off"' not in text and "## Hello" in text
    assert '"In the shadow"' in text and '"Inside a card"' in text


def test_a_row_stays_in_one_line(web):
    web.open(web.base + "/rows")
    text = [re.sub(r"\[\d+\] ", "", x.strip()) for x in web.look().split("\n")]
    assert 'City Library | link "Book due" | May 2' in text and 'Anna | link "Dinner" | May 3' in text
    assert 'link "Menu one"' in text and 'link "Menu two"' in text and 'link "Kettle" | 34.50' in text and 'link "Small kettle" | 20.00' in text and "End" in text


def test_clicks(web):
    web.open(web.base + "/")
    web.click(n(web, "Fancy"))
    assert "div pressed" in web.look()
    web.click(n(web, "In the shadow"))
    assert "shadow pressed" in web.look()
    web.click(n(web, "Second page"))
    assert web.look().startswith("Web page: Two")
    web.back()
    assert web.look().startswith("Web page: Home")


def test_questions_from_the_page_wait_for_an_answer(web):
    web.open(web.base + "/")
    web.click(n(web, "Delete it"))
    assert "Really delete?" in web.look() and [i["name"] for i in web.last["items"]] == ["OK", "Cancel"]
    web.click(2)
    assert "kept" in web.look()
    web.click(n(web, "Delete it"))
    web.look()
    web.click(1)
    assert "deleted" in web.look()
    web.click(n(web, "Tell me"))
    assert "Just so you know" in web.look()
    web.click(1)
    assert "Hello" in web.look()


def test_a_new_window_is_followed(web):
    web.open(web.base + "/")
    web.click(n(web, "New window"))
    assert "A window of its own" in web.look()


def test_forms_and_secrets(web):
    web.open(web.base + "/form")
    text = web.look()
    assert "hunter2" not in text and "4111" not in text and "hunter2" not in json.dumps(web.last) and "4111" not in json.dumps(web.last)
    assert secret(web.item(n(web, "Password"))) and secret(web.item(n(web, "Card number")))
    assert web.type(n(web, "Your name"), "Zoë O'Neil \"Z\"") == "typed"
    assert web.type(n(web, "Topic"), "repairs") == "chosen: Repairs"
    assert "no 'Nothing'" in web.type(n(web, "Topic"), "Nothing")
    web.click(n(web, "Newsletter"))
    assert web.item(n(web, "Newsletter"))["value"] == "off"
    assert web.type(n(web, "When"), "2026-12-31") == "typed"
    web.type(n(web, "Message"), "First line\nSecond line")
    web.type(n(web, "react"), "hello")
    assert "seen hello" in web.look()
    assert web.item(n(web, "Search here"))["search"] and web.item(n(web, "Go"))["search"] and not web.item(n(web, "Send"))["search"]
    web.click(n(web, "Send"))
    d = web.got[-1]
    assert d["name"] == "Zoë O'Neil \"Z\"" and d["topic"] == "Repairs" and d["day"] == "2026-12-31" and "news" not in d
    assert d["text"].replace("\r", "") == "First line\nSecond line"


def test_enter_searches(web):
    web.open(web.base + "/form")
    web.type(n(web, "Search here"), "lamp")
    assert web.press("enter") and "/find q=lamp" in web.look() and not web.press("ctrl+w")


def test_long_pages_come_in_parts(web):
    web.open(web.base + "/long")
    text, seen = web.look(), 0
    assert "Line 0 " in text and "scroll down" in text and len(text) < 8000
    while "The end" not in text and seen < 20:
        web.scroll("down")
        text = web.look()
        seen += 1
    assert "The end" in text and "Line 0 " not in text and web.scroll("down") == "that was all of the page"
    web.scroll("up")
    assert "Line 0 " in web.look()


def test_what_lies_under_a_notice_cant_be_clicked(web):
    web.open(web.base + "/cover")
    text = web.look()
    assert '"Behind"' not in text and '"Reject all"' in text
    web.click(n(web, "Reject all"))
    assert '"Behind"' in web.look()


def test_where_the_hand_goes(web):
    web.open(web.base + "/")
    at = web.where(n(web, "Fancy"))
    assert at["sx"] >= at["x"] - 20 and at["sy"] >= at["y"] and at["d"] > 0


@pytest.mark.parametrize("bad", ["file:///etc/passwd", "javascript:alert(1)", "chrome://settings", "data:text/html,x", "", "hello", "https://user:pw@example.com"])
def test_only_web_addresses(bad):
    with pytest.raises(RuntimeError):
        B.address(bad)


def test_addresses():
    assert B.address("example.com/a b") == "https://example.com/a" and B.address("localhost:80/x") == "https://localhost:80/x" and B.address('"http://a.b"') == "http://a.b"


def test_a_closed_window_says_so(tmp_path):
    b = B.Browser(headless=True, profile=tmp_path / "p")
    b.p.kill()
    b.p.wait()
    with pytest.raises(B.BrowserGone):
        for _ in range(5):
            b.look()
            b.click(1)
    b.close()


def test_a_page_that_leads_home_is_left_again(web):
    """A click or a redirect to this computer: the browser goes away from there and says why."""
    web.open(web.base + "/")
    web.look()
    web.may = lambda url: False
    try:
        with pytest.raises(RuntimeError, match="home network"):
            web.click(n(web, "Second page"))
        assert "second page" not in web.look()
        with pytest.raises(RuntimeError, match="home network"):
            web.open(web.base + "/two")
    finally:
        web.may = lambda url: True
    web.open(web.base + "/two")
    assert "second page" in web.look()


def test_a_window_left_by_a_killed_hands_is_no_obstacle(tmp_path):
    first = B.Browser(headless=True, profile=tmp_path / "p")
    first.ws.close()                                          # Hands is gone, its browser isn't
    t = time.time()
    second = B.Browser(headless=True, profile=tmp_path / "p")
    try:
        assert time.time() - t < 40 and second.look().startswith("Web page:")
        assert first.p.wait(10) is not None
    finally:
        second.close()
        first.p.poll() is None and first.p.kill()
