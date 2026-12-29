"""A browser window of Hands' own: the Chrome, Edge, Brave or Chromium that's already installed, with an empty profile
(so nothing the person is signed in to), driven through its control connection. Python's standard library only.

The page becomes a short numbered text list. Boxes for passwords and cards are listed, never read.
"""
import base64
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional

from .. import config
from ..online import _LOCAL_NAMES, is_public
from .rules import SECRET, site

ROOM = 7000                 # letters of a page the AI gets at once; the rest comes with "scroll"


class BrowserGone(RuntimeError):
    """The window was closed, or the browser couldn't start."""


def installed() -> Optional[str]:
    """The browser Hands can use, or None."""
    own = os.environ.get("TLAV_HANDS_BROWSER")
    if own:
        return own if os.path.exists(own) else None
    if os.name == "nt":
        roots = [os.environ.get(k) for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
        ends = (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe",
                r"BraveSoftware\Brave-Browser\Application\brave.exe", r"Chromium\Application\chrome.exe")
        return next((os.path.join(r, e) for e in ends for r in roots if r and os.path.exists(os.path.join(r, e))), None)
    if os.path.isdir("/Applications"):
        for n in ("Google Chrome", "Microsoft Edge", "Brave Browser", "Chromium"):
            for r in ("/Applications", str(Path.home() / "Applications")):
                p = f"{r}/{n}.app/Contents/MacOS/{n}"
                if os.path.exists(p):
                    return p
    return next((p for p in map(shutil.which, ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge", "microsoft-edge-stable",
                                               "brave-browser", "brave")) if p), None)


# ------------------------------------------------------------------ the page as a list

SNAP = r"""(() => {
  const SECRET = new RegExp(%s, 'i');
  const out = [], els = []; window.__tlavEls = els;
  const clean = t => (t || '').replace(/[\s\u200b\u00ad]+/g, ' ').trim();
  const seen = e => { if (e.checkVisibility && !e.checkVisibility({checkOpacity: true, checkVisibilityCSS: true})) return false;
    const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    return s.display === 'contents' || r.width > 1 && r.height > 1 && s.visibility !== 'hidden' && +s.opacity > .05 && r.right > 0 && r.left < innerWidth + 5; };
  const covered = e => { const r = e.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
    if (x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) return false;
    let t = document.elementFromPoint(x, y); while (t && t.shadowRoot) { const u = t.shadowRoot.elementFromPoint(x, y); if (!u || u === t) break; t = u; }
    if (!t || t === e || e.contains(t) || t.contains(e)) return false;
    for (let n = t; n; n = n.parentNode || n.host) if (n === e) return false;
    return !(e.labels && [...e.labels].some(l => l.contains(t))); };
  const byIds = (e, a) => (e.getAttribute(a) || '').split(/\s+/).map(i => i && e.getRootNode().getElementById && e.getRootNode().getElementById(i)).filter(Boolean).map(x => x.textContent).join(' ');
  const lab = e => { const l = e.labels && e.labels[0]; if (!l) return ''; const c = l.cloneNode(true); c.querySelectorAll('select,textarea,input,script,style').forEach(x => x.remove()); return c.textContent; };
  const img = e => { const i = e.querySelector && e.querySelector('img[alt],svg title,[aria-label]'); return i ? i.alt || i.getAttribute('aria-label') || i.textContent : ''; };
  const name = e => clean(byIds(e, 'aria-labelledby') || e.getAttribute('aria-label') || lab(e) || e.placeholder || (/^(INPUT|SELECT|TEXTAREA)$/.test(e.tagName) ? '' : e.innerText) ||
    (/^(submit|button|reset)$/.test(e.type) ? e.value : '') || img(e) || e.title || e.name || e.id || '').slice(0, 90);
  const T = 'a[href],button,input,select,textarea,summary,[role=button],[role=link],[role=checkbox],[role=switch],[role=radio],[role=tab],[role=menuitem],[role=option],[role=combobox],[role=textbox],[contenteditable=""],[contenteditable=true],[onclick]';
  const top = e => Math.round(e.getBoundingClientRect().top + scrollY);
  const add = (kind, e, x) => { if (e.disabled || covered(e)) return; els.push(e); out.push({n: els.length, kind, name: name(e), y: top(e), ...x}); };
  const search = e => { const s = [e.type, e.name, e.id, e.placeholder, e.getAttribute('aria-label'), e.getAttribute('role')].join(' ').toLowerCase(), f = e.form;
    return /search|suche|recherche|buscar|cerca|zoek|\bq\b|query/.test(s) || !!f && (f.getAttribute('role') === 'search' || /search/.test((f.getAttribute('action') || '').toLowerCase())) && (f.method || 'get') === 'get'; };
  const say = (t, e) => { t = clean(t); if (!t) return; const b = e.closest ? e.closest('p,li,td,th,h1,h2,h3,h4,div,tr,section,article') : null, l = out[out.length - 1];
    if (l && l.kind === 'text' && l.b === b) l.name += ' ' + t; else out.push({kind: 'text', name: t, b, y: top(e), h: b && /^H[1-4]$/.test(b.tagName) ? 1 : 0}); };
  let rows = 0;
  const kids = n => { if (n.shadowRoot) n.shadowRoot.childNodes.forEach(walk); else if (n.tagName === 'SLOT') n.assignedNodes().forEach(walk); n.childNodes.forEach(walk); };
  const walk = n => {
    if (out.length > 1500) return;
    if (n.nodeType === 3) { if (n.data.trim()) say(n.data, n.parentElement || n.parentNode.host || document.body); return; }
    if (n.nodeType !== 1 || /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|HEAD)$/.test(n.tagName) || n.getAttribute('aria-hidden') === 'true' && !n.querySelector(T) || !seen(n) && !/^(TBODY|THEAD|SLOT)$/.test(n.tagName)) return;
    if (n.tagName === 'IFRAME') { out.push({kind: 'text', name: '(a part of this page comes from ' + (n.src ? new URL(n.src, location.href).hostname : 'elsewhere') + ' and can\'t be used)', y: top(n)}); return; }
    if (n.matches('label') && n.control) { if (n.contains(n.control)) walk(n.control); return; }
    if (n.matches(T)) {
      const t = (n.type || '').toLowerCase(), r = n.getAttribute('role') || '';
      if (n.tagName === 'SELECT') return add('choice', n, {value: clean(n.selectedOptions[0] && n.selectedOptions[0].text), options: [...n.options].map(o => clean(o.text)).slice(0, 30)});
      if (n.tagName === 'INPUT' && (t === 'checkbox' || t === 'radio')) return add(t === 'radio' ? 'option' : 'tick box', n, {value: n.checked ? 'on' : 'off'});
      if (/^(checkbox|switch|radio)$/.test(r)) return add(r === 'radio' ? 'option' : 'tick box', n, {value: n.getAttribute('aria-checked') === 'true' ? 'on' : 'off'});
      if (t === 'file') return add('file button', n, {});
      if (n.tagName === 'TEXTAREA' || n.tagName === 'INPUT' && !/^(button|submit|reset|image|hidden)$/.test(t) || n.isContentEditable || r === 'textbox') {
        const x = [n.name, n.id, n.autocomplete, name(n)].join(' '), hide = t === 'password' || /^cc-|one-time-code|password/.test(n.autocomplete || '') || SECRET.test(x);
        return add(t === 'password' ? 'password box' : 'box', n, {value: hide ? '' : clean(n.isContentEditable ? n.innerText : n.value).slice(0, 300), secret: hide, search: !hide && search(n)});
      }
      if (n.tagName === 'A' || r === 'link') return add('link', n, {href: n.href || ''});
      if (n.matches('[onclick]') && !n.matches('button,input,summary,[role]') && n.querySelector(T)) { kids(n); return; }
      return add('button', n, {search: !!n.form && (n.form.method || 'get') === 'get' && [...n.form.elements].some(search) && (t === 'submit' || t === 'image')});
    }
    if (n.tagName === 'TR' && !n.querySelector(T)) { const c = [...n.children].map(x => clean(x.innerText)); if (c.join('')) out.push({kind: 'text', name: c.join(' | '), y: top(n)}); return; }
    if (n.matches('tr,li,[role=row],[role=listitem]') && n.textContent.length < 400 && n.querySelectorAll(T).length < 7) {      // what stands in one row stays in one row
      const from = out.length; kids(n); rows++; for (let i = from; i < out.length; i++) if (!out[i].h && !out[i].r) out[i].r = rows; return; }
    kids(n);
  };
  if (document.body) walk(document.body);
  return JSON.stringify({url: location.href, title: clean(document.title), y: Math.round(scrollY), h: innerHeight, all: document.documentElement.scrollHeight,
    items: out.map(o => { delete o.b; return o; })});
})()"""


class WS:
    """The small part of WebSockets the control connection needs."""

    def __init__(self, url: str):
        m = re.match(r"ws://([^:/]+):(\d+)(/.*)", url)
        if not m:
            raise BrowserGone("The browser gave an odd address.")
        host, port, path = m.groups()
        self.s = socket.create_connection((host, int(port)), 20)
        self.s.settimeout(40)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall((f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            c = self.s.recv(1)
            if not c or len(head) > 20000:
                raise BrowserGone("The browser refused the connection.")
            head += c

    def _get(self, n: int) -> bytes:
        parts = []
        while n:
            c = self.s.recv(min(n, 1 << 20))
            if not c:
                raise BrowserGone("The browser window was closed.")
            parts.append(c)
            n -= len(c)
        return b"".join(parts)

    def recv(self) -> dict:
        data = b""
        while True:
            a, b = self._get(2)
            n = b & 127
            n = struct.unpack(">H", self._get(2))[0] if n == 126 else struct.unpack(">Q", self._get(8))[0] if n == 127 else n
            body, op = self._get(n), a & 15
            if op == 8:
                raise BrowserGone("The browser window was closed.")
            if op == 9:
                self._frame(10, body)
            elif op in (0, 1, 2):
                data += body
                if a & 128:
                    return json.loads(data.decode("utf-8", "replace"))

    def _frame(self, op: int, p: bytes) -> None:
        m = os.urandom(4)
        n = len(p)
        size = bytes([128 | n]) if n < 126 else bytes([254]) + struct.pack(">H", n) if n < 65536 else bytes([255]) + struct.pack(">Q", n)
        self.s.sendall(bytes([128 | op]) + size + m + bytes(c ^ m[i % 4] for i, c in enumerate(p)))

    def send(self, obj: dict) -> None:
        self._frame(1, json.dumps(obj).encode())

    def close(self) -> None:
        try:
            self.s.close()
        except OSError:
            pass


def _close_left(port_file: Path) -> None:
    """A window from a Hands that was killed (its terminal was closed, say) still holds the profile: a new one couldn't start."""
    try:
        port, at = port_file.read_text().split()[:2]
        ws = WS(f"ws://127.0.0.1:{int(port)}{at}")
    except (OSError, ValueError, BrowserGone):
        return                                                # the usual case: there is none
    try:
        ws.s.settimeout(3)
        ws.send({"id": 1, "method": "Browser.close"})
        for _ in range(50):
            ws.recv()
    except (OSError, ValueError, BrowserGone):
        pass                                                  # it's gone
    finally:
        ws.close()
    time.sleep(.5)


class Browser:
    def __init__(self, start: str = "about:blank", headless: bool = False, profile: Optional[Path] = None):
        exe = installed()
        if not exe:
            raise BrowserGone("Hands needs Chrome, Edge, Brave or Chromium on this computer for jobs on the web.")
        self.dir = Path(profile or config.home() / "hands" / "browser")
        self.dir.mkdir(parents=True, exist_ok=True)
        port_file = self.dir / "DevToolsActivePort"
        _close_left(port_file)
        try:
            port_file.unlink()
        except OSError:
            pass
        args = [exe, f"--user-data-dir={self.dir}", "--remote-debugging-port=0", "--no-first-run", "--no-default-browser-check", "--disable-sync",
                "--disable-session-crashed-bubble", "--hide-crash-restore-bubble", "--disable-features=Translate,MediaRouter", "--window-size=1180,860"]
        if headless:
            args.append("--headless=new")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            args.append("--no-sandbox")                       # Chrome refuses to start for the root user without it
        self.ws: Optional[WS] = None
        self.dialog: Optional[dict] = None
        self.last: Dict = {"items": [], "url": "", "title": ""}
        self.n, self.tab, self.scroll_to = 0, "", 0
        self.may = lambda url: True                           # may it go to this address at home? (the job says)
        kw = {"creationflags": 0x00000200} if os.name == "nt" else {"start_new_session": True}
        try:
            self.p = subprocess.Popen(args + ["about:blank"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
        except OSError as e:
            raise BrowserGone(f"The browser couldn't start: {e.strerror or e}") from None
        try:
            for _ in range(300):
                try:
                    lines = port_file.read_text().split()
                    if len(lines) >= 2:
                        break
                except OSError:
                    pass
                if self.p.poll() is not None and not port_file.exists() and self.p.returncode:
                    raise BrowserGone("The browser closed right after it started.")
                time.sleep(.1)
            else:
                raise BrowserGone("The browser didn't answer. Close its Hands window if one is still open, then try again.")
            self.port = int(lines[0])
            self._attach()
            self.call("Browser.setDownloadBehavior", _soft=True, behavior="deny")
            if start != "about:blank":
                self.open(start)
        except BaseException:
            self.close()
            raise

    # the connection

    def _tabs(self) -> List[dict]:
        try:
            with config.local_open(f"http://127.0.0.1:{self.port}/json", timeout=10) as r:
                tabs = json.load(r)
        except (OSError, ValueError):
            raise BrowserGone("The browser window was closed.") from None
        return [t for t in tabs if t.get("type") == "page" and not str(t.get("url", "")).startswith(("devtools:", "chrome-extension:"))]

    def _attach(self, tab: Optional[dict] = None) -> None:
        for _ in range(50):
            if tab:
                break
            tab = next(iter(self._tabs()), None)
            time.sleep(.1)
        if not tab:
            raise BrowserGone("The browser has no window open.")
        if self.ws:
            self.ws.close()
        self.ws, self.tab, self.dialog = WS(tab["webSocketDebuggerUrl"]), tab["id"], None
        self.call("Page.enable")
        self.call("Runtime.enable")

    def call(self, method: str, _soft: bool = False, **params) -> dict:
        if not self.ws:
            raise BrowserGone("The browser window was closed.")
        self.n += 1
        me = self.n
        try:
            self.ws.send({"id": me, "method": method, "params": params})
            while True:
                r = self.ws.recv()
                if r.get("method") == "Page.javascriptDialogOpening":
                    self.dialog = r["params"]                # the page asks something: everything else waits until it's answered
                    if method not in ("Page.handleJavaScriptDialog", "Page.enable"):
                        return {}
                elif r.get("method") == "Page.javascriptDialogClosed":
                    self.dialog = None
                elif r.get("id") == me:
                    if "error" in r and not _soft:
                        raise RuntimeError(r["error"].get("message") or "the browser said no")
                    return r.get("result", {})
        except (socket.timeout, TimeoutError):
            raise BrowserGone("The page stopped answering.") from None
        except OSError:
            raise BrowserGone("The browser window was closed.") from None

    def js(self, code: str):
        for _ in range(4):
            if self.dialog:
                return None
            try:
                return self.call("Runtime.evaluate", expression=code, returnByValue=True, userGesture=True).get("result", {}).get("value")
            except RuntimeError:                             # the page was just changing
                time.sleep(.3)
        return None

    def settle(self, most: float = 12) -> None:
        """Wait until the page has loaded and stopped changing (or `most` seconds)."""
        end, last, still = time.time() + most, None, 0
        time.sleep(.25)
        while time.time() < end and not self.dialog:
            now = self.js("document.readyState + ' ' + (document.body ? document.body.innerText.length + ' ' + document.querySelectorAll('a,button,input').length : 0)")
            still = still + 1 if now == last and str(now).startswith("complete") else 0
            if still >= 2:
                break
            last = now
            time.sleep(.2)

    def _not_home(self) -> None:
        """A click or a redirect led to this computer or the home network, and the job didn't name it: away from there."""
        url = "" if self.dialog else str(self.js("location.href") or "")
        if url.startswith("http") and not self.may(url) and leads_home(url):
            self.call("Page.navigate", _soft=True, url="about:blank")
            self.settle(3)
            raise RuntimeError(AT_HOME)

    def _newest(self) -> None:
        """A click that opened a new tab: go on there."""
        tabs = self._tabs()
        new = [t for t in tabs if t["id"] not in self.known]
        if new:
            self._attach(new[0])
        elif self.tab not in [t["id"] for t in tabs]:
            self._attach(tabs[0] if tabs else None)

    # looking

    def look(self) -> str:
        if self.dialog:
            d = self.dialog
            yes = d.get("type") != "alert"
            self.last = dict(self.last, items=[{"n": 1, "kind": "button", "name": "OK", "dialog": True}] + ([{"n": 2, "kind": "button", "name": "Cancel", "dialog": False}] if yes else []))
            return f'The page asks: "{str(d.get("message"))[:500]}"\n[1] button "OK"' + ('\n[2] button "Cancel"' if yes else "")
        got = self.js(SNAP % json.dumps(SECRET.pattern))
        self.last = json.loads(got) if got else {"items": [], "url": "", "title": "", "y": 0, "h": 0, "all": 0}
        lines, room, self.more, start, row = [], ROOM, False, self.scroll_to, 0
        hidden = 0
        for it in self.last["items"]:
            if it.get("y", 0) + 4 < start:
                hidden += 1
                continue
            line = self._line(it)
            if room - len(line) < 0:
                self.more = True
                self.next_y = it.get("y", 0)
                break
            room -= len(line) + 1
            if row and it.get("r") == row:
                lines[-1] += " | " + line.strip()
            else:
                lines.append(line)
            row = it.get("r") or 0
        head = f'Web page: {self.last["title"] or "(no title)"}  ({site(self.last["url"]) or "empty page"})'
        if hidden:
            head += "\n(the top of the page is above: scroll up)"
        return head + "\n" + ("\n".join(lines) or "(nothing on this page)") + ("\n(there is more of this page: scroll down)" if self.more else "")

    @staticmethod
    def _line(it: dict) -> str:
        if it["kind"] == "text":
            return ("## " if it.get("h") else "   ") + it["name"][:600]
        v = f' = "{it["value"]}"' if it.get("value") not in (None, "") else (" (the person fills this in)" if it.get("secret") else " (empty)" if it["kind"] == "box" else "")
        o = " choices: " + ", ".join(it["options"]) if it.get("options") else ""
        return f'[{it["n"]}] {it["kind"]} "{it["name"]}"{v}{o}'

    shots = True

    def shot(self) -> Optional[bytes]:
        """A small picture of the page, for the person to follow along (it stays on this computer). None when there's none."""
        if not self.shots or self.dialog or not self.ws:
            return None
        try:
            if self.js("document.hidden") is not False:           # (a window that's put away can't be photographed)
                return None
            self.ws.s.settimeout(6)
            got = self.call("Page.captureScreenshot", _soft=True, format="jpeg", quality=60, optimizeForSpeed=True)
            return base64.b64decode(got["data"]) if got.get("data") else None
        except (BrowserGone, ValueError):
            self.shots = False                                    # it goes on without pictures
            return None
        finally:
            if self.ws:
                self.ws.s.settimeout(40)

    def item(self, n) -> Optional[dict]:
        return next((i for i in self.last["items"] if i.get("n") == n), None)

    def named(self, name: str) -> List[dict]:
        return [i for i in self.last["items"] if i.get("n") and i["name"].lower() == name.lower()]

    def where(self, n: int) -> Optional[dict]:
        """Where on the screen a thing is (for the hand), after bringing it into view."""
        if self.dialog or not self.item(n):
            return None
        return self.js(f"(()=>{{const e=__tlavEls[{int(n) - 1}];if(!e||!e.isConnected)return null;e.scrollIntoView({{block:'center',inline:'nearest',behavior:'instant'}});"
                       "const r=e.getBoundingClientRect(),x=Math.min(Math.max(r.left+r.width/2,2),innerWidth-2),y=Math.min(Math.max(r.top+r.height/2,2),innerHeight-2);"
                       "return {x,y,vw:innerWidth,vh:innerHeight,sx:screenX+(outerWidth-innerWidth)/2+x,sy:screenY+(outerHeight-innerHeight)-(outerWidth-innerWidth)/2+y,d:devicePixelRatio};})()")

    # doing

    def click(self, n: int) -> None:
        it = self.item(n)
        if self.dialog:
            self.call("Page.handleJavaScriptDialog", accept=bool(it and it.get("dialog")))
            self.dialog = None
            return self.settle()
        self.known = {t["id"] for t in self._tabs()}
        at = self.where(n)
        if not at:
            raise RuntimeError("that isn't on the page any more")
        hit = self.js(f"(()=>{{const e=__tlavEls[{int(n) - 1}];let t=document.elementFromPoint({at['x']},{at['y']});while(t&&t.shadowRoot){{const u=t.shadowRoot.elementFromPoint({at['x']},{at['y']});if(!u||u===t)break;t=u;}}"
                      "for(let x=t;x;x=x.parentNode||x.host)if(x===e)return true;return false;})()")
        if hit:                                               # a real click, as a mouse makes it
            for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
                self.call("Input.dispatchMouseEvent", type=kind, x=at["x"], y=at["y"], button="none" if kind == "mouseMoved" else "left", clickCount=0 if kind == "mouseMoved" else 1)
        else:
            self.js(f"__tlavEls[{int(n) - 1}].click()")
        self.scroll_to = 0 if (it or {}).get("kind") in ("link", "button") else self.scroll_to
        self.settle()
        if not self.dialog:
            self._newest()
            self._not_home()

    def type(self, n: int, text: str) -> str:
        it = self.item(n)
        e = f"__tlavEls[{int(n) - 1}]"
        if it["kind"] == "choice":
            got = self.js(f"(()=>{{const e={e},w={json.dumps(text)}.trim().toLowerCase(),t=o=>o.text.trim().toLowerCase();const o=[...e.options].find(o=>t(o)===w)||[...e.options].find(o=>w&&t(o).includes(w));"
                          "if(!o)return null;e.value=o.value;e.dispatchEvent(new Event('input',{bubbles:true}));e.dispatchEvent(new Event('change',{bubbles:true}));return o.text.trim();})()")
            self.settle(4)
            return f"chosen: {got}" if got else f"there is no '{text}' to choose there"
        self.where(n)
        self.js(f"(()=>{{const e={e};e.focus();if(e.select)e.select();else{{const r=document.createRange();r.selectNodeContents(e);const s=getSelection();s.removeAllRanges();s.addRange(r);}}}})()")
        if text:
            self.call("Input.insertText", text=text)
        else:
            self.js("document.execCommand('delete')")
        now = self.js(f"(()=>{{const e={e};return e.isContentEditable?e.innerText:e.value;}})()")
        if text and (now is None or text.split("\n")[0][:40] not in str(now)):     # some boxes take a value only this way (dates, numbers)
            self.js(f"(()=>{{const e={e},d=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(e),'value');if(d&&d.set)d.set.call(e,{json.dumps(text)});e.dispatchEvent(new Event('input',{{bubbles:true}}));e.dispatchEvent(new Event('change',{{bubbles:true}}));}})()")
            now = self.js(f"{e}.value")
        self.settle(2)
        return "typed" if text and now else "emptied" if not text else "that box didn't take it"

    def press(self, key: str) -> bool:
        k = {"enter": ("Enter", 13, "\r"), "return": ("Enter", 13, "\r"), "tab": ("Tab", 9, ""), "esc": ("Escape", 27, ""), "escape": ("Escape", 27, ""), "up": ("ArrowUp", 38, ""),
             "down": ("ArrowDown", 40, ""), "home": ("Home", 36, ""), "end": ("End", 35, ""), "pageup": ("PageUp", 33, ""), "pagedown": ("PageDown", 34, "")}.get(key.lower().replace(" ", ""))
        if not k:
            return False
        self.known = {t["id"] for t in self._tabs()}
        for kind in ("keyDown", "keyUp"):
            self.call("Input.dispatchKeyEvent", type=kind, key=k[0], code=k[0], windowsVirtualKeyCode=k[1], **({"text": k[2]} if k[2] and kind == "keyDown" else {}))
        if k[0] == "Enter":
            self.scroll_to = 0
        self.settle()
        if not self.dialog:
            self._newest()
            self._not_home()
        return True

    def scroll(self, how: str) -> str:
        if "up" in how.lower() or "top" in how.lower():
            self.scroll_to = 0
            return "back at the top"
        if not getattr(self, "more", False):
            return "that was all of the page"
        self.scroll_to = max(self.next_y, self.scroll_to + 1)
        self.js(f"scrollTo(0,{int(self.scroll_to)})")
        self.settle(3)
        return "further down the page"

    def open(self, url: str) -> str:
        url = address(url)
        if not self.may(url) and leads_home(url):
            raise RuntimeError(AT_HOME)
        r = self.call("Page.navigate", _soft=True, url=url)
        self.scroll_to = 0
        self.settle()
        self._not_home()
        return f"that page couldn't be opened ({r['errorText']})" if r.get("errorText") else ""

    def back(self) -> None:
        h = self.call("Page.getNavigationHistory")
        i = h.get("currentIndex", 0)
        if i > 0 and not h["entries"][i - 1]["url"].startswith("about:"):
            self.call("Page.navigateToHistoryEntry", entryId=h["entries"][i - 1]["id"])
        self.scroll_to = 0
        self.settle()
        self._not_home()

    def close(self) -> None:
        try:
            if self.ws and self.p.poll() is None:
                self.ws.s.settimeout(3)
                self.call("Browser.close", _soft=True)       # the polite way: nothing to restore next time
        except (BrowserGone, RuntimeError):
            pass
        if self.ws:
            self.ws.close()
            self.ws = None
        for how in ("wait", "terminate", "kill"):
            if how != "wait":
                getattr(self.p, how)()
            try:
                self.p.wait(4)
                break
            except subprocess.TimeoutExpired:
                continue


def address(text: str) -> str:
    """What the AI wrote as an address: web pages only (no files, no scripts)."""
    s = text.strip().strip("\"'<>`").split()[0] if text.strip() else ""
    if not re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", s) or re.match(r"[\w.-]+:\d+(/|$)", s):
        s = "https://" + s
    u = urllib.parse.urlsplit(s)
    if u.scheme not in ("http", "https") or not u.hostname or "@" in u.netloc or "." not in u.hostname and u.hostname != "localhost":
        raise RuntimeError("that isn't a web address")
    return s


AT_HOME = "that address is this computer or your home network, and the job doesn't name it, so Hands doesn't go there"


def at_home(url: str) -> bool:
    """This computer or the network around it (a router, a printer, Tlav's own pages), as the address says."""
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").rstrip(".")
    except ValueError:
        return True
    if not host:
        return False
    if ":" in host:
        return not is_public(host)
    try:
        return not is_public(socket.inet_ntoa(socket.inet_aton(host)))      # (also the odd ways to write one: 2130706433, 127.1)
    except (OSError, UnicodeError):
        return "." not in host or host.endswith(_LOCAL_NAMES)


def leads_home(url: str) -> bool:
    """Also a public-looking name that stands for this computer or a device at home."""
    if at_home(url):
        return True
    host, got = urllib.parse.urlsplit(url).hostname, []

    def ask():
        try:
            got.extend(a[4][0] for a in socket.getaddrinfo(host, 80, proto=socket.IPPROTO_TCP))
        except (OSError, UnicodeError):
            pass                                              # (behind some company networks only the browser can look names up)
    t = threading.Thread(target=ask, daemon=True)
    t.start()
    t.join(3)
    return any(not is_public(ip) for ip in list(got))


def search_address(words: str) -> str:
    return "https://duckduckgo.com/html/?q=" + urllib.parse.quote_plus(words.strip()[:300])
