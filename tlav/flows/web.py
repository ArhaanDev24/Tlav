"""The steps that use the web: read a page, ask a web service, and send messages (Telegram, Discord, Slack).

The person sets where something goes. A value from a page, a file or an AI can fill in a part of an address after the
site's name, but never the site; and a key is only ever sent to the address it was made for.
"""

import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from . import store, values
from .checks import Said
from .steps import KINDS, Again, Asks, Ctx, Done, Kind, StepError, field

TELEGRAM = "https://api.telegram.org"
DISCORD = re.compile(r"^https://(?:[a-z]+\.)?discord(?:app)?\.com/api/webhooks/\d+/[\w-]+$")
SLACK = re.compile(r"^https://hooks\.slack\.com/services/[\w/]+$")
MOST = 2_000_000
_SENT = [("done", "Yes, it's there"), ("again", "No, send it"), ("stop", "Stop this run")]


# ------------------------------------------------------------------ addresses

def fixed_site(setting: Any) -> Optional[str]:
    """Why an address can't be used, before it's filled in: the site must be typed by the person."""
    parts = [setting] if isinstance(setting, str) or values.is_ref(setting) else list(setting or [])
    if not parts:
        return None
    if not isinstance(parts[0], str):
        return "The address must begin with the site's name, typed by you. Values can only stand after it."
    if len(parts) > 1 and not re.match(r"^\s*(https?://)?[^/\s]+\.[^/\s]+/", parts[0]) and not re.match(r"^\s*https?://[^/\s]+/", parts[0]):
        return "Values can only stand after the site's name, like https://example.com/search?q= and then the value."
    return None


def address(c: Ctx, key: str = "url") -> str:
    """The filled-in address. What came from a value is written so that it stays one part of it."""
    s = c.raw.get(key) if c.raw else c.set.get(key)
    if isinstance(s, list) and any(values.is_ref(p) for p in s):
        return "".join(p if isinstance(p, str) else urllib.parse.quote(values.as_text(c.look(p)).strip()[:500], safe="") for p in s).strip()
    return c.text(key, "The address is empty.").strip()


class Maybe(StepError):
    """It was sent, but no answer came: it may have arrived."""


def call(url: str, data: Optional[bytes] = None, headers: Optional[dict] = None, home: bool = False, hops: int = 0, timeout: float = 30) -> Tuple[int, bytes, str]:
    """(code, answer, kind of answer). Nothing is sent on to another address: a key must not travel."""
    import http.client
    from .. import online
    site = online._site(url)
    try:
        if home:                                      # a program on the person's own network, which they ticked themselves
            if urllib.parse.urlsplit(url).scheme not in ("http", "https") or not urllib.parse.urlsplit(url).hostname:
                raise StepError("The address must start with http:// or https://")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), online._NoRedirect)
            r = opener.open(urllib.request.Request(url, data, dict({"User-Agent": online.AGENT}, **(headers or {}))), timeout=timeout)
        else:
            if online.allowed() is not True:
                raise StepError(online.OFF)
            r, _at = online._open(url, headers, data, timeout, hops)
        with r:
            import time
            body, cut = online._body(r, MOST, time.time() + 60)
            if cut:
                raise StepError(f"{site} answered with more than Tlav takes (2 MB).")
            return r.status, body, r.headers.get_content_type() if r.headers.get("Content-Type") else ""
    except urllib.error.HTTPError as e:
        try:
            said = e.read(3000)
        except Exception:  # noqa: BLE001 - the code alone says enough
            said = b""
        return e.code, said, ""
    except online.OnlineError as e:
        raise (StepError(f"{site} sends Tlav on to another address. Use that address itself.") if "sending Tlav on" in str(e) else StepError(str(e))) from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, online.OnlineError):
            raise StepError(str(e.reason)) from None
        raise Again(online._net_words(e.reason, site)) from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        raise (Again if data is None else Maybe)(online._net_words(e, site)) from None      # (it was on its way already)


def _plain(b: bytes) -> str:
    return " ".join(re.sub(r"<[^>]*>", " ", b.decode("utf-8", "replace")).split())[:200]


def _no(code: int, body: bytes, who: str) -> StepError:
    say = _plain(body)
    if code in (401, 403):
        return StepError(f"{who} doesn't accept the key ({code}). {say}".strip())
    if code == 429 or code >= 500:
        return Again(f"{who} can't take it right now ({code}). {say}".strip())
    return StepError(f"{who} said no ({code}). {say}".strip())


# ------------------------------------------------------------------ pages and services

class ReadPage(Kind):
    id, group, name, icon, web = "page", "Web", "Read a page", "globe", True
    about = "Opens a public web page and gives its text."
    files = ()
    fields = [field("url", "Web page", "text", help_="For example: https://example.com/news")]
    gives = {"text": "its text", "title": "its title", "url": "its address"}

    def problem(self, s):
        return super().problem(s) or fixed_site(s.get("url"))

    def run(self, c, intent):
        from .. import online
        if online.allowed() is not True:
            raise StepError(online.OFF)
        try:
            got = online.read(address(c))
        except online.OnlineError as e:
            raise Again(str(e)) from None
        said = [Said(True, f"The page has text ({len(got['text'].split()):,} words)")]
        if got["cut"]:
            said = [Said(False, "The page is so long that only its beginning was read", "text")]
        return Done({"text": got["text"], "title": got["title"], "url": got["url"]}, said=said)


def dig(data: Any, path: str) -> Any:
    """A value deep in an answer: price, or data.items.0.name"""
    for k in [p for p in re.split(r"[.\[\]]+", path.strip()) if p]:
        if isinstance(data, dict) and k in data:
            data = data[k]
        elif isinstance(data, list) and k.lstrip("-").isdigit() and -len(data) <= int(k) < len(data):
            data = data[int(k)]
        else:
            return None
    return data


class Service(Kind):
    id, group, name, icon, acts, web = "service", "Web", "Ask a web service", "plug", True, True
    about = "Calls a web service (an API) and takes values out of its answer."
    files = ()
    fields = [field("url", "Address", "text", help_="For example: https://api.example.com/v1/rates"),
              field("how", "What to do", "choice", options=[["get", "Ask (GET)"], ["post", "Send (POST)"]], default="get"),
              field("body", "What to send", "columns", need=False), field("key", "Key", "key", need=False, help_="Only sent to this address. It's kept apart, never in the workflow."),
              field("header", "The key goes into", "text", need=False, default="Authorization: Bearer", help_="As the service's help pages say it, for example X-Api-Key"),
              field("take", "Values to take out", "takes", need=False), field("home", "It's on my own network", "yes", need=False, default=False)]

    def gives_for(self, s):
        got = {str(t["name"]).strip(): str(t["name"]).strip() for t in s.get("take") or [] if isinstance(t, dict) and str(t.get("name") or "").strip()}
        return dict(got, answer="the whole answer")

    def problem(self, s):
        for t in s.get("take") or []:
            if not isinstance(t, dict) or not str(t.get("name") or "").strip() or not str(t.get("path") or "").strip():
                return "A value to take out isn't complete."
        if s.get("key") and str(s["key"]) not in store.keys():
            return "Its key isn't there any more. Pick one."
        u = s.get("url")
        if s.get("key") and isinstance(u, (str, list)) and not s.get("home") and str(u if isinstance(u, str) else u[0] if u else "").strip().lower().startswith("http://"):
            return "A key must not go over http://, where others can read it. Use https://"
        return super().problem(s) or fixed_site(u)

    def _req(self, c: Ctx) -> Tuple[str, Optional[bytes]]:
        url = address(c)
        body = {str(x["name"]).strip(): x.get("value") for x in c.set.get("body") or [] if str(x.get("name") or "").strip()}
        return url, json.dumps(body, ensure_ascii=False, default=str).encode() if c.set.get("how") == "post" else None

    def prepare(self, c):
        url, body = self._req(c)
        return {"url": url, "post": body is not None, "id": hashlib.sha256(f"{c.began}{url}".encode() + (body or b"")).hexdigest()[:32]}

    def says(self, i):
        return f"{'Send this to' if i['post'] else 'Ask'} {urllib.parse.urlsplit(i['url']).hostname}"

    def run(self, c, i):
        url, body = self._req(c)
        head = {"Accept": "application/json, text/plain;q=0.9, */*;q=0.5"}
        if body is not None:
            head.update({"Content-Type": "application/json", "Idempotency-Key": i["id"]})        # (services that know it never do it twice)
        name = values.as_text(c.set.get("key"))
        if name:
            key = store.keys().get(name)
            if not key:
                raise StepError("Its key isn't there any more.")
            where, _, word = (c.text("header").strip() or "Authorization: Bearer").partition(":")
            if not re.match(r"^[A-Za-z0-9-]+$", where.strip()) or re.search(r"[\r\n]", word + key):
                raise StepError("\u201cThe key goes into\u201d must look like X-Api-Key, or Authorization: Bearer")
            head[where.strip()] = (word.strip() + " " + key).strip()
        c.point("before")
        try:
            code, got, _k = call(url, body, head, home=c.set.get("home") is True, hops=0 if name or body is not None else 5)
        except Maybe:
            return self.recover(c, i)
        c.point("sent")
        who = urllib.parse.urlsplit(url).hostname or "The service"
        if not 200 <= code < 300:
            raise _no(code, got, who)
        text = got.decode("utf-8", "replace")
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            data = None
        out: Dict[str, Any] = {"answer": data if isinstance(data, list) else text}
        said = [Said(True, f"{who} answered ({code})")]
        takes = c.set.get("take") or []
        if takes and data is None:
            return Done(out, said=[Said(False, f"{who} didn't answer with data (JSON), so nothing can be taken out")])
        for t in takes:
            n = str(t["name"]).strip()
            v = dig(data, str(t["path"]))
            out[n] = v if v is not None else ""
            said.append(Said(v is not None and v != "", f"{n} is in the answer" if v not in (None, "") else f"{n} isn't in the answer (looked for {t['path']})", n))
        return Done(out, said=said)

    def recover(self, c, i):
        if not i.get("post"):
            return None
        raise Asks("unsure", f"Tlav sent something to {urllib.parse.urlsplit(i['url']).hostname} and got no answer, so it can't know if it arrived. Please look there. Did it?", _SENT, {"answer": ""})


# ------------------------------------------------------------------ messages

class Message(Kind):
    group, icon, acts, web = "Messages", "chat", True, True
    files = ()
    gives = {"text": "the text"}
    room, where = 4000, ""

    def _text(self, c: Ctx) -> str:
        s = c.text("text", "The message is empty.").strip()
        return s if len(s) <= self.room else s[:self.room - 2].rstrip() + " \u2026"

    def prepare(self, c):
        self.ready(c)
        return {"text": self._text(c)}

    def ready(self, c: Ctx) -> None:
        pass

    def says(self, i):
        return f"Send to {self.where}: \u201c{i['text'][:160]}{chr(8230) if len(i['text']) > 160 else ''}\u201d"

    def send(self, c: Ctx, text: str) -> None:
        raise NotImplementedError

    def run(self, c, i):
        c.point("before")
        try:
            self.send(c, i["text"])
        except Maybe:
            return self.recover(c, i)
        c.point("sent")
        short = len(c.text("text").strip()) > self.room
        return Done({"text": i["text"], "_show": {"text": i["text"][:600]}}, said=[Said(True, f"{self.where} took it" + (", shortened (it was too long)" if short else ""))])

    def recover(self, c, i):
        raise Asks("unsure", f"Tlav sent a message to {self.where} and got no answer, so it can't know if it arrived. Please look there. Did it?", _SENT, {"text": i["text"]})


class Telegram(Message):
    id, name, where, room = "telegram", "Telegram", "Telegram", 4000
    about = "Sends you a message on Telegram."
    fields = [field("text", "Message", "long"), field("to", "Telegram", "telegram", need=False)]

    def problem(self, s):
        return super().problem(s) or (None if store.keys().get("telegram_chat") else "Telegram isn't connected yet.")

    def send(self, c, text):
        chat = store.keys().get("telegram_chat")
        if not chat:
            raise StepError("Telegram isn't connected yet.")
        telegram("sendMessage", {"chat_id": int(chat), "text": text, "link_preview_options": {"is_disabled": True}})


class Hook(Message):
    ok: Any = None

    def ready(self, c):
        if not self.ok.match(store.keys().get(values.as_text(c.set.get("key"))) or ""):
            raise StepError(f"The {self.where} address isn't there, or isn't one from {self.where}.")

    def problem(self, s):
        if s.get("key") and not self.ok.match(store.keys().get(str(s["key"])) or ""):
            return f"That isn't an address from {self.where}, or it isn't there any more."
        return super().problem(s)

    def body(self, text: str) -> dict:
        raise NotImplementedError

    def send(self, c, text):
        self.ready(c)
        code, got, _k = call(store.keys()[values.as_text(c.set["key"])], json.dumps(self.body(text), ensure_ascii=False).encode(), {"Content-Type": "application/json"})
        if not 200 <= code < 300:
            raise _no(code, got, self.where)


class Discord(Hook):
    id, name, where, room, ok = "discord", "Discord", "Discord", 1900, DISCORD
    about = "Sends a message into a Discord channel."
    fields = [field("text", "Message", "long"), field("key", "Channel", "key", help_="In Discord: the channel's settings, Integrations, Webhooks, Copy address.")]

    def body(self, text):
        return {"content": text, "allowed_mentions": {"parse": []}}             # (a text from a web page can't ring everybody)


class Slack(Hook):
    id, name, where, room, ok = "slack", "Slack", "Slack", 3500, SLACK
    about = "Sends a message into a Slack channel."
    fields = [field("text", "Message", "long"), field("key", "Channel", "key", help_="In Slack: make an \u201cIncoming Webhook\u201d for the channel and copy its address.")]

    def body(self, text):
        return {"text": text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")}


class TelegramStart(Kind):
    id, group, name, icon, start, web = "telegram_start", "Starts", "Telegram message", "chat", True, True
    about = "Starts when you write to your own Telegram bot."
    files = ()
    fields = [field("word", "Only if it begins with", "text", need=False, help_="Good when several workflows listen. For example: note"), field("to", "Telegram", "telegram", need=False)]
    gives = {"text": "your message"}

    def problem(self, s):
        return super().problem(s) or (None if store.keys().get("telegram_chat") else "Telegram isn't connected yet.")

    def run(self, c, intent):
        t = values.as_text(c.given.get("text"))
        return Done({"text": t}, said=[Said(bool(t.strip()), "You wrote it" if t.strip() else "The message is empty")])


def telegram(what: str, body: dict, token: str = "", timeout: float = 30) -> Any:
    token = token or store.keys().get("telegram", "")
    if not re.match(r"^\d{5,20}:[\w-]{20,80}$", token):
        raise StepError("That isn't a Telegram bot token. It looks like 123456789:ABC\u2026")
    try:
        code, got, _k = call(f"{TELEGRAM}/bot{token}/{what}", json.dumps(body, ensure_ascii=False).encode(), {"Content-Type": "application/json"}, timeout=timeout)
    except StepError as e:
        raise type(e)(str(e).replace(token, "\u2026")) from None                 # (a token never stands in a message or a log)
    try:
        data = json.loads(got)
    except ValueError:
        data = {}
    if code != 200 or not isinstance(data, dict) or data.get("ok") is not True:
        why = str(data.get("description") or "") if isinstance(data, dict) else ""
        if code in (401, 404):
            raise StepError("Telegram doesn't know this bot token (any more).")
        if code == 409:
            raise Again("Another program is reading this bot's messages. Give Tlav a bot of its own.")
        raise _no(code, why.encode(), "Telegram")
    return data.get("result")


for _k in (ReadPage, Service, Telegram, Discord, Slack, TelegramStart):
    KINDS[_k.id] = _k()


# ------------------------------------------------------------------ talking with the person's own Telegram chat

def _mark(res: dict) -> str:
    return hashlib.sha256(f"{res['step']}|{res['path']}|{res['question']['words']}".encode()).hexdigest()[:8]


class Bot:
    """Joins the person's chat, brings them the questions, and takes their answers and messages. Only from that one chat."""

    def __init__(self, eng, flows, tell=lambda e: None):
        self.eng, self.flows, self.tell = eng, flows, tell
        self.code, self.trouble, self.name, self.wrong = "", "", "", 0

    def state(self) -> dict:
        k = store.keys()
        return {"connected": bool(k.get("telegram_chat")), "bot": self.name or k.get("telegram_name", ""), "code": self.code, "trouble": self.trouble}

    def connect(self, token: str) -> dict:
        import secrets
        got = telegram("getMe", {}, token.strip())
        self.name = str((got or {}).get("username") or "")
        store.save_key("telegram", token.strip())
        store.save_key("telegram_name", self.name)
        store.save_key("telegram_chat", None)
        self.eng.runs.unsee("telegram")                             # (another bot counts its messages anew)
        self.code, self.trouble, self.wrong = f"{secrets.randbelow(10 ** 6):06d}", "", 0
        return self.state()

    def forget(self) -> None:
        for k in ("telegram", "telegram_name", "telegram_chat"):
            store.save_key(k, None)
        self.code = self.name = self.trouble = ""

    def needed(self) -> bool:
        k = store.keys()
        if not k.get("telegram"):
            return False
        return bool(self.code) or bool(k.get("telegram_chat")) and (bool(self.eng.runs.waiting_for_you()) or any(s["kind"] == "telegram_start" for f in self.flows() for s in f["steps"]))

    def once(self, wait: int = 25) -> None:
        """Bring the open questions, then listen for a while."""
        if store.keys().get("telegram_chat"):
            self._bring()
        last = int(self.eng.runs.seen("telegram", "last") or 0)
        got = telegram("getUpdates", {"offset": last + 1, "timeout": wait, "allowed_updates": ["message", "callback_query"]}, timeout=wait + 15)
        self.trouble = ""
        for u in got or []:
            if isinstance(u, dict) and isinstance(u.get("update_id"), int):
                if u["update_id"] > last:
                    self._one(u)
                    last = u["update_id"]
                    self.eng.runs.saw("telegram", "last", str(last), self.eng.now())

    def _bring(self) -> None:
        chat = int(store.keys()["telegram_chat"])
        for r, res in self.eng.runs.waiting_for_you():
            key = f"{r['id']}:{res['step']}:{res['path']}:{res['question']['words'][:60]}"
            if r["trying"] or self.eng.runs.seen("telegram", key):
                continue
            q, mark = res["question"], _mark(res)
            rows: List[list] = []
            for n, x in enumerate(q.get("suggest") or []):
                rows.append([{"text": f"It's {x}"[:60], "callback_data": f"{r['id']}|{n}|s|{mark}"}])
            for x in q["choices"]:
                if x["id"] != "enter":
                    rows.append([{"text": x["words"], "callback_data": f"{r['id']}|{x['id']}|c|{mark}"}])
            telegram("sendMessage", {"chat_id": chat, "text": f"{r['name']}\n\n{q['words']}"[:3900], "reply_markup": {"inline_keyboard": rows}})
            self.eng.runs.saw("telegram", key, "asked", self.eng.now())

    def _one(self, u: dict) -> None:
        from .engine import Refused
        m, cb = u.get("message"), u.get("callback_query")
        chat = store.keys().get("telegram_chat", "")
        if isinstance(cb, dict):
            frm = str(((cb.get("message") or {}).get("chat") or {}).get("id") or "")
            say = "That didn't work."
            if chat and frm == chat:
                say = self._press(str(cb.get("data") or ""))
                try:
                    telegram("answerCallbackQuery", {"callback_query_id": cb.get("id"), "text": say[:190]})
                    telegram("editMessageReplyMarkup", {"chat_id": int(chat), "message_id": cb["message"]["message_id"], "reply_markup": {"inline_keyboard": []}})
                except StepError:
                    pass
            return
        if not isinstance(m, dict) or (m.get("chat") or {}).get("type") != "private":
            return
        frm, text = str((m.get("chat") or {}).get("id") or ""), str(m.get("text") or "").strip()
        if self.code and text == self.code:
            store.save_key("telegram_chat", frm)
            self.code = ""
            telegram("sendMessage", {"chat_id": int(frm), "text": "Connected. Tlav Workflows on your computer can write to you here now."})
            self.tell({"what": "telegram"})
            return
        if self.code and re.match(r"^\d{6}$", text):                 # someone tries codes: no more of that
            self.wrong += 1
            if self.wrong >= 5:
                self.code, self.trouble = "", "Too many wrong codes came in. Connect it again."
                self.tell({"what": "telegram"})
        if not chat or frm != chat or not text:                    # (someone else found the bot)
            return
        for f in self.flows():
            s = next((s for s in f["steps"] if s["kind"] == "telegram_start"), None)
            if not s:
                continue
            word = values.plain(s["set"].get("word"))
            if word and not values.plain(text).startswith(word):
                continue
            if self.eng.runs.seen(f["id"], "telegram") == str(u["update_id"]):
                continue
            try:
                self.eng.begin(f, {"text": text[len(values.as_text(s["set"].get("word")).strip()):].strip() if word else text}, saw=("telegram", str(u["update_id"])))
            except Refused as e:
                telegram("sendMessage", {"chat_id": int(chat), "text": str(e)})

    def _press(self, data: str) -> str:
        p = data.split("|")
        if len(p) != 4 or not p[0].isdigit():
            return "That didn't work."
        for r, res in self.eng.runs.waiting_for_you():
            if r["id"] == int(p[0]) and _mark(res) == p[3]:            # (an old button must not answer a newer question)
                q, choice, value = res["question"], p[1], None
                if p[2] == "s":
                    some = q.get("suggest") or []
                    if not p[1].isdigit() or int(p[1]) >= len(some):
                        return "That didn't work."
                    choice, value = "enter", some[int(p[1])]
                try:
                    self.eng.answer(r["id"], res["step"], res["path"], choice, value)
                    return "Done."
                except ValueError as e:
                    return str(e)
        return "This question was answered already."
