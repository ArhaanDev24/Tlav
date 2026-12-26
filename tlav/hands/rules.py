"""What is risky. Code decides, never the AI, and anything it doesn't recognise is risky.

Only a short list of things may happen alone in Auto; a button in a language Tlav doesn't know is asked about, not guessed.
"""
import re
from typing import Optional
from urllib.parse import parse_qs, urlsplit

# words that make a button or link risky whatever else it says
RISKY = re.compile(
    r"\b(buy|pay|order|place|checkout|check out|purchase|send|submit|post|publish|reply|share|delete|remove|erase|empty|clear|reset|install|uninstall|"
    r"download|save|apply|confirm|agree|accept|allow|enable|sign|log ?(in|out|off|on)|unsubscribe|subscribe|cancel|close|deactivate|transfer|donate|bid|book|"
    r"reserve|upload|overwrite|replace|discard|quit|exit|continue|proceed|finish|start|join|leave|block|report|follow|vote|rate|call|invite|ok|yes)\b", re.I)
# the few buttons that only look around
LOOKING = re.compile(
    r"^\W*(search|find|go to page \d+|next( page)?|previous( page)?|prev|back|more|show more|load more|see more|read more|show all|details|menu|open menu|close menu|filter|sort|"
    r"reject( all)?|decline( all)?|no,? thanks|not now|necessary only|only necessary|refuse( all)?|skip|expand|collapse|"
    r"add to (basket|cart|bag)|view (basket|cart|bag)|\d+|[<>«»‹›×+-]|"
    r"suche?n?|weiter|zurück|ablehnen|alle ablehnen|rechercher|suivant|précédent|refuser|tout refuser|buscar|siguiente|anterior|rechazar( todo)?|"
    r"cerca|avanti|indietro|rifiuta|zoeken|volgende|vorige|weigeren)\W*$", re.I)
# addresses that do something just by being opened
ACTS = re.compile(r"(delete|remove|log-?_?out|sign-?_?out|unsubscribe|confirm|checkout|purchase|order|pay|cancel|activate|verify)(?=[/?=&#._-]|$)", re.I)
SECRET = re.compile(r"pass(word|code|phrase)|passwort|mot de passe|contraseñ|senha|\bpin\b|\bcvv\b|\bcvc\b|security code|card ?number|kartennummer|\biban\b|account number|"
                    r"\bssn\b|social security|one[- ]time|\botp\b|2fa", re.I)
FREE_KEYS = re.compile(r"(?i)^(tab|esc|escape|page ?(up|down)|up|down|home|end)$")
LOOKS = ("list", "find", "read", "same", "scroll", "back", "done", "ask", "search")


def secret(item: Optional[dict]) -> bool:
    """A box Hands never reads or types into: passwords, card numbers, codes."""
    return bool(item) and (item.get("secret") or item.get("kind") == "password box" or
                           item.get("kind") == "box" and bool(SECRET.search(item.get("name") or "")))


def site(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def same_site(a: str, b: str) -> bool:
    """shop.example.com and example.com belong together; example.com and example.org don't."""
    x, y = site(a), site(b)
    return bool(x) and bool(y) and (x == y or x.endswith("." + y) or y.endswith("." + x))


def named(job: str, url: str) -> bool:
    """Did the person's own words name this site?"""
    host = site(url)
    if not host:
        return False
    text = job.lower()
    main = host.split(".")[-2] if host.count(".") else host
    return host in text or len(main) >= 4 and bool(re.search(rf"(?<![\w-]){re.escape(main)}(?![\w-])", text))


def risk(verb: str, args: list, item: Optional[dict] = None, job: str = "", here: str = "", exists: bool = False) -> str:
    """'' when Auto may do it alone, otherwise the reason the person is asked."""
    if verb in LOOKS or verb == "make folder":
        return ""
    if verb in ("move", "copy"):
        return ""                                       # never over another file, and Undo takes it back
    if verb in ("write", "add"):
        return "changing a file you already have" if exists else ""
    if verb == "trash":
        return "deleting"
    if verb == "open":
        return "" if named(job, args[0]) or same_site(args[0], here) else "going to a site you didn't name"
    if verb == "press":
        if FREE_KEYS.match(args[0]):
            return ""
        return "" if args[0].lower() in ("enter", "return") and item and item.get("search") else "Enter can send what was typed"
    if verb in ("type", "choose"):
        return "" if item and item["kind"] in ("box", "choice") else "filling in something unusual"
    if verb == "click" and item:
        name, kind = item.get("name") or "", item["kind"]
        if kind == "link":
            to = unwrap(item.get("href") or "")
            if not to.startswith(("http://", "https://")):
                return "" if LOOKING.match(name) and (not to or to.startswith(("javascript:", "#"))) else f'the link "{name}"'
            u = urlsplit(to)
            if ACTS.search(u.path + "?" + u.query) and not same_page(to, here):
                return f'the link "{name}"'
            return "" if same_site(to, here) or named(job, to) else f"going to another site ({site(to)})"
        if kind in ("box", "choice", "tick box", "option"):
            return "" if not RISKY.search(name) or kind in ("box", "choice") else f'"{name}"'
        if item.get("search") or LOOKING.match(name):
            return ""
        return f'the button "{name}"' if name else "a button without a name"
    return "something Hands doesn't know"


def unwrap(url: str) -> str:
    """A search page's link leads somewhere else: the place it really goes to."""
    u = urlsplit(url)
    if (u.hostname or "").endswith("duckduckgo.com") and u.path.startswith("/l/"):
        return (parse_qs(u.query).get("uddg") or [url])[0]
    return url


def same_page(a: str, b: str) -> bool:
    return a.split("#")[0] == b.split("#")[0]
