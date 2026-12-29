"""Setup's calm screens: one question at a time, a small path that shows how far along it is, and choices made
with the arrow keys (typing a number or a word still works).

Only on a real terminal of a usable size. Everywhere else (pipes, old consoles, tiny windows, TLAV_PLAIN=1) the
callers use their plain questions, so nothing depends on this module.
"""

import os
import re
import shutil
import sys
import time
from typing import Callable, List, Optional

from . import ui

STEPS = ("Computer", "Purpose", "Model", "Download", "Ready")
WIDE = 76                       # the text column: long lines are tiring to read on a wide window

DARK = {"ink": 254, "text": 252, "soft": 248, "mute": 244, "line": 238, "ok": 108, "ok2": 65, "now": 209, "card": 236}
LIGHT = {"ink": 234, "text": 236, "soft": 240, "mute": 244, "line": 251, "ok": 65, "ok2": 65, "now": 166, "card": 254}
_palette = DARK
_flow: Optional["Flow"] = None


def paint(name: str, text: str, bold: bool = False, on_card: bool = False) -> str:
    if not ui.ON or not text:
        return text
    back = f";48;5;{_palette['card']}" if on_card else ""
    return f"\033[{'1;' if bold else ''}38;5;{_palette[name]}{back}m{text}\033[0m"


def size() -> tuple:
    s = shutil.get_terminal_size((80, 24))
    return s.columns, s.lines


def usable() -> bool:
    w, h = size()
    return ui.ON and not os.environ.get("TLAV_PLAIN") and w >= 60 and h >= 16


def has_keys() -> bool:
    """Can single keys be read here?"""
    try:
        if not usable() or not sys.stdin.isatty():
            return False
        if os.name == "nt":
            import msvcrt  # noqa: F401
        else:
            import termios
            termios.tcgetattr(sys.stdin.fileno())
        return True
    except Exception:  # noqa: BLE001 - no terminal behind it (or a stand-in in a test)
        return False


def flow() -> Optional["Flow"]:
    return _flow


# ------------------------------------------------------------------ keys

class Keys:
    """Reads one key at a time: "up", "down", "left", "right", "enter", "esc", "back", or the character."""
    ARROWS = {"A": "up", "B": "down", "C": "right", "D": "left"}
    WIN = {"H": "up", "P": "down", "K": "left", "M": "right"}

    def __enter__(self):
        self.old = None
        if os.name != "nt":
            import termios
            import tty
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)                       # Ctrl+C still works as always
        return self

    def __exit__(self, *_):
        if self.old is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def _byte(self, wait: float) -> Optional[bytes]:
        import select
        if not select.select([self.fd], [], [], wait)[0]:
            return None
        got = os.read(self.fd, 1)
        if not got:
            raise EOFError
        return got

    def read(self, wait: float = 0.25) -> Optional[str]:
        """The next key, or None when none came within `wait` seconds."""
        if os.name == "nt":
            import msvcrt
            end = time.time() + wait
            while not msvcrt.kbhit():
                if time.time() >= end:
                    return None
                time.sleep(0.02)
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                return self.WIN.get(msvcrt.getwch(), "")
            return self._name(ch)
        b = self._byte(wait)
        if b is None:
            return None
        if b == b"\x1b":
            return self._escape()
        n = 1 if b[0] < 0xC0 else 2 if b[0] < 0xE0 else 3 if b[0] < 0xF0 else 4       # one letter, however many bytes
        while len(b) < n:
            more = self._byte(0.1)
            if more is None:
                break
            b += more
        return self._name(b.decode("utf-8", "ignore"))

    @staticmethod
    def _name(ch: str) -> str:
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch in ("\x04", "\x1a"):
            raise EOFError
        return {"\r": "enter", "\n": "enter", "\x1b": "esc", "\x7f": "back", "\b": "back", "\t": "down"}.get(ch, ch)

    def _escape(self) -> str:
        """Esc alone, an arrow, or something the terminal says about itself (taken in and ignored)."""
        b = self._byte(0.06)
        if b is None:
            return "esc"
        self.said = b""
        if b in (b"[", b"O"):
            while True:
                c = self._byte(0.06)
                if c is None:
                    return ""
                self.said += c
                if 0x40 <= c[0] <= 0x7E:
                    return self.ARROWS.get(c.decode(), "") if len(self.said) == 1 or b";" in self.said else ""
        if b == b"]":
            while True:
                c = self._byte(0.06)
                if c is None or c == b"\x07" or self.said.endswith(b"\x1b"):
                    return "said"
                self.said += c
        return ""


def light_background(answer: str) -> Optional[bool]:
    """From a terminal's answer to "what is your background colour?" ("11;rgb:ffff/ffff/ffff")."""
    m = re.search(r"rgb:([0-9a-f]+)/([0-9a-f]+)/([0-9a-f]+)", answer, re.I)
    if not m:
        return None
    r, g, b = (int(x, 16) / (16 ** len(x) - 1) for x in m.groups())
    return 0.299 * r + 0.587 * g + 0.114 * b > 0.55


_asked = False


def _pick_palette() -> None:
    """Light greys can't be read on a white window (the Mac's Terminal is white by default): ask the terminal, once."""
    global _palette, _asked
    if _asked:
        return
    _asked = True
    light = None
    if has_keys() and os.name != "nt":
        try:
            with Keys() as k:
                sys.stdout.write("\033]11;?\007\033[c")       # its colour, then a question every terminal answers
                sys.stdout.flush()
                end = time.time() + 0.5
                while time.time() < end:
                    got = k.read(0.1)
                    if got == "said":
                        light = light_background(k.said.decode("ascii", "ignore"))
                    elif got == "" and k.said.endswith(b"c"):
                        break
        except (OSError, EOFError):
            pass
    if light is None:
        last = os.environ.get("COLORFGBG", "").split(";")[-1]
        light = last in ("7", "15")
    _palette = LIGHT if light else DARK


# ------------------------------------------------------------------ the page

def logo() -> List[str]:
    """The mark and the name, three lines tall (two pixels to a letter's height)."""
    rows = [[px == "#" for ch in "TLAV" for px in ui._LETTERS[ch][r] + "."] for r in range(5)] + [[False] * 24]
    mark = [paint("ink", "██") + ui.c(ui.ORANGE, "██"), paint("ink", "████"), "    "]
    out = []
    for i in range(3):
        top, low = rows[i * 2], rows[i * 2 + 1]
        out.append(mark[i] + "  " + paint("ink", "".join("█" if a and b else "▀" if a else "▄" if b else " " for a, b in zip(top, low)).rstrip()))
    return out


def meter(share: float, cells: int = 12, strong: bool = True, on_card: bool = False) -> str:
    """A thin bar without a gap where its two parts meet."""
    full = round(max(0.0, min(1.0, share)) * cells)
    return (paint("ok" if strong else "ok2", "━" * full, on_card=on_card)
            + paint("line" if not on_card else "mute", "─" * (cells - full), on_card=on_card))


def pad(text: str, n: int) -> str:
    return text + " " * max(0, n - ui.visible_len(text))


class Item:
    """One thing to choose. `about` and `right` make a second line, `bars` a third."""
    def __init__(self, title: str, about: str = "", right: str = "", tag: str = "", bars: Optional[list] = None,
                 group: str = "", facts: str = ""):
        self.facts = facts or right          # the right side where there's no room for bars, with what they say
        self.title, self.about, self.right, self.tag, self.bars, self.group = title, about, right, tag, bars or [], group

    def lines(self, chosen: bool, width: int, roomy: bool, bars: bool, single: bool) -> List[str]:
        w = width - 1                             # beside the edge
        # a coloured space, not a "▌": letters leave thin dark seams between rows in terminals with extra line
        # spacing, a background fills them. Everything on the card is one white, so it reads as one thing.
        edge = f"\033[48;5;{_palette['now']}m \033[0m" if chosen else " "

        def row(left: str, left_colour: str, right: str = "", right_colour: str = "mute", bold=False) -> str:
            room = w - 4 - (len(right) + 2 if right else 0)
            left = left if len(left) <= room else left[:max(1, room - 1)].rstrip() + "…" if room >= 14 or not right else ""
            gap = " " * max(0, w - 4 - len(left) - len(right))
            return edge + (paint("text", "  ", on_card=True) + paint(left_colour, left, bold, True)
                           + paint("text", gap, on_card=True) + paint(right_colour, right, on_card=True)
                           + paint("text", "  ", on_card=True) if chosen else
                           ("  " + paint(left_colour, left, bold) + gap + paint(right_colour, right)).rstrip())

        if single:
            about = "" if self.facts else self.about
            title = self.title.ljust(22) if about else self.title
            if self.facts:                         # a long list: the name, and its facts at the right
                right = self.facts + (f" · {self.tag}" if self.tag else "")
                if len(title) > w - 6 - len(right):                # the name matters more than how fast or marked it is
                    right = " · ".join(x for x in (self.facts.split(" · ")[0], self.tag.split(" · ")[0]) if x)
                title = title if len(title) <= w - 6 - len(right) else title[:w - 7 - len(right)].rstrip() + "…"
                gap = " " * max(2, w - 4 - len(title) - len(right))
                line = (paint("ink" if chosen else "soft", title, chosen, chosen) + paint("text", gap, on_card=chosen)
                        + paint("ink" if chosen else "ok2", right, on_card=chosen))
                return [edge + (paint("text", "  ", on_card=True) + line + paint("text", "  ", on_card=True) if chosen else "  " + line)]
            room = max(0, w - 4 - len(title))
            about = about if len(about) <= room else about[:max(0, room - 1)].rstrip() + "…"
            body = paint("ink" if chosen else "soft", title, chosen, chosen) + paint("ink" if chosen else "mute", about, on_card=chosen)
            return [edge + (paint("text", "  ", on_card=True) + body + paint("text", " " * max(0, w - 2 - len(title) - len(about)), on_card=True)
                            if chosen else "  " + body)]
        out = [row(self.title, "ink" if chosen else "soft", self.tag, "now", chosen)]
        if self.about or self.right:
            out.append(row(self.about, "ink" if chosen else "mute", self.right if bars and self.bars else self.facts, "ink" if chosen else "ok2"))
        if bars and self.bars:
            text = sep = ""
            for name, share in self.bars:
                text += paint("ink" if chosen else "mute", sep + name + " ", on_card=chosen) + meter(share, strong=chosen, on_card=chosen)
                sep = "    "
            out.append(edge + (paint("text", "  ", on_card=True) + text
                               + paint("text", " " * max(0, w - 2 - ui.visible_len(text)), on_card=True) if chosen else "  " + text))
        if roomy and chosen:
            blank = edge + paint("text", " " * w, on_card=True)
            out = [blank] + out + [blank]
        return out


class Flow:
    """The setup's page: the logo, the path, a title, and what the current step shows under it."""

    def __init__(self):
        self.step = STEPS[0]
        self.title = self.sub = ""
        self.notes: List[str] = []
        self.rows: List[tuple] = []           # facts under the title: [(name, value)]
        self.about = ""                       # this computer in a sentence
        self.finished = False

    def path(self) -> str:
        at = STEPS.index(self.step)
        out = []
        for i, name in enumerate(STEPS):
            if i < at or self.finished:
                out.append(paint("ok", "● ") + paint("soft", name))
            elif i == at:
                out.append(paint("now", "● ") + paint("ink", name, True))
            else:
                out.append(paint("line", "● ") + paint("mute", name))
        return paint("line", " ── " if size()[0] >= 68 else " ").join(out)

    def head(self, small: bool = False) -> List[str]:
        import textwrap
        w = min(size()[0] - 4, WIDE)
        out = ["", self.path(), ""] if small else [""] + logo() + ["", self.path(), "", ""]
        if self.title:
            out += [paint("ink", x, True) for x in textwrap.wrap(self.title, w)]
        if self.sub:
            out += [paint("mute", x) for x in textwrap.wrap(self.sub, w)]
        if self.rows:
            out += [""] + [paint("mute", k.ljust(12)) + paint("text", v) for k, v in self.rows]
        for n in self.notes:
            out += [""] + [paint("soft", x) for x in textwrap.wrap(n, w)]
        return out + [""]

    def stage(self, step: str, title: str = "", sub: str = "", notes: Optional[List[str]] = None) -> None:
        """A fresh page for this step. What runs next prints under it as usual."""
        self.step, self.title, self.sub, self.notes = step, title, sub, list(notes or [])
        self.rows = []
        self.draw()

    def draw(self) -> None:
        small = size()[1] < 30
        sys.stdout.write("\033[H\033[J" + "\n".join("  " + x if x else "" for x in self.head(small)) + "\n")
        sys.stdout.flush()


def begin() -> bool:
    """Start the calm pages (False: not here, the plain look is used). What was on the terminal scrolls up; none
    of it is lost."""
    global _flow
    if _flow:
        return True
    if not usable():
        return False
    _pick_palette()
    sys.stdout.write("\n" * (size()[1] - 1))
    _flow = Flow()
    if ui.animations_on():
        global _palette
        keep = _palette
        try:                                     # the logo comes up softly
            for g in ((236, 239, 243, 247, 251) if keep is DARK else (252, 249, 245, 241, 237)):
                _palette = dict(keep, ink=g)
                sys.stdout.write("\033[H\033[J" + "\n".join("  " + x for x in [""] + logo()) + "\n")
                sys.stdout.flush()
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            _palette = keep
    return True


def end() -> None:
    global _flow
    _flow = None


def sheet(title: str, sub: str = "", rows: Optional[List[tuple]] = None, notes: Optional[List[str]] = None, dot: str = "",
          tag: str = "") -> List[str]:
    """The same look for a command that shows something and is done (status, update): lines to print where the
    cursor is. rows: [(name, value)], a value may already carry colours. dot: the colour of a light before the title."""
    import textwrap
    _pick_palette()
    w = min(size()[0] - 4, WIDE)
    out = ["", paint("ink", "██") + ui.c(ui.ORANGE, "██") + "  " + (paint(dot, "● ") if dot else "") + paint("ink", title, True)
           + (paint("mute", "  " + tag) if tag else ""),
           paint("ink", "████") + ("  " + paint("mute", sub if len(sub) <= w - 6 else sub[:w - 7] + "…") if sub else "")]
    if rows:
        col = max(len(k) for k, _ in rows) + 3
        out.append("")
        for k, v in rows:
            if ui.visible_len(v) == len(v):
                first, *more = textwrap.wrap(v, max(20, w - col), break_long_words=False) or [""]
                out += [paint("mute", k.ljust(col)) + paint("text", first)] + [" " * col + paint("text", x) for x in more]
            else:
                out.append(paint("mute", k.ljust(col)) + v)
    for n in notes or []:
        out += [""] + [paint("mute", x) for x in textwrap.wrap(n, w)]
    return out + [""]


def show(lines: List[str]) -> None:
    print("\n".join("  " + x if x else "" for x in lines))


# ------------------------------------------------------------------ choosing

HINTS = "↑ ↓ choose    enter continue"


def _layout(items: List[Item], at: int, room: int, width: int, single: bool) -> List[str]:
    """The list in at most `room` lines: with air when there is space, tighter when there isn't, and only the part
    around the chosen one when even that is too long."""
    def build(roomy: bool, bars: bool, one_line: bool, gaps: bool):
        blocks, group = [], ""
        for i, it in enumerate(items):
            block = []
            if it.group and it.group != group:
                block += ([""] if blocks else []) + [paint("mute", "   " + it.group)]
                group = it.group
            elif gaps and blocks and not one_line:
                block.append("")
            blocks.append(block + it.lines(i == at, width, roomy, bars, one_line))
        return blocks

    tries = [(False, False, True, False)] if single else \
        [(True, True, False, True), (False, True, False, True), (False, False, False, True), (False, False, False, False),
         (False, False, True, False)]
    for t in tries:
        blocks = build(*t)
        if sum(map(len, blocks)) <= room:
            return [x for b in blocks for x in b]
    # still too long: a window that keeps the chosen one in sight
    lo = hi = at
    used = len(blocks[at]) + 2
    while True:
        grew = False
        for side in (1, -1):
            k = hi + 1 if side > 0 else lo - 1
            if 0 <= k < len(blocks) and used + len(blocks[k]) <= room:
                used += len(blocks[k])
                lo, hi, grew = min(lo, k), max(hi, k), True
        if not grew:
            break
    return ([paint("mute", f"   ↑ {lo} more")] if lo else [""]) + [x for b in blocks[lo:hi + 1] for x in b] \
        + ([paint("mute", f"   ↓ {len(blocks) - 1 - hi} more")] if hi < len(blocks) - 1 else [""])


def choose(items: List[Item], at: int = 0, back: bool = False, match: Optional[Callable[[str], Optional[int]]] = None,
           single: bool = False, title: str = "", above: Optional[List[str]] = None) -> Optional[int]:
    """The index picked with the arrow keys and Enter; a typed number (or a word `match` knows) moves there too.
    None: Esc, when `back` allows it. Ctrl+C leaves Tlav. Outside a flow it draws where the cursor is, with the lines
    of `above` over the question when there is room, and clears it all once something is chosen."""
    typed, typed_at, drawn, last = "", 0.0, 0, None
    out = sys.stdout
    page = _flow

    def frame() -> List[str]:
        w, h = size()
        width = min(w - 4, WIDE)
        head = []
        if page:
            head = page.head(small=h < 30)
            foot = 3
            least = len(items) if single else len(items) * 3
            if len(head) + least + foot > h - 1:
                head = page.head(small=True)
        elif title:
            _pick_palette()
            head = ["", paint("ink", title, True), ""]
            if above and len(above) + len(head) + len(items) * (1 if single else 3) + 4 <= h:
                head = above + head[1:]
        hint = HINTS + ("    esc back" if back else "") + (f"    {typed}" if typed and not typed.isdecimal() else "")
        return head + _layout(items, at, max(3, h - 1 - len(head) - 3), width, single) + ["", paint("mute", hint)]

    def draw() -> None:
        nonlocal drawn
        lines = ["  " + x if x else "" for x in frame()]
        start = "\033[H" if page else (f"\033[{drawn}A" if drawn else "")
        out.write(start + "".join("\r" + x + "\033[K\n" for x in lines) + "\033[J")
        out.flush()
        drawn = len(lines)

    def leave() -> None:
        if page:
            page.draw()
        elif drawn:
            out.write(f"\033[{drawn}A\r\033[J")
            out.flush()

    out.write("\033[?25l")
    try:
        with Keys() as keys:
            while True:
                now = (size(), at, typed)
                if now != last:
                    draw()
                    last = now
                k = keys.read()
                if typed and k is None and time.time() - typed_at > 1.5:
                    typed = ""
                if not k:
                    continue
                if k in ("up", "left"):
                    at, typed = (at - 1) % len(items), ""
                elif k in ("down", "right"):
                    at, typed = (at + 1) % len(items), ""
                elif k == "enter":
                    leave()
                    return at
                elif k == "esc" and back:
                    leave()
                    return None
                elif k == "back":
                    typed = typed[:-1]
                elif len(k) == 1 and k.isprintable():
                    if time.time() - typed_at > 1.5:
                        typed = ""
                    typed, typed_at = (typed + k).lstrip().lower(), time.time()
                    if typed.isdecimal():
                        if not 1 <= int(typed) <= len(items):
                            typed = k if k != "0" else ""
                        if typed and 1 <= int(typed) <= len(items):
                            at = int(typed) - 1
                    elif match:
                        hit = match(typed)
                        at = hit if hit is not None else at
    except (KeyboardInterrupt, EOFError):
        leave()
        print("  " + paint("mute", "Stopped. Type tlav any time to carry on."))
        sys.exit(0)
    finally:
        out.write("\033[?25h")
        out.flush()


def yes_no(question: str, default: str = "y", sub: str = "", yes: str = "Yes", no: str = "No",
           notes: Optional[List[str]] = None, above: Optional[List[str]] = None) -> bool:
    """A yes/no question on its own page of the flow; y and n work too, and Esc means no."""
    page = _flow
    if page:
        page.title, page.sub, page.notes = question, sub, list(notes or [])

    def by_letter(t: str) -> Optional[int]:
        return 0 if t[-1:] == "y" else 1 if t[-1:] == "n" else None
    got = choose([Item(yes), Item(no)], 0 if default == "y" else 1, back=True, match=by_letter, single=True,
                 title="" if page else question, above=above)
    return got == 0
