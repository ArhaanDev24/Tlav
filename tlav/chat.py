"""Tlav chat: a terminal chat for the model Tlav set up.

Streams answers, shows speed after each reply, keeps conversations on disk,
trims old turns to fit the model's context and lets Ctrl+C stop an answer
without leaving the chat. Standard library only.
"""

import functools
import json
import os
import re
import shutil
import signal
import threading
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import config, loops, season, server, skills

# ------------------------------------------------------------------ look

from .ui import ON as _COLOR   # one decision for all of Tlav (plain text where the console can't do codes)


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _COLOR else s


# A real grey rather than the terminal's "faint" style, which many terminals (Windows Terminal
# especially) draw at half brightness: the chat looked washed out.
dim = lambda s: _c("38;5;246", s)    # noqa: E731  quiet details
soft = lambda s: _c("38;5;250", s)   # noqa: E731  secondary text that should still read easily
bold = lambda s: _c("1", s)          # noqa: E731
white = lambda s: _c("1;38;5;255", s)  # noqa: E731
accent = lambda s: _c("38;5;209", s)  # noqa: E731  Tlav orange
green = lambda s: _c("38;5;114", s)  # noqa: E731
ANSWER = "\033[38;5;255m"            # the model's words: bright and crisp
THINK = "\033[38;5;246m"

# Every /command: (name, what goes after it, what it does). /help, the list that "/" opens and Tab all use it.
COMMANDS = [
    ("search", "WORDS", "look something up on the web, with links to the pages used"),
    ("read", "ADDRESS [QUESTION]", "open one web page and answer from it"),
    ("skills", "", "ways of working you use by name: /writing, /code, /summarise, and your own"),
    ("file", "PATH", "give it a file: PDF, Word, Excel, PowerPoint, text, code, CSV (or a picture)"),
    ("new", "", "start a fresh conversation"),
    ("retry", "", "ask your last question again"),
    ("copy", "", "copy the last answer"),
    ("save", "[NAME]", "save this conversation"),
    ("load", "NAME", "open a saved conversation (/load last = the previous one)"),
    ("list", "", "list saved conversations"),
    ("export", "[PATH]", "write this conversation to a Markdown file"),
    ("models", "", "switch to another downloaded model"),
    ("think", "[on|off]", "let the model reason before answering (slower, smarter)"),
    ("thoughts", "[on|off]", "show or hide the reasoning text itself"),
    ("system", "TEXT", "set how the assistant should behave (empty: clear)"),
    ("temp", "X", "creativity, 0 = precise, 1 = creative"),
    ("context", "", "how full the model's memory is"),
    ("compact", "", "turn the older part of this chat into a short summary (frees memory)"),
    ("undo", "", "take back the last /compact"),
    ("stats", "", "speed, memory and model details"),
    ("web", "", "open the browser chat"),
    ("help", "", "everything you can type"),
    ("stop", "", "stop the model and quit"),
    ("exit", "", "quit (the model keeps running in the background)"),
]
GROUPS = [("Ask with more", ("skills", "search", "read", "file")),
          ("This chat", ("new", "retry", "copy", "save", "load", "list", "export")),
          ("The model", ("models", "think", "thoughts", "system", "temp")),
          ("Its memory", ("context", "compact", "undo", "stats")),
          ("Leave", ("web", "stop", "exit"))]


def help_text(temp: float = 0.7, width: int = 100) -> str:
    """What /help shows: every command by what it is for."""
    import textwrap
    about = {n: (arg, what) for n, arg, what in COMMANDS}
    small = width < 80                         # a narrow window: the descriptions get the room
    col = 12 if small else 27
    out = []

    def row(left: str, extra: str, what: str) -> None:
        lines = textwrap.wrap(what, max(16, width - 5 - col)) or [""]
        gap = col - len(left) - len(extra)
        out.append("    " + accent(left) + dim(extra) + " " * max(1, gap) + soft(lines[0]))
        out.extend(" " * (4 + col) + soft(x) for x in lines[1:])

    for title, names in GROUPS:
        out.append("  " + white(title))
        for n in names:
            arg, what = about[n]
            row(f"/{n}", f" {arg}" if arg and not small else "", what + (f" (now {temp:g})" if n == "temp" else ""))
        out.append("")
    out.append("  " + white("Keys"))
    for k, v in (("/", "pick a command from a list (Tab finishes one you started)"),
                 ('"""', "start and end a message with several lines"), ("Ctrl+C", "stop an answer"), ("Ctrl+D", "quit")):
        row(k, "", v)
    out.append("")
    for t in ("Only /search, /read and, once you allow it, /tlav go online.",
              "Outside the chat: tlav help, tlav update, tlav remove (deletes models), tlav uninstall"):
        out += ["  " + dim(x) for x in textwrap.wrap(t, max(16, width - 3))]
    return "\n".join(out)


CHARS_PER_TOKEN = 3.5


# What Tlav says while the model gets going: a nod to the old machines it runs on.
VERBS = [
    "Defragmenting the C: drive", "Blowing dust out of the fan", "Waiting for the dial-up handshake",
    "Rewinding the cassette with a pencil", "Inserting disk 2 of 7", "Warming up the CRT",
    "Pressing any key", "Turning it off and on again", "Blowing on the cartridge",
    "Degaussing the monitor", "Spinning up the 5,400 RPM drive", "Feeding the punch cards",
    "Consulting the BIOS", "Counting to 640K", "Checking the turbo button",
    "Calibrating the ball mouse", "Untangling the printer cable", "Paging to swap, sorry",
    "Waiting for the screensaver to finish", "Adjusting the rabbit ears", "Rebooting the hamster wheel",
    "Asking the paperclip for help", "Compiling, go make some tea", "Tlaving",
]


def wide(ch: str) -> bool:
    """Chinese, Japanese and Korean letters and most emoji take two columns."""
    return ch > "\u1100" and unicodedata.east_asian_width(ch) in "WF"


def cells(s: str) -> int:
    """How many columns of the terminal a text takes."""
    if s.isascii():
        return len(s)
    return sum(0 if unicodedata.combining(c) or c in "\u200b\u200d\ufe0f" else 2 if wide(c) else 1 for c in s)


def fits(s: str, room: int) -> int:
    """How many letters of `s` go into `room` columns."""
    n = 0
    for i, c in enumerate(s):
        n += cells(c)
        if n > room:
            return i
    return len(s)


def table_lines(rows: List[str], room: int) -> List[str]:
    """A Markdown table with its columns lined up, long cells wrapped so it fits the window. What isn't a
    whole table (no line under the header) comes back as it was."""
    split = lambda r: [re.sub(r"\*\*|(?<!`)`(?!`)", "", c).replace("\\|", "|").replace("<br>", " ").strip()       # noqa: E731
                       for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))]
    under = split(rows[1]) if len(rows) > 1 else []
    if not under or not all(re.fullmatch(r":?-+:?", c) for c in under):
        return [r[:room] for r in rows]
    data = [split(rows[0])] + [split(r) for r in rows[2:]]
    n = max(len(r) for r in data)
    data = [r + [""] * (n - len(r)) for r in data]
    want = [max(1, max(cells(r[i]) for r in data)) for i in range(n)]
    avail = max(n * 4, room - 3 * (n - 1))
    while sum(want) > avail:                        # the widest column gives way first
        k = want.index(max(want))
        want[k] -= 1
    right = [i < len(under) and under[i].endswith(":") and not under[i].startswith(":") for i in range(n)]

    def wrap(t: str, w: int) -> List[str]:
        lines, cur = [], ""
        for word in t.split():
            if cur and cells(cur) + 1 + cells(word) > w:
                lines.append(cur)
                cur = ""
            cur = f"{cur} {word}" if cur else word
            while cells(cur) > w:
                k = max(1, fits(cur, w))
                lines.append(cur[:k])
                cur = cur[k:]
        return lines + [cur] if cur or not lines else lines

    out = []
    for r, row in enumerate(data):
        parts = [wrap(c, want[i]) for i, c in enumerate(row)]
        for k in range(max(len(p) for p in parts)):
            line = []
            for i, p in enumerate(parts):
                t = p[k] if k < len(p) else ""
                pad = " " * (want[i] - cells(t))
                line.append((white(t) if r == 0 and t else _c("38;5;255", t) if t else "") + pad if not right[i]
                            else pad + (white(t) if r == 0 else _c("38;5;255", t)))
            out.append(dim(" │ ").join(line).rstrip())
        if r == 0:
            out.append(dim("─┼─".join("─" * w for w in want)))
    return out


def width() -> int:
    return max(20, shutil.get_terminal_size((100, 24)).columns)


def note(text: str, indent: str = "  ") -> None:
    """A quiet line from Tlav, broken between words (never inside them) and kept under its indent."""
    import textwrap
    text = text.strip()
    lines = [text] if not _COLOR else textwrap.wrap(text, width() - 1 - len(indent), break_long_words=False, break_on_hyphens=False)
    for x in lines or [""]:
        print(indent + dim(x))


def short_path(p) -> str:
    """~/.tlav/chats/x.json rather than the whole way there."""
    try:
        return "~" + os.sep + str(Path(p).relative_to(Path.home()))
    except ValueError:
        return str(p)


class Mark:
    """The Tlav square, animated while the model answers.

    The logo is a dark square with an orange top-right quarter; here that quarter moves
    corner to corner (top-right, bottom-right, bottom-left, top-left).

    1. Waiting: a header line at the top left shows the moving square, an old-computer
       phrase that changes every few seconds, and the seconds elapsed.
    2. Writing: the header settles into "■ Tlav" and the square follows the last
       character like a pen until the answer is done.

    Only on real terminals; plain output stays plain.
    """
    FRAMES = "▝▗▖▘"

    def __init__(self, enabled: bool = _COLOR, interval: float = 0.14, verb_every: float = 2.8,
                 verbs: Optional[List[str]] = None):
        import random
        import threading
        self.on = enabled
        self.interval = interval
        self.verb_every = verb_every
        self.verbs = list(verbs or VERBS + (season.VERBS if season.christmas() else []))
        random.shuffle(self.verbs)
        self.lock = threading.Lock()
        self.i = 0
        self.writing = False
        self.t0 = time.time()
        self.col = 0          # cursor column, so Tlav wraps lines itself (keeps the indent,
        self.word = ""        # never splits a word, leaves a column for the moving square)
        self.style = None
        self.width = max(20, shutil.get_terminal_size((80, 24)).columns)
        self.thought_chunks = 0
        self.rows = shutil.get_terminal_size((80, 24)).lines
        self.live = True          # live tokens/s on the bottom row while writing
        self.status_on = False
        self.resized = False
        self.tokens = 0
        self.real, self.real_tps = 0, 0.0        # the engine's own count and speed, when it tells them
        self.write_t0 = 0.0
        self.markdown = True     # show **bold**, `code` and headings as styles, not symbols
        self.bold = self.code = self.heading = self.star = False
        self.bol, self.head = True, ""       # at a line's start: what is held until it says what the line is
        self.hang = 2                        # where a wrapped line goes on (under a bullet's text)
        self.table: List[str] = []           # a table's rows, drawn together when it ends
        self.fence = self.lang = self.chead = self.quote = self.prev = ""       # inside a code block
        self.cbol, self.comment, self.inset = True, False, 0
        self.t_bold = self.t_code = False   # the style already on screen (vs. still in the pending word)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True) if enabled else None

    def _frame(self) -> str:
        # the pen's colour code resets the terminal, so put the text style back right after it
        return accent(self.FRAMES[self.i % 4]) + self._restore()

    def _restore(self) -> str:
        """The style the text on screen is in right now (base colour, bold, code)."""
        if self.fence:
            return self._code_colour()
        base = ANSWER if self.style is None else THINK
        return ("\033[0m" + base + ("\033[1m" if self.t_bold else "")
                + ("\033[38;5;180m" if self.t_code else "")) if (self.on and _COLOR) else ""

    def verb(self) -> str:
        return self.verbs[int((time.time() - self.t0) / self.verb_every) % len(self.verbs)]

    def _header(self) -> str:
        secs = int(time.time() - self.t0)
        extra = (f"  {secs}s" if secs else "") + (f" · thinking, {self.thought_chunks} tokens"
                                                    if self.thought_chunks else "")
        verb = self.verb() + "…"
        room = self.width - 1 - 4                # never wrap the status line, or \r can't redraw it
        if len(verb) > room:
            verb, extra = verb[: max(1, room - 1)] + "…", ""
        elif len(verb) + len(extra) > room:
            extra = extra[: room - len(verb)]
        from .ui import shimmer
        return ("\r\033[K  " + accent(self.FRAMES[self.i % 4]) + " " + shimmer(verb, self.i, "\033[38;5;250m")
                + dim(extra))

    def thought(self, text: str) -> None:
        """Reasoning text arrived: count it on the status line instead of printing it."""
        if not self.on:
            return
        with self.lock:
            self.thought_chunks += 1
            if not self.writing:
                sys.stdout.write(self._header())
                sys.stdout.flush()

    def _run(self):
        last_status = 0.0
        while not self._stop.wait(self.interval):
            with self.lock:
                self.i += 1
                if self.resized:
                    self._on_resize()
                sys.stdout.write("\b" + self._frame() if self.writing else self._header())
                if self.status_on and time.time() - last_status >= 1.0:
                    last_status = time.time()
                    self._draw_status()
                sys.stdout.flush()

    # -- live speed on a status line pinned to the bottom row while the answer is written
    def counted(self, n: int, tps: float) -> None:
        """The engine's own count and speed so far: what the finished answer will say too."""
        self.real, self.real_tps = n, tps
        if not self.writing:
            self.thought_chunks = n if self.thought_chunks else 0

    def count(self, n: int = 1) -> None:
        """One more token of the answer arrived."""
        self.tokens += n

    def _status_text(self) -> str:
        secs = max(0.0, time.time() - (self.write_t0 or time.time()))
        tps = self.real_tps or (self.tokens / secs if secs >= 0.5 else 0.0)
        return f"  {self.real or self.tokens} tokens · {tps:.1f} tokens/s · {int(secs)}s" + "   Ctrl+C stops"

    def _draw_status(self) -> None:
        # save the cursor, write on the reserved last row, come back: the answer is not disturbed
        text = self._status_text()[: self.width - 1]
        # the speed is the number people watch: Tlav orange, the rest quiet grey
        m = re.search(r"[0-9.]+ tokens/s", text)
        shown = dim(text[:m.start()]) + accent(m.group()) + dim(text[m.end():]) if m else dim(text)
        sys.stdout.write(f"\0337\033[{self.rows};1H\033[2K" + shown + "\0338")

    def _status_begin(self) -> None:
        if self.rows < 6:
            return
        # make sure the cursor is not on the last row, then keep that row out of the scrolling area
        sys.stdout.write("\n\033[1A" + f"\0337\033[1;{self.rows - 1}r\0338")
        self.status_on = True
        self._draw_status()

    def _status_end(self) -> None:
        if not self.status_on:
            return
        self.status_on = False
        sys.stdout.write(f"\0337\033[r\033[{self.rows};1H\033[2K\0338")

    def start(self, prefix: str = "  ") -> None:
        self.t0 = time.time()
        if not self.on:
            sys.stdout.write(prefix)
            sys.stdout.flush()
            return
        sys.stdout.write(self._header())
        sys.stdout.flush()
        # follow window resizes: the reserved status row and the wrap width depend on the size
        self._old_winch = None
        if hasattr(signal, "SIGWINCH") and threading.current_thread() is threading.main_thread():
            self._old_winch = signal.signal(signal.SIGWINCH, lambda *a: setattr(self, "resized", True))
        if self._thread:
            self._thread.start()

    def _on_resize(self) -> None:
        """The window changed size: move the status row and re-wrap at the new width."""
        self.resized = False
        size = shutil.get_terminal_size((self.width, self.rows))
        old = self.rows
        self.width, self.rows = max(20, size.columns), size.lines
        if self.status_on:
            # wipe the status where it was, release the old region, reserve the new last row
            sys.stdout.write(f"\0337\033[{old};1H\033[2K\033[r\0338")
            if self.rows >= 6:
                sys.stdout.write(f"\0337\033[1;{self.rows - 1}r\0338")
                self._draw_status()
            else:
                self.status_on = False

    # Markdown inside a word is kept as invisible markers until the word is printed, so the
    # wrapping math only counts letters people actually see.
    MARKS = {"\x01": "\033[1m", "\x02": "\033[22m", "\x03": "\033[38;5;180m", "\x04": "", "\x05": "\033[38;5;209m", "\x06": ""}

    @classmethod
    def _visible(cls, s: str) -> str:
        return "".join(ch for ch in s if ch not in cls.MARKS)

    def _ansi(self, s: str) -> str:
        base = ANSWER if self.style is None else THINK      # leaving `code` goes back to the text colour
        out = []
        for ch in s:
            if ch == "\x01":
                self.t_bold = True
            elif ch == "\x02":
                self.t_bold = False
            elif ch == "\x03":
                self.t_code = True
            elif ch == "\x04":
                self.t_code = False
            if ch in self.MARKS:
                ch = (base if ch in "\x04\x06" else self.MARKS[ch]) if _COLOR else ""
            out.append(ch)
        return "".join(out)

    def _new_line(self) -> str:
        """The rest of a wrapped line starts under the text of its bullet, not under the bullet."""
        self.col = min(self.hang, self.limit // 2)
        return "\n" + " " * self.col

    def _word_out(self) -> str:
        """Print the pending word, moving to a new indented line first if it doesn't fit."""
        w, self.word = self.word, ""
        if not w:
            return ""
        limit = self.limit
        out = []
        n = cells(self._visible(w))
        if self.col + n > limit and self.col > self.hang:
            out.append(self._new_line())
        if n > limit - self.col:            # a word longer than a whole line: cut it (plain)
            w = self._visible(w)
            while cells(w) > limit - self.col:
                cut = max(1, fits(w, limit - self.col))
                out.append(self._paint(w[:cut]) + self._new_line())
                w = w[cut:]
            n = cells(w)
        out.append(self._paint(self._ansi(w)))
        self.col += n
        return "".join(out)

    @property
    def limit(self) -> int:
        # Text stops two columns before the edge: the square takes the next one, and it must
        # never sit in the very last column, where a backspace lands one column short.
        return self.width - 2

    def _paint(self, s: str) -> str:
        return self.style(s) if self.style else s

    def _flow(self, text: str) -> str:
        """Streamed text as it goes on screen: wrapped between words to the terminal's width with a
        2-space indent, Markdown as styles, code blocks in their own frame exactly as written, tables
        with their columns lined up. The start of each line is held back until it says what the line is."""
        out = []
        for ch in text:
            if ch == "\r":
                continue
            if self.fence:
                out.append(self._code(ch))
            elif not self.markdown or self.style is not None:
                out.append(self._inline(ch))
            elif self.bol:
                self.head += ch
                out.append(self._line_start(ch))
            else:
                out.append(self._inline(ch))
        return "".join(out)

    def _line_start(self, ch: str) -> str:
        s = self.head.lstrip(" ")
        if ch != "\n":
            if not s:
                return ""
            k = s[0]
            if k == "|" or (k in "`~" and s[:3] == (k * 3)[:len(s[:3])]):
                return ""                          # a table's row, or a code block's fence: the whole line first
            if k in "-*_+>" and set(s) <= {k, " "}:
                return ""                          # a line across the page, or a bullet
            return self._release()
        line, inset, self.head = s[:-1].rstrip(), len(self.head) - len(s), ""
        if line.startswith("|") and line.count("|") > 1:
            self.table.append(line)
            return ""
        out = self._table_out()
        m = re.match(r"(`{3,}|~{3,})\s*([^\s`]*)[^`]*$", line)
        if m:
            self.fence, self.lang = m.group(1), m.group(2).strip("{}.").lower()
            self.inset = inset                              # in a list the whole block is moved right
            self.cbol, self.chead, self.quote, self.comment, self.prev = True, "", "", False, ""
            self.col = 2
            return out + dim("╭─" + (f" {self.lang}" if self.lang else "")) + self._restore() + "\n  "
        if re.fullmatch(r"([-*_])( ?\1){2,}", line):
            return out + dim("─" * min(40, self.limit - 2)) + self._restore() + "\n  "
        self.head = line
        return out + (self._release() if line else "") + self._inline("\n")

    def _release(self) -> str:
        """The held start of a line is ordinary text after all: print it."""
        out, head = self._table_out(), self.head
        self.head, self.bol = "", False
        m = re.match(r"( *)([-*+]) (?=.)", head, re.S)
        if m:                                       # a bullet; what wraps goes under its text
            self.word = " " * len(m.group(1)) + "\x05•\x06"
            out += self._word_out() + " "
            self.col += 1
            self.hang, head = self.col, head[m.end():]
        elif head[:1] == ">":
            self.word = "\x05▎\x06"
            out += self._word_out() + " "
            self.col += 1
            self.hang, head = self.col, head[1:].lstrip(" ")
        return out + "".join(self._inline(c) for c in head)

    def _inline(self, ch: str) -> str:
        out = ""
        if self.star:                   # a lone '*' before this character
            self.star = False
            if ch == "*" and not self.code:             # '**' toggles bold
                self.bold = not self.bold
                self.word += "\x01" if self.bold else "\x02"
                return ""
            self.word += "*"
        if ch == "*" and self.markdown and not self.code:
            self.star = True
        elif ch == "`" and self.markdown:
            self.code = not self.code
            self.word += "\x03" if self.code else "\x04"
        elif ch == "\n":
            if self.bold or self.code or self.heading:     # markdown never spans lines
                self.word += ("\x02" if self.bold or self.heading else "") + ("\x04" if self.code else "")
                self.bold = self.code = self.heading = False
            out = self._word_out() + "\n  "
            self.col, self.hang, self.bol, self.head = 2, 2, True, ""
        elif ch == " ":
            if self.markdown and self.word and self.col <= 2 and len(self.word) <= 6 and set(self.word) == {"#"}:
                self.word, self.heading = "\x01", True          # '## Heading' -> a bold line
                return ""
            numbered = self.col <= 6 and self.hang == 2 and re.fullmatch(r"\d{1,3}[.)]", self.word)
            out = self._word_out()
            if self.col < self.limit:
                out += " "
                self.col += 1
            if numbered:
                self.hang = self.col
        else:
            self.word += ch
            if wide(ch):                # Chinese, Japanese...: no spaces to wait for
                out = self._word_out()
        return out

    # -- code blocks: every character as the model wrote it, in a frame with the language's name
    HASH = {"py", "python", "python3", "sh", "bash", "shell", "zsh", "console", "rb", "ruby", "yaml", "yml", "toml", "r", "perl",
            "ps1", "powershell", "dockerfile", "makefile", "make", "conf", "ini", "nim", "elixir", "cmake"}
    PLAIN = {"", "text", "txt", "plain", "plaintext", "output", "csv", "log", "md", "markdown"}

    def _code_colour(self) -> str:
        if not _COLOR:
            return ""
        return "\033[0m\033[38;5;" + ("245m" if self.comment else "150m" if self.quote else "223m")

    def _code(self, ch: str) -> str:
        out = ""
        if self.cbol:
            self.chead += ch
            s = self.chead.lstrip(" ")
            k = self.fence[0]
            if ch == "\n" and len(s.strip()) >= len(self.fence) and set(s.strip()) == {k}:
                self.fence, self.bol, self.head, self.col, self.hang = "", True, "", 2, 2
                return dim("╰─") + self._restore() + "\n  "
            if ch != "\n" and (not s or set(s) == {k}):
                return ""
            text = self.chead[min(self.inset, len(self.chead) - len(s)):]
            self.chead, self.cbol = "", False
            out = dim("│ ") + self._code_colour()
            self.col = 4
        else:
            text = ch
        for c in text:
            if c == "\n":
                self.quote, self.comment, self.cbol, self.prev = "", False, True, ""
                out += "\n  "
                self.col = 2
                continue
            if self.lang not in self.PLAIN:
                out += self._lex(c)
            c = "    " if c == "\t" else c
            if self.col + cells(c) > self.limit:            # longer than the window: goes on under a dotted edge
                out += "\n  " + dim("┆ ") + self._code_colour()
                self.col = 4
            out += c
            self.col += cells(c)
            if self.quote == "end":
                self.quote = ""
                out += self._code_colour()
        return out

    def _lex(self, c: str) -> str:
        """Just enough to colour strings and comments while the code is still arriving."""
        was, prev, self.prev = (self.quote, self.comment), self.prev, c
        if self.comment:
            return ""
        if self.quote:
            if c == self.quote and prev != "\\":
                self.quote = "end"
            elif prev == "\\" and c == "\\":
                self.prev = ""
            return ""
        if c in "\"'" and not (c == "'" and prev.isalnum()):
            self.quote = c
        elif c == "#" and self.lang in self.HASH and (not prev or prev.isspace()):
            self.comment = True
        elif c == "/" and prev == "/" and self.lang not in self.HASH or c == "-" and prev == "-" and self.lang == "sql":
            self.comment = True
        return self._code_colour() if was != (self.quote, self.comment) else ""

    def _table_out(self, last: bool = False) -> str:
        rows, self.table = self.table, []
        if not rows:
            return ""
        lines = table_lines(rows, self.limit - 2)
        return ("\n  ".join(lines) + self._restore()) + ("" if last else "\n  ")

    def _finish(self) -> str:
        """Whatever was still held back when the answer ended."""
        out = ""
        if self.fence:
            closing = set(self.chead.strip()) == {self.fence[0]} and len(self.chead.strip()) >= len(self.fence)
            if self.cbol and self.chead.strip() and not closing:
                self.cbol = False
                text, self.chead = self.chead, ""
                self.col = 4
                out += dim("│ ") + self._code_colour() + text
            out += ("" if self.cbol else "\n  ") + dim("╰─")
            self.fence = ""
            return out
        line, self.head = self.head.strip(), self.head if self.head.strip() else ""
        if line.startswith("|") and line.count("|") > 1:
            self.table.append(line)
            self.head = ""
        if self.head:
            out += self._table_out() + self._release()
        else:
            out += self._table_out(last=True)
        if self.star:
            self.word += "*"
            self.star = False
        return out + self._word_out()

    def write(self, text: str, style=None) -> None:
        if not self.on:
            sys.stdout.write(style(text) if style else text)
            sys.stdout.flush()
            return
        with self.lock:
            out = ""
            if style is not self.style:     # finish the pending word in its own style
                out = self._finish() if self.style is None else self._word_out()
                self.style = style
                self.bol, self.hang = True, 2
                out += self._restore()
            if not self.writing:            # first words: the header settles into the logo
                self.writing = True
                self.col = 2
                self.write_t0 = time.time()
                sys.stdout.write(f"\r\033[K  {accent('■')} {white('Tlav')}\n")
                if self.live:
                    self._status_begin()
                sys.stdout.write("  " + self._restore())
            else:
                sys.stdout.write("\b \b")
            sys.stdout.write(out + self._flow(text) + self._frame())
            sys.stdout.flush()

    def aside(self, text: str) -> None:
        """A quiet line from Tlav in the middle of an answer; what comes after it starts on a new line."""
        if not self.on:
            sys.stdout.write(f"\n  ({text})\n  ")
            sys.stdout.flush()
            return
        with self.lock:
            fence, lang = self.fence, self.lang
            out = ("\b \b" if self.writing else "") + self._finish()
            self.bol, self.head, self.col, self.hang, self.word = True, "", 2, 2, ""
            self.bold = self.code = self.heading = self.star = self.t_bold = self.t_code = False
            room = self.width - 4
            out += "\n  " + dim(text if len(text) <= room else text[:room - 1] + "…") + "\n  "
            if fence:                                # still inside a code block: its frame opens again
                self.fence, self.lang, self.cbol, self.chead = fence, lang, True, ""
                self.quote, self.comment, self.prev = "", False, ""
                out += dim("╭─" + (f" {lang}" if lang else "")) + "\n  "
            sys.stdout.write(out + self._restore() + (self._frame() if self.writing else ""))
            sys.stdout.flush()

    def stop(self) -> None:
        if not self.on or self._stop.is_set():
            return
        self._stop.set()
        if getattr(self, "_old_winch", None) is not None and threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGWINCH, self._old_winch)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1)
        with self.lock:
            if self.writing:
                sys.stdout.write("\b \b" + self._finish() + ("\033[0m" if _COLOR else ""))
                self._status_end()
            else:
                sys.stdout.write("\r\033[K")
            sys.stdout.flush()


# ------------------------------------------------------------------ pure helpers (unit tested)

# What the running model's own tokenizer counted for a text (Chat.measure fills it). Characters say little:
# at 3.5 a token, English came out 40% too high and Chinese or Hindi at a third to a half of the real count.
COUNTED: Dict[str, int] = {}


def text_tokens(text: str) -> int:
    n = COUNTED.get(text)
    return n if n is not None else int(len(text) / CHARS_PER_TOKEN)


def estimate_tokens(messages: List[dict]) -> int:
    return sum(text_tokens(m.get("content") or "") + 4 + 600 * len(m.get("media") or []) for m in messages)


# ------------------------------------------------------------------ long files (the web chat's method)
# A file longer than the model can read at once is compressed, not cut: repeated page headers,
# footers and page numbers go first, then Tlav keeps the passages that matter most for the question
# (or, to summarise, passages spread through the whole file), in their original order, with [...]
# where parts were left out.

_STOP = set(("the a an and or but if of to in on at by for with from as is are was were be been being it its this that "
             "these those there here what which who whom whose when where why how all any both each few more most other "
             "some such no nor not only own same so than too very can will just do does did done have has had having i me "
             "my we our you your he him his she her they them their about into over under again further then once also "
             "please could would should tell give make read file files attached document summarise summarize summary "
             "explain "
             "यह वह इस उस इन उन इसका इसके इसकी उसका उसके उसकी और एक "
             "क्या कौन कब कहाँ कहां कैसे क्यों किस किसने कितना कितने कितनी लिए साथ "
             "नहीं पर हुआ हुई हुए गया गई गए कर करें करो करता करते करती "
             "रहा रहे रही मुझे मेरा मेरे अपने अपनी अपना बताओ बताइए बताएं बताएँ कृपया "
             "फाइल फ़ाइल दस्तावेज दस्तावेज़ सारांश संक्षेप संक्षिप्त समझाओ समझाइए ").split())


# Written without spaces between words (Chinese, Japanese, Thai, Lao, Burmese, Khmer; Korean glues its
# particles on): every two characters next to each other count as a word
_UNSPACED = "\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\U00020000-\U0003ffff"
_RUNS = re.compile(f"[{_UNSPACED}]+|[^{_UNSPACED}]+")
_SYLLABLES = re.compile("[\u0900-\u109f\u1200-\u137f]")   # Hindi, Bengali, Tamil...: a two-letter word is a full word
# "summarise this file" in languages without spaces: not words to look for
_ASK = re.compile("请|請|帮我|幫我|总结|總結|概括|概述|归纳|歸納|摘要|大意|一下|这[个份篇]|這[個份篇]|文件|文档|文檔|要約|まとめ|この|ファイル|文書|(?:して)?ください|教えて|요약|해\\s*(?:줘|주세요)|이\\s*파일|파일|สรุป|ไฟล์|นี้|ให้|หน่อย")


@functools.lru_cache(None)
def _word():
    """A word with its vowel signs and accents: Python's own letters leave those out ("पानी" fell apart)."""
    marks = "".join(re.escape(c) for c in map(chr, range(0x300, 0x1f000)) if unicodedata.category(c)[0] == "M")
    one = f"\\w[\\w{marks}]*"                       # ("_" is taken out before)
    return re.compile(f"{one}(?:[.,:/-]{one})*"), re.compile(f"[{marks}]")


@functools.lru_cache(None)
def _special(c: str) -> bool:
    """A letter the quick way of finding words would get wrong: a vowel sign, or a script without spaces."""
    return c > "\u02ff" and (unicodedata.category(c)[0] == "M" or c in "\u200c\u200d"
                             or bool(re.match(f"[{_UNSPACED}]|[\u0900-\u109f\u1200-\u137f]", c)))


def _terms(s: str) -> List[str]:
    out = []
    s = s.lower()
    if s.isascii() or not any(_special(c) for c in set(s)):      # (curly quotes and é alone: the quick way)
        words, bare = re.findall(r"[^\W_]+(?:[.,:/-][^\W_]+)*", s), len
    else:
        find, marks = _word()
        # one spelling for each letter; vowel points of Arabic and Hebrew and invisible joiners are optional
        s = re.sub("[\u064b-\u065f\u0670\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7\u200d\ufe00-\ufe0f]|(?<=[\u0900-\u0dff])\u200c", "",
                   unicodedata.normalize("NFC", s.replace("_", " ")))
        words, bare = find.findall(s), lambda w: len(w) if len(w) > 8 else len(marks.sub("", w))
    glued = not s.isascii() and re.search(f"[{_UNSPACED}]", s)
    for w in words:
        runs = _RUNS.findall(w) if glued and not w.isascii() else [w]
        for r in runs:
            if glued and re.match(f"[{_UNSPACED}]", r):
                out += [r[i:i + 2] for i in range(len(r) - 1)] or [r]
                continue
            r = r.strip(".,:/-") if len(runs) > 1 else r
            digit = any(ch.isdigit() for ch in r)
            least = (1 if len(runs) > 1 else 2) if digit else 2 if _SYLLABLES.search(r) else 3
            if r and bare(r) >= least and r not in _STOP:
                out.append(r if digit else (re.sub(r"(ingly|edly|ing|ed|es|s)$", "", r) or r))
    return out


def _shape(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "9", re.sub(r"[^\W\d_]+", "a", s)))


def _rebuild_rows(page: str) -> str:
    """PDFs often give a table one cell per line. When the cells under the column names repeat in a
    steady pattern, put each row back on one line: "12299999 | K7777A77 | ... | 9.99"."""
    L = [x.strip() for x in page.split("\n")]

    def word(k):
        return bool(k) and len(k) <= 40 and not re.search(r"\d", k)
    i = 0
    while i < len(L):
        if not word(L[i]):
            i += 1
            continue
        j = i
        while j < len(L) and word(L[j]):
            j += 1
        n = j - i
        rows = (len(L) - j) // n
        if 3 <= n <= 30 and rows >= 3 and re.search(r"\d", L[j]):
            same = 0
            for c in range(n):
                count: Dict[str, int] = {}
                for r in range(rows):
                    sh = _shape(L[j + r * n + c])
                    count[sh] = count.get(sh, 0) + 1
                same += max(count.values())
            if same >= .85 * n * rows:
                out = L[:i] + [" | ".join(L[i:j])]
                out += [" | ".join(L[j + r * n:j + r * n + n]) for r in range(rows)]
                return "\n".join(out + L[j + rows * n:])
        i = j
    return page


def tidy(text: str) -> str:
    text = "\f".join(_rebuild_rows(pg) for pg in text.split("\f"))
    lines = text.split("\n")
    seen: Dict[str, int] = {}
    for line in lines:
        k = line.strip()
        if k and len(k) < 90:
            seen[k] = seen.get(k, 0) + 1
    pages = text.count("\f")
    keep, once = [], set()
    for line in lines:
        k = line.strip()
        if re.fullmatch(r"(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?", k, re.I):
            continue                                  # page numbers
        if pages >= 3 and k and seen.get(k, 0) >= max(3, pages * .5) and not re.search(r"[.!?:]$", k):
            # a line on every page: a running header or footer (dropped), or a table's column names (kept once)
            if re.search(r"\d", k) or k in once:
                continue
            once.add(k)
        keep.append(line)
    t = "\n".join(keep).replace("\f", "\n\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def _chunks(text: str) -> List[str]:
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        while len(para) > 1400:                       # very long paragraphs: split at a sentence end
            cut = max(para.rfind(end, 0, 1000) for end in (". ", "\u3002", "\u0964 "))      # also 。 and ।
            if cut < 400:
                cut = 1000
            if cur:
                out.append(cur)
                cur = ""
            out.append(para[:cut + 1])
            para = para[cut + 1:].strip()
        if cur and len(cur) + len(para) > 900:
            out.append(cur)
            cur = ""
        cur = cur + "\n\n" + para if cur else para
    if cur:
        out.append(cur)
    return out


def _table_header(lines):
    """A table's column names: one line of 3+ words, or 3+ short word-only lines in a row (a PDF
    table, one cell per line), with numbers on the next two lines."""
    def words(k):
        return bool(k) and not re.search(r"\d", k) and len(k) <= 160
    n = len(lines)
    for i in range(n - 2):
        k = lines[i].strip()
        if not words(k):
            continue
        j = i
        while j < n and words(lines[j].strip()) and len(lines[j].strip()) <= 40:
            j += 1
        if j - i >= 3 and j + 1 < n and re.search(r"\d", lines[j]) and re.search(r"\d", lines[j + 1]):
            return " | ".join(x.strip() for x in lines[i:j])
        if len(k) >= 6 and len(re.split(r"[\s,;|\t]+", k)) >= 3 and re.search(r"\d", lines[i + 1]) \
                and re.search(r"\d", lines[i + 2]):
            return k
    return ""


def squeeze(text: str, question: str, max_chars: int) -> Tuple[str, float]:
    """The parts of `text` that matter most for `question`, in order, within max_chars.
    Returns (text, the fraction of the file kept)."""
    import math
    clean = tidy(text)
    if len(clean) <= max_chars:
        return clean, 1.0
    ch = _chunks(clean)
    q = set(_terms(_ASK.sub(" ", question)))
    tf = []
    for c in ch:
        m: Dict[str, int] = {}
        for t in _terms(c):
            m[t] = m.get(t, 0) + 1
        tf.append(m)
    avg = sum(len(c) for c in ch) / len(ch)
    if not any(t in m for m in tf for t in q):        # not one word of it is in the file: spread, don't guess
        q = set()
    if q:                                             # BM25: passages sharing rare words with the question
        df = {t: sum(1 for m in tf if t in m) for t in q}
        score = []
        for c, m in zip(ch, tf):
            sc = 0.0
            for t in q:
                f = m.get(t, 0)
                if f:
                    idf = math.log(1 + (len(ch) - df[t] + .5) / (df[t] + .5))
                    sc += idf * f * 2.2 / (f + 1.2 * (.25 + .75 * len(c) / avg))
            score.append(sc)
        order = sorted(range(len(ch)), key=lambda i: -score[i])
    else:                                             # no question: spread evenly, plus the start and the end
        score = [1 + len(set(_terms(c))) / 200 + (5 if i in (0, len(ch) - 1) else 0) for i, c in enumerate(ch)]
        k = max(2, int(max_chars / avg))
        order = [len(ch) - 1] + [round(j * (len(ch) - 1) / max(1, k - 1)) for j in range(k)]
        order += sorted(range(len(ch)), key=lambda i: -score[i])
    # the opening passage is kept when it fits; a first passage longer than the whole budget is not
    pick, used = ({0}, len(ch[0])) if len(ch[0]) + 8 <= max_chars else (set(), 0)
    for i in order:
        if i in pick:
            continue
        if q and score[i] <= 0 and used > max_chars * .6:
            break
        if used + len(ch[i]) + 8 > max_chars:
            continue
        pick.add(i)
        used += len(ch[i]) + 8
    if not pick:                                      # every passage is longer than the budget: the best one, cut
        best = order[0] if q else 0
        return ch[best][:max(0, max_chars - 4)].rstrip() + " […]", max(0, max_chars - 4) / max(1, len(clean))
    header = _table_header(clean.split("\n"))
    out, last = [], -1
    for i in sorted(pick):
        gap = i != last + 1
        if gap:
            out.append("[…]")
        out.append((f"(columns: {header})\n" if header and i > 0 and gap and header not in ch[i] else "") + ch[i])
        last = i
    if last != len(ch) - 1:
        out.append("[…]")
    kept = sum(len(ch[i]) for i in pick) / max(1, len(clean))
    return "\n\n".join(out), kept


def count_tokens(url: str, text: str) -> Optional[int]:
    """Tokens in `text` as the running model counts them (None when the engine can't say)."""
    try:
        req = urllib.request.Request(url + "/tokenize", data=json.dumps({"content": text}).encode(),
                                     headers=server.headers({"Content-Type": "application/json"}))
        with config.local_open(req, timeout=30) as r:
            toks = json.load(r).get("tokens")
        return len(toks) if isinstance(toks, list) else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def chars_per_token(url: str, text: str) -> float:
    half = len(text) // 2
    sample = text if len(text) <= 16000 else text[:8000] + "\n" + text[half:half + 8000]
    n = count_tokens(url, sample)
    return min(6.0, max(0.8, len(sample) / n)) if n else CHARS_PER_TOKEN


def wire(messages: List[dict]) -> List[dict]:
    """Messages as the engine takes them: a picture becomes an image part next to the text."""
    out = []
    for m in messages:
        if m.get("media"):
            parts = [{"type": "text", "text": m.get("content") or ""}]
            parts += [{"type": "image_url", "image_url": {"url": x}} for x in m["media"]]
            out.append({"role": m["role"], "content": parts})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
TEXTLIKE = (".txt", ".md", ".csv", ".json", ".py", ".js", ".ts", ".html", ".htm", ".css", ".xml", ".yaml", ".yml", ".log",
            ".ini", ".toml", ".c", ".h", ".cpp", ".java", ".go", ".rs", ".rb", ".php", ".sh", ".sql", ".tsv", ".srt")


def _xml_text(x: str) -> str:
    import html as _html
    # what tracked changes deleted, a field's code (PAGEREF _Toc12...), and the copy of text boxes for old programs
    x = re.sub(r"<(w:delText|w:instrText|mc:Fallback|w:delInstrText)\b[^>]*>[\s\S]*?</\1>", "", x)
    x = re.sub(r"<(w:tab|a:tab)\s*/>", "\t", x)
    x = re.sub(r"<(w:br|a:br)\b[^>]*/>", "\n", x)
    x = re.sub(r"</(w:p|a:p)>", "\n", x)
    return re.sub(r"\n{3,}", "\n\n", _html.unescape(re.sub(r"<[^>]+>", "", x))).strip()


def office_text(path: Path) -> str:
    """The text of a Word, PowerPoint or Excel file (they are zip files of XML)."""
    import html as _html
    import zipfile
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        read = lambda n: z.read(n).decode("utf-8", "replace")
        ext = path.suffix.lower()
        if ext == ".docx":
            x = re.sub(r"<w:tbl>[\s\S]*?</w:tbl>", lambda m: re.sub(r"</w:tr>", "</w:p>", re.sub(r"</w:tc>", " | ",
                       re.sub(r"</w:p>(?=[\s\S]*?</w:tc>)", " ", m.group(0)))), read("word/document.xml"))
            return re.sub(r" \| *(\n|$)", r"\1", _xml_text(x))
        if ext == ".pptx":
            slides = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                            key=lambda n: int(re.search(r"\d+", n).group()))
            return "\n\n".join(f"Slide {i}\n" + _xml_text(read(n)) for i, n in enumerate(slides, 1))
        shared = [_html.unescape(re.sub(r"<rPh[\s\S]*?</rPh>|<[^>]+>", "", m)) for m in         # (rPh: how it is pronounced)
                  re.findall(r"<si(?:/>|>([\s\S]*?)</si>)", read("xl/sharedStrings.xml") if "xl/sharedStrings.xml" in names else "")]
        sheets = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                        key=lambda n: int(re.search(r"(\d+)\.xml", n).group(1)))
        # which file is which sheet: the workbook says so (a chart on its own sheet has a name but no file here)
        attr = lambda x, name: _html.unescape((re.search(rf'(?<![\w]){name}="([^"]*)"', x) or ["", ""])[1])       # noqa: E731
        rels = {attr(x, "Id"): attr(x, "Target") for x in
                re.findall(r"<Relationship\b[^>]*>", read("xl/_rels/workbook.xml.rels") if "xl/_rels/workbook.xml.rels" in names else "")}
        listed = [(attr(x, "name"), rels.get(attr(x, "r:id"), "")) for x in
                  re.findall(r"<sheet\b[^>]*>", read("xl/workbook.xml") if "xl/workbook.xml" in names else "")]
        titles = [t for t, _ in listed]
        found = [(t, f[1:] if f.startswith("/") else "xl/" + f) for t, f in listed]
        found = [(t, f) for t, f in found if f in sheets]
        if {f for _, f in found} == set(sheets):
            titles, sheets = [t for t, _ in found], [f for _, f in found]
        out = []
        for i, n in enumerate(sheets):
            rows = []
            for row in re.findall(r"<row\b[^>]*>([\s\S]*?)</row>", read(n)):
                cells: Dict[int, str] = {}
                nxt = 0
                for attrs, body in re.findall(r"<c\b([^>]*?)(?:/>|>([\s\S]*?)</c>)", row):
                    ref = re.search(r'\br="([A-Z]+)', attrs)
                    col = nxt
                    if ref:
                        col = 0
                        for ch in ref.group(1):
                            col = col * 26 + ord(ch) - 64
                        col -= 1
                    nxt = col + 1
                    t = re.search(r'\bt="(\w+)"', attrs)
                    v = re.search(r"<v>([\s\S]*?)</v>", body or "")
                    fx = re.search(r"<f[^>]*>([\s\S]*?)</f>", body or "")
                    if t and t.group(1) == "s" and v:
                        val = shared[int(v.group(1))] if int(v.group(1)) < len(shared) else ""
                    elif t and t.group(1) == "inlineStr":
                        val = _html.unescape(re.sub(r"<[^>]+>", "", body or ""))
                    else:
                        val = _html.unescape(v.group(1)) if v and v.group(1) else ("=" + _html.unescape(fx.group(1)) if fx else "")
                    cells[col] = val
                line = ", ".join(cells.get(c, "") for c in range(max(cells) + 1)) if cells else ""
                if line.replace(",", "").strip():
                    rows.append(line.rstrip(", "))
            out.append(f"Sheet: {titles[i] if i < len(titles) else i + 1}\n" + "\n".join(rows))
        return "\n\n".join(out)


def decode_text(data: bytes) -> str:
    """A text file's words, whatever program wrote it: UTF-8, UTF-16 (Excel's "Unicode text"), or Windows' own."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    text = data.decode("utf-8-sig", errors="replace")
    bad = text.count("\ufffd")
    # more broken characters than good ones: not UTF-8, most likely Windows' own encoding (a German letter
    # has only a few such characters in it)
    if bad and bad > sum(1 for ch in text if ord(ch) > 127) / 2:
        return data.decode("cp1252", errors="replace")
    return text


def read_attachment(path_text: str, sees_pictures: bool) -> Tuple[Optional[dict], str]:
    """A file given with /file: ({"name", "text"} or {"name", "image"}, "") or (None, why not)."""
    import base64
    raw = path_text.strip().strip('"').strip("'")
    path = Path(raw).expanduser()
    if raw and not path.exists() and os.name != "nt" and "\\" in raw:
        # dragged into the macOS Terminal: "My\ File.pdf" means "My File.pdf"
        unescaped = Path(re.sub(r"\\(.)", r"\1", raw)).expanduser()
        if unescaped.exists():
            path = unescaped
    if not raw:
        return None, "Usage: /file PATH  (PDF, Word, Excel, PowerPoint, text, code, CSV" + (", or a picture)" if sees_pictures else ")")
    if not path.is_file():
        return None, f"No file at {path}."
    ext = path.suffix.lower()
    if ext in PICTURES:
        if ext == ".webp":
            return None, ("The AI engine can't open .webp pictures. Save it as PNG or JPG, or attach it in the "
                          "web chat (/web), which converts it.")
        if not sees_pictures:
            return None, ("This model can't look at pictures. Qwen3.5, Qwen3.6 and Gemma 4 can: "
                          "`tlav setup` picks one and adds that part.")
        if path.stat().st_size > 20 * 1024 ** 2:
            return None, "That picture is too big (over 20 MB)."
        mime = {".jpg": "jpeg", ".jpeg": "jpeg"}.get(ext, ext[1:])
        return {"name": path.name, "image": f"data:image/{mime};base64,"
                + base64.b64encode(path.read_bytes()).decode()}, ""
    if ext in (".docx", ".pptx", ".xlsx", ".xlsm"):
        try:
            text = office_text(path)
        except Exception:  # noqa: BLE001 - a damaged or unusual file
            return None, "This file couldn't be opened. It may be damaged; try the web chat (/web)."
        return ({"name": path.name, "text": text}, "") if text.strip() else (None, "That file has no text in it.")
    if ext == ".pdf":
        from . import pdf
        if path.stat().st_size > 200 * 1024 ** 2:
            return None, "That PDF is too big (over 200 MB)."
        try:
            text = pdf.pdf_text(path.read_bytes())
        except pdf.Locked:
            return None, "This PDF is password-protected. Open it, save a copy without the password, then give it again."
        except pdf.Scanned:
            return None, ("This PDF has no text inside, only pictures (a scan?). "
                          + ("This model can look at pictures: give it a screenshot or photo of the page instead."
                             if sees_pictures else "Copy the text out of it, or use a model that sees pictures."))
        except Exception:  # noqa: BLE001 - a damaged or unusual file
            return None, "This PDF couldn't be read. It may be damaged; try the web chat (/web)."
        cut = len(text) > 12_000_000
        return {"name": path.name, "text": text[:12_000_000], "cut": cut}, ""
    if ext in (".doc", ".ppt", ".xls", ".odt", ".ods", ".odp", ".pages", ".key", ".numbers", ".rtfd"):
        return None, "Save it as .docx, .pptx or .xlsx (or PDF), then give it again."
    limit = 12 * 1024 ** 2
    data = path.read_bytes()[:limit]
    if b"\0" in data[:8192] and ext not in TEXTLIKE and data[:2] not in (b"\xff\xfe", b"\xfe\xff"):
        return None, "That isn't a file Tlav can read. /file takes PDF, Word, Excel, PowerPoint, text, code, CSV" + (" or a picture." if sees_pictures else ".")
    text = decode_text(data).replace("\r\n", "\n").strip()
    if ext in (".html", ".htm", ".xhtml"):
        import html as _html
        text = re.sub(r"<(script|style|noscript)\b[\s\S]*?</\1>", " ", text, flags=re.I)
        text = re.sub(r"</(p|div|h[1-6]|li|tr|title)>|<br\s*/?>", "\n", text, flags=re.I)
        text = re.sub(r"[ \t]+", " ", _html.unescape(re.sub(r"<[^>]+>", "", text)))
        text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    if not text:
        return None, "That file is empty."
    cut = path.stat().st_size > limit
    return {"name": path.name, "text": text, "cut": cut}, ""


def trim_history(messages: List[dict], ctx: int, reserve: int) -> Tuple[List[dict], int]:
    """Drop the oldest turns until the prompt fits in ctx - reserve tokens.

    The system prompt and the newest message are always kept. Returns the
    trimmed list and how many messages were dropped.
    """
    system = [m for m in messages[:1] if m["role"] == "system"]
    rest = messages[len(system):]
    budget = max(256, ctx - reserve)
    dropped = 0
    while len(rest) > 1 and estimate_tokens(system + rest) > budget:
        # drop a whole user/assistant pair when possible
        n = 2 if len(rest) > 2 and rest[0]["role"] == "user" and rest[1]["role"] == "assistant" else 1
        rest = rest[n:]
        dropped += n
    return system + rest, dropped


class ThinkSplitter:
    """Separates <think>...</think> reasoning from the answer in streamed text."""

    def __init__(self):
        self.buf = ""
        self.inside = False

    def feed(self, text: str) -> List[Tuple[str, str]]:
        """Returns [(kind, text)] with kind 'think' or 'answer'."""
        self.buf += text
        out = []
        while self.buf:
            tag = "</think>" if self.inside else "<think>"
            i = self.buf.find(tag)
            if i >= 0:
                if i:
                    out.append(("think" if self.inside else "answer", self.buf[:i]))
                self.buf = self.buf[i + len(tag):]
                self.inside = not self.inside
                continue
            # keep a possible partial tag at the end for the next chunk
            keep = next((k for k in range(min(len(tag) - 1, len(self.buf)), 0, -1)
                         if tag.startswith(self.buf[-k:])), 0)
            emit = self.buf[: len(self.buf) - keep]
            if emit:
                out.append(("think" if self.inside else "answer", emit))
            self.buf = self.buf[len(emit):]
            break
        return out


def parse_command(line: str) -> Tuple[str, str]:
    """'/temp 0.3' -> ('temp', '0.3'); plain text -> ('', text)."""
    if not line.startswith("/") or line.startswith("//"):
        return "", line[1:] if line.startswith("//") else line
    name, _, arg = line[1:].partition(" ")
    return name.lower().strip(), arg.strip()


def shorten(text: str, max_tokens: int, chars_per_token: float = 3.0) -> str:
    """Keep the start and the end of a message that is too long for the model's memory."""
    keep = max(200, int(max_tokens * chars_per_token))
    if len(text) <= keep:
        return text
    head = int(keep * 0.7)
    return text[:head] + "\n\n[… the middle of this message was left out to fit the model's memory …]\n\n" \
        + text[-(keep - head):]


_WIN_RESERVED = {"con", "prn", "aux", "nul"} | {f"{d}{i}" for d in ("com", "lpt") for i in range(1, 10)}


def shown(m: dict) -> str:
    """A message as the person typed it (a skill's own text isn't shown again)."""
    return f"/{m['skill']} {m.get('typed') or ''}".strip() if m.get("skill") else m["content"].strip()


def safe_name(name: str) -> str:
    # letters of any language stay ("été" used to become "t", and "/save thé" would have replaced it)
    out = re.sub(r"[^\w.-]+", "-", unicodedata.normalize("NFC", name)).strip("-.")[:60] or "chat"
    # Windows can't create files called CON, NUL, AUX... (even with an extension)
    return "chat-" + out if out.split(".")[0].lower() in _WIN_RESERVED else out


# ------------------------------------------------------------------ streaming

class Answer:
    def __init__(self):
        self.text = ""
        self.reasoning = ""
        self.tokens = 0
        self.tps = 0.0
        self.read_tps = 0.0     # how fast the model read the question (0 when it was too short to tell)
        self.seconds = 0.0
        self.stopped = False
        self.finished = False   # the server said the answer is complete
        self.hit_limit = False  # ...because it reached the length limit
        self.looped = False     # it went round in circles and was stopped there (loops.py); text ends before that

    @property
    def cut(self) -> bool:
        """The stream ended without the server finishing the answer (it crashed, or a cluster
        worker dropped out) and not because the user pressed Ctrl+C."""
        return not self.finished and not self.stopped


def stream(url: str, messages: List[dict], temperature: float, max_tokens: int, think: Optional[bool],
           on_text: Callable[[str, str], None]) -> Answer:
    """POST a streaming chat request; calls on_text(kind, text) as tokens arrive."""
    # timings_per_token: the engine says with every piece how many tokens it wrote. Pieces aren't tokens: an
    # emoji or a Hindi letter takes several (counting pieces showed 62 for 110), and a stopped answer never
    # gets the final count
    body = {"messages": wire(messages), "stream": True, "max_tokens": max_tokens, "temperature": temperature,
            "timings_per_token": True}
    told = getattr(on_text, "counted", None)
    if think is not None:
        body["chat_template_kwargs"] = {"enable_thinking": think}
    body.update(getattr(on_text, "settings", None) or {})
    watch, before, pieces = getattr(on_text, "watch", False), getattr(on_text, "before", ""), 0
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=server.headers({"Content-Type": "application/json"}))
    ans, split, t0, first, counted = Answer(), ThinkSplitter(), time.time(), None, False
    # Ctrl+C must never land in the middle of drawing a piece of the answer: Python would drop the
    # text it was writing (the answer's first line vanished). While a piece is drawn, a Ctrl+C is
    # only noted, and it stops the answer right after.
    guard = {"busy": False, "pending": False}

    def _interrupt(signum, frame):
        if guard["busy"]:
            guard["pending"] = True
        else:
            raise KeyboardInterrupt

    old_int = None
    if threading.current_thread() is threading.main_thread():
        try:
            old_int = signal.signal(signal.SIGINT, _interrupt)
        except (ValueError, OSError):
            old_int = None
    try:
        with config.local_open(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                t = chunk.get("timings")
                if t:
                    counted = True
                    ans.tokens = int(t.get("predicted_n") or ans.tokens)
                    if ans.tokens > 1:            # (the first one takes no time by the engine's clock)
                        ans.tps = float(t.get("predicted_per_second") or ans.tps)
                    if told:
                        told(ans.tokens, ans.tps)
                    if int(t.get("prompt_n") or 0) >= 200:
                        ans.read_tps = float(t.get("prompt_per_second") or 0)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                if choices[0].get("finish_reason"):
                    ans.finished = True
                    ans.hit_limit = choices[0]["finish_reason"] == "length"
                delta = choices[0].get("delta") or {}
                parts = []
                if delta.get("reasoning_content"):
                    parts.append(("think", delta["reasoning_content"]))
                if delta.get("content"):
                    parts += split.feed(delta["content"])
                for kind, text in parts:
                    if first is None:
                        first = time.time()
                    if kind == "think":
                        ans.reasoning += text
                    else:
                        ans.text += text
                    if not counted:
                        ans.tokens += 1   # an engine that doesn't say: roughly one per piece
                    guard["busy"] = True
                    try:
                        on_text(kind, text)
                    finally:
                        guard["busy"] = False
                    if guard["pending"]:
                        raise KeyboardInterrupt
                if watch and parts:
                    pieces += 1
                    if pieces % loops.EVERY == 0 and _stuck(ans, before):
                        break            # (leaving closes the connection, which stops the engine too)
    except KeyboardInterrupt:
        ans.stopped = True
    finally:
        if old_int is not None:
            signal.signal(signal.SIGINT, old_int)
    ans.seconds = time.time() - t0
    if not ans.tps and first and ans.tokens:
        ans.tps = ans.tokens / max(0.01, time.time() - first)
    if not ans.looped and watch and ans.finished:
        _stuck(ans, before)              # the last few words weren't looked at yet
    if not ans.looped:                   # (cut at a loop: the line break it ends on stays, more is coming)
        ans.text = ans.text.strip() if not before else ans.text.rstrip()
    return ans


def _stuck(ans: "Answer", before: str) -> bool:
    """Is it repeating itself? Then the answer is cut to where that began. `before`: what it wrote before this part."""
    if ans.text.strip():
        cut = loops.find(before + ans.text)
        if cut is not None:
            ans.text, ans.looped, ans.finished = ans.text[:max(0, cut - len(before))], True, True
    elif ans.reasoning and loops.find(ans.reasoning) is not None:
        ans.looped = ans.finished = True                 # round in circles while thinking: no answer will come of it
    return ans.looped


# ------------------------------------------------------------------ the chat session

def refusal(e) -> dict:
    """Why the engine turned a request down: {"text", "used", "ctx", "context"}. llama-server sends JSON;
    for too much context it gives the real token count (n_prompt_tokens) and its memory size (n_ctx)."""
    if getattr(e, "_tlav_refusal", None) is not None:
        return e._tlav_refusal
    used = ctx = 0
    try:
        body = e.read().decode("utf-8", "replace")
        err = json.loads(body).get("error", {})
        if isinstance(err, dict):
            msg = err.get("message", "")
            used, ctx = int(err.get("n_prompt_tokens") or 0), int(err.get("n_ctx") or 0)
        else:
            msg = str(err)
    except Exception:  # noqa: BLE001
        msg = ""
    text = " ".join(msg.split())[:160]
    out = {"text": text, "used": used, "ctx": ctx,
           "context": bool(used and ctx) or any(w in text.lower() for w in ("context", "exceed", "too long", "too large"))}
    try:
        e._tlav_refusal = out
    except Exception:  # noqa: BLE001
        pass
    return out


def server_error(e) -> str:
    """The engine's own error message from an HTTP error (llama-server sends JSON)."""
    return refusal(e)["text"]


SUMMARY_HEAD = "Summary of the earlier part of this conversation (compacted to save memory; the user saw all of it):\n"


class TooLong(Exception):
    """More than the model's memory holds, even after leaving out the older messages."""
    def __init__(self, used: int, ctx: int):
        super().__init__(f"about {used} tokens, and this model holds {ctx}")
        self.used, self.ctx = used, ctx


def _card_line() -> str:
    from . import cli
    return cli._card_line(config.load_state().get("gpu_report") or {})


class Chat:
    def __init__(self, url: str, info: Dict, system: Optional[str] = None, think: Optional[bool] = None,
                 restart=None, switch=None):
        self.url = url
        self.restart = restart               # starts the model again (returns its URL), when Tlav runs it
        self.switch = switch                 # starts another downloaded model (path -> its URL)
        self.before_compact: Optional[List[dict]] = None      # what /undo brings back
        self._cant_count = False             # the engine has no tokenizer to ask
        COUNTED.clear()                      # counts of another model
        self.info = info                      # model, quant, ctx, where, est_tps
        self.messages: List[dict] = [{"role": "system", "content": system}] if system else []
        self.temperature = 0.7
        self.ctx = int(info.get("ctx") or 4096)
        self.max_tokens = max(256, min(2048, self.ctx // 2))
        # Reasoning makes answers better but on a slow PC it can take minutes: default it on
        # only when the machine is quick enough.
        self.reasons = bool(info.get("reasons", False))   # model can think before answering (Qwen3/3.5...)
        self.think = think if think is not None else default_think(info)
        self.show_thoughts = False   # reasoning runs quietly behind the status line unless asked
        self.speeds: List[float] = []
        self.stopped = False
        self.last = ""
        self._tag: Optional[tuple] = None    # (a message sent with a skill, what the person typed)
        self.pending: List[dict] = []    # files given with /file, sent with the next question
        self._sees: Optional[bool] = None
        self.read_tps: Optional[float] = None    # measured on a real question: sizes the next web page

    # -- files
    @staticmethod
    def chats_dir() -> Path:
        p = config.home() / "chats"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save(self, name: str) -> Path:
        path = self.chats_dir() / (safe_name(name) + ".json")
        kept = [{k: v for k, v in m.items() if k != "media"} for m in self.messages]
        tmp = path.with_name(f".{os.getpid()}.tmp")          # a full disk must not cost the chat saved before
        try:
            tmp.write_text(json.dumps({"model": self.info.get("model"), "saved": time.time(),
                                       "messages": kept}, indent=1))
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        return path

    def free_name(self, name: str) -> str:
        """The name to save under: the one asked for, unless another conversation has it (that one is never
        replaced: "trip" becomes "trip-2"). "last" is where Tlav itself keeps the newest chat."""
        base = safe_name(name)
        if base == "last":
            base = time.strftime("chat-%Y%m%d-%H%M")
        out, n = base, 1
        while (self.chats_dir() / (out + ".json")).exists() and out != getattr(self, "_saved_as", None):
            n += 1
            out = f"{base}-{n}"
        return out

    def load(self, name: str) -> bool:
        """False if there's no such chat; ValueError if the file is damaged."""
        path = self.chats_dir() / (safe_name(name) + ".json")
        if not path.exists():             # saved by an older Tlav, which kept only a-z
            path = self.chats_dir() / ((re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")[:60] or "chat") + ".json")
        if not path.exists():
            return False
        try:
            msgs = json.loads(path.read_text()).get("messages", [])
        except (OSError, ValueError, AttributeError):
            raise ValueError("damaged") from None
        if not isinstance(msgs, list) or not all(isinstance(m, dict) and isinstance(m.get("role"), str)
                                                 and isinstance(m.get("content"), str) for m in msgs):
            raise ValueError("damaged")
        self.messages = msgs
        return True

    # -- output
    def check_reasons(self) -> None:
        """Ask the running engine whether its model can reason (its chat template says so): a model
        that can't gets no reasoning on/off, whatever Tlav guessed from the file name."""
        props = server.get_json(self.url + "/props") or {}
        tpl = props.get("chat_template")
        if isinstance(tpl, str) and tpl:
            from .gguf import template_reasons
            self.reasons = template_reasons(tpl)
            if not self.reasons:
                self.think = False

    def measure(self) -> None:
        """Count this chat's texts with the model's own tokenizer (each once; milliseconds, on this computer)."""
        if self._cant_count:
            return
        for m in self.messages:
            text = m.get("content") or ""
            if not text or text in COUNTED:
                continue
            n = count_tokens(self.url, text)
            if n is None:
                self._cant_count = True          # an engine that can't: the estimate does
                return
            if len(COUNTED) > 5000:
                COUNTED.clear()
            COUNTED[text] = n

    def _answer_room(self, prompt: List[dict], budget: int) -> int:
        """How long the answer may be: all the memory the question leaves free (at least `budget`, which
        decides how much history is kept). Long workings and explanations aren't cut at a fixed length."""
        return max(budget, self.ctx - estimate_tokens(prompt) - 64)

    def header(self) -> None:
        """The mark in two rows, and beside it what runs here."""
        i, room = self.info, width() - 1
        name, quant = str(i.get("model") or "local model"), str(i.get("quant") or "")
        facts = " · ".join([str(i.get("where") or "this PC"), "offline", f"{self.ctx:,} tokens of memory"]
                           + ([f"reasoning {'on' if self.think else 'off'}"] if self.reasons else []))
        tips = ["/ commands", "/search the web", "/file add a file", "Ctrl+C stops an answer"]
        while len(tips) > 1 and len(" · ".join(tips)) > room - 2:
            tips.pop()                                     # whole tips only
        tips = " · ".join(tips)
        print()
        if _COLOR and season.christmas():
            # snow in the sky, and a hat: red with a white bobble, its white rim resting on the mark
            sky = lambda n, seed: "".join(_c("38;5;252", "▪") if (k * k * 7 + k * seed) % 11 == 0 else _c("38;5;244", "·")
                                          if (k * 5 + k * k * seed) % 9 == 0 else " " for k in range(n))      # noqa: E731
            wide_ = min(58, room - 10)
            print("   " + _c("38;5;160", "▗▟▙") + _c("38;5;255", "▖") + " " + sky(wide_, 3))
            print("  " + _c("38;5;255;48;5;160", "▄▄▄▄") + "  " + _c("1;38;5;203", "Merry Christmas") + soft(" from Tlav") + "  " + sky(max(0, wide_ - 28), 5))
        if _COLOR:
            top, low = _c("38;5;255", "██") + accent("██"), _c("38;5;255", "████")
            print(f"  {top}  {white('Tlav')}  {white(name[:max(8, room - 24)])}  {soft(quant)}")
            print(f"  {low}  {soft(facts[:room - 8])}")
            print("\n" + dim("  " + tips))
        else:
            print(f"  Tlav  {name}  {quant}\n  {facts}\n  {tips}")
        if i.get("health"):
            from .planner import HEALTH_NOTE
            note(HEALTH_NOTE)
        print()

    def news(self) -> None:
        """What's new and worth knowing, shown once, under the header."""
        from . import cli
        if not sys.stdin.isatty() or not cli._hint_once("skills", 1):
            return
        rows = skills.all_skills()
        w = min(width() - 4, 72)
        if not _COLOR or w < 44:
            note("New: skills. Type a skill's name with your question: " + ", ".join("/" + s["name"] for s in rows if not s["own"]) + ". /skills lists them.")
            print()
            return
        import textwrap
        inner = w - 4

        def row(text: str = "") -> None:
            print("  " + dim("│ ") + text + " " * max(0, inner - cells(re.sub(r"\x1b\[[0-9;]*m", "", text))) + dim(" │"))
        print("  " + dim("╭" + "─" * (w - 2) + "╮"))
        row(accent("✦ ") + white("New: skills"))
        for ln in textwrap.wrap("Type a skill's name in front of your question, and the model knows how to do that kind of work.", inner - 2):
            row("  " + soft(ln))
        row()
        col = max(len(s["name"]) for s in rows if not s["own"]) + 3
        for s in rows:
            if not s["own"]:
                lines = textwrap.wrap(s["description"], inner - 2 - col)
                row("  " + accent("/" + s["name"]) + " " * (col - 1 - len(s["name"])) + soft(lines[0]))
                for ln in lines[1:]:
                    row(" " * (2 + col) + soft(ln))
        row()
        row("  " + dim("/skills lists them and your own"))
        print("  " + dim("╰" + "─" * (w - 2) + "╯") + "\n")

    def _fit_files(self, docs: List[dict], question: str, extra: int = 0) -> List[dict]:
        """Files longer than the model can read at once, compressed to what matters for the question
        (measured with the model's own tokenizer). Says so, and says when a file is too big for it."""
        budget = max(self.max_tokens, self.ctx // 2) if (self.think and self.reasons) else self.max_tokens
        history = max(min(estimate_tokens(self.messages), int(self.ctx * .15)), int(self.ctx * .1))
        room = max(200, self.ctx - budget - history - int((len(question) + extra) / CHARS_PER_TOKEN) - 96)
        for f in docs:
            f.setdefault("cpt", chars_per_token(self.url, f["text"]))
        total = sum(len(f["text"]) / f["cpt"] for f in docs)
        web = all(f.get("url") for f in docs)
        if web:                      # a web page: also no more than this computer reads in a reasonable time
            from . import online
            room = min(room, online.read_tokens(self.info.get("est_tps"), self.read_tps))
        if total <= room:
            return docs
        name = self.info.get("model") or "this model"
        share = room / total
        out = []
        for f in docs:
            want = int(room * (len(f["text"]) / f["cpt"]) / total * f["cpt"] * 0.92)
            text, kept = squeeze(f["text"], question, max(400, want))
            out.append(dict(f, text=f"[Tlav compressed this {'page' if web else 'file'} to fit the model's memory: it kept the parts most "
                                    f"related to the question, about {max(1, round(kept * 100))}% of the text. \"[…]\" "
                                    f"marks left-out parts.]\n\n" + text))
        import textwrap
        width = max(40, shutil.get_terminal_size((100, 24)).columns - 2)
        if web:
            print(dim(f"  (a long page: Tlav gave the model the ~{max(1, round(share * 100))}% that matters most for your question)"))
            return out
        wrap = lambda t, first, rest: "\n".join(textwrap.wrap(t, width, initial_indent=first, subsequent_indent=rest))
        if share < .05:
            head = wrap(f"This file is too big for {name}: the model can read about {room:,} tokens at a time and the file "
                        f"is about {int(total):,}, so only ~{max(1, round(share * 100))}% of it fits.", "  ! ", "    ")
            print(head.replace("!", accent("!"), 1))
            print(dim(wrap("Tlav uses the parts that match your question. Ask about one specific thing, give it a smaller "
                           "part of the file, or choose a model with more memory (tlav setup).", "    ", "    ")))
        else:
            print(dim(wrap(f"(the file is longer than {name} can read at once: Tlav kept the ~{max(1, round(share * 100))}% "
                           f"that matters most for your question)", "  ", "   ")))
        return out

    def sees_pictures(self) -> bool:
        """Does the running model take pictures? (The engine says so in /props.)"""
        if self._sees is None:
            props = server.get_json(self.url + "/props") or {}
            self._sees = bool((props.get("modalities") or {}).get("vision"))
        return self._sees

    def ask(self, text: str, _retried: bool = False, _direct: bool = False, _again: bool = False, _empty: bool = False,
            skill: Optional[dict] = None, after: str = "", tag: Optional[tuple] = None) -> None:
        files, self.pending = self.pending, []
        typed = text
        if not (_retried or _direct or _again or _empty):  # asked again after a hiccup: still from the same pages
            self._sources = [f for f in files if f.get("url")]
        sources = getattr(self, "_sources", [])
        if files:
            docs = [f for f in files if "text" in f]
            pics = [f["image"] for f in files if "image" in f]
            if not text.strip() and skill:
                text = "Do this for the attached " + ("file." if len(files) == 1 else "files.")
            elif not text.strip():
                text = ("Describe this picture." if pics and not docs else
                        "Summarise this web page briefly." if sources and len(docs) == 1 else
                        "Read the attached file and summarise it briefly." if len(docs) == 1 else
                        "Read the attached files and summarise each one briefly.")
            if docs:
                docs = self._fit_files(docs, text, min(len(skill["text"]), int(self.ctx * skills.SHARE * CHARS_PER_TOKEN)) if skill else 0)
            if skill:
                text = self._with_skill(skill, text) + after
            web = [f for f in docs if f.get("url")]
            if web:
                from . import online
                text = online.block(web) + text
            text = "".join(f"Attached file: {f['name']}\n<<<\n{f['text']}\n>>>\n\n" for f in docs if not f.get("url")) + text
            msg = {"role": "user", "content": text}
            if pics:
                msg["media"] = pics
            self.messages.append(msg)
        else:
            if skill:
                text = self._with_skill(skill, text) + after
            self.messages.append({"role": "user", "content": text})
        if skill or tag:
            self._tag = (self.messages[-1]["content"], {"skill": skill["name"] if skill else tag[0], "typed": typed})
        if self._tag and self._tag[0] == self.messages[-1]["content"]:      # (also when it's asked again after a hiccup)
            self.messages[-1].update(self._tag[1])
        self._sent_pictures = self.messages[-1].get("media") or []
        self.measure()
        # thinking needs room for the reasoning *and* the answer
        budget = max(self.max_tokens, self.ctx // 2) if (self.think and self.reasons) else self.max_tokens
        prompt, dropped = trim_history(self.messages, self.ctx, budget)
        if dropped:
            note(f"(oldest {dropped} messages left out so the model has room to answer)")
        room = self.ctx - budget - estimate_tokens(prompt[:-1]) - 16
        if estimate_tokens(prompt[-1:]) > room:
            prompt[-1] = dict(prompt[-1], content=shorten(prompt[-1]["content"], room))
            note("(your message is longer than this model can hold at once; Tlav kept its start and end)")
        if estimate_tokens(prompt[-1:]) > 2500:
            note("(a long message: the model reads all of it before the first word, which can take a few "
                      "minutes on an older PC)")
        # from a web page it should repeat facts, not get creative (a small model at 0.7 made up a height)
        temperature = min(self.temperature, 0.2) if sources else self.temperature
        if _empty:
            temperature = max(temperature, 0.7)            # the same settings would give the same nothing
        state = {"kind": None}
        mark = Mark()

        from .texmath import Stream
        maths = Stream()             # LaTeX in the answer ($\sin 30^\circ$) printed as sin 30°

        def on_text(kind, chunk):
            if kind == "answer":
                chunk = maths.feed(chunk)
                if not chunk:
                    return
            if kind == "think" and (not self.think or not self.show_thoughts):
                mark.thought(chunk)     # the status line counts it; the text stays out of the way
                return
            if kind != state["kind"]:
                if state["kind"] is not None:
                    mark.write(("\n\n" if state["kind"] == "think" else "\n") + ("" if mark.on else "  "))
                if kind == "think":
                    mark.write("thinking · ", dim)
                state["kind"] = kind
            out = chunk if mark.on else chunk.replace("\n", "\n  ")
            if kind == "answer":
                mark.count()
            mark.write(out, dim if kind == "think" else None)

        on_text.counted = mark.counted
        on_text.watch = not loops.asked_for(typed)
        if _COLOR:
            print()        # a little air between your message and the answer
        mark.start("  ")   # the square starts moving the moment you press Enter
        echo_back = _quiet_keys()
        try:
            try:
                ans = stream(self.url, prompt, temperature, self._answer_room(prompt, budget),
                             self.think if self.reasons else None, on_text)
                rest = maths.flush()
                if rest:
                    mark.write(rest if mark.on else rest.replace("\n", "\n  "))
                self._unstick(ans, prompt, budget, on_text, mark, maths, factual=bool(sources or files))
                ans.text = ans.text.strip()
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                r = refusal(e)
                why = r["text"]
                if not r["context"]:
                    # refused for another reason (a picture it can't decode...): say what, don't shorten
                    mark.stop()
                    self.messages.pop()
                    pic = " Try the picture as PNG or JPG, or in the web chat (/web)." if self._sent_pictures else ""
                    print("\n  " + accent("!") + f" The model couldn't take that message: {why}.{pic}"
                          + ("" if pic else " If it keeps happening, start fresh with /new."))
                    return
                # too much for the model's memory: our estimate was low (often a chat with code in it).
                # Learn the real count, leave out the oldest messages first, keep the new one whole.
                ans = None
                for attempt in range(2):
                    est = max(1, estimate_tokens(prompt))
                    scale = max(1.0, (r["used"] / est) * 1.1) if r["used"] else 1.4 + attempt * 0.4
                    ctx = r["ctx"] or self.ctx
                    eff = max(256, int(ctx / scale))           # the room as our estimate sees it
                    prompt, dropped2 = trim_history(self.messages, eff, int(budget / scale) + 32)
                    if dropped2:
                        gone = "(older messages left out: this chat is bigger than the model can hold at once)\n"
                        mark.write(gone if mark.on else gone + "  ", dim)
                    left = eff - int(budget / scale) - estimate_tokens(prompt[:-1]) - 16
                    think = self.think if self.reasons else None
                    if estimate_tokens(prompt[-1:]) > left:
                        prompt = [m for m in prompt[:-1] if m.get("role") == "system"] + prompt[-1:]
                        left = eff - int(budget / scale) - estimate_tokens(prompt[:-1]) - 16
                        if estimate_tokens(prompt[-1:]) > left and budget > max(256, ctx // 4):
                            # a small model memory with room set aside for thinking: a shorter, direct answer
                            budget = max(256, ctx // 4)
                            think = False if self.reasons else None
                            left = eff - int(budget / scale) - estimate_tokens(prompt[:-1]) - 16
                        if estimate_tokens(prompt[-1:]) > left and left < 120:
                            raise TooLong(r["used"] or est, ctx)
                        if estimate_tokens(prompt[-1:]) > left:
                            prompt[-1] = dict(prompt[-1], content=shorten(prompt[-1]["content"], left))
                    try:
                        ans = stream(self.url, prompt, temperature, budget, think, on_text)   # what was measured to fit
                        ans.text = ans.text.strip()
                        break
                    except urllib.error.HTTPError as e2:
                        if e2.code != 400:
                            raise
                        r = refusal(e2)
                        if not r["context"]:
                            raise
                if ans is None:
                    raise TooLong(r["used"], r["ctx"] or self.ctx)
        except urllib.error.HTTPError as e:
            mark.stop()
            self.messages.pop()
            if e.code == 400:
                why = server_error(e)
                print("\n  " + accent("!") + f" The model couldn't take that request{': ' + why if why else ''}. "
                      "If it keeps happening, start fresh with /new.")
                return
            why = server_error(e)
            print("\n  " + accent("!") + f" The model ran into a problem ({e.code}{': ' + why if why else ''}).")
            # a stuck model (out of memory on the graphics card, a crashed request...) usually
            # works again after a fresh start: restart it and send the message once more
            if self._recover(text, _retried):
                return
            print("  " + self._restart_hint() + dim(f"  Details: {server.log_path()}"))
            return
        except TooLong as e:
            mark.stop()
            self.messages.pop()
            print("\n  " + accent("!") + f" That is more than this model's memory holds ({e}). "
                  "Shorten it, send it in parts, or start fresh with /new.")
            return
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            mark.stop()
            self.messages.pop()
            gone = not server.healthy(self.url)
            print("\n  " + ("The model isn't running any more." if gone else f"The model isn't answering ({e})."))
            if gone and self._recover(text, _retried):
                return
            print("  " + self._restart_hint())
            return
        finally:
            mark.stop()
            echo_back()
        print()
        if ans.cut and (ans.text or ans.reasoning or ans.tokens):
            if not server.healthy(self.url):
                print("  " + accent("!") + " The model stopped in the middle of this answer.")
                self.messages.pop()
                if self._recover(text, _retried):
                    return
                print("  " + self._restart_hint() + "\n")
                return
            print("  " + accent("!") + " The answer was cut off: the model stopped responding. " + self._restart_hint())
        elif ans.hit_limit and ans.text:
            note("(the answer reached its length limit; ask it to continue)")
        if ans.text:
            self.messages.append({"role": "assistant", "content": ans.text})
            if PLOT_FENCE.search(ans.text):
                note("(the web chat draws this: type  tlav  and choose the browser)")
            self.last = ans.text
        else:
            self.messages.pop()
            if ans.reasoning and not ans.stopped and self.think and self.reasons and not _direct:
                # it thought until it ran out of room (small models go round in circles): ask again
                # with reasoning off, so there is an answer
                note("It went round in circles while thinking: asking again with reasoning off..." if ans.looped else
                     "It thought for too long without an answer: asking again with reasoning off...")
                self.pending = [{"name": "picture", "image": x} for x in self._sent_pictures]
                self.think = False
                try:
                    self.ask(text, _retried=_retried, _direct=True)
                finally:
                    self.think = True
                return
            if ans.reasoning and not ans.stopped:
                note("It used all its room thinking and never got to the answer. /think off answers "
                          "directly; /thoughts shows the reasoning.")
            elif not ans.stopped and not ans.cut:
                # it said nothing at all (small models do now and then, after a long page say)
                if not _empty:
                    note("The model gave an empty answer: asking once more...")
                    self.pending = [{"name": "picture", "image": x} for x in self._sent_pictures]
                    return self.ask(text, _retried=_retried, _direct=_direct, _again=_again, _empty=True)
                note("The model gave no answer. Ask it in other words, or start fresh with /new.")
                return
        if ans.tps:
            self.speeds.append(ans.tps)
        self.read_tps = ans.read_tps or self.read_tps
        if sources and ans.text:
            note("Sources" if len(sources) > 1 else "Source")
            for f in sources:
                print("  " + (accent(f"[{f['n']}]") + " " if f.get("n") else "") + soft(f["name"]) + dim("  " + f["url"]))
        stop = " · stopped" if ans.stopped else ""
        if ans.stopped and not ans.tokens:
            print("  " + dim("stopped") + "\n")
            return
        print("  " + dim(f"{ans.tokens} tokens · ") + accent(f"{ans.tps:.1f} tokens/s")
              + dim(f" · {ans.seconds:.1f}s{stop}") + "\n")
        self._memory_note()

    def _with_skill(self, skill: dict, question: str) -> str:
        """The message with the skill's text before it, as much of it as this model has room for."""
        body, left = skills.fit(skill["text"], int(self.ctx * skills.SHARE), chars_per_token(self.url, skill["text"]))
        if left:
            note(f"(/{skill['name']} is long for this model's memory: it got the first {round(100 * (1 - left))}% of it)")
        return skills.wrap(body, question)

    def _unstick(self, ans: Answer, prompt: List[dict], budget: int, on_text, mark: Mark, maths, factual: bool) -> None:
        """The model got stuck repeating itself (loops.py): carry on from just before that, with settings that make it vary,
        and add what it writes to `ans`. Whatever goes wrong here, the clean part it has stays the answer. factual: it
        answers from a page or a file, where varied words would mean made-up ones: the answer just ends there."""
        for go in range(loops.TRIES + 1):
            if not ans.looped or not ans.text.strip() or ans.stopped:
                return
            last = factual or go == loops.TRIES
            mark.aside("It began to repeat itself, so Tlav ended the answer there." if last else
                       "It began to repeat itself: Tlav takes it back and carries on.")
            if last:
                return
            done, written, seconds = ans.text, ans.tokens, ans.seconds
            on_text.settings, on_text.before = dict(loops.UNSTICK, seed=go + 1), done
            on_text.counted = lambda n, tps, written=written: mark.counted(written + n, tps)
            try:
                more = stream(self.url, prompt + [{"role": "assistant", "content": done}], loops.UNSTICK["temperature"],
                              max(64, self._answer_room(prompt, budget) - written), False if self.reasons else None, on_text)
                rest = maths.flush()
                if rest:
                    mark.write(rest if mark.on else rest.replace("\n", "\n  "))
            except (urllib.error.URLError, OSError, ValueError):      # an engine that can't carry on from a half answer
                return
            ans.text, ans.tokens, ans.seconds = done + more.text, written + more.tokens, seconds + more.seconds
            ans.tps, ans.looped, ans.stopped = more.tps or ans.tps, more.looped, more.stopped
            ans.hit_limit = more.hit_limit

    # -- the model's memory (context window) ------------------------------------------------
    def context(self) -> dict:
        """What fills the model's memory now (estimated): instructions (with any summary), the
        conversation, and the room kept free for the answer."""
        self.measure()
        sys_t = estimate_tokens([m for m in self.messages if m["role"] == "system"])
        conv = estimate_tokens([m for m in self.messages if m["role"] != "system"])
        answer = max(self.max_tokens, self.ctx // 2) if (self.think and self.reasons) else self.max_tokens
        room = max(1, self.ctx - answer)
        return {"system": sys_t, "conversation": conv, "answer": answer, "used": sys_t + conv,
                "room": room, "ctx": self.ctx, "pct": round(100 * (sys_t + conv) / room)}

    def _memory_note(self) -> None:
        """A one-line note the first time the chat passes 75% and 90% of the room for the conversation."""
        c = self.context()
        seen = getattr(self, "_warned", set())
        for level in (90, 75):
            if c["pct"] >= level and level not in seen:
                seen.update(lv for lv in (75, 90) if lv <= level)
                self._warned = seen
                note(f"This chat fills {min(c['pct'], 99)}% of the model's memory: /compact turns the older "
                     "part into a short summary, /new starts fresh.")
                print()
                return

    def show_context(self) -> None:
        c = self.context()
        wide_ = min(44, width() - 10)
        total = max(c["ctx"], c["used"] + c["answer"])
        parts = [("instructions" + (" and summary" if SUMMARY_HEAD in self._system_text() else ""), c["system"], "110"),
                 ("conversation", c["conversation"], "209"),
                 ("kept free for the answer" + (", with thinking" if self.think and self.reasons else ""), c["answer"], "240")]
        pct = "full" if c["pct"] > 100 else f"{c['pct']}%"
        colour = green if c["pct"] < 75 else accent
        print(f"  {white(str(self.info.get('model') or 'The model'))}{soft(' remembers ')}{white(format(c['ctx'], ','))}{soft(' tokens')}")
        print(f"  {colour(pct)} " + soft(f"used: ~{c['used']:,} of the {c['room']:,} tokens for this chat"))
        cellsof = [round(wide_ * n / total) or (1 if n else 0) for _, n, _ in parts]
        cellsof[2] = max(0, min(cellsof[2], wide_ - cellsof[0] - cellsof[1]))
        rest = max(0, wide_ - sum(cellsof))
        blocks = "█" if _COLOR else "#"
        print("\n  " + _c("38;5;" + parts[0][2], blocks * cellsof[0]) + _c("38;5;" + parts[1][2], blocks * cellsof[1])
              + _c("38;5;236", ("█" if _COLOR else ".") * rest) + _c("38;5;" + parts[2][2], ("▒" if _COLOR else "-") * cellsof[2]) + "\n")
        for name, n, col in parts:
            print(f"  {_c('38;5;' + col, '■')} {soft(name)}{' ' * max(1, 40 - len(name))}{white(f'{n:>7,}')}")
        print()
        note("When it's full the oldest messages are left out first. /compact turns them into a short summary instead.")

    def _system_text(self) -> str:
        return self.messages[0]["content"] if self.messages and self.messages[0]["role"] == "system" else ""

    def compact(self) -> None:
        """Turn everything but the last two exchanges into a short summary the model writes (Tlav's own
        shortening if it can't), kept with the instructions so the model still knows what came before."""
        from . import ui
        turns = [m for m in self.messages if m["role"] in ("user", "assistant")]
        # the last two exchanges stay word for word, or only the last one when two would fill half the room
        n = 2 if estimate_tokens(turns[-4:]) > self.context()["room"] / 2 else 4
        keep, older = turns[-n:], turns[:-n]
        base, _, prev = self._system_text().partition(SUMMARY_HEAD)
        base = base.rstrip()
        if len(older) < 2:
            note("Nothing to compact yet: " + ("the chat is one long exchange. /new starts fresh." if self.context()["pct"] >= 75 else
                                               "the chat is still short."))
            return
        self.measure()
        before = estimate_tokens(self.messages)
        src = ("Earlier summary: " + prev.strip() + "\n\n" if prev.strip() else "") + "\n\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {shown(m)}" for m in older)
        limit = int(self.ctx * 0.55 * CHARS_PER_TOKEN)
        if len(src) > limit:
            src = src[:int(limit * 0.4)] + "\n[…]\n" + src[-int(limit * 0.6):]
        text, local, stopped = "", False, False
        with ui.Step("Compacting") as step:
            step.status("the model is summarizing the earlier messages, Ctrl+C cancels")
            echo_back = _quiet_keys()
            try:
                ask = [{"role": "system", "content": "You write short, faithful summaries of conversations."},
                       {"role": "user", "content": src + "\n\nSummarize the conversation above so you can continue it later: "
                        "the facts, names, numbers, decisions and open questions, and any code or file names in it. "
                        "Write nothing that isn't in the conversation. Under 200 words, "
                        "plain sentences or short bullets. Write only the summary."}]
                ans = stream(self.url, ask, 0.2, 360, False if self.reasons else None, lambda kind, chunk: None)
                stopped = ans.stopped
                text = re.sub(r"<think>[\s\S]*?</think>", "", ans.text or "").strip()
                text = "\n".join(dict.fromkeys(x.rstrip() for x in text.split("\n")))      # a small model can repeat itself
            except KeyboardInterrupt:
                stopped = True
            except (urllib.error.URLError, OSError, ValueError):
                text = ""
            finally:
                echo_back()
            if stopped:                      # half a summary would have replaced the conversation
                step.fail("stopped, nothing changed")
                return
            if len(text) < 40:
                local = True
                text = "\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: "
                                  + shorten(" ".join(m["content"].split()), 60, CHARS_PER_TOKEN) for m in older[-12:])
            new = [{"role": "system", "content": (base + "\n\n" if base else "") + SUMMARY_HEAD + text}] + keep
            saved = before - estimate_tokens(new)
            if saved <= 0:
                step.done("nothing to gain: a summary would be as long as the messages")
                return
            self.before_compact, self.messages, self._warned = self.messages, new, set()
            self._compacted_at = len(new)
            step.done(f"{len(older)} messages summarized, ~{saved:,} tokens freed")
        if local:
            note("The model didn't answer, so Tlav shortened them itself.")
        note("The model still knows what was said. /undo brings the full messages back.")

    def undo(self) -> None:
        """Take back the last /compact. What was said since stays."""
        if not self.before_compact:
            note("Nothing to undo: /undo takes back a /compact.")
            return
        since = self.messages[self._compacted_at:]
        self.messages, self.before_compact = self.before_compact + since, None
        self._warned = set()
        note("Undone: the full messages are back.")

    def _recover(self, text: str, retried: bool) -> bool:
        """Start the model again and send the message once more (only once: a model that keeps
        failing is left alone). False when Tlav can't restart it here (not started by Tlav)."""
        if not self.restart or retried:
            return False
        print(dim("  Starting the model again and asking once more..."))
        self.pending = [{"name": "picture", "image": x} for x in getattr(self, "_sent_pictures", [])]
        self._sees = None
        try:
            self.url = self.restart()
        except (Exception, SystemExit) as err:  # noqa: BLE001 - sys.exit too: the chat and what was said stay open
            print("  Couldn't restart it (" + str(err).strip().rstrip(".")[:300] + "). " + self._restart_hint())
            return True
        self.ask(text, _retried=True)
        return True

    def _restart_hint(self) -> str:
        if str(self.info.get("where", "")).endswith("computers"):
            return ("In a cluster this usually means a worker computer went offline: check `tlav cluster list`, "
                    "start `tlav worker` there again, then type `tlav`.")
        return "Type `tlav` to start it again (or `tlav status` to check it)."

    # -- commands
    def command(self, name: str, arg: str) -> bool:
        """Run a /command. Returns False to leave the chat."""
        if name in ("exit", "quit", "q", "bye"):
            return False
        on_off = {"on": True, "off": False}
        if name in ("help", "h", "?"):
            print(help_text(self.temperature, width()))
        elif name in ("new", "reset", "clear"):
            self.autosave()
            self.messages = [m for m in self.messages[:1] if m["role"] == "system"]
            if self.messages:                              # the instructions stay, the old chat's summary goes
                self.messages[0]["content"] = self.messages[0]["content"].partition(SUMMARY_HEAD)[0].rstrip()
                self.messages = [m for m in self.messages if m["content"]]
            self._fresh()
            note("New conversation. The last one is kept: /load last")
        elif name in ("retry", "again"):
            self.retry()
        elif name == "system":
            _, _, summary = self._system_text().partition(SUMMARY_HEAD)
            self.messages = [m for m in self.messages if m["role"] != "system"]
            text = (arg + "\n\n" if arg else "") + (SUMMARY_HEAD + summary if summary else "")
            if text.strip():
                self.messages.insert(0, {"role": "system", "content": text.strip()})
            self.before_compact = None
            note("System prompt " + ("set." if arg else "cleared."))
        elif name in ("think", "thoughts", "thought") and not self.reasons:
            note("This model answers directly; it has no reasoning mode.")
        elif name in ("think", "thoughts", "thought") and arg and arg.lower() not in on_off:
            note(f"Usage: /{name} on  or  /{name} off  (/{name} alone flips it)")
        elif name in ("thoughts", "thought"):
            self.show_thoughts = on_off.get(arg.lower(), not self.show_thoughts)
            note(f"Reasoning text {'shown as it is written' if self.show_thoughts else 'hidden (the status line shows progress)'}.")
        elif name == "think":
            self.think = on_off.get(arg.lower(), not self.think)
            note(f"Reasoning {'on: better answers, slower' if self.think else 'off: faster answers'}.")
        elif name in ("temp", "temperature"):
            try:
                want = float(arg.replace(",", "."))
                self.temperature = max(0.0, min(2.0, want)) if want == want else self.temperature
                more = "" if self.temperature == want else " (it goes from 0 to 2)"
                note(f"Temperature {self.temperature:g}{more}.")
            except ValueError:
                note(f"Usage: /temp 0.7  (now {self.temperature:g})")
        elif name == "save":
            try:
                wanted = safe_name(arg) if arg else ""
                saved = self.save(self.free_name(arg or getattr(self, "_saved_as", None) or time.strftime("chat-%Y%m%d-%H%M")))
                self._saved_as = saved.stem
                note((f"Another chat is called {wanted}, so this one is {saved.stem}." if wanted and wanted not in ("last", saved.stem) else "Saved.")
                     + f" Open it again with  /load {saved.stem}")
            except OSError as e:
                note(f"Couldn't save the chat ({e.strerror or e}). Is the disk full?")
        elif name in ("load", "open"):
            if not arg:
                note("Usage: /load NAME  (/list shows the names)")
                return True
            if safe_name(arg) != "last":          # what is open now isn't lost ("last" itself is what's asked for)
                self.autosave()
            try:
                found = self.load(arg)
            except ValueError:
                note(f"The saved chat '{arg}' is damaged and can't be opened.")
                return True
            if not found:
                note(f"No saved chat '{arg}'. /list shows them.")
                return True
            self._fresh()
            self._saved_as = safe_name(arg) if safe_name(arg) != "last" else None
            self.last = next((m["content"] for m in reversed(self.messages) if m["role"] == "assistant"), "")
            n = sum(1 for m in self.messages if m["role"] != "system")
            note(f"Loaded '{arg}' ({n} message{'' if n == 1 else 's'}). It ended with:")
            self._show_end()
        elif name in ("list", "ls"):
            files = sorted(self.chats_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            for f in files[:20]:
                print(f"  {soft(f.stem)}{' ' * max(2, 34 - cells(f.stem))}{dim(time.strftime('%d %b %H:%M', time.localtime(f.stat().st_mtime)))}")
            note("No saved chats yet. /save NAME keeps this one." if not files else
                 (f"and {len(files) - 20} older. " if len(files) > 20 else "") + "/load NAME opens one.")
        elif name in ("file", "attach", "image", "picture"):
            got, why = read_attachment(arg, self.sees_pictures())
            if not got:
                note(why)
            else:
                if "text" in got:
                    got["cpt"] = chars_per_token(self.url, got["text"])     # measured once, reused when asking
                self.pending.append(got)
                what = "picture" if "image" in got else f"~{int(len(got['text']) / got['cpt']):,} tokens"
                if got.get("cut"):
                    what += ", only its first 12 MB were read"
                print(f"  {accent('+')} {soft(got['name'])} {dim('(' + what + ')')}")
                note("Now ask about it, or press Enter for a summary.")
        elif name in ("skills", "skill"):
            self.show_skills(arg)
        elif name in ("read", "url", "search", "google"):
            self.online("read" if name in ("read", "url") else "search", arg)
        elif name == "copy":
            if not self.last:
                note("Nothing to copy yet.")
            elif copy_text(self.last):
                note("Copied the last answer.")
            else:
                note("This computer has no clipboard program Tlav can use. /export writes the chat to a file instead.")
        elif name == "export":
            self.export(arg)
        elif name in ("models", "model"):
            self.models()
        elif name in ("context", "ctx"):
            self.show_context()
        elif name == "compact":
            self.compact()
        elif name == "undo":
            self.undo()
        elif name == "stats":
            st = server.status()
            self.measure()
            mem = (st.get("memory") or {}).get("used")
            avg = sum(self.speeds) / len(self.speeds) if self.speeds else 0
            est = f"  (estimated {self.info['est_tps']})" if self.info.get("est_tps") else ""
            for k, v in (("model", f"{self.info.get('model')} {self.info.get('quant', '')}"),
                         ("runs on", str(self.info.get("where", "this PC"))),
                         ("memory", f"{mem:.2f} GB in use" if mem else "unknown"),
                         ("speed", (f"{avg:.1f} tokens/s on average" if avg else "not measured yet") + est),
                         *([("card", _card_line())] if _card_line() else []),
                         ("chat", f"~{estimate_tokens(self.messages):,} of {self.ctx:,} tokens  (/context for more)")):
                print(f"  {dim(f'{k:<9}')}{soft(v)}")
        elif name == "web":
            url = server.browser_url(self.url)
            if server.has_screen():
                server.open_browser(url)
                note(f"Opened {self.url} in your browser.")
            else:
                note(f"No screen here to open a browser on. The web chat is at {url}")
        elif name == "stop":
            self.autosave()
            note("Model stopped, memory freed." if server.stop() else "The model was not started by Tlav.")
            self.stopped = True
            return False
        elif skills.get(name):
            self.use_skill(skills.get(name), arg)
        else:
            import difflib
            names = [c for c, _, _ in COMMANDS] + [s["name"] for s in skills.all_skills()]
            near = [c for c in names if name and c.startswith(name)] or difflib.get_close_matches(name, names, 1, 0.6)
            note(f"There's no /{name}." + (f" Did you mean /{near[0]}?" if len(near) == 1 else " Type / to see every command."))
        return True

    def best_try(self, skill: dict, text: str) -> None:
        """/tlav: the way of working that suits the question (best.py)."""
        from . import best
        way = best.way(text, files=bool(self.pending))
        if way == "web" and self._may_look_up() and self.online("search", text, skill):
            return
        if way == "sums":
            return self._three_tries(skill, text)
        if way == "web":
            note("(from what the model knows, not looked up: check names, dates and numbers)")
        self.ask(text, skill=skill)

    def _may_look_up(self) -> bool:
        """May /tlav look facts up? Asked once, apart from /search: there the words were typed to be sent."""
        from . import online, ui
        known = config.load_state().get("best_online")
        if online.allowed() is False or known == "off":
            return False
        if known == "on":
            return True
        if not sys.stdin.isatty():
            return False
        print(f"  {accent('?')} {white('Look facts up on the web?')}")
        print(dim(f"    When /tlav gets a question about facts, it sends that question to {online.ENGINES[online.engine()]} and reads the pages "
                  "it finds.\n    Never a question about yourself, and never your chat or files. Asked only once."))
        yes = ui.ask("Look facts up?", ended="n")
        config.save_state(best_online="on" if yes else "off")
        if yes and online.allowed() is None:
            online.allow(True)
            online.install_in_background()
        return yes

    def _three_tries(self, skill: dict, text: str) -> None:
        """A sum or word problem: answered, then worked out twice more, quietly. When all three end on the same number
        it is right far more often than not; when they all differ, hardly ever (measured): said plainly."""
        from . import best, ui
        had = len(self.messages)
        self.ask(text, skill=dict(skill, text="Work out the question below."), after=best.STEPS)
        if len(self.messages) < had + 2 or best.number(self.messages[-1]["content"]) is None:
            return                                   # stopped, or no number to compare
        tries = [self.messages[-1]["content"]]
        prompt, _ = trim_history(self.messages[:-1], self.ctx, self.max_tokens)
        with ui.Step("Checking it") as step:
            echo_back = _quiet_keys()
            try:
                for k in range(1, best.TRIES):
                    step.status(f"working it out again, {k} of {best.TRIES - 1} (Ctrl+C skips this)")

                    def quiet(kind, chunk):
                        pass
                    quiet.settings = {"seed": k}
                    a = stream(self.url, prompt, 0.7, self._answer_room(prompt, self.max_tokens), False if self.reasons else None, quiet)
                    if a.stopped:
                        raise KeyboardInterrupt
                    tries.append((a.text or "").strip())
            except (KeyboardInterrupt, urllib.error.URLError, OSError, ValueError):
                step.fail("not checked")
                return
            finally:
                echo_back()
            which, same = best.agree(tries)
            if same == best.TRIES:
                step.done("all three tries got the same result")
            elif which == 0 and same == 2:
                step.done("two of three tries got this result: look it over")
            elif same == 2:
                step.done("the other two tries got a different result, so here is theirs")
            else:
                step.fail("three tries, three different results: don't trust this one")
        if which:
            self.messages[-1]["content"] = self.last = tries[which]
            self._show_end()
        print()

    def use_skill(self, skill: dict, text: str) -> None:
        if not text and not self.pending and not any(m["role"] == "assistant" for m in self.messages):
            note(f"{skill['description']}.")
            note(f"Type it with your question:  /{skill['name']} " + (skill.get("example") or "..."))
            return
        if skill["name"] == "tlav":
            return self.best_try(skill, text)
        self.ask(text, skill=skill)

    def show_skills(self, arg: str = "") -> None:
        one = skills.get(arg) if arg else None
        if arg and not one:
            note(f"There's no skill called {arg}. /skills lists them.")
            return
        if one:
            print("  " + white("/" + one["name"]) + "  " + soft(one["description"]) + "\n")
            print("\n".join("  " + dim(ln) for ln in one["text"].split("\n")))
            return
        import textwrap
        rows = skills.all_skills()
        col = max(len(s["name"]) for s in rows) + 4
        for s in rows:
            lines = textwrap.wrap(s["description"], max(16, width() - 4 - col)) or [""]
            print("  " + accent("/" + s["name"]) + " " * (col - 1 - len(s["name"])) + soft(lines[0]))
            for ln in lines[1:]:
                print(" " * (2 + col) + soft(ln))
        print()
        note("Type one with your question, like  /writing make this friendlier: ...")
        note("Your own:  tlav skills new    From a file or a link:  tlav skills add LINK")

    def _fresh(self) -> None:
        """Another conversation from here: nothing of the one before goes along (a file waiting to be asked
        about, the answer /copy takes, the memory notes, what /undo would bring back)."""
        self.pending, self.last, self.before_compact = [], "", None
        self._saved_as = None
        self._warned, self._sources = set(), []

    def _show_end(self) -> None:
        """The last question and answer of a chat that was just opened."""
        user = next((m for m in reversed(self.messages) if m["role"] == "user"), None)
        if user:
            q = shown(user) if user.get("skill") else " ".join(user["content"].split(">>>")[-1].split())
            print("\n" + accent("›") + " " + (q if len(q) < 300 else q[:300] + "…") + "\n")
        if self.last:
            mark = Mark(interval=60)
            mark.live = False
            mark.start("  ")
            mark.write(self.last if mark.on else self.last.replace("\n", "\n  "))
            mark.stop()
            print()

    def retry(self) -> None:
        """/retry: the last question once more; the answer it had comes back if none arrives."""
        at = next((i for i in range(len(self.messages) - 1, -1, -1) if self.messages[i]["role"] == "user"), None)
        if at is None:
            note("There's no question to ask again yet.")
            return
        was, m = list(self.messages), self.messages[at]
        waiting, self.messages = self.pending, self.messages[:at]
        self.pending = [{"name": "picture", "image": x} for x in m.get("media") or []]
        if m.get("skill"):
            self._tag = (m["content"], {"skill": m["skill"], "typed": m.get("typed") or ""})
        self.ask(m["content"], _again=True)
        self.pending = waiting
        if len(self.messages) < at + 2:             # stopped, or the model wasn't there
            self.messages = was

    def export(self, arg: str) -> None:
        """/export: the chat as a Markdown file, in the folder the person is in unless they say where."""
        turns = [m for m in self.messages if m["role"] in ("user", "assistant")]
        if not turns:
            note("There's nothing to export yet.")
            return
        path = Path(arg.strip().strip("\"'")).expanduser() if arg else Path.cwd()
        if path.is_dir() or arg.endswith(("/", os.sep)):
            path = path / time.strftime("tlav-chat-%Y%m%d-%H%M.md")
        elif not path.suffix:
            path = path.with_suffix(".md")
        n, first = 1, path
        while path.exists():                      # never over a file that is there
            n += 1
            path = first.with_name(f"{first.stem}-{n}{first.suffix}")
        text = f"# Chat with {self.info.get('model') or 'Tlav'}\n\n" + "\n\n".join(
            ("**You**" if m["role"] == "user" else "**Tlav**") + "\n\n" + shown(m) for m in turns) + "\n"
        try:
            path.write_text(text, encoding="utf-8")
            note(f"Wrote {short_path(path.resolve())}")
        except OSError as e:
            note(f"Couldn't write {path} ({e.strerror or e}).")

    def models(self) -> None:
        """/models: another downloaded model, with this conversation kept."""
        from . import switcher, ui
        if not self.switch:
            note("This chat uses a model you started yourself, so Tlav can't switch it here.")
            return
        rows = [m for m in switcher.models() if m["kind"] == "chat"]
        for i, m in enumerate(rows, 1):
            tag = accent("  in use") if m["active"] else dim("  may be slow here") if m["slow"] else ""
            print(f"  {dim(f'{i:>2}')}  {white(m['name'])}{' ' * max(2, 44 - cells(m['name']))}{dim(m['size'])}{tag}")
        if len(rows) < 2:
            note("Only one model so far. In a terminal,  tlav setup  gets another.")
            return
        if not sys.stdin.isatty():
            return
        try:
            pick = input(ui.prompt(dim("  Which one? Its number (Enter keeps this one): "))).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not pick:
            return
        if not (pick.isdecimal() and 1 <= int(pick) <= len(rows)):
            note(f"That isn't a number from 1 to {len(rows)}.")
            return
        m = rows[int(pick) - 1]
        if m["active"]:
            note(f"{m['name']} is already in use.")
            return
        with ui.Step("Switching") as step:
            step.status(f"loading {m['name']}")
            try:
                with ui.quiet():
                    self.url, info, why = self.switch(m["path"])
            except KeyboardInterrupt:
                step.fail("stopped. Type `tlav` to start a model again")
                return
            if why:
                step.fail(why)
            else:
                step.done(f"now chatting with {m['name']}, this conversation goes on")
        if not info:
            return
        self.info, self._sees, self.read_tps, self.speeds = info, None, None, []
        self._cant_count = False
        COUNTED.clear()
        self.ctx = int(info.get("ctx") or 4096)
        self.max_tokens = max(256, min(2048, self.ctx // 2))
        self.reasons, self.think = bool(info.get("reasons", False)), default_think(info)
        self.check_reasons()
        self._warned = set()

    # -- the web, when asked
    def online(self, kind: str, arg: str, skill: Optional[dict] = None) -> bool:
        """/read ADDRESS [QUESTION] and /search WORDS (also for /tlav, once allowed): the only things that leave this
        computer. True when an answer was asked for."""
        from . import online, ui
        words = arg.split()
        if not words:
            print(dim("  Usage: /read https://example.com what does it cost?" if kind == "read" else
                      "  Usage: /search best budget graphics card"))
            return False
        if kind == "read":
            try:
                online.clean_url(words[0])             # (a typo is said before anything is asked)
            except online.OnlineError as e:
                print("  " + accent("!") + f" {e}")
                return False
        ok = online.allowed()
        if ok is False:
            print(dim("  " + online.OFF))
            return False
        if ok is None:
            if not sys.stdin.isatty():
                print(dim("  This goes online. Allow it once with:  tlav web on"))
                return False
            fit = online.tools_fit()[0] and not online.tools_ready()
            print(f"  {accent('?')} {white('Go online for this?')}")
            print(dim("    /search sends the words you type to " + online.ENGINES[online.engine()] + ", and opens the pages it finds. "
                      "/read opens the page you give.\n    Your chat and files are never sent."
                      + (f"\n    Tlav also gets better web tools in the background ({online.TOOLS_SIZE}, in its own folder)." if fit else "")
                      + "\n    Asked only once;  tlav web off  turns it off."))
            if not ui.ask("Allow it?", ended="n"):
                print(dim("  Fine, nothing was sent."))
                return False
            online.allow(True)
            online.install_in_background()
        try:
            if kind == "read":
                url = online.clean_url(words[0])
                question = arg.strip()[len(words[0]):].strip()
                print(dim(f"  Opening {url}"))
                p = online.read(url)
                self.pending.append({"name": p["title"], "url": p["url"], "date": p["date"], "text": p["text"]})
            else:
                question = " ".join(words)
                want = online.read_tokens(self.info.get("est_tps"), self.read_tps)
                want = min(want, max(300, self.ctx - self.max_tokens - 400))
                print(dim(f"  Searching {online.ENGINES[online.engine()]}: \"{question[:400]}\""))
                got = online.search(question, int(want * 3.2), online.pages_for(want))
                if got["note"]:
                    print(dim(f"  ({got['note']})"))
                print(dim("  Reading " + ", ".join(dict.fromkeys(r["site"] for r in got["results"]))))
                self.pending += [{"name": r["title"], "url": r["url"], "date": r["date"], "n": r["n"], "text": r["text"]}
                                 for r in got["results"]]
        except online.OnlineError as e:
            print("  " + accent("!") + f" {e}")
            return False
        except KeyboardInterrupt:
            print(dim("  Stopped."))
            return False
        if skill:
            self.ask(question, tag=(skill["name"], question))
        else:
            self.ask(question)
        return True

    def menu(self) -> Optional[str]:
        """The list a lone "/" opens. Returns the command line to run, or None."""
        from . import ui
        rows = [c for c in COMMANDS if self.reasons or c[0] not in ("think", "thoughts")]
        rows += [(s["name"], "[TEXT]", s["description"]) for s in skills.all_skills()]
        room = max(12, width() - 19)
        for i, (name, arg, what) in enumerate(rows, 1):
            if len(what) > room:
                what = what[:room - 1].rstrip() + "…"
            print(f"  {dim(f'{i:>2}')}  {accent('/' + name)}{' ' * max(1, 11 - len(name))}{soft(what)}")
        print()
        try:
            pick = input(ui.prompt(dim("  Number or name (Enter closes): "))).strip().lstrip("/")
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not pick:
            return None
        head, _, rest = pick.partition(" ")
        hit = rows[int(head) - 1] if head.isdecimal() and 1 <= int(head) <= len(rows) else \
            next((c for c in rows if c[0] == head.lower()), None) or next((c for c in rows if c[0].startswith(head.lower())), None)
        if not hit:
            print(dim(f"  There's no '{head}' in the list."))
            return None
        if not rest and hit[1] and not hit[1].startswith("["):
            try:
                rest = input(ui.prompt(dim(f"  /{hit[0]} "))).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return None
            if not rest and hit[0] != "system":
                return None
        return f"/{hit[0]} {rest}".strip()

    def autosave(self) -> None:
        if any(m["role"] == "user" for m in self.messages):
            try:
                self.save("last")
            except OSError:
                pass       # a full disk must not stop the chat; /save reports it when asked

    # -- loop
    def read(self) -> Optional[str]:
        # \001/\002 mark the colour codes as invisible for readline, and the reset must come before
        # the final space: readline drops a code at the very end, which left typed text orange.
        line = input("\001\033[38;5;209m\002›\001\033[0m\002 " if _COLOR else "› ")
        if line.strip() != '"""':
            # a pasted email or list arrives as several lines at once: one message, not one per line
            lines = [line]
            # (only from a keyboard: piped input is read ahead, so each line there is its own message)
            while sys.stdin.isatty() and not line.lstrip().startswith("/") and _more_waiting():
                try:
                    lines.append(input(""))
                except EOFError:
                    break
            return "\n".join(lines).strip()
        lines = []
        while True:
            more = input("\001\033[38;5;246m\002·\001\033[0m\002 " if _COLOR else "· ")
            if more.strip() == '"""':
                return "\n".join(lines).strip()
            lines.append(more)

    def loop(self) -> None:
        self.check_reasons()
        self.header()
        self.news()
        _setup_readline()
        if hasattr(signal, "SIGHUP"):
            # The terminal was closed (or the SSH link dropped): save and quit, even under nohup,
            # instead of spinning on a terminal that's gone and taking the model's processor time.
            def _hangup(*_):
                raise EOFError
            try:
                signal.signal(signal.SIGHUP, _hangup)
                _watch_terminal(self.autosave)
            except (ValueError, OSError):
                pass
        while True:
            try:
                line = self.read()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print(dim("\n  (Ctrl+D or /exit to quit)"))
                continue
            if not line and not self.pending:
                continue
            if line == "/":
                line = self.menu()
                if not line:
                    continue
            name, arg = parse_command(line)
            was, waiting = list(self.messages), list(self.pending)
            try:
                if name:
                    if not self.command(name, arg):
                        break
                    if _COLOR and name not in ("read", "url", "search", "google", "retry", "again"):
                        print()
                    continue
                self.ask(arg)
            except EOFError:             # hung up mid-answer
                break
            except KeyboardInterrupt:    # while a file was being read, the model started again...: only that stops
                print(dim("\n  Stopped."))
                if self.messages and self.messages[-1]["role"] == "user":        # asked, but never answered
                    self.messages, self.pending = was, waiting
        self.autosave()
        if not self.stopped:
            if server.healthy(self.url):
                print(dim("  Bye. The model keeps running in the background: `tlav` brings you back, "
                          "`tlav stop` frees its memory."))
            else:
                print(dim("  Bye. The model has stopped; type `tlav` to start it again."))


# ------------------------------------------------------------------ small system helpers

def copy_text(text: str) -> bool:
    for cmd in (["pbcopy"], ["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-b", "-i"], ["clip"]):
        if shutil.which(cmd[0]):
            try:
                # Windows' clip reads plain bytes in an old code page ("café" came out as "cafÃ©"), but knows UTF-16
                data = text.encode("utf-16") if cmd[0] == "clip" else text.encode()
                subprocess.run(cmd, input=data, check=True, timeout=5)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


def _quiet_keys() -> Callable[[], None]:
    """While an answer is written, keys pressed are not drawn over it (the terminal's own '^C'
    left stray characters inside the answer). Returns the function that turns echo back on."""
    try:
        import termios
        fd = sys.stdin.fileno()
        if not sys.stdin.isatty():
            return lambda: None
        old = termios.tcgetattr(fd)
        new = termios.tcgetattr(fd)
        new[3] &= ~(termios.ECHO | getattr(termios, "ECHOCTL", 0))
        termios.tcsetattr(fd, termios.TCSANOW, new)
    except Exception:  # noqa: BLE001 - Windows, or not a terminal
        return lambda: None

    def restore() -> None:
        try:
            termios.tcsetattr(fd, termios.TCSANOW, old)
        except Exception:  # noqa: BLE001
            pass
    return restore


def _watch_terminal(on_gone: Callable[[], None]) -> None:
    """When the terminal goes away (window closed, SSH dropped), the line editor can spin on it at
    full speed, stealing the model's processor, and never return to Python. A quiet background check
    saves the conversation and ends the chat instead (the model itself keeps running, as with /exit)."""
    try:
        import termios
        fd = sys.stdin.fileno()
        termios.tcgetattr(fd)
    except Exception:  # noqa: BLE001 - Windows, or not a terminal (termios.error isn't an OSError)
        return                               # nothing to watch

    def check():
        while True:
            time.sleep(2)
            try:
                termios.tcgetattr(fd)
            except (OSError, termios.error):
                try:
                    on_gone()
                finally:
                    os._exit(0)

    threading.Thread(target=check, daemon=True).start()


def _more_waiting(wait: float = 0.04) -> bool:
    """More typed input is already there (the rest of a paste), not a person typing the next line."""
    try:
        if os.name == "nt":
            import msvcrt
            end = time.time() + wait
            while time.time() < end:
                if msvcrt.kbhit():
                    return True
                time.sleep(0.005)
            return False
        import select
        return bool(select.select([sys.stdin], [], [], wait)[0])
    except (OSError, ValueError, ImportError):
        return False


def _setup_readline() -> None:
    try:
        import atexit
        import readline
    except ImportError:  # Windows without pyreadline
        return
    hist = config.home() / "chat_history"
    try:
        readline.read_history_file(hist)
    except OSError:
        pass
    readline.set_history_length(1000)
    try:                                       # Tab finishes a /command
        names = [f"/{c} " for c in [c for c, _, _ in COMMANDS] + [s["name"] for s in skills.all_skills()]]
        readline.set_completer_delims(" ")
        readline.set_completer(lambda text, k: ([n for n in names if text.startswith("/") and n.startswith(text)] + [None])[k])
        readline.parse_and_bind("bind ^I rl_complete" if "libedit" in (readline.__doc__ or "") else "tab: complete")
    except Exception:  # noqa: BLE001 - only a convenience
        pass
    atexit.register(lambda: _write_history(readline, hist))


def _write_history(readline, hist: Path) -> None:
    try:
        readline.write_history_file(hist)
    except OSError:
        pass


def default_think(info: Dict) -> bool:
    """Reason before answering only where it pays: a fast PC and a model big enough to reason
    well (tiny models can spend minutes second-guessing a greeting)."""
    if not info.get("reasons", False):
        return False
    try:
        from . import config
        wanted = {"thinking": True, "fast": False}.get(config.load_state().get("purpose"))
    except Exception:  # noqa: BLE001
        wanted = None
    if wanted is not None:
        return wanted                    # what the person chose in setup ("deep thinking" / "fast answers")
    params = info.get("params_b")
    return float(info.get("est_tps") or 0) >= 8 and (params is None or params >= 3)


# a graph the model wrote for the web chat to draw (```plot)
PLOT_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*(plot|graph|chart)\s*$", re.M | re.I)

# models made for medical questions, known by name when they aren't in the catalog
HEALTH_NAMES = re.compile(r"med-?gemma|medical|clinical|meditron|biomistral|med42|openbiollm", re.I)


def file_info(path: str, ctx: Optional[int] = None, est_tps: Optional[float] = None) -> Dict:
    """Header details for any GGUF file (used when the running model isn't the set-up one)."""
    from . import gguf
    stem = Path(path).stem
    m = re.match(r"(.+?)[-.](I?Q\d[A-Z0-9_]*|BF16|F16|FIT[0-9.]*G?)(?:[-.].*)?$", stem, re.I)
    name, quant = (m.group(1), m.group(2).upper()) if m else (stem, "")
    if "_" in name:                      # publisher prefix: Qwen_Qwen3.5-0.8B -> Qwen3.5-0.8B
        head, rest = name.split("_", 1)
        if rest.lower().startswith(head.lower()) or (head.islower() and head.isalpha()):
            name = rest                  # ...and google_gemma-3-1b -> gemma-3-1b
    name = name.replace("_", " ").replace("-", " ")
    info = {"model": name, "quant": quant, "ctx": ctx, "est_tps": est_tps, "where": "this PC",
            "health": bool(HEALTH_NAMES.search(stem))}
    try:
        g = gguf.read(path)
        info.update(reasons=g.reasons, params_b=g.n_params / 1e9)
    except (ValueError, OSError, EOFError):
        info.update(reasons=False)          # unknown: no Reasoning switch (the running engine is asked too)
    return info


def running_info(status: Dict) -> Dict:
    """Details of the model the server is actually running."""
    active = status.get("active") or {}
    path = status.get("model_path")
    if not path or (active.get("path") and Path(active["path"]).resolve() == Path(path).resolve()):
        info = model_info(active)
        if info and config.load_state().get("purpose") == "health":
            info["health"] = True          # set up for health questions: the note shows with any model
    else:
        info = file_info(path, ctx=status.get("ctx"))
    rpc = config.load_state().get("server_rpc")
    if rpc:
        info["where"] = f"{len(rpc) + 1} computers"
    return info


def model_info(active: Optional[dict]) -> Dict:
    """Header details from the set-up model's plan."""
    if not active:
        return {}
    p = active.get("plan", {})
    from . import catalog
    try:
        name = catalog.get(p.get("model", "")).name
    except KeyError:
        name = Path(active.get("path", "model")).stem
    nodes = p.get("nodes")
    try:
        m = catalog.get(p.get("model", ""))
        reasons, params, health = "reasoning" in m.tags, m.params_b, "health" in m.tags
    except KeyError:
        reasons, params, health = False, None, bool(HEALTH_NAMES.search(Path(active.get("path", "")).stem))
    return {"health": health, "model": name, "quant": p.get("quant", ""), "reasons": reasons, "params_b": params, "ctx": active.get("settings", {}).get("ctx") or p.get("ctx"),
            "where": f"{len(nodes)} computers" if nodes else "this PC", "est_tps": p.get("est_tps")}
