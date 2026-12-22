"""Tlav chat: a terminal chat for the model Tlav set up.

Streams answers, shows speed after each reply, keeps conversations on disk,
trims old turns to fit the model's context and lets Ctrl+C stop an answer
without leaving the chat. Standard library only.
"""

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

from . import config, server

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
    ("file", "PATH", "give it a file: PDF, Word, Excel, PowerPoint, text, code, CSV (or a picture)"),
    ("new", "", "start a fresh conversation"),
    ("think", "[on|off]", "let the model reason before answering (slower, smarter)"),
    ("thoughts", "", "show or hide the reasoning text itself"),
    ("system", "TEXT", "set how the assistant should behave (empty: clear)"),
    ("temp", "X", "creativity, 0 = precise, 1 = creative"),
    ("save", "[NAME]", "save this conversation"),
    ("load", "NAME", "open a saved conversation (/load last = the previous one)"),
    ("list", "", "list saved conversations"),
    ("copy", "", "copy the last answer"),
    ("context", "", "how full the model's memory is"),
    ("compact", "", "turn the older part of this chat into a short summary (frees memory)"),
    ("stats", "", "speed, memory and model details"),
    ("web", "", "open the browser chat"),
    ("help", "", "everything you can type"),
    ("stop", "", "stop the model and quit"),
    ("exit", "", "quit (the model keeps running in the background)"),
]

HELP = """\
  /new              start a fresh conversation
  /system TEXT      set how the assistant should behave (empty: clear)
  /think [on|off]   let the model reason before answering (slower, smarter)
  /thoughts         show or hide the reasoning text itself
  /temp X           creativity, 0 = precise, 1 = creative (now {temp})
  /save [NAME]      save this conversation
  /load NAME        open a saved conversation (/load last = the previous one)
  /list             list saved conversations
  /search WORDS     look something up on the web, with links to the pages used
  /read ADDRESS     open one web page and answer from it (add a question after the address)
  /file PATH        give it a file: PDF, Word, Excel, PowerPoint, text, code, CSV (or a picture)
  /copy             copy the last answer
  /stats            speed, memory and model details
  /context          how full the model's memory is
  /compact          turn the older part of this chat into a short summary (frees memory)
  /web              open the browser chat
  /stop             stop the model and quit
  /                 pick a command from a list (or press Tab after typing its first letters)
  /exit             quit (the model keeps running in the background)
  \"\"\"               start/end a message with several lines
  Ctrl+C stops an answer; Ctrl+D quits. Only /search and /read go online.
  Outside the chat:  tlav help  lists everything else, e.g.
    tlav remove      delete models      tlav uninstall   remove Tlav
    tlav update      update now         tlav stop        free the memory"""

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
        self.verbs = list(verbs or VERBS)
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
        self.write_t0 = 0.0
        self.markdown = True     # show **bold**, `code` and headings as styles, not symbols
        self.bold = self.code = self.heading = self.star = False
        self.t_bold = self.t_code = False   # the style already on screen (vs. still in the pending word)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True) if enabled else None

    def _frame(self) -> str:
        # the pen's colour code resets the terminal, so put the text style back right after it
        return accent(self.FRAMES[self.i % 4]) + self._restore()

    def _restore(self) -> str:
        """The style the text on screen is in right now (base colour, bold, code)."""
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
    def count(self, n: int = 1) -> None:
        """One more token of the answer arrived."""
        self.tokens += n

    def _status_text(self) -> str:
        secs = max(0.0, time.time() - (self.write_t0 or time.time()))
        tps = self.tokens / secs if secs >= 0.5 else 0.0
        return f"  {self.tokens} tokens · {tps:.1f} tokens/s · {int(secs)}s" + "   Ctrl+C stops"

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
    MARKS = {"\x01": "\033[1m", "\x02": "\033[22m", "\x03": "\033[38;5;180m", "\x04": ""}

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
                ch = (base if ch == "\x04" else self.MARKS[ch]) if _COLOR else ""
            out.append(ch)
        return "".join(out)

    def _word_out(self) -> str:
        """Print the pending word, moving to a new indented line first if it doesn't fit."""
        w, self.word = self.word, ""
        if not w:
            return ""
        limit = self.limit
        out = []
        n = len(self._visible(w))
        if self.col + n > limit and self.col > 2:
            out.append("\n  ")
            self.col = 2
        if n > limit - self.col:            # a word longer than a whole line: cut it (plain)
            w = self._visible(w)
            while len(w) > limit - self.col:
                cut = limit - self.col
                out.append(self._paint(w[:cut]) + "\n  ")
                w, self.col = w[cut:], 2
            n = len(w)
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
        """Word-wrap streamed text to the terminal width, keeping the 2-space indent.
        Letters wait in `word` until the word ends, so a word is never split."""
        out = []
        for ch in text:
            if self.star:                   # a lone '*' before this character
                self.star = False
                if ch == "*":               # '**' toggles bold
                    self.bold = not self.bold
                    self.word += "\x01" if self.bold else "\x02"
                    continue
                at_line_start = not self.word and self.col <= 2
                self.word += "•" if (ch == " " and at_line_start) else "*"
            if ch == "*" and self.markdown:
                self.star = True
            elif ch == "`" and self.markdown:
                self.code = not self.code
                self.word += "\x03" if self.code else "\x04"
            elif ch == "\n":
                if self.bold or self.code or self.heading:     # markdown never spans lines
                    self.word += ("\x02" if self.bold or self.heading else "") + ("\x04" if self.code else "")
                    self.bold = self.code = self.heading = False
                out.append(self._word_out() + "\n")
                self.col = 0
            elif ch == " ":
                if (self.markdown and self.word and self.col <= 2 and len(self.word) <= 6
                        and set(self.word) == {"#"}):           # '## Heading' -> a bold line
                    self.word, self.heading = "\x01", True
                    continue
                out.append(self._word_out())
                if self.col < self.limit:
                    out.append(" ")
                    self.col += 1
            else:
                self.word += ch
        return "".join(out)

    def write(self, text: str, style=None) -> None:
        if not self.on:
            sys.stdout.write(style(text) if style else text)
            sys.stdout.flush()
            return
        with self.lock:
            out = ""
            if style is not self.style:     # finish the pending word in its own style
                out = self._word_out()
                self.style = style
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
                if self.star:
                    self.word += "*"
                    self.star = False
                sys.stdout.write("\b \b" + self._word_out() + ("\033[0m" if _COLOR else ""))
                self._status_end()
            else:
                sys.stdout.write("\r\033[K")
            sys.stdout.flush()


# ------------------------------------------------------------------ pure helpers (unit tested)

def estimate_tokens(messages: List[dict]) -> int:
    return sum(int(len(m.get("content") or "") / CHARS_PER_TOKEN) + 4 + 600 * len(m.get("media") or [])
               for m in messages)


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
             "explain").split())


def _terms(s: str) -> List[str]:
    out = []
    for w in re.findall(r"[^\W_]+(?:[.,:/-][^\W_]+)*", s.lower()):
        digit = any(ch.isdigit() for ch in w)
        if (len(w) >= 3 or digit and len(w) >= 2) and w not in _STOP:
            out.append(w if digit else (re.sub(r"(ingly|edly|ing|ed|es|s)$", "", w) or w))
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
            cut = para.rfind(". ", 0, 1000)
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
    q = set(_terms(question))
    tf = []
    for c in ch:
        m: Dict[str, int] = {}
        for t in _terms(c):
            m[t] = m.get(t, 0) + 1
        tf.append(m)
    avg = sum(len(c) for c in ch) / len(ch)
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
    req = urllib.request.Request(url + "/tokenize", data=json.dumps({"content": text}).encode(),
                                 headers=server.headers({"Content-Type": "application/json"}))
    try:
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
    x = re.sub(r"<(w:tab|a:tab)\b[^>]*/>", "\t", x)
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
        shared = [_html.unescape(re.sub(r"<[^>]+>", "", m)) for m in
                  re.findall(r"<si>([\s\S]*?)</si>", read("xl/sharedStrings.xml") if "xl/sharedStrings.xml" in names else "")]
        titles = re.findall(r'<sheet\b[^>]*\bname="([^"]*)"', read("xl/workbook.xml")) if "xl/workbook.xml" in names else []
        sheets = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                        key=lambda n: int(re.search(r"(\d+)\.xml", n).group(1)))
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
    if ext in (".doc", ".ppt", ".xls"):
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

    @property
    def cut(self) -> bool:
        """The stream ended without the server finishing the answer (it crashed, or a cluster
        worker dropped out) and not because the user pressed Ctrl+C."""
        return not self.finished and not self.stopped


def stream(url: str, messages: List[dict], temperature: float, max_tokens: int, think: Optional[bool],
           on_text: Callable[[str, str], None]) -> Answer:
    """POST a streaming chat request; calls on_text(kind, text) as tokens arrive."""
    body = {"messages": wire(messages), "stream": True, "max_tokens": max_tokens, "temperature": temperature,
            "timings_per_token": False}
    if think is not None:
        body["chat_template_kwargs"] = {"enable_thinking": think}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=server.headers({"Content-Type": "application/json"}))
    ans, split, t0, first = Answer(), ThinkSplitter(), time.time(), None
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
                    ans.tokens = int(t.get("predicted_n") or ans.tokens)
                    ans.tps = float(t.get("predicted_per_second") or ans.tps)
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
                    if not ans.tps:
                        ans.tokens += 1   # rough count until the server reports timings
                    guard["busy"] = True
                    try:
                        on_text(kind, text)
                    finally:
                        guard["busy"] = False
                    if guard["pending"]:
                        raise KeyboardInterrupt
    except KeyboardInterrupt:
        ans.stopped = True
    finally:
        if old_int is not None:
            signal.signal(signal.SIGINT, old_int)
    ans.seconds = time.time() - t0
    if not ans.tps and first and ans.tokens:
        ans.tps = ans.tokens / max(0.01, time.time() - first)
    ans.text = ans.text.strip()
    return ans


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


class Chat:
    def __init__(self, url: str, info: Dict, system: Optional[str] = None, think: Optional[bool] = None,
                 restart=None):
        self.url = url
        self.restart = restart               # starts the model again (returns its URL), when Tlav runs it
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

    def _answer_room(self, prompt: List[dict], budget: int) -> int:
        """How long the answer may be: all the memory the question leaves free (at least `budget`, which
        decides how much history is kept). Long workings and explanations aren't cut at a fixed length."""
        return max(budget, self.ctx - estimate_tokens(prompt) - 64)

    def header(self) -> None:
        i = self.info
        print()
        print(f"  {accent('■')} {white('Tlav')}  {white(str(i.get('model', 'local model')))}  {soft(i.get('quant', ''))}")
        extra = f" · reasoning {'on' if self.think else 'off'}" if self.reasons else ""
        print(soft(f"    {i.get('where', 'this PC')} · {self.ctx} tokens of memory · offline{extra}"))
        if i.get("health"):
            from .planner import HEALTH_NOTE
            print(soft("    " + HEALTH_NOTE))
        print(dim("    / commands · /search the web · Ctrl+C stops an answer · tlav help for everything else\n"))

    def _fit_files(self, docs: List[dict], question: str) -> List[dict]:
        """Files longer than the model can read at once, compressed to what matters for the question
        (measured with the model's own tokenizer). Says so, and says when a file is too big for it."""
        budget = max(self.max_tokens, self.ctx // 2) if (self.think and self.reasons) else self.max_tokens
        history = max(min(estimate_tokens(self.messages), int(self.ctx * .15)), int(self.ctx * .1))
        room = max(200, self.ctx - budget - history - int(len(question) / CHARS_PER_TOKEN) - 96)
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

    def ask(self, text: str, _retried: bool = False, _direct: bool = False) -> None:
        files, self.pending = self.pending, []
        if not (_retried or _direct):            # asked again after a hiccup: still from the same pages
            self._sources = [f for f in files if f.get("url")]
        sources = getattr(self, "_sources", [])
        if files:
            docs = [f for f in files if "text" in f]
            pics = [f["image"] for f in files if "image" in f]
            if not text.strip():
                text = ("Describe this picture." if pics and not docs else
                        "Summarise this web page briefly." if sources and len(docs) == 1 else
                        "Read the attached file and summarise it briefly." if len(docs) == 1 else
                        "Read the attached files and summarise each one briefly.")
            if docs:
                docs = self._fit_files(docs, text)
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
            self.messages.append({"role": "user", "content": text})
        self._sent_pictures = self.messages[-1].get("media") or []
        # thinking needs room for the reasoning *and* the answer
        budget = max(self.max_tokens, self.ctx // 2) if (self.think and self.reasons) else self.max_tokens
        prompt, dropped = trim_history(self.messages, self.ctx, budget)
        if dropped:
            print(dim(f"  (oldest {dropped} messages left out so the model has room to answer)"))
        room = self.ctx - budget - estimate_tokens(prompt[:-1]) - 16
        if estimate_tokens(prompt[-1:]) > room:
            prompt[-1] = dict(prompt[-1], content=shorten(prompt[-1]["content"], room))
            print(dim("  (your message is longer than this model can hold at once; Tlav kept its start and end)"))
        if estimate_tokens(prompt[-1:]) > 2500:
            print(dim("  (a long message: the model reads all of it before the first word, which can take a few "
                      "minutes on an older PC)"))
        # from a web page it should repeat facts, not get creative (a small model at 0.7 made up a height)
        temperature = min(self.temperature, 0.2) if sources else self.temperature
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
                    mark.write("\n\n  " if state["kind"] == "think" else "\n  ")
                if kind == "think":
                    mark.write("thinking · ", dim)
                state["kind"] = kind
            out = chunk.replace("\n", "\n  ")
            if kind == "answer":
                mark.count()
            mark.write(out, dim if kind == "think" else None)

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
                    mark.write(rest.replace("\n", "\n  "))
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
                        mark.write(dim("\n  (older messages left out: this chat is bigger than the model "
                                       "can hold at once)\n  "))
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
            print(dim("  (the answer reached its length limit; ask it to continue)"))
        if ans.text:
            self.messages.append({"role": "assistant", "content": ans.text})
            if PLOT_FENCE.search(ans.text):
                print(dim("  (the web chat draws this: type  tlav  and choose the browser)"))
            self.last = ans.text
        else:
            self.messages.pop()
            if ans.reasoning and not ans.stopped and self.think and self.reasons and not _direct:
                # it thought until it ran out of room (small models go round in circles): ask again
                # with reasoning off, so there is an answer
                print(dim("  It thought for too long without an answer: asking again with reasoning off..."))
                self.pending = [{"name": "picture", "image": x} for x in self._sent_pictures]
                self.think = False
                try:
                    self.ask(text, _retried=_retried, _direct=True)
                finally:
                    self.think = True
                return
            if ans.reasoning and not ans.stopped:
                print(dim("  It used all its room thinking and never got to the answer. /think off answers "
                          "directly; /thoughts shows the reasoning."))
        if ans.tps:
            self.speeds.append(ans.tps)
        self.read_tps = ans.read_tps or self.read_tps
        if sources and ans.text:
            print(dim("  Sources" if len(sources) > 1 else "  Source"))
            for f in sources:
                print("  " + (accent(f"[{f['n']}]") + " " if f.get("n") else "") + soft(f["name"]) + dim("  " + f["url"]))
        stop = " · stopped" if ans.stopped else ""
        if ans.stopped and not ans.tokens:
            print("  " + dim("stopped") + "\n")
            return
        print("  " + dim(f"{ans.tokens} tokens · ") + accent(f"{ans.tps:.1f} tokens/s")
              + dim(f" · {ans.seconds:.1f}s{stop}") + "\n")
        self._memory_note()

    # -- the model's memory (context window) ------------------------------------------------
    def context(self) -> dict:
        """What fills the model's memory now (estimated): instructions (with any summary), the
        conversation, and the room kept free for the answer."""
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
                print(dim(f"  (this chat fills {min(c['pct'], 99)}% of the model's memory: /compact turns the older "
                          "part into a short summary, /new starts fresh)\n"))
                return

    def show_context(self) -> None:
        c = self.context()
        width = 24
        fill = min(width, round(width * min(1.0, c["used"] / c["room"])))
        bar = "\u2588" * fill + "\u2581" * (width - fill)
        pct = "full" if c["pct"] > 100 else f"{c['pct']}%"
        print(f"  context \u2595{bar}\u258f {pct} · ~{c['used']:,} of {c['room']:,} tokens"
              + dim(f"  ({self.info.get('model') or 'the model'} holds {c['ctx']:,})"))
        print(dim(f"    instructions{' and summary' if SUMMARY_HEAD in self._system_text() else ''}  {c['system']:,}"))
        print(dim(f"    conversation  {c['conversation']:,}"))
        print(dim(f"    kept free for the answer  {c['answer']:,}" + (" (with thinking)" if self.think and self.reasons else "")))
        print(dim("    When it's full the oldest messages are left out first; /compact summarizes them instead."))

    def _system_text(self) -> str:
        return self.messages[0]["content"] if self.messages and self.messages[0]["role"] == "system" else ""

    def compact(self) -> None:
        """Turn everything but the last two exchanges into a short summary the model writes (Tlav's own
        shortening if it can't), kept with the instructions so the model still knows what came before."""
        turns = [m for m in self.messages if m["role"] in ("user", "assistant")]
        if len(turns) < 6:
            print(dim("  Nothing to compact yet: the chat is still short."))
            return
        # the last two exchanges stay word for word, or only the last one when two would fill half the room
        n = 2 if estimate_tokens(turns[-4:]) > self.context()["room"] / 2 else 4
        keep, older = turns[-n:], turns[:-n]
        base, _, prev = self._system_text().partition(SUMMARY_HEAD)
        base = base.rstrip()
        before = estimate_tokens(self.messages)
        src = ("Earlier summary: " + prev.strip() + "\n\n" if prev.strip() else "") + "\n\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in older)
        limit = int(self.ctx * 0.55 * CHARS_PER_TOKEN)
        if len(src) > limit:
            src = src[:int(limit * 0.4)] + "\n[…]\n" + src[-int(limit * 0.6):]
        print(dim("  Compacting: the model is writing a short summary of the earlier messages..."))
        text, local = "", False
        try:
            ask = [{"role": "system", "content": "You write short, faithful summaries of conversations."},
                   {"role": "user", "content": src + "\n\nSummarize the conversation above so you can continue it later: "
                    "the facts, names, numbers, code and file names, decisions and open questions. Under 200 words, "
                    "plain sentences or short bullets. Write only the summary."}]
            ans = stream(self.url, ask, 0.2, 360, False if self.reasons else None, lambda kind, chunk: None)
            text = re.sub(r"<think>[\s\S]*?</think>", "", ans.text or "").strip()
        except (urllib.error.URLError, OSError, ValueError, KeyboardInterrupt):
            text = ""
        if len(text) < 40:
            local = True
            text = "\n".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: "
                              + shorten(" ".join(m["content"].split()), 60, CHARS_PER_TOKEN) for m in older[-12:])
        system = (base + "\n\n" if base else "") + SUMMARY_HEAD + text
        self.messages = [{"role": "system", "content": system}] + keep
        self._warned = set()
        saved = max(0, before - estimate_tokens(self.messages))
        print(dim(f"  Compacted: {len(older)} messages into a short summary"
                  f"{' (shortened by Tlav: the model did not answer)' if local else ''}, about {saved:,} tokens freed."))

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
        except Exception as err:  # noqa: BLE001
            print("  Couldn't restart it (" + str(err)[:80] + "). " + self._restart_hint())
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
        if name in ("help", "h", "?"):
            print(HELP.format(temp=self.temperature))
        elif name in ("new", "reset", "clear"):
            self.autosave()
            self.messages = [m for m in self.messages[:1] if m["role"] == "system"]
            self._warned = set()
            print(dim("  New conversation."))
        elif name == "system":
            _, _, summary = self._system_text().partition(SUMMARY_HEAD)
            self.messages = [m for m in self.messages if m["role"] != "system"]
            text = (arg + "\n\n" if arg else "") + (SUMMARY_HEAD + summary if summary else "")
            if text.strip():
                self.messages.insert(0, {"role": "system", "content": text.strip()})
            print(dim("  System prompt " + ("set." if arg else "cleared.")))
        elif name in ("thoughts", "thought") and self.reasons:
            self.show_thoughts = {"on": True, "off": False}.get(arg.lower(), not self.show_thoughts)
            print(dim(f"  Reasoning text {'shown as it is written' if self.show_thoughts else 'hidden (the status line shows progress)'}."))
        elif name == "think" and not self.reasons:
            print(dim("  This model answers directly; it has no reasoning mode."))
        elif name == "think":
            self.think = {"on": True, "off": False}.get(arg.lower(), not self.think)
            print(dim(f"  Reasoning {'on: better answers, slower' if self.think else 'off: faster answers'}."))
        elif name in ("temp", "temperature"):
            try:
                want = float(arg)
                self.temperature = max(0.0, min(2.0, want)) if want == want else self.temperature
                note = "" if self.temperature == want else " (it goes from 0 to 2)"
                print(dim(f"  Temperature {self.temperature}{note}."))
            except ValueError:
                print(dim(f"  Usage: /temp 0.7 (now {self.temperature})"))
        elif name == "save":
            name_ = arg or time.strftime("chat-%Y%m%d-%H%M")
            try:
                print(dim(f"  Saved to {self.save(name_)}"))
            except OSError as e:
                print(dim(f"  Couldn't save the chat ({e.strerror or e}). Is the disk full?"))
        elif name in ("load", "open"):
            try:
                found = bool(arg) and self.load(arg)
            except ValueError:
                print(dim(f"  The saved chat '{arg}' is damaged and can't be opened."))
                return True
            if not arg:
                print(dim("  Usage: /load NAME (see /list)"))
            elif found:
                n = sum(1 for m in self.messages if m["role"] != "system")
                print(dim(f"  Loaded '{arg}' ({n} messages). Carry on where you left off."))
            else:
                print(dim(f"  No saved chat '{arg}'. See /list."))
        elif name in ("list", "ls"):
            files = sorted(self.chats_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            for f in files[:20]:
                print(dim(f"  {f.stem:<30} {time.strftime('%d %b %H:%M', time.localtime(f.stat().st_mtime))}"))
            if not files:
                print(dim("  No saved chats yet. /save NAME keeps this one."))
        elif name in ("file", "attach", "image", "picture"):
            got, why = read_attachment(arg, self.sees_pictures())
            if not got:
                print(dim("  " + why))
            else:
                if "text" in got:
                    got["cpt"] = chars_per_token(self.url, got["text"])     # measured once, reused when asking
                self.pending.append(got)
                what = "picture" if "image" in got else f"~{int(len(got['text']) / got['cpt']):,} tokens"
                if got.get("cut"):
                    what += ", only its first 12 MB were read"
                print(dim(f"  Attached {got['name']} ({what}). Now ask about it, or press Enter for a summary."))
        elif name in ("read", "url", "search", "google"):
            self.online("read" if name in ("read", "url") else "search", arg)
        elif name == "copy":
            print(dim("  Copied." if self.last and copy_text(self.last) else
                      "  Nothing to copy." if not self.last else "  No clipboard tool found."))
        elif name in ("context", "ctx"):
            self.show_context()
        elif name == "compact":
            self.compact()
        elif name == "stats":
            st = server.status()
            mem = (st.get("memory") or {}).get("used")
            avg = sum(self.speeds) / len(self.speeds) if self.speeds else 0
            print(dim(f"  model    {self.info.get('model')} {self.info.get('quant', '')}"))
            print(dim(f"  runs on  {self.info.get('where', 'this PC')}"))
            print(dim(f"  memory   {mem:.2f} GB in use" if mem else "  memory   unknown"))
            print(dim(f"  speed    {avg:.1f} tokens/s average" + (f" (estimated {self.info['est_tps']})"
                                                                     if self.info.get("est_tps") else "")))
            print(dim(f"  context  ~{estimate_tokens(self.messages)} of {self.ctx} tokens used (/context for more)"))
        elif name == "web":
            server.open_browser(self.url)
            print(dim(f"  Opened {self.url}"))
        elif name == "stop":
            self.autosave()
            print(dim("  Model stopped, memory freed." if server.stop() else "  The model was not started by Tlav."))
            self.stopped = True
            return False
        else:
            near = [c for c, _, _ in COMMANDS if name and c.startswith(name)]
            print(dim(f"  Unknown command /{name}." + (f" Did you mean /{near[0]}?" if len(near) == 1 else " Type / to see them all.")))
        return True

    # -- the web, when asked
    def online(self, kind: str, arg: str) -> None:
        """/read ADDRESS [QUESTION] and /search WORDS: the only two things that leave this computer."""
        from . import online, ui
        words = arg.split()
        if not words:
            print(dim("  Usage: /read https://example.com what does it cost?" if kind == "read" else
                      "  Usage: /search best budget graphics card"))
            return
        ok = online.allowed()
        if ok is False:
            print(dim("  " + online.OFF))
            return
        if ok is None:
            if not sys.stdin.isatty():
                print(dim("  This goes online. Allow it once with:  tlav web on"))
                return
            fit = online.tools_fit()[0] and not online.tools_ready()
            print(f"  {accent('?')} {white('Go online for this?')}")
            print(dim("    /search sends the words you type to " + online.ENGINES[online.engine()] + ", and opens the pages it finds. "
                      "/read opens the page you give.\n    Your chat and files are never sent."
                      + (f"\n    Tlav also gets better web tools in the background ({online.TOOLS_SIZE}, in its own folder)." if fit else "")
                      + "\n    Asked only once;  tlav web off  turns it off."))
            if not ui.ask("Allow it?", ended="n"):
                print(dim("  Fine, nothing was sent."))
                return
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
            return
        except KeyboardInterrupt:
            print(dim("  Stopped."))
            return
        self.ask(question)

    def menu(self) -> Optional[str]:
        """The list a lone "/" opens. Returns the command line to run, or None."""
        from . import ui
        rows = [c for c in COMMANDS if self.reasons or c[0] not in ("think", "thoughts")]
        for i, (name, arg, what) in enumerate(rows, 1):
            print(f"  {dim(f'{i:>2}')}  {accent('/' + name)}{' ' * max(1, 10 - len(name))}{soft(what)}")
        try:
            pick = input(ui.prompt(dim("  Number or name (Enter closes): "))).strip().lstrip("/")
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not pick:
            return None
        head, _, rest = pick.partition(" ")
        hit = rows[int(head) - 1] if head.isdigit() and 1 <= int(head) <= len(rows) else \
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
            try:
                if name:
                    if not self.command(name, arg):
                        break
                    continue
                self.ask(arg)
            except EOFError:             # hung up mid-answer
                break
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
                subprocess.run(cmd, input=text.encode(), check=True, timeout=5)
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
        names = [f"/{c} " for c, _, _ in COMMANDS]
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
