"""Tlav's terminal look: the wordmark, animated step lines, a download bar and styled questions.

Everything degrades to plain text when the output isn't a real terminal (pipes, logs, CI).
"""

import os
import re
import shutil
import sys
import threading
import time
from typing import Optional

def _windows_vt() -> bool:
    """Ask the Windows console to understand colour and cursor codes. Windows 10/11 can; Windows 7/8
    and the "legacy console" can't, and would print them as junk like ←[38;5;209m, so Tlav uses
    plain text there instead."""
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32          # type: ignore[attr-defined]
        handle = k32.GetStdHandle(-11)        # the console Tlav writes to
        mode = wintypes.DWORD()
        if not k32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        VT, PROCESSED = 0x0004, 0x0001
        if mode.value & VT:
            return True
        return bool(k32.SetConsoleMode(handle, mode.value | VT | PROCESSED))
    except Exception:  # noqa: BLE001
        return False


def _terminal_ok() -> bool:
    """Can this output show colours, boxes and in-place animations? (Decided once, for all of Tlav.)"""
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    return _windows_vt() if os.name == "nt" else True


ON = _terminal_ok()
ORANGE, GREEN, RED = "\033[38;5;209m", "\033[38;5;108m", "\033[38;5;167m"
# DIM is a real mid grey, not the terminal's "faint" style: faint is drawn at half brightness by many
# terminals (Windows Terminal especially) and made Tlav look washed out.
LIGHT, DIM, BOLD, RESET = "\033[38;5;255m", "\033[38;5;246m", "\033[1m", "\033[0m"
SOFT, LINE = "\033[38;5;250m", "\033[38;5;240m"
FRAMES = "▝▗▖▘"     # the logo's orange quarter moving corner to corner


def c(code: str, s: str) -> str:
    return f"{code}{s}{RESET}" if ON else s


def width() -> int:
    return max(40, shutil.get_terminal_size((80, 24)).columns)


_ANSI = re.compile(r"\033\[[0-9;]*m")


def visible_len(text: str) -> int:
    return len(_ANSI.sub("", text))


def fit(text: str, room: int) -> str:
    """Cut text to `room` visible columns (colour codes kept), ending with '…'.
    A line that wraps can't be redrawn in place: each frame would leave a copy behind."""
    if visible_len(text) <= room:
        return text
    out, n, i = [], 0, 0
    while i < len(text) and n < max(0, room - 1):
        m = _ANSI.match(text, i)
        if m:
            out.append(m.group())
            i = m.end()
            continue
        out.append(text[i])
        n += 1
        i += 1
    return "".join(out) + "…" + (RESET if ON else "")


# ------------------------------------------------------------------ wordmark

# 5-row pixel letters; '#' is a filled cell. The logo sits on the left: a light square with an
# orange top-right quarter, the same mark as the website and the chat.
_LETTERS = {
    "T": ["#####", "..#..", "..#..", "..#..", "..#.."],
    "L": ["#....", "#....", "#....", "#....", "#####"],
    "A": [".###.", "#...#", "#####", "#...#", "#...#"],
    "V": ["#...#", "#...#", "#...#", ".#.#.", "..#.."],
}


def wordmark() -> list:
    """The TLAV wordmark as terminal lines (each pixel is two characters wide)."""
    rows = []
    for r in range(5):
        line = []
        for ch in "TLAV":
            line.append("".join("██" if px == "#" else "  " for px in _LETTERS[ch][r]))
        rows.append("  ".join(line))
    logo = [c(LIGHT, "████") + c(ORANGE, "████"), c(LIGHT, "████") + c(ORANGE, "████"),
            c(LIGHT, "████████"), c(LIGHT, "████████"), "        "]
    return [logo[r] + "   " + c(LIGHT, rows[r]) for r in range(5)]


def _wordmark_cells() -> list:
    """The wordmark as rows of (text, colour) cells, so it can be drawn a column at a time.
    Same layout as `wordmark()`: the mark (4 cells), a 3-space gap, then T L A V with 1-cell gaps."""
    rows = []
    for r in range(5):
        cells = [("██", (ORANGE if (r < 2 and k >= 2) else LIGHT)) if r < 4 else ("  ", "") for k in range(4)]
        cells.append(("   ", ""))
        for li, ch in enumerate("TLAV"):
            if li:
                cells.append(("  ", ""))
            cells += [("██", LIGHT) if px == "#" else ("  ", "") for px in _LETTERS[ch][r]]
        rows.append(cells)
    return rows


def _sweep(cells: list, k: int) -> str:
    """One wordmark row with only its first `k` cells drawn, and an orange scan cell leading."""
    out = []
    for i, (txt, col) in enumerate(cells):
        if i < k:
            out.append(c(col, txt) if col and txt.strip() else txt)
        elif i == k and len(txt) == 2:
            out.append(c(ORANGE, "▐▌") if txt.strip() else c(DIM, "▐▌"))
        else:
            out.append(" " * len(txt))
    return "".join(out)


def animations_on() -> bool:
    return ON and not os.environ.get("TLAV_NO_ANIM") and sys.stdout.isatty()


def banner(subtitle: str = "", lines: Optional[list] = None, animate: bool = False) -> None:
    """A welcome box in the spirit of Claude Code's: the mark, a tagline and what happens next.
    With `animate`, the wordmark builds up left to right behind a scan line and the tagline types in."""
    from . import __version__
    w = min(width() - 2, 74)
    if not ON or w < 60:
        print(f"Tlav {__version__} · Old PCs. New minds.")
        if subtitle:
            print(subtitle)
        for ln in lines or []:
            print("  " + ln)
        print()
        return
    inner = w - 4
    top = c(DIM, "╭" + "─" * (w - 2) + "╮")
    bot = c(DIM, "╰" + "─" * (w - 2) + "╯")
    side = c(DIM, "│")

    def row(text: str = "", visible: Optional[int] = None) -> str:
        n = len(re.sub(r"\033\[[0-9;]*m", "", text)) if visible is None else visible
        return f"{side} {text}{' ' * max(0, inner - n)} {side}"

    mark_w = 8 + 3 + 4 * 10 + 3 * 2              # logo, gap, four 5-pixel letters, letter gaps
    tag = f"Old PCs. New minds.  v{__version__}"
    after = [row(), row(c(BOLD, "Old PCs. New minds.") + "  " + c(DIM, "v" + __version__), len(tag))]
    if subtitle:
        after.append(row(c(DIM, subtitle), len(subtitle)))
    if lines:
        after.append(row())
        after += [row(ln) for ln in lines]
    after += [row(), bot]
    animate = animate and animations_on()
    out = sys.stdout
    print(top)
    print(row())
    if not animate:
        for ln in wordmark():
            print(row(ln, mark_w))
        for ln in after:
            print(ln)
        print()
        return
    # draw the empty box, then build the wordmark into it column by column
    cells = _wordmark_cells()
    for _ in range(5):
        print(row("", 0))
    for ln in after:
        print(ln)
    up = 5 + len(after)
    total = len(cells[0])
    try:
        for k in range(0, total + 1):
            frame = "".join("\r\033[K" + row(_sweep(cr, k), mark_w) + "\n" for cr in cells)
            out.write(f"\033[{up}A" + frame + f"\033[{up - 5}B")
            out.flush()
            time.sleep(0.022)
        # final, exact wordmark (same as the still version)
        out.write(f"\033[{up}A" + "".join("\r\033[K" + row(ln, mark_w) + "\n" for ln in wordmark()) + f"\033[{up - 5}B")
        # the tagline types in
        out.write(f"\033[{up - 6}A\r")
        typed = ""
        for ch in "Old PCs. New minds.":
            typed += ch
            out.write("\r\033[K" + row(c(BOLD, typed), len(typed)))
            out.flush()
            time.sleep(0.018)
        out.write("\r\033[K" + after[1] + f"\033[{up - 6}B\r")
        out.flush()
    except KeyboardInterrupt:
        pass
    print()


# ------------------------------------------------------------------ steps

def event(_ev: str, **data) -> None:
    """For the LLIB app (TLAV_EVENTS=1): one JSON line it reads to show progress, charts and results.
    Nothing is printed otherwise."""
    if os.environ.get("TLAV_EVENTS"):
        import json as _json
        sys.__stdout__.write("@@" + _json.dumps(dict(data, ev=_ev)) + "\n")
        sys.__stdout__.flush()


class Step:
    """One line per stage: a moving square while it works, then a settled result.

        with ui.Step("Measuring your computer") as s:
            ...
            s.done("16 GB RAM · 4 cores")
    """
    LABEL = 20

    def __init__(self, label: str, enabled: Optional[bool] = None):
        self.label = label
        self.on = ON if enabled is None else enabled
        self.note = ""
        self.prog: Optional[tuple] = None
        self.tall = False               # a download's bar is on screen: several lines to clear
        self.result: Optional[str] = None
        self.ok = True
        self.t0 = time.time()
        self.i = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.out = sys.stdout           # the real terminal, even while quiet() captures prints

    def _line(self, frame: str, tail: str) -> str:
        return f"\r\033[K  {frame} {self.label:<{self.LABEL}} {tail}"

    def _draw(self):
        if self.prog:
            from . import screen
            if screen.flow():
                self.tall = True
                return self._draw_progress()
        if self.tall:
            self.out.write("\r\033[J")
            self.tall = False
        secs = int(time.time() - self.t0)
        coloured = self.note.startswith("\033")          # e.g. a download bar draws its own colours
        clock = c(DIM, f"{secs}s") if secs and not coloured else ""
        # Keep the whole line inside the window, whatever its size: the elapsed time stays visible
        # and a long note is shortened instead of wrapping onto a second row.
        room = max(8, width() - 1 - (5 + self.LABEL) - (visible_len(clock) + 2 if clock else 0))
        if coloured or not self.note:
            note = fit(self.note, room)
        else:   # plain text: a soft highlight sweeps across it while the step works
            plain = self.note if len(self.note) <= room else self.note[:room - 1] + "…"
            note = shimmer(plain, self.i)
        tail = note + ("  " + clock if clock else "")
        self.out.write(self._line(c(ORANGE, FRAMES[self.i % 4]), tail))
        self.out.flush()

    def _run(self):
        while not self._stop.wait(0.14):
            with self._lock:
                self.i += 1
                self._draw()

    def __enter__(self):
        event("step", label=self.label)
        if self.on:
            self._draw()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def status(self, note: str) -> None:
        """Change the small grey text after the label while the step runs."""
        if note != self.note:
            event("status", label=self.label, note=re.sub(r"\033\[[0-9;]*m", "", note))
        self.note = note
        self.prog = None

    def progress(self, done: int, total: int, speed: float) -> None:
        """A download: a bar with how far, how fast and how long; on setup's pages a wide, quiet one."""
        self.status(bar_line("", done, total, speed).strip())
        self.prog = (done, total, speed)

    def _draw_progress(self) -> None:
        from . import screen
        done, total, speed = self.prog
        share = min(1.0, done / total) if total else 0.0
        wide = min(width() - 4, screen.WIDE)
        pct, left = f"{share * 100:.0f}%", (total - done) / speed if speed > 0 else 0
        facts = f"{_fmt(done)} of {_fmt(total)}  ·  {_fmt(speed)} a second"
        eta = "" if not speed or done >= total else "less than a minute left" if left < 60 else f"{left / 60:.0f} min left"
        gap = " " * max(2, wide - len(pct) - 3 - len(facts) - len(eta))
        rows = [f"  {c(ORANGE, FRAMES[self.i % 4])} {self.label}", "", "  " + screen.meter(share, wide),
                "  " + screen.paint("text", pct) + "   " + screen.paint("mute", facts + gap + eta)]
        self.out.write("\r" + "\n".join(r + "\033[K" for r in rows) + f"\033[{len(rows) - 1}A\r")
        self.out.flush()

    def done(self, result: str = "") -> None:
        self.result = result

    def fail(self, result: str) -> None:
        self.result, self.ok = result, False

    def pause(self):
        """Stop drawing (before printing other lines or asking a question)."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        if self.on:
            self.out.write("\r\033[J" if self.tall else "\r\033[K")       # (a download's bar is several lines)
            self.out.flush()

    def __exit__(self, exc_type, exc, tb):
        self.pause()
        if exc_type is not None and self.result is None:
            self.fail("stopped" if exc_type is KeyboardInterrupt else "failed")
        mark = c(GREEN if self.ok else RED, "■" if self.ok else "✗")
        text = self.result if self.result is not None else ""
        event("done" if self.ok else "fail", label=self.label, text=text)
        if self.on:
            left = 2 + 2 + self.LABEL + 1
            if "\033" not in text and left + len(text) > width() - 1:       # a narrow window: goes on under itself
                import textwrap
                text = ("\n" + " " * left).join(textwrap.wrap(text, max(14, width() - 1 - left)))
            self.out.write(f"  {mark} {self.label:<{self.LABEL}} {text}\n")
        else:
            text = "" if text == "failed" and not self.ok else text       # not "failed: X - failed"
            self.out.write(f"  {'done' if self.ok else 'failed'}: {self.label}" + (f" - {text}" if text else "") + "\n")
        self.out.flush()
        return False


class quiet:
    """Capture what the code inside prints, to show it later (with --details, or if it fails)."""

    def __init__(self, show: bool = False):
        self.show = show
        self.text = ""

    def __enter__(self):
        import contextlib
        import io
        self._buf = io.StringIO()
        self._cm = contextlib.redirect_stdout(self._buf) if not self.show else contextlib.nullcontext()
        self._cm.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._cm.__exit__(exc_type, exc, tb)
        self.text = self._buf.getvalue()
        if exc_type is not None and self.text.strip():
            sys.stdout.write(self.text)          # something went wrong: show everything it said
        return False


NOTES: Optional[list] = None       # while a list, detail() collects here (for setup's next page) instead of printing


class notes:
    """Collect what detail() says inside, to show it on the page that comes next."""

    def __enter__(self) -> list:
        global NOTES
        self.kept, NOTES = NOTES, []
        return NOTES

    def __exit__(self, *_):
        global NOTES
        NOTES = self.kept
        return False


def warn(text: str) -> None:
    """Something the person should know, in orange; collected like detail() when the next page shows it."""
    if NOTES is not None:
        NOTES.append(text)
    else:
        print(c(ORANGE, "  ! " + text))


def detail(text: str) -> None:
    """Dim lines under a step, wrapped to the terminal and indented under the step's result."""
    import textwrap
    if NOTES is not None:
        NOTES.append(text)
        return
    indent = " " * (2 + 2 + Step.LABEL + 1)
    if not ON:
        print(f"      {text}")
        return
    for line in textwrap.wrap(text, width=max(30, width() - len(indent) - 1)):
        print(c(DIM, indent + line))


def prompt(text: str) -> str:
    """Text for input(), its colour codes marked for the line editor once the chat has loaded one: without
    the marks it prints them as "[38;5;246m" (libedit: Macs and many Python builds) or miscounts the line."""
    return re.sub(r"(\033\[[0-9;]*m)", "\001\\1\002", text) if "readline" in sys.modules else text


def ask(question: str, default: str = "y", ended: str = "") -> bool:
    """A yes/no question styled like the steps; Enter takes the default. ended: the answer when there is nobody to
    ask (a script, a closed terminal) and the default isn't safe to assume."""
    hint = "[Y/n]" if default == "y" else "[y/N]"
    line = f"  {c(ORANGE, '?')} {question} {c(DIM, hint)} " if ON else f"  ? {question} {hint} "
    while True:
        try:
            ans = input(prompt(line)).strip().lower()
        except EOFError:
            print()
            return (ended or default) == "y"
        if not ans:
            return default == "y"
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print(f"  {c(DIM, 'Type y or n, or press Enter for the default.')}" if ON
              else "  Type y or n, or press Enter for the default.")


def enter_pressed() -> bool:
    """True once the user has pressed Enter (never blocks). Works in real terminals on every OS."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    try:
        if os.name == "nt":
            import msvcrt
            hit = False
            while msvcrt.kbhit():
                if msvcrt.getwch() in ("\r", "\n"):
                    hit = True
            return hit
        import select
        if select.select([sys.stdin], [], [], 0)[0]:
            sys.stdin.readline()
            return True
    except (OSError, ValueError):
        pass
    return False


def shimmer(text: str, tick: int, base: str = "\033[38;5;248m") -> str:
    """Text with a soft highlight sweeping across it (an "it's working" animation)."""
    if not ON or not text:
        return text
    span = len(text) + 8
    pos = tick % span - 4
    out = []
    for i, ch in enumerate(text):
        d = abs(i - pos)
        out.append(("\033[38;5;231m" if d == 0 else "\033[38;5;254m" if d == 1 else
                    "\033[38;5;251m" if d == 2 else base) + ch)
    return "".join(out) + RESET


def heading(text: str) -> None:
    print(c(BOLD, text) if ON else text)


# ------------------------------------------------------------------ download bar

def _fmt(n: float) -> str:
    return f"{n / 1024 ** 3:.2f} GB" if n >= 1024 ** 3 else f"{n / 1024 ** 2:.0f} MB"


def bar_line(name: str, done: int, total: int, speed: float) -> str:
    """'  ━━━━━━━━━━────── 62%  3.55 / 5.75 GB  19 MB/s  about 2 min left'"""
    frac = done / total if total else 0
    n = 22
    full = int(frac * n)
    bar = c(GREEN, "━" * full) + c(LINE, "─" * (n - full))
    left = (total - done) / speed if speed > 0 else 0
    eta = ("under a min left" if left < 60 else f"~{left / 60:.0f} min left") if speed > 0 and done < total else ""
    head = f"  {bar} {frac * 100:3.0f}%  {_fmt(done)} / {_fmt(total)}  {_fmt(speed)}/s"
    return head + (f"  {c(DIM, eta)}" if eta else "")
