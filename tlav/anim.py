"""Small terminal animations for cluster connections.

A link line shows this PC and another computer as two Tlav squares, with a
packet gliding between them while they talk:

    ■ this PC  ·  ·  ·  ▪ ■ ·  ·  ·  ■ study-imac   connecting…  2s

When the work is done the line settles into a solid connection:

    ■ this PC ━━━━━━━━━━━━━━━━━━━━━ ■ study-imac   connected · 0.4 ms, wired

Several lines can animate at once (one per worker while the model's layers
are sent). On anything that isn't a real terminal, plain lines are printed.
"""

import math
import shutil
import sys
import threading
import time
from typing import List, Optional

from .ui import ON as _TTY   # one decision for all of Tlav (plain text where the console can't do codes)
ORANGE, GREEN, DIM, BOLD, RESET = "\033[38;5;209m", "\033[38;5;114m", "\033[38;5;246m", "\033[1m", "\033[0m"
TRACK = 22          # cells between the two squares
FPS = 14


def _c(code: str, s: str, on: bool) -> str:
    return f"{code}{s}{RESET}" if on else s


class _Line:
    def __init__(self, left: str, right: str, label: str, offset: float):
        self.left, self.right, self.label = left, right, label
        self.offset = offset            # so several links don't pulse in lockstep
        self.final: Optional[str] = None      # the settled note (plain text)
        self.ok = True


class Links:
    """One or more animated links. Use as a context manager, or start()/finish()."""

    def __init__(self, pairs: List[tuple], label: str = "connecting", enabled: Optional[bool] = None,
                 direction: int = 1):
        self.on = _TTY if enabled is None else enabled
        self.lines = [_Line(a, b, label, i * 0.37) for i, (a, b) in enumerate(pairs)]
        self.direction = direction      # 1: this PC -> worker (sending), -1: replies coming back
        self.t0 = time.time()
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._drawn = 0
        self.width = shutil.get_terminal_size((80, 24)).columns
        lw = max(len(ln.left) for ln in self.lines) if self.lines else 7
        rw = max(len(ln.right) for ln in self.lines) if self.lines else 7
        self.lw, self.rw = lw, rw
        # keep every line on one row (a wrapped line would break the redraw): ~34 columns of text
        self.track = max(6, min(TRACK, self.width - lw - rw - 46))

    # -- drawing
    def _track(self, ln: _Line, t: float) -> str:
        if ln.final is not None:
            bar = "━" * self.track if ln.ok else "╌" * self.track
            return _c(GREEN if ln.ok else DIM, bar, self.on)
        # a packet glides across with a short fading trail; eased so it slows near each end
        phase = ((t / 1.6) + ln.offset) % 1.0
        ease = 0.5 - 0.5 * math.cos(phase * math.pi)
        n = self.track
        pos = ease * (n - 1)
        if self.direction < 0:
            pos = (n - 1) - pos
        cells = []
        for i in range(n):
            d = (pos - i) * self.direction
            if abs(i - pos) < 0.5:
                cells.append(_c(ORANGE, "■", self.on))
            elif 0 < d < 2.5:
                cells.append(_c(ORANGE + DIM, "▪", self.on))
            elif i % 3 == 1:
                cells.append(_c(DIM, "·", self.on))
            else:
                cells.append(" ")
        return "".join(cells)

    def _render(self, ln: _Line, t: float) -> str:
        sq_l = _c(ORANGE, "■", self.on)
        sq_r = _c(ORANGE if ln.final is None else (GREEN if ln.ok else DIM), "■", self.on)
        if ln.final is not None:
            tail, color = ln.final, (GREEN if ln.ok else DIM)
        else:
            secs = int(time.time() - self.t0)
            tail, color = f"{ln.label}…" + (f"  {secs}s" if secs else ""), DIM
        # never wrap: a wrapped line would throw the redraw off by a row
        room = self.width - 1 - (self.lw + self.rw + self.track + 11)
        if len(tail) > room:
            tail = tail[:max(0, room - 1)] + "…"
        return (f"  {sq_l} {ln.left:<{self.lw}} {self._track(ln, t)} {sq_r} {_c(BOLD, f'{ln.right:<{self.rw}}', self.on)}"
                f"   {_c(color, tail, self.on)}")

    def _draw(self):
        t = time.time() - self.t0
        out = []
        if self._drawn:
            out.append(f"\033[{self._drawn}A")
        for ln in self.lines:
            out.append("\r\033[K" + self._render(ln, t) + "\n")
        out.append("\033[J")          # wipe anything left below (e.g. after the terminal echoed Enter)
        sys.stdout.write("".join(out))
        sys.stdout.flush()
        self._drawn = len(self.lines)

    def _run(self):
        while not self._stop.wait(1 / FPS):
            with self.lock:
                self._draw()

    # -- control
    def start(self) -> "Links":
        self.t0 = time.time()
        if self.on and self.lines:
            with self.lock:
                self._draw()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def add(self, left: str, right: str, label: str = "connecting") -> int:
        """Add a link while the others keep animating (a worker that just appeared). Returns its index."""
        with self.lock:
            self.lines.append(_Line(left, right, label, len(self.lines) * 0.37))
            self.lw = max(self.lw, len(left))
            self.rw = max(self.rw, len(right))
            self.track = max(6, min(TRACK, self.width - self.lw - self.rw - 46))
            if self.on and self._thread is None and not self._stop.is_set():
                self._draw()
            return len(self.lines) - 1

    def rename(self, index: int, right: str) -> None:
        """Change a line's computer name (e.g. add its port once a second helper with the same name joins)."""
        with self.lock:
            self.lines[index].right = right
            self.rw = max(self.rw, len(right))
            self.track = max(6, min(TRACK, self.width - self.lw - self.rw - 46))

    def cursor_moved(self, rows: int = 1) -> None:
        """The terminal moved the cursor down (it echoed the Enter key); keep the redraw aligned."""
        with self.lock:
            if self._drawn:
                self._drawn += rows

    def done(self, index: int, note: str, ok: bool = True) -> None:
        """Settle one link: solid green when ok, dashed grey when not."""
        ln = self.lines[index]
        with self.lock:
            ln.final = note
            ln.ok = ok

    def finish(self, note: Optional[str] = None, ok: bool = True) -> None:
        """Stop animating; any link not settled yet gets `note`."""
        for i, ln in enumerate(self.lines):
            if ln.final is None:
                self.done(i, note or ("connected" if ok else "no answer"), ok)
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        if self.on:
            with self.lock:
                self._draw()
        else:
            for ln in self.lines:
                print(f"  {ln.left} -> {ln.right}: {ln.final}")

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        self.finish("stopped" if exc_type else None, ok=exc_type is None)
        return False


# ------------------------------------------------------------------ compressing a model

from . import ui as _ui                                    # noqa: E402

SQUEEZE = "█▇▆▅▄▃▂▪"     # a block of weights being pressed down to fewer bits


def _dur(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s" if s >= 60 else f"{s}s"


class Squeeze(_ui.Step):
    """The compression step: every pixel is a slice of the model's weights. Grey blocks are still
    full size, the orange one is being squeezed right now, green squares are done.

        ■ Compressing      ▪▪▪▪▪▪▪▪▪▪▅█████████████  41%  layer 26 of 64 · 51.0 → ~16.4 GB · 3m left

        with anim.Squeeze("Compressing", total_bytes) as sq:
            sq.progress(done_tensors, all_tensors, tensor_name, bytes_in, bytes_out)
    """
    CELLS = 24

    def __init__(self, label: str, source_bytes: int = 0, layers: int = 0, enabled: Optional[bool] = None):
        super().__init__(label, enabled)
        self.source_bytes, self.layers = source_bytes, layers
        self.done_n = self.total_n = 0
        self.bytes_in = self.bytes_out = 0
        self.layer = -1
        self.phase = ""              # e.g. "choosing the bits for every tensor" before squeezing starts

    def progress(self, i: int, n: int, name: str = "", bytes_in: float = 0, bytes_out: float = 0) -> None:
        with self._lock:
            self.done_n, self.total_n = i, n
            self.bytes_in += bytes_in
            self.bytes_out += bytes_out
            self.phase = ""
            parts = name.split(".")
            if len(parts) > 1 and parts[0] == "blk" and parts[1].isdigit():
                self.layer = int(parts[1])

    def set_phase(self, text: str) -> None:
        with self._lock:
            self.phase = text

    @property
    def frac(self) -> float:
        return self.done_n / self.total_n if self.total_n else 0.0

    def estimate_out(self) -> float:
        """The finished file's size, from the ratio so far."""
        if not self.bytes_in or not self.source_bytes:
            return 0.0
        return self.source_bytes * self.bytes_out / self.bytes_in

    def bar(self, tick: int) -> str:
        n, f = self.CELLS, self.frac
        done = min(n, int(f * n))
        cells = [_ui.c(_ui.GREEN, "▪") * done]
        if done < n:
            cells.append(_ui.c(_ui.ORANGE, SQUEEZE[tick % len(SQUEEZE)]))
            cells.append(_ui.c(_ui.DIM, "█" * (n - done - 1)))
        return "".join(cells)

    def info(self) -> str:
        bits = [f"{self.frac * 100:3.0f}%"]
        if self.layer >= 0 and self.layers:
            bits.append(f"layer {min(self.layer + 1, self.layers)} of {self.layers}")
        out = self.estimate_out()
        if out and self.source_bytes:
            bits.append(f"{self.source_bytes / 1024 ** 3:.1f} → ~{out / 1024 ** 3:.1f} GB")
        spent = time.time() - self.t0
        if 0.03 < self.frac < 1 and spent > 5:
            bits.append(f"{_dur(spent / self.frac * (1 - self.frac))} left")
        return " · ".join(bits)

    def _draw(self):
        if self.phase or not self.total_n:
            self.note = self.phase or "starting"
            return super()._draw()
        secs = int(time.time() - self.t0)
        tail = self.bar(self.i) + "  " + _ui.c(_ui.SOFT, self.info()) + "  " + _ui.c(_ui.DIM, f"{secs}s")
        room = max(8, _ui.width() - 1 - (5 + self.LABEL))
        frame = _ui.c(_ui.ORANGE, _ui.FRAMES[self.i % 4])
        self.out.write(self._line(frame, _ui.fit(tail, room)))
        self.out.flush()

    def summary(self, quant: str = "") -> str:
        out = self.bytes_out or self.estimate_out()
        size = (f"{self.source_bytes / 1024 ** 3:.1f} GB → {out / 1024 ** 3:.1f} GB"
                if out and self.source_bytes else "")
        return " ".join(x for x in [size, f"({quant})" if quant else "", f"in {_dur(time.time() - self.t0)}"] if x)
