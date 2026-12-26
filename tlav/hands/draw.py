"""The look of Hands, drawn dot by dot into small pictures: the soft light along the four sides of the screen, the small
white pixel hand with the green cuff, its label, the ring of a tap, and the slim dark bar with Stop. Every system shows
these same pictures (light.py). Colours are kept already mixed with their see-through part, as all three systems want."""
import json
import math
import struct
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Tuple

GLOW = "#6cf0ab"                   # the light along the four sides of the screen
DARK, PALE, BRIGHT, GREY = "#17191c", "#f4f5f3", "#4fdc95", "#a4a8ab"
HAND = (".....XX.........", "....X11X........", "....X11X........", "....X11X........", "....X11XXX......", "....X11X11XXX...", "....X11X11X11XX.",
        "XXX.X11X11X11X1X", "X11XX1111111112X", "X111X1111111112X", ".X1111111111112X", "..X111111111122X", "..X11111111122X.", "...X111111112X..",
        "...XGGGGGGGGGX..", "...XGGGGGGGGGX..", "...XXXXXXXXXXX..")
INK = {"X": "#12301f", "1": "#ffffff", "2": "#cfe9da", "G": "#19a463"}
DOT = 3                           # screen dots for one dot of the hand
TIP = (20, 2)                     # where the finger points, in the hand's picture
DEEP = 84                         # how far the light reaches into the screen
BAR = (680, 62)


def bgra(color: str) -> bytes:
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return bytes((b, g, r, 255))


class Picture:
    """w x h dots, blue-green-red-alpha, transparent at first."""

    def __init__(self, w: int, h: int, color: str = ""):
        self.w, self.h = w, h
        self.data = bytearray((bgra(color) if color else b"\0\0\0\0") * (w * h))

    def rect(self, x: int, y: int, w: int, h: int, color: str) -> None:
        x, y, x2, y2 = max(0, x), max(0, y), min(self.w, x + w), min(self.h, y + h)
        if x2 <= x or y2 <= y:
            return
        row = bgra(color) * (x2 - x)
        for i in range(y, y2):
            at = (i * self.w + x) * 4
            self.data[at:at + len(row)] = row

    def text(self, x: int, y: int, words: str, color: str, back: str, k: int, bold: bool = False) -> int:
        """Letters on a plain background. Returns where they end."""
        c1, c0 = bgra(color), bgra(back)
        mix = [bytes((c0[i] + (c1[i] - c0[i]) * a // 255 for i in range(3))) + b"\xff" for a in range(256)]
        w, h, glyphs, chars = _font(min(k, 2), bold)
        for ch in words:
            i = chars.find(ch)
            i = chars.find("?") if i < 0 or (i + 1) * w * h > len(glyphs) else i
            g = glyphs[i * w * h:(i + 1) * w * h]
            if x + w > self.w:
                break
            for r in range(max(0, -y), min(h, self.h - y)):
                at = ((y + r) * self.w + x) * 4
                self.data[at:at + w * 4] = b"".join(mix[a] for a in g[r * w:(r + 1) * w])
            x += w
        return x


@lru_cache(None)
def _all():
    raw = zlib.decompress((Path(__file__).resolve().parent.parent / "data" / "hands_font.bin").read_bytes())
    n = struct.unpack(">I", raw[:4])[0]
    return json.loads(raw[4:4 + n].decode()), raw[4 + n:]


@lru_cache(None)
def _font(k: int, bold: bool) -> tuple:
    head, blob = _all()
    s = next(s for s in head["sets"] if s["k"] == k and s["name"] == ("bold" if bold else "plain"))
    return s["w"], s["h"], blob[s["at"]:s["at"] + s["w"] * s["h"] * s["n"]], head["chars"]


def clear(color: str, a: float) -> bytes:
    """A colour with a see-through part (0 to 1)."""
    b, g, r, _ = bgra(color)
    return bytes((round(b * a), round(g * a), round(r * a), round(255 * a)))


def side(length: int, k: int = 1, upright: bool = False, far: bool = False, strong: float = .62) -> Picture:
    """One side of the light: strongest at the very edge, gone after DEEP dots."""
    n = DEEP * k
    steps = [clear(GLOW, strong * (1 - i / n) ** 2.3) for i in range(n)]
    if far:                                       # right and bottom: the edge is at the other end
        steps.reverse()
    p = Picture(1, 1)
    p.w, p.h = (n, length) if upright else (length, n)
    p.data = bytearray(b"".join(steps) * length if upright else b"".join(s * length for s in steps))
    return p


def spark(k: int = 1, upright: bool = False, far: bool = False) -> Picture:
    """The brighter part that wanders slowly around the screen."""
    n, m = DEEP * k, 420 * k
    p = Picture(n if upright else m, m if upright else n)
    along = [math.sin(math.pi * (i + .5) / m) ** 2 for i in range(m)]
    down = [.5 * (1 - i / n) ** 2 for i in range(n)]
    if far:
        down.reverse()
    mix = [clear("#b9ffd9", a / 255) for a in range(256)]
    if upright:
        p.data = bytearray(b"".join(b"".join(mix[int(255 * a * d)] for d in down) for a in along))
    else:
        p.data = bytearray(b"".join(b"".join(mix[int(255 * a * d)] for a in along) for d in down))
    return p


def rounded(w: int, h: int, r: int, color: str, a: float = 1.0) -> Picture:
    """A box with soft round corners."""
    p = Picture(w, h)
    row = clear(color, a) * w
    p.data = bytearray(row * h)
    for y in range(r):
        for x in range(r):
            d = r - math.hypot(r - x - .5, r - y - .5) + .5
            if d < 1:
                c = clear(color, a * max(0.0, d))
                for X, Y in ((x, y), (w - 1 - x, y), (x, h - 1 - y), (w - 1 - x, h - 1 - y)):
                    p.data[(Y * w + X) * 4:(Y * w + X) * 4 + 4] = c
    return p


def put(p: Picture, q: Picture, x: int, y: int) -> None:
    """q on top of p."""
    for r in range(q.h):
        for c in range(q.w):
            i = (r * q.w + c) * 4
            a = q.data[i + 3]
            if a:
                j = ((y + r) * p.w + x + c) * 4
                p.data[j:j + 4] = q.data[i:i + 4] if a == 255 else bytes(q.data[i + n] + p.data[j + n] * (255 - a) // 255 for n in range(4))


def hand(k: int = 1) -> Picture:
    s = DOT * k
    p = Picture(len(HAND[0]) * s, len(HAND) * s)
    for y, row in enumerate(HAND):
        for x, c in enumerate(row):
            if c in INK:
                p.rect(x * s, y * s, s, s, INK[c])
    return p


def sheet(k: int = 1) -> Picture:
    """The file in the hand while it's carried."""
    p = rounded(24 * k, 30 * k, 4 * k, "#17191c", .55)
    put(p, rounded(22 * k, 28 * k, 3 * k, "#ffffff"), k, k)
    p.rect(5 * k, 16 * k, 14 * k, 6 * k, "#f26b3a")
    return p


RINGS = 9


def ring(i: int, k: int = 1) -> Picture:
    """A tap: a soft ring that grows and fades (i: 0 to RINGS - 1)."""
    n, part = 72 * k, (i + 1) / RINGS
    p, r, thick = Picture(n, n), (6 + 28 * part ** .6) * k, 3.2 * k
    for y in range(n):
        for x in range(n):
            d = abs(math.hypot(x - n / 2 + .5, y - n / 2 + .5) - r)
            if d < thick:
                p.data[(y * n + x) * 4:(y * n + x) * 4 + 4] = clear(BRIGHT, (1 - d / thick) * .95 * (1 - part) ** .8)
    return p


def label(words: str, k: int = 1) -> Picture:
    w, h, _g, _c = _font(min(k, 2), False)
    p = rounded(w * len(words) + 22 * k, h + 10 * k, 8 * k, DARK)
    p.text(11 * k, 5 * k, words, PALE, DARK, k)
    return p


def cut(words: str, n: int) -> str:
    return words if len(words) <= n else words[:max(1, n - 1)].rstrip() + "…"


CORNERS = ((1, 0), (1, 1), (0, 1), (0, 0))            # where the orange quarter of Tlav's sign goes, clockwise


def logo(p: Picture, k: int, turn: int = 0, at: int = -1) -> None:
    """Tlav's own sign at the start of the bar. While Hands works, its orange quarter walks from corner to corner."""
    n, x, y = 7 * k, 16 * k, (p.h - 14 * k) // 2 if at < 0 else at
    p.rect(x, y, 2 * n, 2 * n, PALE)
    cx, cy = CORNERS[turn % 4]
    p.rect(x + cx * n, y + cy * n, n, n, "#f26b3a")


def bar(mode: str, title: str, why: str, step: str, k: int = 1, width: int = 0) -> Tuple[Picture, Tuple[int, int, int, int]]:
    """(the bar: what it does now, and why; where Stop is on it)."""
    W, H = (width or BAR[0]) * k, BAR[1] * k
    p = rounded(W, H, 16 * k, DARK)
    w, h, _g, _c = _font(min(k, 2), False)
    logo(p, k)
    sw = 8 * w + 22 * k
    stop = (W - sw - 11 * k, (H - 32 * k) // 2, sw, 32 * k)
    side_ = f"{mode}, {step}"
    x = stop[0] - 16 * k - len(side_) * w
    p.text(x, (H - h) // 2, side_, GREY, DARK, k)
    room = (x - 60 * k) // w
    p.text(43 * k, 11 * k if why else (H - h) // 2, cut(title, room), PALE, DARK, k, True)
    p.text(43 * k, 33 * k, cut(why, room), GREY, DARK, k)
    _button(p, stop, "Stop Esc", k)
    return p, stop


def _button(p: Picture, at: Tuple[int, int, int, int], words: str, k: int, strong: bool = False) -> None:
    back, ink = (PALE, DARK) if strong else ("#34383d", PALE)
    w, h, _g, _c = _font(min(k, 2), False)
    put(p, rounded(at[2], at[3], 8 * k, back), at[0], at[1])
    first, _, rest = words.partition(" ")
    y = at[1] + (at[3] - h) // 2
    x = p.text(at[0] + (at[2] - len(words) * w) // 2, y, first, ink, back, k, True)
    if rest:
        p.text(x + w, y, rest, GREY, back, k)


ASK = 116                         # the bar's height while it asks


def asks(question: str, about: str, k: int = 1, width: int = 0) -> Tuple[Picture, dict]:
    """(the bar with a question on it, where Yes, No and Stop are)."""
    W, H = (width or BAR[0]) * k, ASK * k
    p = rounded(W, H, 16 * k, DARK)
    w, h, _g, _c = _font(min(k, 2), False)
    logo(p, k, at=16 * k)
    room = (W - 62 * k) // w
    p.text(43 * k, 14 * k, cut(question, room), PALE, DARK, k, True)
    p.text(43 * k, 38 * k, cut(about, room), GREY, DARK, k)
    y, tall = H - 43 * k, 32 * k
    where = {"yes": (43 * k, y, 74 * k, tall), "no": (125 * k, y, 66 * k, tall), "stop": (W - (8 * w + 22 * k) - 11 * k, y, 8 * w + 22 * k, tall)}
    _button(p, where["yes"], "Yes", k, True)
    _button(p, where["no"], "No", k)
    _button(p, where["stop"], "Stop Esc", k)
    return p, where
