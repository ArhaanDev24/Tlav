"""The look of Hands, drawn dot by dot into small pictures: the stepped green corners, the white pixel hand with the
green cuff, its label, the trail, and the dark bar with Stop. Every system shows these same pictures (light.py)."""
import json
import struct
import zlib
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

GREENS = ("#19a463", "#35c07c", "#6fd8a3", "#a9e9c8")
DARK, PALE, BRIGHT = "#12301f", "#eafff3", "#35e08c"
HAND = (".....XX.........", "....X11X........", "....X11X........", "....X11X........", "....X11XXX......", "....X11X11XXX...", "....X11X11X11XX.",
        "XXX.X11X11X11X1X", "X11XX1111111112X", "X111X1111111112X", ".X1111111111112X", "..X111111111122X", "..X11111111122X.", "...X111111112X..",
        "...XGGGGGGGGGX..", "...XGGGGGGGGGX..", "...XXXXXXXXXXX..")
INK = {"X": DARK, "1": "#ffffff", "2": "#cfe9da", "G": "#19a463"}
TIP = (39, 3)                     # where the finger points, in the hand's picture
CORNER = 288
BAR = (820, 58)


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

    def flip(self, sideways: bool, down: bool) -> "Picture":
        p, n = Picture(self.w, self.h), self.w * 4
        rows = [bytes(self.data[i:i + n]) for i in range(0, len(self.data), n)]
        if sideways:
            rows = [b"".join(r[i:i + 4] for i in range(n - 4, -1, -4)) for r in rows]
        p.data = bytearray(b"".join(reversed(rows) if down else rows))
        return p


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


def dim(color: str, by: float) -> str:
    """A little closer to the deepest green, for the slow breathing."""
    deep = GREENS[0]
    return "#" + "".join(f"{round(int(color[i:i + 2], 16) * (1 - by) + int(deep[i:i + 2], 16) * by):02x}" for i in (1, 3, 5))


def corner(k: int = 1, breath: float = 0.0) -> Picture:
    """The top left one: stepped rings and four loose dots along each edge."""
    p, s = Picture(CORNER * k, CORNER * k), 12 * k
    for r in (3, 2, 1, 0):
        c = dim(GREENS[r], breath * (r + 1) / 4)
        for i in range((16, 12, 8, 5)[r]):
            p.rect(i * s, r * s, s, s, c)
            p.rect(r * s, i * s, s, s, c)
    for i in range(4):
        c = dim(GREENS[i], breath * (i + 1) / 4)
        p.rect((17 + i * 2) * s, 0, s, s, c)
        p.rect(0, (17 + i * 2) * s, s, s, c)
    return p


def corners(k: int = 1, breath: float = 0.0) -> List[Picture]:
    """Top left, top right, bottom left, bottom right."""
    p = corner(k, breath)
    return [p, p.flip(True, False), p.flip(False, True), p.flip(True, True)]


def hand(k: int = 1) -> Picture:
    s = 6 * k
    p = Picture(len(HAND[0]) * s, len(HAND) * s)
    for y, row in enumerate(HAND):
        for x, c in enumerate(row):
            if c in INK:
                p.rect(x * s, y * s, s, s, INK[c])
    return p


def dot(k: int = 1, i: int = 0) -> Picture:
    n = (8 + i) * k
    return Picture(n, n, GREENS[max(0, 3 - i // 2)])


def label(words: str, k: int = 1) -> Picture:
    w, h, _g, _c = _font(min(k, 2), False)
    p = Picture(w * len(words) + 26 * k, h + 16 * k, DARK)
    p.text(13 * k, 8 * k, words, PALE, DARK, k)
    return p


def cut(words: str, n: int) -> str:
    return words if len(words) <= n else words[:max(1, n - 1)].rstrip() + "…"


def bar(mode: str, job: str, step: str, k: int = 1, waiting: bool = False, width: int = 0) -> Tuple[Picture, Tuple[int, int, int, int]]:
    """(the bar, where Stop is on it)."""
    W, H = (width or BAR[0]) * k, BAR[1] * k
    p = Picture(W, H, GREENS[0])
    p.rect(4 * k, 4 * k, W - 8 * k, H - 8 * k, DARK)
    w, h, _g, _c = _font(min(k, 2), False)
    y, grey = (H - h) // 2, "#a5b8ac"
    p.rect(24 * k, H // 2 - 7 * k, 14 * k, 14 * k, "#f26b3a" if waiting else BRIGHT)
    x = p.text(60 * k, y, "Hands", PALE, DARK, k, True) + 22 * k
    x = p.text(x, y, mode, grey, DARK, k) + 22 * k
    sw = 8 * w + 28 * k
    stop = (W - sw - 24 * k, H // 2 - 16 * k, sw, 32 * k)
    room = (stop[0] - 24 * k - x - (len(step) * w + 22 * k)) // w
    x = p.text(x, y, cut(job, max(4, room)), PALE, DARK, k) + 22 * k
    p.text(x, y, step, grey, DARK, k)
    p.rect(*stop, PALE)
    p.text(stop[0] + 14 * k, y, "Stop Esc", DARK, PALE, k, True)
    return p, stop
