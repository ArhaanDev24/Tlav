"""Pictures for the AI: upright, as small as it can still read them, or a part of them enlarged.

Python's standard library can't open pictures, and Tlav installs nothing extra. So the computer's own tools do it:
Windows' picture classes, the Mac's `sips`, ImageMagick on Linux, and everywhere the browser that's already there.
Phones store photos sideways with a note how to turn them; the AI engine doesn't read that note, these tools do.
"""

import base64
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from ..pdf import _a85, _ahx
from .steps import StepError

SIDE = 1000                      # pixels on the long side: enough to read a photographed bill (measured), and 4x quicker than 1500
ENDS = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".heic", ".heif", ".tif", ".tiff")
PLAIN = ("jpeg", "png", "gif", "bmp")             # what the AI engine opens by itself
MOST = 60 * 1024 ** 2
WHOLE = (0.0, 0.0, 1.0, 1.0)
Box = Tuple[float, float, float, float]


class NoTool(RuntimeError):
    pass


# ------------------------------------------------------------------ what it is

def look(data: bytes) -> dict:
    """{kind, w, h, turn} from the first bytes. turn: the EXIF number (1 upright, 6 a quarter to the right...)."""
    if data[:2] == b"\xff\xd8":
        w = h = 0
        turn, i = 1, 2
        while i + 9 < len(data):
            if data[i] != 0xff:
                i += 1
                continue
            m = data[i + 1]
            if m in (0xd8, 0x01, 0xff) or 0xd0 <= m <= 0xd7:
                i += 1 if m == 0xff else 2
                continue
            n = struct.unpack(">H", data[i + 2:i + 4])[0]
            if m == 0xe1 and data[i + 4:i + 10] == b"Exif\0\0":
                turn = _exif(data[i + 10:i + 2 + n])
            if 0xc0 <= m <= 0xcf and m not in (0xc4, 0xc8, 0xcc):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                break
            if m == 0xda:
                break
            i += 2 + n
        return {"kind": "jpeg", "w": w, "h": h, "turn": turn}
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 24:
        w, h = struct.unpack(">II", data[16:24])
        return {"kind": "png", "w": w, "h": h, "turn": 1}
    if data[:4] == b"GIF8" and len(data) > 10:
        w, h = struct.unpack("<HH", data[6:10])
        return {"kind": "gif", "w": w, "h": h, "turn": 1}
    if data[:2] == b"BM" and len(data) > 26:
        w, h = struct.unpack("<ii", data[18:26])
        return {"kind": "bmp", "w": w, "h": abs(h), "turn": 1}
    kind = "webp" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else "tiff" if data[:4] in (b"II*\0", b"MM\0*") else \
        "heic" if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"mif1", b"msf1", b"heim", b"hevc") else ""
    return {"kind": kind, "w": 0, "h": 0, "turn": 1}


def _exif(b: bytes) -> int:
    try:
        e = "<" if b[:2] == b"II" else ">"
        at = struct.unpack(e + "I", b[4:8])[0]
        for k in range(struct.unpack(e + "H", b[at:at + 2])[0]):
            tag, _t, _n, v = struct.unpack(e + "HHIH", b[at + 2 + 12 * k:at + 12 + 12 * k])
            if tag == 0x0112:
                return v if 1 <= v <= 8 else 1
    except struct.error:
        pass
    return 1


# ------------------------------------------------------------------ the tools. Each gives the boxes as PNG or JPEG bytes

def _run(cmd: List[str], secs: int = 90, env: Optional[dict] = None) -> bytes:
    kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
    try:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=secs, env=dict(os.environ, **(env or {})), **kw)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise NoTool(str(e)) from None
    if p.returncode:
        raise NoTool(p.stderr.decode("utf-8", "replace")[-300:])
    return p.stdout


def _pixels(w: int, h: int, box: Box, side: int) -> Tuple[int, int, int, int, int, int]:
    """Where the box is (x, y, width, height), and how big it becomes. Nothing is made bigger than twice."""
    x, y = int(box[0] * w), int(box[1] * h)
    bw, bh = max(1, int(box[2] * w) - x), max(1, int(box[3] * h) - y)
    k = min(2.0, side / max(bw, bh))
    return x, y, bw, bh, max(1, round(bw * k)), max(1, round(bh * k))


_PS = r"""
$ErrorActionPreference = 'Stop'
$j = $env:TLAV_JOB | ConvertFrom-Json
Add-Type -AssemblyName System.Drawing
try { $im = [System.Drawing.Image]::FromFile($j.file) } catch {
  Add-Type -AssemblyName PresentationCore, WindowsBase
  $s = [IO.File]::OpenRead($j.file)
  $d = [Windows.Media.Imaging.BitmapDecoder]::Create($s, 'PreservePixelFormat', 'OnLoad'); $s.Close()
  $e = New-Object Windows.Media.Imaging.BmpBitmapEncoder; $e.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($d.Frames[0]))
  $m = New-Object IO.MemoryStream; $e.Save($m); $m.Position = 0; $im = [System.Drawing.Image]::FromStream($m)
}
$turns = @{ 2 = 'RotateNoneFlipX'; 3 = 'Rotate180FlipNone'; 4 = 'RotateNoneFlipY'; 5 = 'Rotate90FlipX'; 6 = 'Rotate90FlipNone'; 7 = 'Rotate270FlipX'; 8 = 'Rotate270FlipNone' }
if ($turns.ContainsKey([int]$j.turn)) { $im.RotateFlip($turns[[int]$j.turn]) }
$n = 0
foreach ($b in $j.boxes) {
  $x = [int][Math]::Floor($b[0] * $im.Width); $y = [int][Math]::Floor($b[1] * $im.Height)
  $w = [Math]::Max(1, [int][Math]::Floor($b[2] * $im.Width) - $x); $h = [Math]::Max(1, [int][Math]::Floor($b[3] * $im.Height) - $y)
  $k = [Math]::Min(2.0, $j.side / [Math]::Max($w, $h))
  $tw = [Math]::Max(1, [int][Math]::Round($w * $k)); $th = [Math]::Max(1, [int][Math]::Round($h * $k))
  $o = New-Object System.Drawing.Bitmap $tw, $th, ([System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
  $g = [System.Drawing.Graphics]::FromImage($o); $g.Clear([System.Drawing.Color]::White)
  $g.InterpolationMode = 'HighQualityBicubic'; $g.PixelOffsetMode = 'HighQuality'
  $g.DrawImage($im, (New-Object System.Drawing.Rectangle 0, 0, $tw, $th), $x, $y, $w, $h, [System.Drawing.GraphicsUnit]::Pixel)
  $g.Dispose(); $o.Save((Join-Path $j.out "$n.png"), [System.Drawing.Imaging.ImageFormat]::Png); $o.Dispose(); $n++
}
"""


def _windows(p: Path, about: dict, boxes: List[Box], side: int) -> List[bytes]:
    if os.name != "nt":
        raise NoTool("not Windows")
    code = base64.b64encode(_PS.encode("utf-16-le")).decode()
    with tempfile.TemporaryDirectory() as d:
        _run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", code], env={"TLAV_JOB": json.dumps({"file": str(p), "turn": about["turn"], "boxes": [list(b) for b in boxes], "side": side, "out": d})})
        return [Path(d, f"{n}.png").read_bytes() for n in range(len(boxes))]


def _mac(p: Path, about: dict, boxes: List[Box], side: int) -> List[bytes]:
    if sys.platform != "darwin":
        raise NoTool("not a Mac")
    out = []
    with tempfile.TemporaryDirectory() as d:
        a, b = str(Path(d, "a.png")), str(Path(d, "b.png"))
        _run(["sips", "-s", "format", "png", str(p), "--out", a])
        # (what sips does with the note about turning differs between versions: turn it only if it's still lying)
        size = look(Path(a).read_bytes())
        t = about["turn"]
        lying = t >= 5 and (size["w"], size["h"]) == (about["w"], about["h"]) and size["w"] != size["h"]
        if lying or t in (2, 3, 4):
            flip = {2: "horizontal", 4: "vertical", 5: "horizontal", 7: "horizontal"}.get(t)
            turn = {3: 180, 5: 270, 6: 90, 7: 90, 8: 270}.get(t)
            _run(["sips"] + (["-f", flip] if flip else []) + [a, "--out", a]) if flip else None
            _run(["sips", "-r", str(turn), a, "--out", a]) if turn else None
        size = look(Path(a).read_bytes())
        for box in boxes:
            x, y, w, h, tw, th = _pixels(size["w"], size["h"], box, side)
            src = a
            if box != WHOLE:
                _run(["sips", "-c", str(h), str(w), "--cropOffset", str(max(1, y)), str(max(1, x)), a, "--out", b])          # (0 counts as "the middle")
                src = b
            _run(["sips", "-z", str(th), str(tw), src, "--out", b])
            out.append(Path(b).read_bytes())
    return out


def _magick(p: Path, about: dict, boxes: List[Box], side: int) -> List[bytes]:
    exe = shutil.which("magick") or (shutil.which("convert") if os.name != "nt" else None)          # (Windows has another "convert")
    if not exe:
        raise NoTool("no ImageMagick")
    kind = {"jpeg": "jpg", "tiff": "tif"}.get(about["kind"], about["kind"])
    if not kind:
        raise NoTool("not a picture")
    with tempfile.TemporaryDirectory() as d:
        a = str(Path(d, "a.png"))
        _run([exe, f"{kind}:{p}[0]", "-auto-orient", "-background", "white", "-flatten", a])            # (its kind is named: a file can't ask for another reader)
        size, out = look(Path(a).read_bytes()), []
        for box in boxes:
            x, y, w, h, tw, th = _pixels(size["w"], size["h"], box, side)
            out.append(_run([exe, a, "-crop", f"{w}x{h}+{x}+{y}", "+repage", "-resize", f"{tw}x{th}!", "png24:-"]))
        return out


_JS = """(async () => {
  const j = %s, im = new Image(); im.src = j.url; await im.decode();
  return j.boxes.map((b) => { const W = im.naturalWidth, H = im.naturalHeight, x = Math.floor(b[0] * W), y = Math.floor(b[1] * H), w = Math.max(1, Math.floor(b[2] * W) - x), h = Math.max(1, Math.floor(b[3] * H) - y);
    const k = Math.min(2, j.side / Math.max(w, h)), c = document.createElement('canvas'); c.width = Math.max(1, Math.round(w * k)); c.height = Math.max(1, Math.round(h * k));
    const g = c.getContext('2d'); g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height); g.imageSmoothingQuality = 'high'; g.drawImage(im, x, y, w, h, 0, 0, c.width, c.height); return c.toDataURL('image/png').split(',')[1]; });
})()"""


_NO_BROWSER = [0.0]


def _browser(p: Path, about: dict, boxes: List[Box], side: int) -> List[bytes]:
    from ..hands.browser import Browser, BrowserGone, installed
    if about["kind"] not in PLAIN + ("webp",) or not installed() or time.time() - _NO_BROWSER[0] < 900:
        raise NoTool("no browser")
    data = p.read_bytes()
    if len(data) > 25 * 1024 ** 2:
        raise NoTool("too big for the browser")
    d = tempfile.mkdtemp(prefix="tlav-pic-")
    b = None
    try:
        b = Browser(headless=True, profile=Path(d))
        job = json.dumps({"url": f"data:image/{about['kind']};base64," + base64.b64encode(data).decode(), "boxes": [list(x) for x in boxes], "side": side})
        got = b.call("Runtime.evaluate", expression=_JS % job, returnByValue=True, awaitPromise=True).get("result", {}).get("value")
        if not isinstance(got, list) or len(got) != len(boxes):
            raise NoTool("the browser can't open it")
        return [base64.b64decode(x) for x in got]
    except (BrowserGone, RuntimeError, OSError) as e:
        if b is None:                                          # it doesn't start here: not tried again for every picture
            _NO_BROWSER[0] = time.time()
        raise NoTool(str(e)) from None
    finally:
        if b:
            b.close()
        shutil.rmtree(d, ignore_errors=True)


TOOLS: List[Callable] = [_windows, _mac, _magick, _browser]


def cut(p: Path, boxes: Optional[List[Box]] = None, side: int = SIDE) -> List[bytes]:
    """Parts of a picture (shares of its width and height), upright, at most `side` pixels long."""
    boxes = boxes or [WHOLE]
    try:
        size = p.stat().st_size
        with open(p, "rb") as f:
            data = f.read(MOST)
    except OSError as e:
        raise StepError(f"{p.name} can't be opened ({e.strerror or e}).") from None
    about = look(data)
    if not about["kind"]:
        raise StepError(f"{p.name} isn't a picture Tlav can open." if size else f"{p.name} is empty.")
    if size >= MOST:
        raise StepError(f"{p.name} is too big (over 60 MB).")
    if about["w"] * about["h"] > 120_000_000:
        raise StepError(f"{p.name} has too many pixels.")
    for tool in TOOLS:
        try:
            got = tool(p, about, boxes, side)
            if all(look(x)["w"] for x in got):
                return got
        except (NoTool, OSError):
            continue
    if about["kind"] in PLAIN and about["turn"] == 1 and boxes == [WHOLE] and about["w"]:
        return [data]                                       # the engine opens it by itself
    if about["kind"] == "heic":
        raise StepError(f"This computer can't open iPhone photos in HEIC. Save {p.name} as JPG, or set the phone to \u201cMost compatible\u201d.")
    raise StepError(f"Tlav can't open {p.name}: it's damaged, or this computer has no program for it (a browser such as Chrome or Edge, or ImageMagick, would do).")


def url(data: bytes) -> str:
    return f"data:image/{look(data)['kind'] or 'png'};base64," + base64.b64encode(data).decode()


# ------------------------------------------------------------------ scanned PDFs: the pictures in them

def png(w: int, h: int, bits: int, color: int, rows: bytes, palette: bytes = b"", filtered: bool = False) -> bytes:
    """A PNG from raw pixels. filtered: the rows have their PNG filter byte already (PDF's predictors are the same)."""
    line = (w * bits * {0: 1, 2: 3, 3: 1}[color] + 7) // 8
    if not filtered:
        rows = b"".join(b"\0" + rows[k * line:(k + 1) * line].ljust(line, b"\0") for k in range(h))
    else:
        rows = rows[:(line + 1) * h].ljust((line + 1) * h, b"\0")

    def chunk(name: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bits, color, 0, 0, 0)) + (chunk(b"PLTE", palette) if palette else b"") + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


def _codes(text: str) -> dict:
    return {(len(c), int(c, 2)): int(n) for n, c in (x.split(":") for x in text.split())}


_WHITE = _codes("0:00110101 1:000111 2:0111 3:1000 4:1011 5:1100 6:1110 7:1111 8:10011 9:10100 10:00111 11:01000 12:001000 13:000011 14:110100 15:110101 16:101010 17:101011 18:0100111 19:0001100 20:0001000 21:0010111 "
                "22:0000011 23:0000100 24:0101000 25:0101011 26:0010011 27:0100100 28:0011000 29:00000010 30:00000011 31:00011010 32:00011011 33:00010010 34:00010011 35:00010100 36:00010101 37:00010110 38:00010111 "
                "39:00101000 40:00101001 41:00101010 42:00101011 43:00101100 44:00101101 45:00000100 46:00000101 47:00001010 48:00001011 49:01010010 50:01010011 51:01010100 52:01010101 53:00100100 54:00100101 "
                "55:01011000 56:01011001 57:01011010 58:01011011 59:01001010 60:01001011 61:00110010 62:00110011 63:00110100 64:11011 128:10010 192:010111 256:0110111 320:00110110 384:00110111 448:01100100 "
                "512:01100101 576:01101000 640:01100111 704:011001100 768:011001101 832:011010010 896:011010011 960:011010100 1024:011010101 1088:011010110 1152:011010111 1216:011011000 1280:011011001 "
                "1344:011011010 1408:011011011 1472:010011000 1536:010011001 1600:010011010 1664:011000 1728:010011011")
_BLACK = _codes("0:0000110111 1:010 2:11 3:10 4:011 5:0011 6:0010 7:00011 8:000101 9:000100 10:0000100 11:0000101 12:0000111 13:00000100 14:00000111 15:000011000 16:0000010111 17:0000011000 18:0000001000 "
                "19:00001100111 20:00001101000 21:00001101100 22:00000110111 23:00000101000 24:00000010111 25:00000011000 26:000011001010 27:000011001011 28:000011001100 29:000011001101 30:000001101000 "
                "31:000001101001 32:000001101010 33:000001101011 34:000011010010 35:000011010011 36:000011010100 37:000011010101 38:000011010110 39:000011010111 40:000001101100 41:000001101101 42:000011011010 "
                "43:000011011011 44:000001010100 45:000001010101 46:000001010110 47:000001010111 48:000001100100 49:000001100101 50:000001010010 51:000001010011 52:000000100100 53:000000110111 54:000000111000 "
                "55:000000100111 56:000000101000 57:000001011000 58:000001011001 59:000000101011 60:000000101100 61:000001011010 62:000001100110 63:000001100111 64:0000001111 128:000011001000 192:000011001001 "
                "256:000001011011 320:000000110011 384:000000110100 448:000000110101 512:0000001101100 576:0000001101101 640:0000001001010 704:0000001001011 768:0000001001100 832:0000001001101 896:0000001110010 "
                "960:0000001110011 1024:0000001110100 1088:0000001110101 1152:0000001110110 1216:0000001110111 1280:0000001010010 1344:0000001010011 1408:0000001010100 1472:0000001010101 1536:0000001011010 "
                "1600:0000001011011 1664:0000001100100 1728:0000001100101")
_LONG = _codes("1792:00000001000 1856:00000001100 1920:00000001101 1984:000000010010 2048:000000010011 2112:000000010100 2176:000000010101 2240:000000010110 2304:000000010111 2368:000000011100 2432:000000011101 "
               "2496:000000011110 2560:000000011111")
_WHITE.update(_LONG)
_BLACK.update(_LONG)
# how the line differs from the one above: V0, VR1..3, VL1..3, horizontal, pass
_MODES = {(1, 1): 0, (3, 3): 1, (6, 3): 2, (7, 3): 3, (3, 2): -1, (6, 2): -2, (7, 2): -3, (3, 1): "h", (4, 1): "p"}


def fax(data: bytes, w: int, h: int) -> bytes:
    """A page as office copiers store it (CCITT Group 4), as rows of 1-bit pixels, 1 = white."""
    nbits = len(data) * 8
    if len(data) > 4 << 20 or not 0 < w <= 20000:
        raise ValueError("too big")
    at, base, part, plen = 0, 0, 0, 0                     # (looked into 4 KB at a time)

    def bits(n: int) -> int:
        nonlocal base, part, plen
        if at + n > base + plen:
            base = at - at % 8
            piece = data[base // 8:base // 8 + 4096]
            part, plen = int.from_bytes(piece, "big"), len(piece) * 8
            if at + n > base + plen:                       # past the end: zeros
                part, plen = part << 64, plen + 64
        return part >> (base + plen - at - n) & (1 << n) - 1

    def code(table: dict, most: int):
        nonlocal at
        for n in range(1, most + 1):
            got = table.get((n, bits(n)))
            if got is not None:
                at += n
                return got
        return None

    def run(table: dict) -> Optional[int]:
        n = 0
        while True:
            got = code(table, 13)
            if got is None:
                return None
            n += got
            if got < 64:
                return n
    out, line, above = bytearray(), (w + 7) // 8, [w, w, w]
    while h <= 0 or len(out) < line * h:
        now, a, white, k = [], 0, True, 0                  # the places where the colour changes
        first = True
        while a < w:
            if at >= nbits:
                break
            # b1: the first change in the line above, right of a, to the other colour than a's
            while k and above[k - 1] > a:
                k -= 1
            while above[k] < w and (above[k] <= a and not (first and above[k] == 0 == a) or (k % 2 == 0) != white):
                k += 1
            b1, b2 = above[k], above[k + 1] if k + 1 < len(above) else w
            m = code(_MODES, 7)
            if m is None:
                break
            if m == "p":
                a = b2
            elif m == "h":
                r1, r2 = run(_WHITE if white else _BLACK), run(_BLACK if white else _WHITE)
                if r1 is None or r2 is None:
                    at = nbits
                    break
                now += [min(w, a + r1), min(w, a + r1 + r2)]
                a = min(w, a + r1 + r2)
            else:
                a = max(0, min(w, b1 + m))
                now.append(a)
                white = not white
            first = False
        if a < w:                                          # the end, or damaged: what was read counts
            break
        row = (1 << w) - 1                                 # all white
        for i in range(0, len(now), 2):
            s, e = now[i], now[i + 1] if i + 1 < len(now) else w
            if e > s:
                row &= ~(((1 << e - s) - 1) << (w - e))
        out += (row << (line * 8 - w)).to_bytes(line, "big")
        above = [x for x in now if x < w] + [w, w, w]
    if h > 0:
        out = out.ljust(line * h, b"\xff")
    return bytes(out)


def of_pdf(p: Path, most: int = 10) -> List[bytes]:
    """The pages of a scanned PDF as pictures."""
    from .. import pdf
    try:
        data = p.read_bytes()
    except OSError as e:
        raise StepError(f"{p.name} can't be opened ({e.strerror or e}).") from None
    exe = shutil.which("pdftoppm")
    if exe:
        with tempfile.TemporaryDirectory() as d:
            try:
                _run([exe, "-r", "150", "-l", str(most), "-png", str(p), str(Path(d, "p"))])
                got = [x.read_bytes() for x in sorted(Path(d).iterdir())]
                if got:
                    return got
            except (NoTool, OSError):
                pass
    try:
        found = pdf.pdf_pictures(data, most)
    except pdf.Locked:
        raise StepError(f"{p.name} is password-protected. Save a copy without the password.") from None
    except Exception:  # noqa: BLE001 - a damaged or unusual file
        raise StepError(f"{p.name} can't be opened. It may be damaged.") from None
    out = []
    for d, raw in found:
        got = _picture(d, raw)
        if got:
            out.append(got)
    if not out:
        raise StepError(f"The pages of {p.name} are stored in a way Tlav can't open. Take a screenshot or a photo of the page and use that.")
    return out


def _picture(d: dict, raw: bytes) -> Optional[bytes]:
    """One picture of a PDF as a file."""
    try:
        f = d["filters"]
        while f and (f[0] in ("FlateDecode", "Fl") and len(f) > 1 or f[0] in ("ASCIIHexDecode", "AHx", "ASCII85Decode", "A85")):
            raw, f = (zlib.decompress(raw) if f[0][0] == "F" else _ahx(raw) if "Hex" in f[0] or f[0] == "AHx" else _a85(raw)), f[1:]
        if f and f[0] in ("DCTDecode", "DCT"):
            return raw if look(raw)["w"] else None
        w, h, bits = d["w"], d["h"], d["bits"]
        if not (0 < w <= 20000 and 0 < h <= 20000):
            return None
        if f and f[0] in ("CCITTFaxDecode", "CCF"):
            if d["k"] >= 0:
                return None
            rows = fax(raw, d["columns"] or 1728, h)
            if d["black1"] != d["invert"]:
                rows = rows.translate(bytes(255 - x for x in range(256)))
            return png(d["columns"] or 1728, h, 1, 0, rows)
        if f and f[0] not in ("FlateDecode", "Fl"):
            return None
        if f:
            raw = zlib.decompressobj().decompress(raw, 400 << 20)
        color = 3 if d["palette"] else {1: 0, 3: 2}.get(d["colors"])
        if color is None or bits not in (1, 2, 4, 8):
            return None
        if d["invert"] and d["predictor"] < 10 and not d["palette"]:
            raw = raw.translate(bytes(255 - x for x in range(256)))
        return png(w, h, bits, color, raw, d["palette"], d["predictor"] >= 10)
    except (zlib.error, ValueError, KeyError, struct.error, IndexError):
        return None


def is_picture(p: Path) -> bool:
    return p.suffix.lower() in ENDS


def natural(names: List[str]) -> List[str]:
    return sorted(names, key=lambda s: [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", s)])
