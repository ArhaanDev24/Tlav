"""Text out of a PDF, with only the standard library (the same reader as the web chat's).

Pages are walked in order, their content streams unpacked and the text drawing commands (Tj, TJ,
', ") read; each font's ToUnicode table turns its private codes back into letters. PDFs "encrypted"
with an empty password (they open without asking: bank statements, forms, ID documents) are
decrypted like a PDF viewer does: RC4 40/128, AES-128 and AES-256. Only a PDF that really needs a
password is refused.
"""
import hashlib
import re
import struct
import zlib
from typing import Callable, Dict, List, Optional, Tuple


class Locked(Exception):
    """The PDF needs a password."""


class Scanned(Exception):
    """No text inside: only pictures of pages."""


class Bad(Exception):
    """Not a PDF Tlav can read."""


# ------------------------------------------------------------------ AES (decrypt, and encrypt for R6)

def _xt(a: int) -> int:
    a <<= 1
    return (a ^ 0x11b) & 0xff if a & 0x100 else a


def _make_tables():
    sbox = [0] * 256
    p = q = 1
    while True:                                       # the AES S-box from the field's generator
        p = p ^ _xt(p)
        q ^= q << 1
        q ^= q << 2
        q ^= q << 4
        q &= 0xff
        if q & 0x80:
            q ^= 0x09
        x = q ^ ((q << 1) | (q >> 7)) ^ ((q << 2) | (q >> 6)) ^ ((q << 3) | (q >> 5)) ^ ((q << 4) | (q >> 4))
        sbox[p] = (x ^ 0x63) & 0xff
        if p == 1:
            break
    sbox[0] = 0x63
    inv = [0] * 256
    for i, v in enumerate(sbox):
        inv[v] = i
    return sbox, inv


_SBOX, _INV = _make_tables()


def _mul(a: int, b: int) -> int:
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = _xt(a)
        b >>= 1
    return r


_M9, _M11, _M13, _M14 = ([_mul(i, k) for i in range(256)] for k in (9, 11, 13, 14))
_M2, _M3 = ([_mul(i, k) for i in range(256)] for k in (2, 3))


def _expand(key: bytes) -> List[List[int]]:
    nk = len(key) // 4
    rounds = nk + 6
    w = [list(key[4 * i:4 * i + 4]) for i in range(nk)]
    rcon = 1
    for i in range(nk, 4 * (rounds + 1)):
        t = list(w[i - 1])
        if i % nk == 0:
            t = [_SBOX[b] for b in t[1:] + t[:1]]
            t[0] ^= rcon
            rcon = _xt(rcon)
        elif nk > 6 and i % nk == 4:
            t = [_SBOX[b] for b in t]
        w.append([a ^ b for a, b in zip(w[i - nk], t)])
    return [sum(w[4 * r:4 * r + 4], []) for r in range(rounds + 1)]


def _enc_block(rk, b) -> List[int]:
    s = [x ^ k for x, k in zip(b, rk[0])]
    for r in range(1, len(rk)):
        s = [_SBOX[x] for x in s]
        s = [s[(i + 4 * (i % 4)) % 16] for i in range(16)]           # shift rows
        if r != len(rk) - 1:
            t = []
            for c in range(4):
                a0, a1, a2, a3 = s[4 * c:4 * c + 4]
                t += [_M2[a0] ^ _M3[a1] ^ a2 ^ a3, a0 ^ _M2[a1] ^ _M3[a2] ^ a3,
                      a0 ^ a1 ^ _M2[a2] ^ _M3[a3], _M3[a0] ^ a1 ^ a2 ^ _M2[a3]]
            s = t
        s = [x ^ k for x, k in zip(s, rk[r])]
    return s


def _dec_block(rk, b) -> List[int]:
    n = len(rk) - 1
    s = [x ^ k for x, k in zip(b, rk[n])]
    for r in range(n - 1, -1, -1):
        s = [s[(i - 4 * (i % 4)) % 16] for i in range(16)]           # inverse shift rows
        s = [_INV[x] for x in s]
        s = [x ^ k for x, k in zip(s, rk[r])]
        if r:
            t = []
            for c in range(4):
                a0, a1, a2, a3 = s[4 * c:4 * c + 4]
                t += [_M14[a0] ^ _M11[a1] ^ _M13[a2] ^ _M9[a3], _M9[a0] ^ _M14[a1] ^ _M11[a2] ^ _M13[a3],
                      _M13[a0] ^ _M9[a1] ^ _M14[a2] ^ _M11[a3], _M11[a0] ^ _M13[a1] ^ _M9[a2] ^ _M14[a3]]
            s = t
    return s


def aes_cbc_decrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    rk, prev, out = _expand(key), list(iv), bytearray()
    data = data[:len(data) - len(data) % 16]
    for i in range(0, len(data), 16):
        blk = list(data[i:i + 16])
        out += bytes(a ^ b for a, b in zip(_dec_block(rk, blk), prev))
        prev = blk
    return bytes(out)


def aes_cbc_encrypt(key: bytes, iv: bytes, data: bytes) -> bytes:
    rk, prev, out = _expand(key), list(iv), bytearray()
    for i in range(0, len(data), 16):
        prev = _enc_block(rk, [a ^ b for a, b in zip(data[i:i + 16], prev)])
        out += bytes(prev)
    return bytes(out)


def _unpad(b: bytes) -> bytes:
    p = b[-1] if b else 0
    return b[:-p] if 0 < p <= 16 and len(b) >= p else b


def rc4(key: bytes, data: bytes) -> bytes:
    s = list(range(256))
    j = 0
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) & 255
        s[i], s[j] = s[j], s[i]
    out, i, j = bytearray(len(data)), 0, 0
    for k, c in enumerate(data):
        i = (i + 1) & 255
        j = (j + s[i]) & 255
        s[i], s[j] = s[j], s[i]
        out[k] = c ^ s[(s[i] + s[j]) & 255]
    return bytes(out)


# ------------------------------------------------------------------ decryption with the empty password

_PAD = bytes([0x28, 0xbf, 0x4e, 0x5e, 0x4e, 0x75, 0x8a, 0x41, 0x64, 0x00, 0x4e, 0x56, 0xff, 0xfa, 0x01, 0x08,
              0x2e, 0x2e, 0x00, 0xb6, 0xd0, 0x68, 0x3e, 0x80, 0x2f, 0x0c, 0xa9, 0xfe, 0x64, 0x53, 0x69, 0x7a])


def pdf_string(t: str) -> bytes:
    """<hex> or (literal) -> bytes."""
    t = t.strip()
    if t.startswith("<"):
        h = re.sub(r"\s", "", t[1:t.find(">")])
        if len(h) % 2:
            h += "0"
        return bytes.fromhex(h)
    out, depth, i = bytearray(), 0, 0
    while i < len(t):
        c = t[i]
        if c == "(":
            depth += 1
            if depth == 1:
                i += 1
                continue
        elif c == ")":
            depth -= 1
            if depth == 0:
                break
        if c == "\\":
            i += 1
            d = t[i] if i < len(t) else ""
            if d in "01234567" and d:
                o = d
                while len(o) < 3 and i + 1 < len(t) and t[i + 1] in "01234567":
                    i += 1
                    o += t[i]
                out.append(int(o, 8) & 255)
            elif d == "\r":
                if i + 1 < len(t) and t[i + 1] == "\n":
                    i += 1
            elif d == "\n":
                pass
            elif d:
                out.append({"n": 10, "r": 13, "t": 9, "b": 8, "f": 12}.get(d, ord(d) & 255))
            i += 1
            continue
        out.append(ord(c) & 255)
        i += 1
    return bytes(out)


def _hash2b(pw: bytes, salt: bytes, udata: bytes) -> bytes:
    """ISO 32000-2, algorithm 2.B (AES-256, revision 6)."""
    k = hashlib.sha256(pw + salt + udata).digest()
    rnd, e = 0, b""
    while rnd < 64 or e[-1] > rnd - 32:
        k1 = (pw + k + udata) * 64
        e = aes_cbc_encrypt(k[:16], k[16:32], k1)
        k = hashlib.new(("sha256", "sha384", "sha512")[sum(e[:16]) % 3], e).digest()
        rnd += 1
    return k[:32]


def _decryptor(raw: str, obj_text: Callable[[int], str]):
    ref = re.search(r"/Encrypt\s+(\d+)\s+(\d+)\s+R", raw)
    if ref:
        d = obj_text(int(ref.group(1)))
    else:
        m = re.search(r"/Encrypt\s*(<<[\s\S]*?>>)", raw)
        d = m.group(1) if m else ""
    if not d:
        raise Locked()

    def num(k, dflt):
        m = re.search("/" + k + r"\s+(-?\d+)", d)
        return int(m.group(1)) if m else dflt

    def string(k):
        m = re.search("/" + k + r"\s*(<[0-9a-fA-F\s]*>|\((?:\\[\s\S]|[^\\])*?\))", d)
        return pdf_string(m.group(1)) if m else b""

    r, p, o, u = num("R", 2), num("P", -1), string("O"), string("U")
    idm = re.search(r"/ID\s*\[\s*(<[0-9a-fA-F\s]*>|\((?:\\[\s\S]|[^\\])*?\))", raw)
    doc_id = pdf_string(idm.group(1)) if idm else b""
    cfm = (re.search(r"/CFM\s*/(\w+)", d) or [None, "V2"])[1]
    aes = cfm in ("AESV2", "AESV3")
    meta = not re.search(r"/EncryptMetadata\s+false", d)
    if re.search(r"/StmF\s*/Identity", d):
        return None
    if r >= 5:                                        # AES-256: the key is unlocked from /UE
        ue = string("UE")
        check = hashlib.sha256(u[32:40]).digest() if r == 5 else _hash2b(b"", u[32:40], b"")
        if check[:32] != u[:32]:
            raise Locked()
        kk = hashlib.sha256(u[40:48]).digest() if r == 5 else _hash2b(b"", u[40:48], b"")
        key = aes_cbc_decrypt(kk, bytes(16), ue)[:32]
        return meta, lambda b, obj, gen: b if len(b) < 32 else _unpad(aes_cbc_decrypt(key, b[:16], b[16:]))
    # the key's length, in bits. The filter inside /CF has a /Length of its own, often in bytes and written first
    # (read as the key's, bank statements that open without a password were "password-protected")
    bits = re.search(r"/Length\s+(\d+)", re.sub(r"/CF\s*<<(?:[^<>]|<<[^<>]*>>)*>>", "", d))
    n = 5 if r == 2 else max(5, min(16, int(bits.group(1)) // 8 if bits else 16 if r >= 4 else 5))
    extra = b"\xff\xff\xff\xff" if r >= 4 and not meta else b""
    h = hashlib.md5(_PAD + o[:32] + struct.pack("<I", p & 0xffffffff) + doc_id + extra).digest()
    if r >= 3:
        for _ in range(50):
            h = hashlib.md5(h[:n]).digest()
    key = h[:n]
    if r == 2:                                        # the empty password is right when it reproduces /U
        ok = rc4(key, _PAD) == u[:32]
    else:
        x = rc4(key, hashlib.md5(_PAD + doc_id).digest())
        for i in range(1, 20):
            x = rc4(bytes(k ^ i for k in key), x)
        ok = x == u[:16]
    if not ok:
        raise Locked()

    def run(b, obj, gen):
        ok_key = hashlib.md5(key + bytes([obj & 255, (obj >> 8) & 255, (obj >> 16) & 255, gen & 255, (gen >> 8) & 255])
                             + (b"sAlT" if aes else b"")).digest()[:min(n + 5, 16)]
        if not aes:
            return rc4(ok_key, b)
        return b if len(b) < 32 else _unpad(aes_cbc_decrypt(ok_key, b[:16], b[16:]))
    return meta, run


# ------------------------------------------------------------------ reading the text

# the 0x80-0x9F range of the standard PDF text fonts (WinAnsi): quotes, dashes, the euro sign...
_WIN = {0x80: "€", 0x82: "‚", 0x83: "ƒ", 0x84: "„", 0x85: "…", 0x86: "†", 0x87: "‡", 0x88: "ˆ", 0x89: "‰",
        0x8a: "Š", 0x8b: "‹", 0x8c: "Œ", 0x8e: "Ž", 0x91: "‘", 0x92: "’", 0x93: "“", 0x94: "”", 0x95: "•",
        0x96: "–", 0x97: "—", 0x98: "˜", 0x99: "™", 0x9a: "š", 0x9b: "›", 0x9c: "œ", 0x9e: "ž", 0x9f: "Ÿ"}


def _a85(b: bytes) -> bytes:
    s = re.sub(r"\s+", "", b.decode("latin-1"))
    s = re.sub(r"^<~", "", s)
    s = re.sub(r"~>.*$", "", s)
    out, i = bytearray(), 0
    while i < len(s):
        if s[i] == "z":
            out += bytes(4)
            i += 1
            continue
        g = s[i:i + 5]
        n = len(g)
        i += 5
        v = 0
        for k in range(5):
            v = v * 85 + ((ord(g[k]) if k < n else 117) - 33)
        out += struct.pack(">I", v & 0xffffffff)[:n - 1]
    return bytes(out)


def _ahx(b: bytes) -> bytes:
    h = re.sub(r"[^0-9a-fA-F]", "", b.decode("latin-1"))
    return bytes.fromhex(h + ("0" if len(h) % 2 else ""))


MOST, MOST_ALL = 64 << 20, 400 << 20                  # bytes one stream, and a whole PDF, may unpack to


def _inflate(b: bytes) -> bytes:
    d = zlib.decompressobj()
    out = d.decompress(b, MOST)                       # a broken stream raises zlib.error: skipped
    if d.unconsumed_tail:
        raise zlib.error("too big")                   # (a few KB can unpack to gigabytes)
    return out + d.flush()


def _unpack(d: str, data: bytes) -> Optional[str]:
    if re.search(r"/Subtype\s*/Image|/FontFile|/Length1\s", d):
        return None
    m = re.search(r"/Filter\s*(\[[^\]]*\]|/\w+)", d)
    try:
        for f in re.findall(r"/(\w+)", m.group(1) if m else ""):
            if f in ("FlateDecode", "Fl"):
                data = _inflate(data)
            elif f in ("ASCII85Decode", "A85"):
                data = _a85(data)
            elif f in ("ASCIIHexDecode", "AHx"):
                data = _ahx(data)
            else:
                return None                           # pictures and rare old encodings
    except (zlib.error, ValueError, struct.error):
        return None
    return data.decode("latin-1")


def _val(d: str, key: str):
    """The value of /Key in a dictionary: ('ref', n), or ('text', a << dict >>, [array] or token)."""
    m = re.search("/" + re.escape(key) + r"(?![A-Za-z0-9])", d)
    if not m:
        return None
    i = m.end()
    while i < len(d) and d[i].isspace():
        i += 1
    ref = re.match(r"(\d+)\s+\d+\s+R", d[i:])
    if ref:
        return ("ref", int(ref.group(1)))
    pair = ("<<", ">>") if d.startswith("<<", i) else ("[", "]") if d[i:i + 1] == "[" else None
    if not pair:
        t = re.match(r"[^\s/<>\[\]]+", d[i:])
        return ("text", t.group(0) if t else "")
    depth, j = 0, i
    while j < len(d):
        if d.startswith(pair[0], j):
            depth += 1
            j += len(pair[0]) - 1
        elif d.startswith(pair[1], j):
            depth -= 1
            j += len(pair[1]) - 1
            if not depth:
                break
        j += 1
    return ("text", d[i:j + 1])


def _hex16(h: str) -> str:
    """UTF-16 hex -> text (letters beyond the first 65,536, like 𝑥 or an emoji, are written as two halves)."""
    return bytes.fromhex(h[:len(h) // 4 * 4]).decode("utf-16-be", "ignore")


_TOK = re.compile(r"\((?:\\[\s\S]|[^\\)])*\)|<[0-9a-fA-F\s]*>|<<|>>|\[|\]|-?\d*\.?\d+|/[^\s/<>\[\]()]+|[A-Za-z'\"*]+[01]?")
_ESC = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f"}


def _bytes_of(t: str) -> bytes:
    if t[0] == "<":
        h = re.sub(r"\s+", "", t[1:-1])
        return bytes.fromhex(h + ("0" if len(h) % 2 else ""))

    def esc(m):
        c = m.group(1)
        if c[0].isdigit():
            return chr(int(c, 8) & 255)
        return _ESC.get(c, "" if c in "\r\n" else c)
    return bytes(ord(ch) & 255 for ch in re.sub(r"\\([0-7]{1,3}|[\s\S])", esc, t[1:-1]))


def _em(ch: str) -> float:
    """Rough glyph widths (in ems), to tell a word gap from letters placed one by one."""
    if ch in "MWmw@%":
        return .9
    if ch in "il.,:;'|!jtfI[]()":
        return .3
    if ch.isupper():
        return .7
    if ch.isdigit():
        return .56
    return .28 if ch.isspace() else .52


def _objects(data: bytes) -> tuple:
    """(the file as text, its objects by number, how to unlock it)."""
    raw = data.decode("latin-1")
    if not raw.startswith("%PDF"):
        raise Bad()
    crypt = None
    if re.search(r"/Encrypt[\s<]", raw):
        def obj_text(n):
            m = re.search(r"(?:^|\s)" + str(n) + r"\s+\d+\s+obj\b", raw)
            return raw[m.start():raw.find("endobj", m.start())] if m else ""
        crypt = _decryptor(raw, obj_text)
    objs: Dict[int, dict] = {}
    head = re.compile(r"(\d+)\s+(\d+)\s+obj\b")
    pos, room = 0, MOST_ALL
    while True:
        m = head.search(raw, pos)
        if not m:
            break
        at = m.end()
        endobj = raw.find("endobj", at)
        body = raw[at:endobj if endobj >= 0 else len(raw)]
        st = re.search(r"\bstream\r?\n", body)
        if st:
            s0 = raw.find("\n", at + st.start()) + 1
            s1 = raw.find("endstream", s0)
            d = raw[at:at + st.start()]
            ln = re.search(r"/Length\s+(\d+)\b(?!\s+\d+\s+R)", d)
            e = len(data) if s1 < 0 else s1
            if ln and s0 + int(ln.group(1)) <= e:
                e = s0 + int(ln.group(1))
            chunk = data[s0:e]
            if re.search(r"/Subtype\s*/Image|/FontFile|/Length1\s", d):
                chunk = b""                           # pictures and fonts: never read, so never decrypted
            elif crypt and not re.search(r"/Type\s*/XRef", d) and (crypt[0] or not re.search(r"/Type\s*/Metadata", d)):
                try:
                    chunk = crypt[1](chunk, int(m.group(1)), int(m.group(2)))
                except (ValueError, IndexError):
                    chunk = b""
            objs[int(m.group(1))] = {"dict": d, "data": _unpack(d, chunk), "at": at, "place": (s0, e, int(m.group(1)), int(m.group(2)))}
            room -= len(objs[int(m.group(1))]["data"] or "")
            if room < 0:
                raise Bad()                           # it unpacks to more than any real document: a trap for the memory
            pos = len(raw) if s1 < 0 else s1
        else:
            objs[int(m.group(1))] = {"dict": raw[at:endobj if endobj >= 0 else at + 4000], "at": at}
            pos = at
    for o in list(objs.values()):                     # objects packed inside compressed object streams
        if not re.search(r"/Type\s*/ObjStm", o["dict"]) or not o.get("data"):
            continue
        try:
            first = int(re.search(r"/First\s+(\d+)", o["dict"]).group(1))
            n = int(re.search(r"/N\s+(\d+)", o["dict"]).group(1))
            nums = [int(x) for x in o["data"][:first].split()]
        except (AttributeError, ValueError):
            continue
        for i in range(min(n, len(nums) // 2)):
            a = first + nums[2 * i + 1]
            b = first + nums[2 * i + 3] if i + 1 < n and 2 * i + 3 < len(nums) else len(o["data"])
            # a PDF that was changed and saved again has both versions of an object: the one written later counts
            was = objs.get(nums[2 * i])
            if was is None or was["at"] < o["at"]:
                objs[nums[2 * i]] = {"dict": o["data"][a:b], "at": o["at"]}
    return raw, objs, crypt


def pdf_pictures(data: bytes, most: int = 10) -> List[Tuple[dict, bytes]]:
    """The big pictures on the pages, in order (a scan is one per page): [(what the PDF says about it, its bytes)]."""
    raw, objs, crypt = _objects(data)
    if crypt is None and re.search(r"/Encrypt[\s<]", raw):
        raise Locked()

    def deref(v):
        return "" if not v else objs.get(v[1], {}).get("dict", "") if v[0] == "ref" else v[1]

    def num(d, key, no=0):
        try:
            return int(float((deref(_val(d, key)) or "").strip()))
        except ValueError:
            return no

    def about(n):
        d = objs[n]["dict"]
        parms = re.sub(r"^\[|\]$", "", deref(_val(d, "DecodeParms")) or "").strip()
        parms = deref(("ref", int(parms.split()[0]))) if re.fullmatch(r"\d+\s+\d+\s+R", parms) else parms
        space, palette, colors = deref(_val(d, "ColorSpace")), b"", 1
        if (_val(d, "ColorSpace") or ("", ""))[0] == "text" and not space:
            m = re.search(r"/ColorSpace\s*/(\w+)", d)
            space = m.group(1) if m else ""
        if "Indexed" in space:
            m = re.search(r"(\d+)\s*(?:(\d+)\s+\d+\s+R|(<[0-9a-fA-F\s]*>|\((?:\\[\s\S]|[^\\)])*\)))\s*\]\s*$", space)
            if m:
                palette = objs.get(int(m.group(2)), {}).get("data", "").encode("latin-1") if m.group(2) else _bytes_of(m.group(3))
                palette = palette if "Gray" not in space else b"".join(bytes([x] * 3) for x in palette)
        elif "ICCBased" in space:
            m = re.search(r"ICCBased\s+(\d+)", space)
            colors = num(objs.get(int(m.group(1)), {}).get("dict", ""), "N", 3) if m else 3
        elif "RGB" in space:
            colors = 3
        elif "CMYK" in space:
            colors = 4
        m = re.search(r"/Filter\s*(\[[^\]]*\]|/\w+)", d)
        return {"w": num(d, "Width"), "h": num(d, "Height"), "bits": num(d, "BitsPerComponent", 1), "colors": colors, "palette": palette[:768], "filters": re.findall(r"/(\w+)", m.group(1) if m else ""),
                "predictor": num(parms, "Predictor", 1), "k": num(parms, "K"), "columns": num(parms, "Columns"), "black1": bool(re.search(r"/BlackIs1\s+true", parms)), "invert": bool(re.search(r"/Decode\s*\[\s*1\b", d))}

    out, seen = [], set()
    roots = re.findall(r"/Root\s+(\d+)\s+\d+\s+R", raw)
    top = _val(objs.get(int(roots[-1]), {}).get("dict", "") if roots else "", "Pages")
    todo, pages = [(top[1], "")] if top and top[0] == "ref" else [], 0
    while todo and pages < most:
        n, res = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        d = objs.get(n, {}).get("dict", "")
        res = deref(_val(d, "Resources")) if _val(d, "Resources") else res
        if re.search(r"/Type\s*/Pages", d):
            todo += [(int(k), res) for k in reversed(re.findall(r"(\d+)\s+\d+\s+R", deref(_val(d, "Kids")) or ""))]
            continue
        pages += 1
        pics = []
        for k in re.findall(r"/[^\s/<>\[\]()]+\s+(\d+)\s+\d+\s+R", deref(_val(res, "XObject"))):
            o = objs.get(int(k)) or {}
            if re.search(r"/Subtype\s*/Image", o.get("dict", "")) and o.get("place"):
                a = about(int(k))
                pics.append((a["w"] * a["h"], a, o["place"]))
        big = max((x[0] for x in pics), default=0)
        for size, a, (s0, e, i, g) in pics:
            if size >= max(40000, big * .25):                 # (not the logo; a page cut into strips has several)
                chunk = data[s0:e]
                out.append((a, crypt[1](chunk, i, g) if crypt else chunk))
    return out


def pdf_text(data: bytes) -> str:
    """The text of a PDF. Raises Locked, Scanned or Bad."""
    raw, objs, _crypt = _objects(data)

    def deref(v):
        if not v:
            return ""
        return objs.get(v[1], {}).get("dict", "") if v[0] == "ref" else v[1]

    font_cache: Dict[int, dict] = {}

    def font_of(ref, inline=""):
        if ref is not None and ref in font_cache:
            return font_cache[ref]
        d = objs.get(ref, {}).get("dict", "") if ref is not None else inline
        f = {"two": bool(re.search(r"/Subtype\s*/Type0", d)), "map": {}}
        tu = _val(d, "ToUnicode")
        cm = objs.get(tu[1], {}).get("data") if tu and tu[0] == "ref" else None
        if cm:
            for blk in re.findall(r"beginbfchar([\s\S]*?)endbfchar", cm):
                for a, t in re.findall(r"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]*)>", blk):
                    f["map"][int(a, 16)] = _hex16(t)
            for blk in re.findall(r"beginbfrange([\s\S]*?)endbfrange", cm):
                for lo, hi, t in re.findall(r"<([0-9a-fA-F]+)>\s*<([0-9a-fA-F]+)>\s*(<[0-9a-fA-F]*>|\[[^\]]*\])", blk):
                    a = int(lo, 16)
                    z = min(int(hi, 16), a + 65535)
                    lst = [_hex16(x) for x in re.findall(r"<([0-9a-fA-F]*)>", t)] if t[0] == "[" else None
                    base = "" if lst else _hex16(t[1:-1])
                    for c in range(a, z + 1):
                        if lst is not None:
                            f["map"][c] = lst[c - a] if c - a < len(lst) else ""
                        elif base:
                            f["map"][c] = base[:-1] + chr(min(0x10ffff, ord(base[-1]) + c - a))
        if ref is not None:
            font_cache[ref] = f
        return f

    def fonts_in(res):
        out, fd = {}, deref(_val(res, "Font"))
        for name in re.findall(r"/([^\s/<>\[\]()]+)\s*(?=\d+\s+\d+\s+R|<<)", fd):
            v = _val(fd, name)
            if v:
                out[name] = font_of(v[1]) if v[0] == "ref" else font_of(None, v[1])
        return out

    pages: List[dict] = []
    seen = set()

    def walk(num, res):                               # pages in reading order; resources are inherited
        stack = [(num, res)]
        while stack:
            num, res = stack.pop()
            if num in seen or len(pages) > 5000:
                continue
            seen.add(num)
            d = objs.get(num, {}).get("dict", "")
            r = deref(_val(d, "Resources")) if _val(d, "Resources") else res
            if re.search(r"/Type\s*/Pages", d):
                kids = re.findall(r"(\d+)\s+\d+\s+R", deref(_val(d, "Kids")) or "")
                stack += [(int(k), r) for k in reversed(kids)]
                continue
            c = _val(d, "Contents")
            if not c:
                refs = ""
            elif c[0] == "ref":
                refs = deref(c) if "/Length" not in objs.get(c[1], {}).get("dict", "") else f"{c[1]} 0 R"
            else:
                refs = c[1]
            pages.append({"fonts": fonts_in(r or ""),
                          "streams": [objs.get(int(n), {}).get("data") or "" for n in re.findall(r"(\d+)\s+\d+\s+R", refs)]})

    roots = re.findall(r"/Root\s+(\d+)\s+\d+\s+R", raw)
    catalog = objs.get(int(roots[-1]), {}).get("dict", "") if roots else ""
    top = _val(catalog, "Pages")
    if top and top[0] == "ref":
        walk(top[1], "")
    if not pages:
        raise Bad()

    def decode(t, f):
        b = _bytes_of(t)
        if f and f["two"]:
            mp = f["map"]
            return "".join(mp.get((b[i] << 8) | b[i + 1], "" if mp else chr((b[i] << 8) | b[i + 1]))
                           for i in range(0, len(b) - 1, 2))
        mp = f["map"] if f else {}
        return "".join(mp.get(c) if c in mp else _WIN.get(c, chr(c)) for c in b)

    out: List[str] = []
    for pg in pages:
        for s in pg["streams"]:
            if not re.search(r"\bBT\b", s):
                continue
            st = {"line": "", "run": 0.0}
            arr, args, font, last_y, size = None, [], None, None, 10.0

            def flush():
                if st["line"].strip():
                    out.append(st["line"].rstrip())
                st["line"] = ""

            def show(parts):
                t = "".join(parts)
                st["line"] += t
                st["run"] += sum(_em(ch) for ch in t)
            for m in _TOK.finditer(s):
                t = m.group(0)
                if t[0] == "(" or (t[0] == "<" and t != "<<"):
                    txt = decode(t, font)
                    (arr if arr is not None else args).append(txt)
                elif t == "[":
                    arr = []
                elif t == "]":
                    args.append(arr or [])
                    arr = None
                elif re.fullmatch(r"-?\d*\.?\d+", t):
                    if arr is not None:
                        if float(t) < -180:
                            arr.append(" ")
                    else:
                        args.append(float(t))
                elif t[0] == "/":
                    args.append(t[1:])
                elif arr is not None:
                    continue
                else:
                    if t == "Tf" and len(args) >= 2:
                        font = pg["fonts"].get(args[-2]) if isinstance(args[-2], str) else None
                        if isinstance(args[-1], float) and args[-1]:
                            size = abs(args[-1])
                    elif t == "Tj":
                        show([x for x in args if isinstance(x, str)])
                    elif t == "TJ":
                        show(next((x for x in args if isinstance(x, list)), []))
                    elif t in ("'", '"'):
                        flush()
                        show([x for x in args if isinstance(x, str)])
                    elif t == "T*":
                        flush()
                    elif t in ("Td", "TD") and len(args) >= 2 and all(isinstance(x, float) for x in args[-2:]):
                        x, y = args[-2:]
                        # same line: a space only when the jump is wider than the text just drawn
                        if abs(y) > .5:
                            flush()
                        elif x - st["run"] * size > size * .2 and st["line"] and not st["line"][-1].isspace():
                            st["line"] += " "
                        st["run"] = 0.0
                    elif t == "Tm" and args and isinstance(args[-1], float):
                        y = args[-1]
                        if last_y is None or abs(y - last_y) > .5:
                            flush()
                        elif st["line"] and not st["line"][-1].isspace():
                            st["line"] += " "
                        last_y = y
                        st["run"] = 0.0
                    args = []
            flush()
        out.append("\f")                              # page break: lets Tlav spot running headers later
    text = "\n".join(out).encode("utf-16", "surrogatepass").decode("utf-16", "ignore")    # no half letters
    text = re.sub(r"[\u0000-\u0008\u000b\u000e-\u001f\ufffd]", "", text)
    text = re.sub(r"\s*\f\s*$", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    good = sum(1 for ch in text if ch.isalnum() or ch.isspace() or ch.isprintable())
    if len(re.sub(r"\s", "", text)) < 4 or good / max(1, len(text)) < .9:
        raise Scanned()
    return text
