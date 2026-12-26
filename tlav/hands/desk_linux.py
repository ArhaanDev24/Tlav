"""The Linux part of desk.py: opens folder windows with the desktop's file manager and finds files in them.

A program of its own, run by the system's Python (Tlav's may not know the desktop's list of buttons). One question
per line (base64 JSON), one JSON answer per line. X11 only: Wayland doesn't say where windows are.
"""
import base64, ctypes, ctypes.util, json, os, subprocess, sys, time, urllib.parse
spi = None
try:
    import gi
    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi as spi
except Exception:
    pass
x = ctypes.CDLL(ctypes.util.find_library("X11")); P, L, I = ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int
for f, res, args in (("XOpenDisplay", P, [ctypes.c_char_p]), ("XDefaultRootWindow", L, [P]), ("XInternAtom", L, [P, ctypes.c_char_p, I]), ("XSync", I, [P, I]),
                     ("XGetWindowProperty", I, [P, L, L, ctypes.c_long, ctypes.c_long, I, L] + [P] * 5), ("XFree", I, [P]), ("XSendEvent", I, [P, L, I, ctypes.c_long, P]),
                     ("XTranslateCoordinates", I, [P, L, L, I, I, P, P, P]), ("XGetGeometry", I, [P, L] + [P] * 7), ("XDisplayWidth", I, [P, I]), ("XDisplayHeight", I, [P, I]),
                     ("XGetImage", P, [P, L, I, I, ctypes.c_uint, ctypes.c_uint, L, I]), ("XDestroyImage", I, [P])):
    g = getattr(x, f); g.restype, g.argtypes = res, args
HANDLER = ctypes.CFUNCTYPE(I, P, P)(lambda d, e: 0)          # a window that closes meanwhile is no reason to end
x.XSetErrorHandler.argtypes = [P]; x.XSetErrorHandler(ctypes.cast(HANDLER, P))
d = x.XOpenDisplay(None)
if not d:
    print(json.dumps({"no": "no screen"})); sys.exit(1)
root = x.XDefaultRootWindow(d)
atom = lambda n: x.XInternAtom(d, n.encode(), 0)
def prop(w, name):
    t, f, n, left, data = L(), I(), L(), L(), P()
    if x.XGetWindowProperty(d, w, atom(name), 0, 4096, 0, 0, *(ctypes.byref(v) for v in (t, f, n, left, data))) or not data.value: return None
    out = ctypes.cast(data, ctypes.POINTER(L))[:n.value] if f.value == 32 else ctypes.string_at(data.value, n.value); x.XFree(data); return out
def tell(w, name, *a):
    e = (ctypes.c_long * 24)(); c = ctypes.cast(e, ctypes.POINTER(I)); c[0] = 33; e[4], e[5] = w, atom(name)
    ctypes.cast(ctypes.addressof(e) + 6 * ctypes.sizeof(L), ctypes.POINTER(I))[0] = 32
    for i, v in enumerate(a): e[7 + i] = v
    x.XSendEvent(d, root, 0, (1 << 20) | (1 << 19), ctypes.byref(e)); x.XSync(d, 0)
def rect(w):
    r, X, Y, W, H, b, dep, ch = L(), I(), I(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), L()
    if not x.XGetGeometry(d, w, *(ctypes.byref(v) for v in (r, X, Y, W, H, b, dep))): return None
    x.XTranslateCoordinates(d, w, root, 0, 0, ctypes.byref(X), ctypes.byref(Y), ctypes.byref(ch)); return [X.value, Y.value, W.value, H.value]
def photo(w, r):
    """What the window shows (whatever lies over it doesn't count): rows of bytes, 4 for each dot."""
    X = Y = 0; W, H = min(r[2], x.XDisplayWidth(d, 0) - r[0]), min(r[3], x.XDisplayHeight(d, 0) - r[1])
    if W < 9 or H < 9: return None
    im = x.XGetImage(d, w, X, Y, W, H, 0xFFFFFFFF, 2)
    if not im: return None
    head = ctypes.cast(im, ctypes.POINTER(I)); line = ctypes.cast(im + 16 + ctypes.sizeof(P) + 20, ctypes.POINTER(I))[0]       # (width, height, offset, format, data, five numbers, bytes in a line)
    data = ctypes.string_at(ctypes.cast(im + 16, ctypes.POINTER(P))[0], line * H); x.XDestroyImage(im)
    return [data[i * line:i * line + W * 4] for i in range(H)]
def changed(a, b):
    """The middle of the biggest patch that was just marked. (The file marked before loses its colour at the same time:
    only places that now show the marking's colour count.)"""
    if not a or not b or len(a) != len(b): return None
    size, cells, seen, all_ = 12, {}, {}, {}
    rows = [y for y in range(0, len(a) - 44, 3)]        # (not the line at the bottom, which says what is marked)
    dots = lambda line: [line[i:i + 3] for i in range(0, len(line), 8)]
    for y in rows:
        for c in dots(b[y]): all_[c] = all_.get(c, 0) + 1
        if a[y] != b[y]:
            for o, n in zip(dots(a[y]), dots(b[y])):
                if o != n: seen[n] = seen.get(n, 0) + 1
    plain = max(all_, key=all_.get); seen.pop(plain, None)
    if not seen: return None
    mark = max(seen, key=seen.get)
    for y in rows:
        if a[y] != b[y]:
            for i, (o, n) in enumerate(zip(dots(a[y]), dots(b[y]))):
                if n == mark and o != n: cells[(i * 2 // size, y // size)] = 1
    best = []
    while cells:
        todo, got = [next(iter(cells))], []; cells.pop(todo[0])
        while todo:
            q = todo.pop(); got.append(q)
            for n in [(q[0] + i, q[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]:
                if n in cells: cells.pop(n); todo.append(n)
        if len(got) > len(best) and max(g[0] for g in got) - min(g[0] for g in got) < len(a[0]) // (size * 4) * .9: best = got
    if len(best) < 3: return None
    xs, ys = [g[0] for g in best], [g[1] for g in best]
    return [int((min(xs) + min(max(xs) + 1, min(xs) + 10)) / 2 * size), int((min(ys) + max(ys) + 1) / 2 * size)]
def dbus(method, uri):
    import shutil
    return bool(shutil.which("gdbus")) and subprocess.run(["gdbus", "call", "--session", "--timeout", "8", "--dest", "org.freedesktop.FileManager1", "--object-path", "/org/freedesktop/FileManager1", "--method",
        "org.freedesktop.FileManager1." + method, json.dumps([uri]), ""], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
def place(w, side):
    sw, sh = x.XDisplayWidth(d, 0), x.XDisplayHeight(d, 0); n = sw // 2
    tell(w, "_NET_WM_STATE", 0, atom("_NET_WM_STATE_MAXIMIZED_VERT"), atom("_NET_WM_STATE_MAXIMIZED_HORZ")); tell(w, "_NET_ACTIVE_WINDOW", 2, 0, 0)
    tell(w, "_NET_MOVERESIZE_WINDOW", 0x2F00 | 1, (n if side else 0) + 20, 50, n - 40, int(sh * .66)); time.sleep(.35)
wins = lambda: list(prop(root, "_NET_CLIENT_LIST") or [])
title = lambda w: (prop(w, "_NET_WM_NAME") or prop(w, "WM_NAME") or b"")
title = (lambda t: lambda w: (lambda v: v.decode("utf-8", "replace") if isinstance(v, bytes) else "")(t(w)))(title)
known, sides = {}, {}
def show(p, side):
    out, w = {}, known.get(p)
    if w not in wins():
        w = None
    if not w:
        old, uri = set(wins()), "file://" + urllib.parse.quote(p)
        ok = dbus("ShowFolders", uri)
        if not ok: subprocess.Popen(["xdg-open", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            new = [v for v in wins() if v not in old]
            if new: w = new[-1]; break
            time.sleep(.1)
        if not w:                                      # it was open already, or came as a tab
            same = [v for v in wins() if title(v).startswith(os.path.basename(p))]
            w = same[-1] if same else None
        else: out["new"] = True; time.sleep(.5)
    if not w: return out
    known[p] = w; sides[p] = side; place(w, side); out["rect"] = rect(w); return out
def find(node, name, deep=0):
    try:
        if (node.get_name() or "") == name and node.get_role_name() in ("table cell", "icon", "list item", "label", "canvas", "panel"):
            r = node.get_component_iface().get_extents(spi.CoordType.SCREEN)
            if r.width > 4 and r.x > -5: return [r.x + min(r.width // 2, 60), r.y + r.height // 2]
        for i in range(min(node.get_child_count(), 400) if deep < 24 else 0):
            got = find(node.get_child_at_index(i), name, deep + 1)
            if got: return got
    except Exception: return None
def spot(p, name):
    w = known.get(p); out = {"rect": rect(w)} if w else {}
    if spi and w and out["rect"]:
        try:
            desk = spi.get_desktop(0)
            for i in range(desk.get_child_count()):
                a = desk.get_child_at_index(i)
                for j in range(a.get_child_count() if a else 0):
                    f = a.get_child_at_index(j)
                    if f and title(w) == (f.get_name() or ""):
                        at = find(f, name)
                        if at and out["rect"][0] <= at[0] <= out["rect"][0] + out["rect"][2]: out["at"] = at; return out
        except Exception: pass
    # the desktop doesn't say where its icon is: have the file marked, and see what changed in the window
    if w in wins() and out.get("rect") and os.path.exists(os.path.join(p, name)):
        tell(w, "_NET_ACTIVE_WINDOW", 2, 0, 0); time.sleep(.3)
        before, old = photo(w, out["rect"]), set(wins())
        if before and dbus("ShowItems", "file://" + urllib.parse.quote(os.path.join(p, name))):
            for _ in range(15):
                time.sleep(.1); new = [v for v in wins() if v not in old]
                if new: break
            if new:                                    # it came in a window of its own: that one takes the old one's place
                known[p] = new[-1]; place(new[-1], sides.get(p)); tell(w, "_NET_CLOSE_WINDOW", 0, 2); time.sleep(.4); out["rect"] = rect(new[-1])
            else: time.sleep(.3)
            at = changed(before, photo(known[p], out["rect"]))
            if at: out["at"] = [out["rect"][0] + at[0], out["rect"][1] + at[1]]
    return out
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin:
    try:
        q = json.loads(base64.b64decode(line)); w = known.get(q["folder"])
        out = show(q["folder"], q.get("side")) if q["do"] == "show" else spot(q["folder"], q.get("name")) if q["do"] == "spot" else (tell(w, "_NET_CLOSE_WINDOW", 0, 2), {})[1] if w in wins() else {}
    except Exception as e: out = {"error": str(e)}
    print(json.dumps(out), flush=True)
