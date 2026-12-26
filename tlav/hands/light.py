"""The green light, the hand and the bar on the screen while Hands works: a small program of its own.

It gets one JSON line for everything that happens and goes out by itself when that stops coming (Hands finished, was
stopped, or crashed), so the light is never on for nothing. Clicks go through everything except the bar's Stop.
Windows, macOS and Linux (X11, and Wayland desktops that still show X11 windows), with what each system has.
"""
import ctypes
import json
import math
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from . import draw

MODE = {"ask": "Ask me", "auto": "Auto", "full": "Full control"}


# ------------------------------------------------------------------ Linux: X11

class X11:
    """See-through windows where the desktop mixes them (almost all do); elsewhere windows cut to a fine pattern of dots."""

    class Attr(ctypes.Structure):
        _fields_ = [("background_pixmap", ctypes.c_ulong), ("background_pixel", ctypes.c_ulong), ("border_pixmap", ctypes.c_ulong), ("border_pixel", ctypes.c_ulong),
                    ("bit_gravity", ctypes.c_int), ("win_gravity", ctypes.c_int), ("backing_store", ctypes.c_int), ("backing_planes", ctypes.c_ulong), ("backing_pixel", ctypes.c_ulong),
                    ("save_under", ctypes.c_int), ("event_mask", ctypes.c_long), ("do_not_propagate_mask", ctypes.c_long), ("override_redirect", ctypes.c_int),
                    ("colormap", ctypes.c_ulong), ("cursor", ctypes.c_ulong)]

    class Screen(ctypes.Structure):
        _fields_ = [("number", ctypes.c_int), ("x", ctypes.c_short), ("y", ctypes.c_short), ("w", ctypes.c_short), ("h", ctypes.c_short)]

    def __init__(self):
        from ctypes.util import find_library as find
        name, ext = find("X11"), find("Xext")
        if not name or not ext:
            raise OSError("no X11 libraries")
        x, self.e = ctypes.CDLL(name), ctypes.CDLL(ext)
        self.x, P, U, L, I = x, ctypes.c_void_p, ctypes.c_uint, ctypes.c_ulong, ctypes.c_int
        for f, res, args in (("XOpenDisplay", P, [ctypes.c_char_p]), ("XDefaultRootWindow", L, [P]), ("XDefaultScreen", I, [P]), ("XDefaultVisual", P, [P, I]), ("XDefaultDepth", I, [P, I]),
                             ("XCreateWindow", L, [P, L, I, I, U, U, U, I, U, P, L, P]), ("XCreatePixmap", L, [P, L, U, U, U]), ("XCreateGC", P, [P, L, L, P]), ("XFreeGC", I, [P, P]),
                             ("XCreateImage", P, [P, P, U, I, I, P, U, U, I, I]), ("XPutImage", I, [P, L, P, P, I, I, I, I, U, U]), ("XSetWindowBackgroundPixmap", I, [P, L, L]),
                             ("XClearWindow", I, [P, L]), ("XFreePixmap", I, [P, L]), ("XFree", I, [P]), ("XMapRaised", I, [P, L]), ("XUnmapWindow", I, [P, L]), ("XRaiseWindow", I, [P, L]),
                             ("XMoveResizeWindow", I, [P, L, I, I, U, U]), ("XMoveWindow", I, [P, L, I, I]), ("XFlush", I, [P]), ("XPending", I, [P]), ("XNextEvent", I, [P, P]),
                             ("XQueryKeymap", I, [P, P]), ("XKeysymToKeycode", ctypes.c_ubyte, [P, L]), ("XCreateBitmapFromData", L, [P, L, ctypes.c_char_p, U, U]),
                             ("XDisplayWidth", I, [P, I]), ("XDisplayHeight", I, [P, I]), ("XCloseDisplay", I, [P]), ("XStoreName", I, [P, L, ctypes.c_char_p]), ("XInternAtom", L, [P, ctypes.c_char_p, I]),
                             ("XGetSelectionOwner", L, [P, L]), ("XMatchVisualInfo", I, [P, I, I, I, P]), ("XCreateColormap", L, [P, L, P, I]),
                             ("XChangeProperty", I, [P, L, L, L, I, I, P, I])):
            g = getattr(x, f)
            g.restype, g.argtypes = res, args
        self.e.XShapeCombineMask.argtypes = [P, L, I, I, I, L, I]
        self.e.XShapeCombineRectangles.argtypes = [P, L, I, I, I, P, I, I, I]
        self.d = x.XOpenDisplay(None)
        if not self.d:
            raise OSError("no screen")
        self.screen = x.XDefaultScreen(self.d)
        self.root, self.visual, self.depth = x.XDefaultRootWindow(self.d), x.XDefaultVisual(self.d, self.screen), x.XDefaultDepth(self.d, self.screen)
        if self.depth not in (24, 32):
            raise OSError("too few colours")

        class Visual(ctypes.Structure):
            _fields_ = [("visual", P), ("id", L), ("screen", I), ("depth", I), ("cls", I), ("r", L), ("g", L), ("b", L), ("size", I), ("bits", I)]
        got, mixes = Visual(), x.XGetSelectionOwner(self.d, x.XInternAtom(self.d, f"_NET_WM_CM_S{self.screen}".encode(), 0))
        self.mixes, self.cmap = bool(mixes and x.XMatchVisualInfo(self.d, self.screen, 32, 4, ctypes.byref(got))), 0
        if self.mixes:
            self.visual, self.depth = got.visual, 32
            self.cmap = x.XCreateColormap(self.d, self.root, self.visual, 0)
        self.opacity = x.XInternAtom(self.d, b"_NET_WM_WINDOW_OPACITY", 0)
        self.esc, self.k, self.size, self.at = x.XKeysymToKeycode(self.d, 0xFF1B), 1, {}, {}
        self.k = 2 if self.monitors()[0][3] >= 1900 else 1             # a very sharp screen: twice the size

    def monitors(self) -> List[Tuple[int, int, int, int]]:
        from ctypes.util import find_library as find
        try:
            lib = ctypes.CDLL(find("Xinerama") or "libXinerama.so.1")
            lib.XineramaQueryScreens.restype = ctypes.POINTER(self.Screen)
            lib.XineramaQueryScreens.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            n = ctypes.c_int()
            got = lib.XineramaQueryScreens(self.d, ctypes.byref(n))
            if got and n.value:
                out = [(s.x, s.y, s.w, s.h) for s in got[:n.value]]
                self.x.XFree(got)
                return out
        except (OSError, AttributeError):
            pass
        return [(0, 0, self.x.XDisplayWidth(self.d, self.screen), self.x.XDisplayHeight(self.d, self.screen))]

    def scale(self, at: dict) -> Tuple[int, int]:
        return int(at["sx"] * at.get("d", 1)), int(at["sy"] * at.get("d", 1))

    def window(self, clicks: bool = False) -> int:
        a = self.Attr()
        a.override_redirect, a.event_mask, a.colormap = 1, 4 if clicks else 0, self.cmap           # button presses, for Stop
        w = self.x.XCreateWindow(self.d, self.root, 0, 0, 8, 8, 0, self.depth, 1, self.visual, (1 << 3) | (1 << 9) | (1 << 11) | ((1 << 13) if self.cmap else 0), ctypes.byref(a))
        self.x.XStoreName(self.d, w, b"Tlav Hands")
        if not clicks:
            self.e.XShapeCombineRectangles(self.d, w, 2, 0, 0, None, 0, 0, 0)          # no part of it takes a click
        return w

    def paint(self, w: int, p: draw.Picture) -> None:
        x, d, n = self.x, self.d, len(p.data)
        buf = (ctypes.c_char * n).from_buffer_copy(bytes(p.data) if self.mixes else _full(p))
        img = x.XCreateImage(d, self.visual, self.depth, 2, 0, buf, p.w, p.h, 32, p.w * 4)
        pix = x.XCreatePixmap(d, self.root, p.w, p.h, self.depth)
        gc = x.XCreateGC(d, pix, 0, None)
        x.XPutImage(d, pix, gc, img, 0, 0, 0, 0, p.w, p.h)
        x.XFreeGC(d, gc)
        x.XFree(img)                                                       # (the picture's own memory is Python's)
        if self.size.get(w) != (p.w, p.h):
            if not self.mixes:
                mask = x.XCreateBitmapFromData(d, self.root, _pattern(p), p.w, p.h)
                self.e.XShapeCombineMask(d, w, 0, 0, 0, mask, 0)
                x.XFreePixmap(d, mask)
            x.XMoveResizeWindow(d, w, *self.at.get(w, (0, 0)), p.w, p.h)
            self.size[w] = (p.w, p.h)
        x.XSetWindowBackgroundPixmap(d, w, pix)
        x.XClearWindow(d, w)
        x.XFreePixmap(d, pix)



    def move(self, w: int, x: int, y: int) -> None:
        self.at[w] = (x, y)
        self.x.XMoveWindow(self.d, w, x, y)

    def fade(self, w: int, much: float) -> None:
        """How much of a window is seen, 0 to 1."""
        v = ctypes.c_ulong(int(max(0.0, min(1.0, much)) * 0xFFFFFFFF))
        self.x.XChangeProperty(self.d, w, self.opacity, 6, 32, 0, ctypes.byref(v), 1)

    def show(self, w: int, on: bool) -> None:
        (self.x.XMapRaised if on else self.x.XUnmapWindow)(self.d, w)

    def pump(self) -> List[Tuple[int, int, int]]:
        """Clicks on the bar since last time: (window, x, y)."""
        out, ev = [], (ctypes.c_long * 24)()
        while self.x.XPending(self.d):
            self.x.XNextEvent(self.d, ctypes.byref(ev))
            if ctypes.cast(ev, ctypes.POINTER(ctypes.c_int))[0] == 4:        # ButtonPress: ..., window, root, subwindow, time, x, y
                raw = ctypes.string_at(ctypes.addressof(ev), 24 * ctypes.sizeof(ctypes.c_long))
                size = ctypes.sizeof(ctypes.c_long)
                xy = ctypes.cast(ctypes.addressof(ev) + 8 * size, ctypes.POINTER(ctypes.c_int))
                out.append((int.from_bytes(raw[4 * size:5 * size], sys.byteorder), xy[0], xy[1]))
        self.x.XFlush(self.d)
        return out

    def escape(self) -> bool:
        keys = (ctypes.c_char * 32)()
        self.x.XQueryKeymap(self.d, keys)
        return bool(self.esc and keys.raw[self.esc >> 3] & (1 << (self.esc & 7)))

    def raise_(self, w: int) -> None:
        self.x.XRaiseWindow(self.d, w)

    def calm(self) -> bool:
        return False


def _full(p: draw.Picture) -> bytes:
    """The colours at full strength (the pattern of dots does the thinning)."""
    seen: Dict[bytes, bytes] = {}
    out = []
    for i in range(0, len(p.data), 4):
        c = bytes(p.data[i:i + 4])
        if c not in seen:
            seen[c] = bytes(min(255, v * 255 // c[3]) for v in c[:3]) + b"\xff" if c[3] else c
        out.append(seen[c])
    return b"".join(out)


def _pattern(p: draw.Picture) -> bytes:
    """Which dots are there, when nothing can be half see-through: more of them where the picture is stronger."""
    order = (0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5)
    alpha, bits = p.data[3::4], bytearray()
    for y in range(p.h):
        line, out = alpha[y * p.w:(y + 1) * p.w], bytearray((p.w + 7) // 8)
        if any(line):
            need = [order[(y & 3) * 4 + i] * 16 + 8 for i in range(4)]
            for i, a in enumerate(line):
                if a > need[i & 3]:
                    out[i >> 3] |= 1 << (i & 7)
        bits += out
    return bytes(bits)


# ------------------------------------------------------------------ Windows

class Windows:
    """Layered windows: Windows itself mixes the see-through parts."""

    def __init__(self):
        from ctypes import wintypes as W
        self.W, self.u, self.g, k = W, ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("gdi32"), ctypes.WinDLL("kernel32")
        for ctx in (-4, -3):                            # real dots, not Windows' enlarged ones
            try:
                self.u.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
                if self.u.SetProcessDpiAwarenessContext(ctypes.c_void_p(ctx)):
                    break
            except AttributeError:                      # Windows 7 and 8
                self.u.SetProcessDPIAware()
                break
        u, g, P = self.u, self.g, ctypes.c_void_p
        self.proc_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, W.HWND, W.UINT, ctypes.c_size_t, ctypes.c_ssize_t)
        u.DefWindowProcW.restype, u.DefWindowProcW.argtypes = ctypes.c_ssize_t, [W.HWND, W.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
        u.CreateWindowExW.restype, u.CreateWindowExW.argtypes = W.HWND, [W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD] + [ctypes.c_int] * 4 + [W.HWND, P, P, P]
        u.GetDC.restype, u.GetDC.argtypes = P, [W.HWND]
        u.ReleaseDC.argtypes = [W.HWND, P]
        u.ShowWindow.argtypes = [W.HWND, ctypes.c_int]
        u.SetWindowPos.argtypes = [W.HWND, W.HWND] + [ctypes.c_int] * 4 + [W.UINT]
        g.CreateCompatibleDC.restype, g.CreateCompatibleDC.argtypes = P, [P]
        g.CreateDIBSection.restype, g.CreateDIBSection.argtypes = P, [P, P, W.UINT, ctypes.POINTER(P), P, W.DWORD]
        g.SelectObject.restype, g.SelectObject.argtypes = P, [P, P]
        g.DeleteObject.argtypes, g.DeleteDC.argtypes = [P], [P]
        u.UpdateLayeredWindow.argtypes = [W.HWND, P, P, P, P, P, W.DWORD, P, W.DWORD]
        u.GetAsyncKeyState.restype = ctypes.c_short
        k.GetModuleHandleW.restype, k.GetModuleHandleW.argtypes = P, [W.LPCWSTR]
        self.clicks: List[Tuple[int, int, int]] = []

        def proc(hwnd, msg, wp, lp):
            if msg == 0x0201:                           # left button down
                self.clicks.append((hwnd, ctypes.c_short(lp & 0xFFFF).value, ctypes.c_short((lp >> 16) & 0xFFFF).value))
                return 0
            if msg == 0x0021:                           # a click must not take the keyboard from the person's window
                return 3
            return u.DefWindowProcW(hwnd, msg, wp, lp)

        class CLASS(ctypes.Structure):
            _fields_ = [("style", W.UINT), ("proc", self.proc_type), ("a", ctypes.c_int), ("b", ctypes.c_int), ("inst", P), ("icon", P), ("cursor", P), ("brush", P), ("menu", W.LPCWSTR), ("name", W.LPCWSTR)]
        self.proc, self.inst = self.proc_type(proc), k.GetModuleHandleW(None)
        u.LoadCursorW.restype, u.LoadCursorW.argtypes = P, [P, P]
        self.cls = CLASS(0, self.proc, 0, 0, self.inst, None, u.LoadCursorW(None, ctypes.c_void_p(32649)), None, None, "TlavHands")
        if not u.RegisterClassW(ctypes.byref(self.cls)):
            raise OSError("Windows refused the light's window")
        dc = u.GetDC(None)
        g.GetDeviceCaps.argtypes = [P, ctypes.c_int]
        self.k = max(1, min(4, round(g.GetDeviceCaps(dc, 88) / 96)))
        u.ReleaseDC(None, dc)
        self.at: Dict[int, Tuple[int, int]] = {}
        self.kept: Dict[int, tuple] = {}
        self.much: Dict[int, float] = {}

    def monitors(self) -> List[Tuple[int, int, int, int]]:
        W, out = self.W, []

        def one(_m, _dc, r, _d):
            r = r.contents
            out.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
            return 1
        f = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(W.RECT), ctypes.c_ssize_t)(one)
        self.u.EnumDisplayMonitors.argtypes = [ctypes.c_void_p, ctypes.c_void_p, type(f), ctypes.c_ssize_t]
        self.u.EnumDisplayMonitors(None, None, f, 0)
        out.sort(key=lambda m: (m[0], m[1]) != (0, 0))                       # the main one first
        return out or [(0, 0, self.u.GetSystemMetrics(0), self.u.GetSystemMetrics(1))]

    def scale(self, at: dict) -> Tuple[int, int]:
        return int(at["sx"] * at.get("d", 1)), int(at["sy"] * at.get("d", 1))

    def window(self, clicks: bool = False) -> int:
        # layered, on top, not in the taskbar, never takes the keyboard; and (except the bar) clicks go through
        ex = 0x80000 | 0x8 | 0x80 | 0x8000000 | (0 if clicks else 0x20)
        w = self.u.CreateWindowExW(ex, "TlavHands", "Tlav Hands", 0x80000000, 0, 0, 8, 8, None, None, self.inst, None)
        if not w:
            raise OSError("Windows refused the light's window")
        return w

    def paint(self, w: int, p: draw.Picture) -> None:
        W, u, g = self.W, self.u, self.g

        class HEAD(ctypes.Structure):
            _fields_ = [("size", W.DWORD), ("w", W.LONG), ("h", W.LONG), ("planes", W.WORD), ("bits", W.WORD), ("comp", W.DWORD), ("img", W.DWORD), ("xp", W.LONG), ("yp", W.LONG), ("used", W.DWORD), ("imp", W.DWORD)]
        screen = u.GetDC(None)
        mem, dots = g.CreateCompatibleDC(screen), ctypes.c_void_p()
        head = HEAD(40, p.w, -p.h, 1, 32, 0, 0, 0, 0, 0, 0)
        bmp = g.CreateDIBSection(screen, ctypes.byref(head), 0, ctypes.byref(dots), None, 0)
        u.ReleaseDC(None, screen)
        if not bmp:
            g.DeleteDC(mem)
            return
        ctypes.memmove(dots, bytes(p.data), len(p.data))
        old, was = g.SelectObject(mem, bmp), self.kept.get(w)
        self.kept[w] = (mem, bmp, old, p.w, p.h)
        if was:
            g.SelectObject(was[0], was[2])
            g.DeleteObject(was[1])
            g.DeleteDC(was[0])
        self.fade(w, self.much.get(w, 1.0))

    def fade(self, w: int, much: float) -> None:
        W, got = self.W, self.kept.get(w)
        self.much[w] = much
        if got:
            pos, size, src = W.POINT(*self.at.get(w, (0, 0))), W.SIZE(got[3], got[4]), W.POINT(0, 0)
            blend = (ctypes.c_ubyte * 4)(0, 0, int(max(0.0, min(1.0, much)) * 255), 1)
            self.u.UpdateLayeredWindow(w, None, ctypes.byref(pos), ctypes.byref(size), got[0], ctypes.byref(src), 0, ctypes.byref(blend), 2)

    def move(self, w: int, x: int, y: int) -> None:
        self.at[w] = (x, y)
        self.u.SetWindowPos(w, self.W.HWND(-1), x, y, 0, 0, 0x1 | 0x10)      # on top, same size, keyboard stays where it is

    def show(self, w: int, on: bool) -> None:
        self.u.ShowWindow(w, 4 if on else 0)

    def raise_(self, w: int) -> None:
        self.u.SetWindowPos(w, self.W.HWND(-1), 0, 0, 0, 0, 0x1 | 0x2 | 0x10)

    def pump(self) -> List[Tuple[int, int, int]]:
        m = self.W.MSG()
        while self.u.PeekMessageW(ctypes.byref(m), None, 0, 0, 1):
            self.u.TranslateMessage(ctypes.byref(m))
            self.u.DispatchMessageW(ctypes.byref(m))
        out, self.clicks = self.clicks, []
        return out

    def escape(self) -> bool:
        return bool(self.u.GetAsyncKeyState(0x1B) & 0x8000)

    def calm(self) -> bool:
        on = ctypes.c_int(1)
        self.u.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)          # "show animations in Windows"
        return not on.value


# ------------------------------------------------------------------ macOS

class Mac:
    """AppKit through the Objective-C runtime: an app without a Dock icon, whose windows let clicks through."""

    class Point(ctypes.Structure):
        _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

    class Rect(ctypes.Structure):
        _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("w", ctypes.c_double), ("h", ctypes.c_double)]

    def __init__(self):
        from ctypes.util import find_library as find
        self.o = ctypes.CDLL(find("objc") or "/usr/lib/libobjc.A.dylib")
        ctypes.CDLL(find("AppKit") or "/System/Library/Frameworks/AppKit.framework/AppKit")
        ctypes.CDLL(find("QuartzCore") or "/System/Library/Frameworks/QuartzCore.framework/QuartzCore")
        self.cg = ctypes.CDLL(find("CoreGraphics") or "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        self.o.objc_getClass.restype, self.o.objc_getClass.argtypes = ctypes.c_void_p, [ctypes.c_char_p]
        self.o.sel_registerName.restype, self.o.sel_registerName.argtypes = ctypes.c_void_p, [ctypes.c_char_p]
        self.o.objc_autoreleasePoolPush.restype = ctypes.c_void_p
        self.o.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
        P, S, I = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
        cg = self.cg
        cg.CGColorSpaceCreateDeviceRGB.restype = P
        cg.CGDataProviderCreateWithCFData.restype, cg.CGDataProviderCreateWithCFData.argtypes = P, [P]
        cg.CGImageCreate.restype, cg.CGImageCreate.argtypes = P, [S, S, S, S, S, P, I, P, P, ctypes.c_bool, ctypes.c_int]
        cg.CGImageRelease.argtypes = cg.CGDataProviderRelease.argtypes = [P]
        cg.CGEventSourceKeyState.restype, cg.CGEventSourceKeyState.argtypes = ctypes.c_bool, [ctypes.c_int, ctypes.c_uint16]
        self.space = cg.CGColorSpaceCreateDeviceRGB()
        self.app = self.m(self.c("NSApplication"), "sharedApplication")
        self.m(self.app, "setActivationPolicy:", 1, types=[ctypes.c_long], res=ctypes.c_bool)
        self.m(self.app, "finishLaunching", res=None)
        self.k = 1
        self.at: Dict[int, Tuple[int, int]] = {}
        self.size: Dict[int, Tuple[int, int]] = {}
        self.mode = self.text("kCFRunLoopDefaultMode")
        self.m(self.mode, "retain")
        if not self.monitors():
            raise OSError("no screen")
        self.top = self.monitors()[0][3]

    def c(self, name: str) -> int:
        return self.o.objc_getClass(name.encode())

    def m(self, obj, sel: str, *a, types=(), res=ctypes.c_void_p):
        f = ctypes.CFUNCTYPE(res, ctypes.c_void_p, ctypes.c_void_p, *types)(("objc_msgSend", self.o))
        return f(obj, self.o.sel_registerName(sel.encode()), *a)

    def text(self, s: str) -> int:
        return self.m(self.c("NSString"), "stringWithUTF8String:", s.encode(), types=[ctypes.c_char_p])

    def _rect(self, obj, sel: str):
        if platform.machine() == "x86_64":                  # Intel: a big answer comes through a pointer
            r = self.Rect()
            f = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend_stret", self.o))
            f(ctypes.addressof(r), obj, self.o.sel_registerName(sel.encode()))
            return r
        return self.m(obj, sel, res=self.Rect)

    def monitors(self) -> List[Tuple[int, int, int, int]]:
        """Counted from the top left, as the browser does (macOS itself counts from the bottom)."""
        all_ = self.m(self.c("NSScreen"), "screens")
        n = self.m(all_, "count", res=ctypes.c_ulong)
        rs = [self._rect(self.m(all_, "objectAtIndex:", i, types=[ctypes.c_ulong]), "frame") for i in range(n)]
        return [(int(r.x), int(rs[0].h - r.y - r.h), int(r.w), int(r.h)) for r in rs]

    def scale(self, at: dict) -> Tuple[int, int]:
        return int(at["sx"]), int(at["sy"])

    def window(self, clicks: bool = False) -> int:
        w = self.m(self.m(self.c("NSPanel"), "alloc"), "initWithContentRect:styleMask:backing:defer:", self.Rect(0, 0, 8, 8), 1 << 7, 2, False,
                   types=[self.Rect, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_bool])       # no border, doesn't take the keyboard
        for sel, v, t in (("setOpaque:", False, ctypes.c_bool), ("setHasShadow:", False, ctypes.c_bool), ("setIgnoresMouseEvents:", not clicks, ctypes.c_bool), ("setHidesOnDeactivate:", False, ctypes.c_bool),
                          ("setReleasedWhenClosed:", False, ctypes.c_bool), ("setLevel:", 1000, ctypes.c_long), ("setCollectionBehavior:", 1 | 16 | 64 | 256, ctypes.c_ulong)):
            self.m(w, sel, v, types=[t], res=None)
        self.m(w, "setBackgroundColor:", self.m(self.c("NSColor"), "clearColor"), types=[ctypes.c_void_p], res=None)
        view = self.m(w, "contentView")
        self.m(view, "setWantsLayer:", True, types=[ctypes.c_bool], res=None)
        self.m(self.m(view, "layer"), "setMagnificationFilter:", self.text("nearest"), types=[ctypes.c_void_p], res=None)
        return w

    def paint(self, w: int, p: draw.Picture) -> None:
        data = self.m(self.c("NSData"), "dataWithBytes:length:", bytes(p.data), len(p.data), types=[ctypes.c_char_p, ctypes.c_ulong])
        src = self.cg.CGDataProviderCreateWithCFData(data)
        img = self.cg.CGImageCreate(p.w, p.h, 8, 32, p.w * 4, self.space, 2 | (2 << 12), src, None, False, 0)       # blue-green-red-alpha
        if self.size.get(w) != (p.w, p.h):
            self.size[w] = (p.w, p.h)
            self._place(w)
        self.m(self.m(self.m(w, "contentView"), "layer"), "setContents:", img, types=[ctypes.c_void_p], res=None)
        self.cg.CGImageRelease(img)
        self.cg.CGDataProviderRelease(src)

    def fade(self, w: int, much: float) -> None:
        self.m(w, "setAlphaValue:", max(0.0, min(1.0, much)), types=[ctypes.c_double], res=None)

    def _place(self, w: int) -> None:
        (x, y), (W, H) = self.at.get(w, (0, 0)), self.size.get(w, (8, 8))
        self.m(w, "setFrame:display:", self.Rect(x, self.top - y - H, W, H), True, types=[self.Rect, ctypes.c_bool], res=None)

    def move(self, w: int, x: int, y: int) -> None:
        self.at[w] = (x, y)
        self._place(w)

    def show(self, w: int, on: bool) -> None:
        self.m(w, "orderFrontRegardless", res=None) if on else self.m(w, "orderOut:", None, types=[ctypes.c_void_p], res=None)

    def raise_(self, w: int) -> None:
        self.m(w, "orderFrontRegardless", res=None)

    def pump(self) -> List[Tuple[int, int, int]]:
        pool, out = self.o.objc_autoreleasePoolPush(), []
        while True:
            e = self.m(self.app, "nextEventMatchingMask:untilDate:inMode:dequeue:", ctypes.c_ulonglong(-1).value, None, self.mode, True,
                       types=[ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool])
            if not e:
                break
            if self.m(e, "type", res=ctypes.c_ulong) == 1:                   # left button down
                w, at = self.m(e, "window"), self.m(e, "locationInWindow", res=self.Point)
                if w:
                    out.append((w, int(at.x), int(self.size.get(w, (0, 0))[1] - at.y)))
            self.m(self.app, "sendEvent:", e, types=[ctypes.c_void_p], res=None)
        self.o.objc_autoreleasePoolPop(pool)
        return out

    def escape(self) -> bool:
        return bool(self.cg.CGEventSourceKeyState(0, 53))

    def calm(self) -> bool:
        try:
            return bool(self.m(self.m(self.c("NSWorkspace"), "sharedWorkspace"), "accessibilityDisplayShouldReduceMotion", res=ctypes.c_bool))
        except Exception:  # noqa: BLE001 - an older macOS doesn't know it
            return False


# ------------------------------------------------------------------ what is shown

class Show:
    """The light around every screen, the bar, the hand with its label, and the ring of a tap."""

    def __init__(self, sys_, say: Callable[[str], None]):
        self.s, self.say, k = sys_, say, sys_.k
        self.k, self.on, self.state = k, False, {}
        self.calm = sys_.calm()
        self.screens = sys_.monitors()
        self.sides, n = [], draw.DEEP * k
        for x, y, w, h in self.screens:
            for at, pic in (((x, y), draw.side(w, k)), ((x, y + h - n), draw.side(w, k, far=True)), ((x, y), draw.side(h, k, True)), ((x + w - n, y), draw.side(h, k, True, True))):
                self.sides.append(self._window(at, pic))
        # the brighter part walks around the main screen (only there: at a border it would show on the next one)
        self.sparks = [self._window((-4000, -4000), draw.spark(k, up, far)) for up, far in ((False, False), (True, True), (False, True), (True, False))] \
            if not self.calm and len(self.screens) == 1 and getattr(sys_, "mixes", True) else []
        self.ring, self.rings, self.ringed = sys_.window(), [draw.ring(i, k) for i in range(draw.RINGS)], 0.0
        self.hand, self.label, self.bar = sys_.window(), sys_.window(), sys_.window(True)
        sys_.paint(self.hand, draw.hand(k))
        self.load, self.to, self.carries = sys_.window(), None, False        # the file it carries, and where to
        sys_.paint(self.load, draw.sheet(k))
        x, y, w, h = self.screens[0]
        self.bar_w = min(draw.BAR[0], (w - 40 * k) // k)
        self.bar_at = (x + (w - self.bar_w * k) // 2, y + h - (draw.BAR[1] + 56) * k)
        sys_.move(self.bar, *self.bar_at)
        self.home = (self.bar_at[0] + 34 * k, self.bar_at[1] - 58 * k)
        self.above = self.home          # where it rests when nothing is tapped
        self.pos = self.start = self.goal = self.home
        self.moved, self.words, self.press, self.tap, self.asked = 0.0, None, {}, False, 0.0
        self.esc_was, self.raised, self.seen, self.since, self.painted = True, 0.0, 0.0, 0.0, None
        self.turn, self.bar_pic = 0, None

    def _window(self, at, pic) -> int:
        w = self.s.window()
        self.s.move(w, *at)
        self.s.paint(w, pic)
        self.s.fade(w, 0)
        return w

    def _front(self) -> List[int]:
        return [self.bar, self.label, self.hand]

    def set(self, st: dict) -> None:
        now = st.get("state") not in (None, "off")
        s, k = self.s, self.k
        at = st.get("at")
        up = (draw.ASK - draw.BAR[1]) * k if st.get("question") and st.get("state") == "wait" else 0
        resting = self.goal[0] == self.home[0]
        goal = s.scale(at) if at else (self.home[0], self.home[1] - up) if resting or not st.get("stay") else self.goal
        if goal != self.goal:
            self.start, self.goal, self.moved = self.pos, goal, time.time()
        if at:
            self.tap = not st.get("hover")                  # it only points while it asks
        self.to = s.scale(st["to"]) if st.get("to") and at else None
        self._drop()
        if now:
            ask = st["state"] == "wait" and st.get("question")
            bar = (ask, st.get("about") or "", k, self.bar_w) if ask else (MODE.get(st.get("mode"), ""), st.get("title") or "", st.get("job") or "", f"step {st.get('step') or 1}", k, self.bar_w)
            if bar != self.painted:
                if ask:
                    self.bar_pic, self.press = draw.asks(*bar)
                else:
                    self.bar_pic, stop = draw.bar(*bar)
                    self.press = {"stop": stop}
                    draw.logo(self.bar_pic, k, self.turn)
                s.move(self.bar, self.bar_at[0], self.bar_at[1] + draw.BAR[1] * k - self.bar_pic.h)       # it grows upwards
                s.paint(self.bar, self.bar_pic)
                self.painted, self.asked = bar, time.time()
            words = st.get("label") or ("Waiting for you" if st["state"] == "wait" else "Thinking")
            if words != self.words:
                s.paint(self.label, draw.label(draw.cut(words, 44), k))
                self.words = words
        if now != self.on:
            self.on, self.esc_was, self.since = now, True, time.time()          # an Esc held down from before doesn't count
            self._place()
            if now:
                for w in self.sides + self.sparks + self._front():
                    s.fade(w, 0)
                    s.show(w, True)
            else:
                s.show(self.ring, False)
                self._drop()
                for w in self._front():
                    s.show(w, False)
        self.state = st

    def _drop(self) -> None:
        if self.carries:
            self.carries = False
            self.s.show(self.load, False)

    def _place(self) -> None:
        k, (x, y) = self.k, self.pos
        if self.carries:
            self.s.move(self.load, x - 16 * k, y - 22 * k)
        self.s.move(self.hand, x - draw.TIP[0] * k, y - draw.TIP[1] * k)
        lx, ly = x + 34 * k, y + 28 * k
        sx, sy, sw, sh = next((m for m in self.screens if m[0] <= x < m[0] + m[2] and m[1] <= y < m[1] + m[3]), self.screens[0])
        lw = (9 * len(draw.cut(self.words or "", 44)) + 22) * k
        self.s.move(self.label, lx if lx + lw < sx + sw else x - lw - 28 * k, min(ly, sy + sh - 34 * k))

    def _walk(self, t: float) -> None:
        """The brighter part, once around in 14 seconds."""
        (x, y, w, h), n, m = self.screens[0], draw.DEEP * self.k, 420 * self.k
        whole = 2 * (w + h)
        at = (t / 14 % 1) * whole
        for i, win in enumerate(self.sparks):              # top to the right, right side down, bottom to the left, left side up
            start, long = (0, w, w + h, 2 * w + h)[i], (w, h, w, h)[i]
            d = (at - start + whole / 2) % whole - whole / 2           # how far along this side
            if not -m < d < long + m:
                d = -4000 * self.k
            pos = ((x + d - m // 2, y), (x + w - n, y + d - m // 2), (x + w - d - m // 2, y + h - n), (x, y + h - d - m // 2))[i]
            self.s.move(win, round(pos[0]), round(pos[1]))

    def tick(self) -> float:
        """One moment. Returns how long to sleep."""
        s, t = self.s, time.time()
        for w, x, y in s.pump():
            for what, (bx, by, bw, bh) in self.press.items():
                if w == self.bar and self.on and bx <= x < bx + bw and by <= y < by + bh:
                    if what == "stop":
                        self.say("stop")
                    elif t - self.asked > .5:                     # (a click meant for something else, just as it came up, says nothing)
                        self.say(f"{what} {self.state.get('no')}")
        # in and out softly, and a slow breath while it works (it holds still while it waits for the person)
        want = 1.0 if self.on else 0.0
        if self.seen != want:
            step = min(1.0, (t - self.since) / .35)
            self.seen = step if self.on else 1 - step
            for w in self._front() if self.on else []:
                s.fade(w, self.seen)
            if not self.on and self.seen <= 0:
                self.seen = 0.0
                for w in self.sides + self.sparks:
                    s.show(w, False)
        if not self.on and not self.seen:
            return .1
        breath = 1.0 if self.calm or self.state.get("state") != "work" else .74 + .26 * math.cos((t - self.since) * 2 * math.pi / 3.4)
        for w in self.sides:
            s.fade(w, self.seen * breath)
        for w in self.sparks:
            s.fade(w, self.seen * (1.0 if self.state.get("state") == "work" else 0.0))
        if self.sparks and self.state.get("state") == "work":
            self._walk(t)
        if not self.on:
            return .03
        turn = int((t - self.since) / .55) % 4 if self.state.get("state") == "work" and not self.calm else self.turn
        if turn != self.turn and self.bar_pic:
            self.turn = turn
            draw.logo(self.bar_pic, self.k, turn)
            s.paint(self.bar, self.bar_pic)
        esc = s.escape()
        if esc and not self.esc_was:
            self.say("stop")
        self.esc_was = esc
        if t - self.raised > 2:                                   # another program put itself on top
            self.raised = t
            for w in self.sides + self.sparks + self._front():
                s.raise_(w)
        moving = self.pos != self.goal
        if moving:
            part = max(0.0, min(1.0, (t - self.moved) / (.7 if self.carries else .42))) if not self.calm else 1.0
            if part >= 1:
                self._drop()
            ease = part * part * (3 - 2 * part)
            bend = math.sin(math.pi * part) * min(60 * self.k, .12 * math.hypot(self.goal[0] - self.start[0], self.goal[1] - self.start[1]))     # a slight curve, as a real hand moves
            self.pos = (round(self.start[0] + (self.goal[0] - self.start[0]) * ease), round(self.start[1] + (self.goal[1] - self.start[1]) * ease - bend)) if part < 1 else self.goal
            self._place()
        elif self.tap:
            self.tap = False
            if self.to:                                     # taken: now over to the other window with it
                self.start, self.goal, self.moved, self.to, self.carries = self.pos, self.to, t + .15, None, True
                self._place()
                s.show(self.load, True)
            if not self.calm:
                self.ringed = t
                s.move(self.ring, self.pos[0] - 36 * self.k, self.pos[1] - 36 * self.k)
                s.show(self.ring, True)
                s.raise_(self.hand)
        if self.ringed:
            i = int((t - self.ringed) / .05)
            if i >= draw.RINGS:
                self.ringed = 0.0
                s.show(self.ring, False)
            else:
                s.paint(self.ring, self.rings[i])
        return .016 if moving else .04


def backend():
    return {"Windows": Windows, "Darwin": Mac}.get(platform.system(), X11)()


def main() -> int:
    """The program itself (python -m tlav.hands.light)."""
    def say(x: str) -> None:
        try:
            print(x, flush=True)
        except OSError:
            os._exit(0)
    try:
        show = Show(backend(), say)
    except Exception as e:  # noqa: BLE001 - Tlav's page shows the light instead
        say("no: " + (str(e) or type(e).__name__)[:200])
        return 1
    q: "queue.Queue[Optional[dict]]" = queue.Queue()

    def listen():
        for line in sys.stdin:
            try:
                q.put(json.loads(line))
            except ValueError:
                continue
        q.put(None)                                               # nobody there any more: out
    threading.Thread(target=listen, daemon=True).start()
    say("ready")
    while True:
        try:
            while True:
                st = q.get_nowait()
                if st is None:
                    return 0
                show.set(st)
        except queue.Empty:
            pass
        time.sleep(show.tick())


# ------------------------------------------------------------------ from Hands' side

class Light:
    """Starts the light's program and tells it what to show. `on_stop` runs when the person presses Stop or Esc, `on_answer` for Yes and No on the bar."""

    def __init__(self, on_stop: Callable[[], None], on_answer: Callable[[int, bool], None] = lambda no, yes: None):
        self.why, self.p, self.on_stop = "", None, on_stop
        self.ready = threading.Event()
        kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8")
        try:
            self.p = subprocess.Popen([sys.executable, "-m", "tlav.hands.light"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      universal_newlines=True, encoding="utf-8", env=env, **kw)
        except OSError as e:
            self.why = str(e)
            return
        threading.Thread(target=self._listen, args=(on_answer,), daemon=True).start()
        self.ready.wait(15)

    def _listen(self, on_answer) -> None:
        for line in self.p.stdout:
            line = line.strip()
            if line == "stop":
                self.on_stop()
            elif re.fullmatch(r"(yes|no) \d+", line):
                on_answer(int(line.split()[1]), line.startswith("yes"))
            elif line.startswith("no: "):
                self.why = line[4:]
            if line == "ready" or line.startswith("no: "):
                self.ready.set()
        self.why = self.why or "it closed"
        self.ready.set()

    def on(self) -> bool:
        """Can the light be seen on the screen?"""
        return bool(self.p) and self.p.poll() is None and self.ready.is_set() and not self.why

    def show(self, **state) -> None:
        if self.on():
            try:
                self.p.stdin.write(json.dumps(state) + "\n")
                self.p.stdin.flush()
            except (OSError, ValueError):
                self.why = "it closed"

    def close(self) -> None:
        if self.p:
            try:
                self.p.stdin.close()
            except OSError:
                pass
            try:
                self.p.wait(3)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()


if __name__ == "__main__":
    sys.exit(main())
