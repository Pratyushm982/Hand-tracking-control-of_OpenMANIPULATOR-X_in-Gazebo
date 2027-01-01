"""Puts the tracker window where all of it can be seen: top left of the usable screen, left 60 %, in
front of other windows. If a Gazebo window is open it goes beside it on the right. Windows only;
anywhere else, or if something fails, the windows simply stay where they are."""

from __future__ import annotations

import ctypes
import sys

import cv2

NAME = "hand_tracker"
LEFT = 0.60


def _user32():
    u = ctypes.WinDLL("user32")
    p = ctypes.c_void_p
    u.SetWindowPos.argtypes = [p, p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    u.GetWindowRect.argtypes = [p, p]
    u.ShowWindow.argtypes = [p, ctypes.c_int]
    u.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
    u.FindWindowW.restype = p
    return u


def work_area(u) -> tuple[int, int, int, int]:
    r = (ctypes.c_long * 4)()
    u.SystemParametersInfoW(0x0030, 0, ctypes.byref(r), 0)      # the main screen without the taskbar
    return tuple(r)


def _find(u, part: str) -> int | None:
    found = []
    proto = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def each(h, _):
        b = ctypes.create_unicode_buffer(200)
        u.GetWindowTextW(ctypes.c_void_p(h), b, 200)
        if b.value.startswith(part) and u.IsWindowVisible(ctypes.c_void_p(h)):
            found.append(h)
        return True
    u.EnumWindows(proto(each), None)
    return found[0] if found else None


def place(width: int, height: int) -> dict:
    """Create and place the window for a width x height picture. -> rectangles, for checking."""
    out = {}
    cv2.namedWindow(NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    if sys.platform != "win32":
        return out
    try:
        u = _user32()
        x0, y0, x1, y1 = out["screen"] = work_area(u)
        w = int((x1 - x0) * LEFT) - 20
        h = int(w * height / width)
        cv2.resizeWindow(NAME, w, h)
        cv2.moveWindow(NAME, x0 + 4, y0 + 4)
        cv2.setWindowProperty(NAME, cv2.WND_PROP_TOPMOST, 1)
        cv2.waitKey(1)
        g = _find(u, "Gazebo Sim")
        gx = x0 + int((x1 - x0) * LEFT)
        if g:
            u.ShowWindow(g, 9)                                   # restore if minimised or maximised
            u.SetWindowPos(g, None, gx, y0, x1 - gx, y1 - y0, 0x0014)   # keep order, do not take the keys
        for key, hwnd in (("tracker", u.FindWindowW(None, NAME)), ("gazebo", g)):
            if hwnd:
                r = (ctypes.c_long * 4)()
                u.GetWindowRect(hwnd, ctypes.byref(r))
                out[key] = tuple(r)
    except Exception as e:  # never stop the tracker because of a window
        out["error"] = str(e)
    return out
