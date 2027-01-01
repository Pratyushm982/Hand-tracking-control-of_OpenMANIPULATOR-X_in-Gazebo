"""Demo video without a screen recorder (Windows).

    python tools/demo_video.py grab --stop STOPFILE   # while the tracker runs: record the Gazebo window
    python tools/demo_video.py join                   # camera window video + Gazebo video -> data/demo/demo.mp4

`grab` reads only the Gazebo window's own picture (PrintWindow), so it does not matter what is on
top of it. `join` puts the newest tracker recording (data/recordings) on the left and Gazebo on the
right, matched by time, starting just before the hand is first seen.
"""

import argparse
import ctypes
import json
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / 'data' / 'demo'
RECORDINGS = ROOT / 'data' / 'recordings'


def find_gazebo(user32):
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        title = ctypes.create_unicode_buffer(200)
        user32.GetWindowTextW(hwnd, title, 200)
        if user32.IsWindowVisible(hwnd) and title.value.startswith('Gazebo') and '(Ubuntu' in title.value:
            found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


def window_image(user32, gdi32, hwnd):
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w < 100 or h < 100:  # minimised
        return None
    screen = user32.GetDC(None)
    dc = gdi32.CreateCompatibleDC(screen)
    bmp = gdi32.CreateCompatibleBitmap(screen, w, h)
    gdi32.SelectObject(dc, bmp)
    user32.PrintWindow(hwnd, dc, 2)  # PW_RENDERFULLCONTENT
    header = (ctypes.c_uint32 * 11)(40, w, ctypes.c_uint32(-h).value, 1 | (32 << 16), 0, 0, 0, 0, 0, 0, 0)
    pixels = np.empty((h, w, 4), np.uint8)
    gdi32.GetDIBits(dc, bmp, 0, h, pixels.ctypes.data_as(ctypes.c_void_p), header, 0)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(dc)
    user32.ReleaseDC(None, screen)
    return pixels[:, :, :3]


def grab(stop_file: Path, fps: float, max_s: float):
    user32, gdi32 = ctypes.WinDLL('user32'), ctypes.WinDLL('gdi32')
    for f in (user32.GetDC, gdi32.CreateCompatibleDC, gdi32.CreateCompatibleBitmap):
        f.restype = ctypes.c_void_p
    gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
    gdi32.CreateCompatibleBitmap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gdi32.GetDIBits.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
    gdi32.DeleteObject.argtypes = gdi32.DeleteDC.argtypes = [ctypes.c_void_p]
    user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    user32.PrintWindow.argtypes = [wintypes.HWND, ctypes.c_void_p, ctypes.c_uint]
    user32.SetProcessDPIAware()

    DEMO.mkdir(parents=True, exist_ok=True)
    stop_file.unlink(missing_ok=True)  # left over from the last run
    writer, size, times, start, fronted = None, None, [], time.monotonic(), False
    while not stop_file.exists() and time.monotonic() - start < max_s:
        tick = time.monotonic()
        hwnd = find_gazebo(user32)
        image = window_image(user32, gdi32, hwnd) if hwnd else None
        if image is not None:
            if writer is None:
                size = (image.shape[1] // 2 * 2, image.shape[0] // 2 * 2)
                writer = cv2.VideoWriter(str(DEMO / 'gazebo.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            if (image.shape[1], image.shape[0]) != size:
                image = cv2.resize(image, size)
            writer.write(image)
            times.append(time.time_ns())
        # once the tracker has placed the two windows, keep Gazebo from being covered
        if hwnd and not fronted and time.monotonic() - start > 6:
            user32.SetWindowPos(wintypes.HWND(hwnd), wintypes.HWND(-1), 0, 0, 0, 0, 0x13)
            fronted = True
        time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - tick)))
    if writer is None:
        raise SystemExit('demo_video: no Gazebo window found')
    writer.release()
    (DEMO / 'gazebo_times.json').write_text(json.dumps(times))
    print(f'demo_video: {len(times)} Gazebo frames in {(times[-1] - times[0]) / 1e9:.1f} s')


class Stream:
    """A video read forwards only: the last frame at or before a time."""

    def __init__(self, path, times):
        self.cap, self.times, self.i, self.frame = cv2.VideoCapture(str(path)), times, -1, None

    def at(self, t):
        while self.i + 1 < len(self.times) and (self.frame is None or self.times[self.i + 1] <= t):
            ok, frame = self.cap.read()
            if not ok:
                break
            self.i, self.frame = self.i + 1, frame
        return self.frame


def join(recording: Path, crop, height: int, fps: float, cut=(0.0, None), out='demo.mp4'):
    rows = [json.loads(line) for line in (recording / 'frames.jsonl').read_text().splitlines()]
    cam_times = {}
    for r in rows:
        cam_times.setdefault(r['video_frame'], r['t_capture_ns'])
    # not every video frame has a row: fill those in, so that index i is still video frame i
    known = sorted(cam_times)
    first = cam_times[known[0]]
    cam_times = [first + int(t) for t in np.interp(range(known[-1] + 1), known,
                                                   [cam_times[i] - first for i in known])]
    gz_times = json.loads((DEMO / 'gazebo_times.json').read_text())
    seen = [r['t_capture_ns'] for r in rows if r.get('arm')]
    start = max(cam_times[0], gz_times[0], (seen[0] - 2_000_000_000) if seen else cam_times[0])
    end = min(cam_times[-1], gz_times[-1])
    if end <= start:
        raise SystemExit('demo_video: the two videos do not overlap in time')

    start, end = start + int(cut[0] * 1e9), end if cut[1] is None else min(end, start + int(cut[1] * 1e9))
    camera, gazebo = Stream(recording / 'run.mkv', cam_times), Stream(DEMO / 'gazebo.mp4', gz_times)
    writer, t, n = None, start, 0
    while t <= end:
        left, right = camera.at(t), gazebo.at(t)
        h, w = right.shape[:2]
        right = right[int(crop[1] * h):int(crop[3] * h), int(crop[0] * w):int(crop[2] * w)]
        left, right = (cv2.resize(im, (int(im.shape[1] * height / im.shape[0]) // 2 * 2, height),
                                  interpolation=cv2.INTER_AREA) for im in (left, right))
        frame = np.hstack([left, right])
        if writer is None:
            writer = cv2.VideoWriter(str(DEMO / out), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                     (frame.shape[1], frame.shape[0]))
        writer.write(frame)
        t, n = t + int(1e9 / fps), n + 1
    writer.release()
    print(f'demo_video: {DEMO / out}  {n / fps:.1f} s, {frame.shape[1]}x{frame.shape[0]}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=('grab', 'join'))
    p.add_argument('--stop', type=Path, default=DEMO / 'stop', help='grab until this file exists')
    p.add_argument('--fps', type=float, default=15.0)
    p.add_argument('--max-s', type=float, default=600.0)
    p.add_argument('--recording', type=Path, help='tracker recording folder (default: newest)')
    p.add_argument('--crop', type=float, nargs=4, default=(0.01, 0.33, 0.75, 0.9),
                   metavar=('X0', 'Y0', 'X1', 'Y1'), help='part of the Gazebo window to keep (0..1)')
    p.add_argument('--from', dest='t0', type=float, default=0.0, help='join: cut, seconds into the full video')
    p.add_argument('--to', dest='t1', type=float, help='join: cut end, seconds into the full video')
    p.add_argument('--out', default='demo.mp4', help='join: file name in data/demo')
    p.add_argument('--height', type=int, default=720)
    a = p.parse_args()
    if a.what == 'grab':
        grab(a.stop, a.fps, a.max_s)
    else:
        recording = a.recording or max(d for d in RECORDINGS.iterdir() if (d / 'run.mkv').exists())
        join(recording, a.crop, a.height, a.fps, (a.t0, a.t1), a.out)


if __name__ == '__main__':
    main()
