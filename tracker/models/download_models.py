"""Download the MediaPipe Tasks model bundles used by the tracker (Phase 5).

    .venv-win\\Scripts\\python tracker\\models\\download_models.py

Source: Google's litert-community models on Hugging Face (identical files are served by
storage.googleapis.com/mediapipe-models). Apache-2.0. The files are kept out of git
(.gitignore: tracker/models/*.task). Existing files with the expected size are skipped.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF = "https://huggingface.co/litert-community"
MODELS = {  # file: (url, size in bytes, checked 2026-12-26)
    "hand_landmarker.task": (f"{HF}/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task", 7819105),
    "pose_landmarker_full.task": (f"{HF}/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task", 9398198),
    "pose_landmarker_lite.task": (f"{HF}/MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task", 5777746),
    "holistic_landmarker.task": (f"{HF}/MediaPipe-HolisticLandmarker/resolve/main/holistic_landmarker.task", 13683609),
}


def main() -> int:
    bad = 0
    for name, (url, size) in MODELS.items():
        dst = HERE / name
        if dst.exists() and dst.stat().st_size == size:
            print(f"ok       {name} ({size / 1e6:.1f} MB, already there)")
            continue
        tmp = dst.with_suffix(".part")
        print(f"download {name} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "openx-hand-tracker/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 16):
                f.write(chunk)
        got = tmp.stat().st_size
        if got != size:
            print(f"FAIL     {name}: got {got} bytes, expected {size}")
            tmp.unlink()
            bad += 1
            continue
        tmp.replace(dst)
        print(f"ok       {name} ({size / 1e6:.1f} MB)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
