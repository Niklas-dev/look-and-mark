"""Probe the webcam: which backend x resolution actually delivers the most FPS.

Measures REAL achieved fps by timing frame reads (driver-reported fps lies).

Run:  python tests/probe_camera.py [camera_index]
"""

from __future__ import annotations

import sys
import time

import cv2

SOURCE = int(sys.argv[1]) if len(sys.argv) > 1 else 0

BACKENDS = [("MSMF", cv2.CAP_MSMF), ("DSHOW", cv2.CAP_DSHOW)]
RESOLUTIONS = [(1280, 720), (960, 540), (848, 480), (640, 480)]
N_FRAMES = 45


def measure(backend_id: int, w: int, h: int) -> tuple[float, int, int] | None:
    cap = cv2.VideoCapture(SOURCE, backend_id)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 60)

    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # warmup (auto-exposure settles)
    for _ in range(10):
        if not cap.read()[0]:
            cap.release()
            return None

    t0 = time.perf_counter()
    ok_count = 0
    for _ in range(N_FRAMES):
        if cap.read()[0]:
            ok_count += 1
    dt = time.perf_counter() - t0
    cap.release()
    if ok_count < N_FRAMES * 0.8 or dt <= 0:
        return None
    return ok_count / dt, got_w, got_h


def main() -> int:
    print(f"probing camera {SOURCE} (measuring real fps, ~2s per combo) ...\n")
    results = []
    for bname, bid in BACKENDS:
        for w, h in RESOLUTIONS:
            r = measure(bid, w, h)
            if r is None:
                print(f"  {bname:6s} {w}x{h}: failed/unsupported")
                continue
            fps, gw, gh = r
            results.append((fps, bname, gw, gh))
            print(f"  {bname:6s} {w}x{h} -> got {gw}x{gh} @ {fps:5.1f} fps (measured)")

    if not results:
        print("\nno working combos, is another app holding the camera?")
        return 1

    # best = highest fps, tie-break on resolution
    best = max(results, key=lambda r: (round(r[0] / 5), r[2] * r[3]))
    fps, bname, w, h = best
    print(f"\nBEST: {bname} {w}x{h} @ {fps:.1f} fps")
    print(f"config suggestion: CAMERA_BACKEND={bname!r}, "
          f"CAMERA_WIDTH={w}, CAMERA_HEIGHT={h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
