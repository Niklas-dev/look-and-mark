"""SmoothTracker accuracy test. No GPU, webcam, or API key needed.

A textured square moves over a feature-rich static background with motion
blur rendered into the frames. Simulated detections arrive at 10 Hz with
90 ms latency and drop out entirely above 450 px/s (a real detector goes
blind on blur). Two scenarios: wave (~700 px/s sweeps) and shake (~4 Hz
reversals, ~1900 px/s peak). Asserts the production display path beats plain
velocity extrapolation by a wide margin.
"""

import math
import pathlib
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import cv2
import numpy as np

import config
from perception.registry import ObjectRegistry
from perception.render import _display_box
from perception.smooth import SmoothTracker

W, H = 1280, 720
FPS = 30.0
TEX = 140  # object size, px

DET_HZ = 10.0            # simulated detection rate (worst case)
DET_LATENCY = 0.09       # simulated capture->state latency
DET_BLIND_SPEED = 450.0  # px/s; real detectors miss heavily blurred objects


def wave_path(t: float) -> tuple[float, float]:
    cx = W / 2 + 420 * math.sin(1.6 * t)     # peak |vx| ~ 670 px/s
    cy = H / 2 + 150 * math.sin(2.3 * t + 1)
    return cx, cy


def shake_path(t: float) -> tuple[float, float]:
    # rapid reversals: 4.2 Hz horizontal shake, peak ~1900 px/s
    cx = W / 2 + 72 * math.sin(2 * math.pi * 4.2 * t)
    cy = H / 2 + 26 * math.sin(2 * math.pi * 3.1 * t)
    return cx, cy


class SyntheticCamera(threading.Thread):
    """30 fps camera thread: textured square on a moving path, with exposure
    blur (average of sub-positions across the frame interval). Frames render
    once per tick and are buffered; rendering per latest() call would make the
    test's own CPU load dominate the measurement."""

    def __init__(self, path):
        super().__init__(daemon=True, name="synth-camera")
        rng = np.random.default_rng(7)
        self.path = path
        self.tex = rng.integers(0, 255, (TEX, TEX, 3), dtype=np.uint8).astype(np.float32)
        # busy static background, features here must not capture the track
        self.bg = rng.integers(20, 200, (H, W, 3), dtype=np.uint8).astype(np.uint8)
        self.t0 = time.time()
        self.fps = FPS
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = -1
        self._ts = 0.0
        self._stop = threading.Event()

    def pos(self, t: float) -> tuple[float, float]:
        return self.path(t)

    def speed(self, t: float) -> float:
        eps = 1e-3
        (x0, y0), (x1, y1) = self.pos(t - eps), self.pos(t + eps)
        return math.hypot(x1 - x0, y1 - y0) / (2 * eps)

    def run(self) -> None:
        last = -1
        subs = 5  # exposure ~ a full frame interval at speed
        while not self._stop.is_set():
            t = time.time() - self.t0
            seq = int(t * FPS)
            if seq == last:
                time.sleep(0.002)
                continue
            last = seq
            ft = seq / FPS
            acc = self.bg.astype(np.float32)
            for k in range(subs):
                cx, cy = self.pos(ft - (k / subs) * (1.0 / FPS))
                x1, y1 = int(cx - TEX / 2), int(cy - TEX / 2)
                region = acc[y1:y1 + TEX, x1:x1 + TEX]
                region *= (1.0 - 1.0 / subs)
                region += self.tex / subs
            frame = np.clip(acc, 0, 255).astype(np.uint8)
            with self._lock:
                self._frame = frame
                self._seq = seq
                self._ts = self.t0 + seq / FPS

    def latest(self):
        with self._lock:
            if self._frame is None:
                return self._seq, None, 0.0
            return self._seq, self._frame.copy(), self._ts

    def read(self):
        seq, frame, _ = self.latest()
        return seq, frame

    def stop(self) -> None:
        self._stop.set()


def detector_sim(camera: SyntheticCamera, obj, stop: threading.Event) -> None:
    """Feed detections like the engine does: box from a frame captured
    DET_LATENCY ago, velocity EMA on capture timestamps, and no detections
    while the object moves fast."""
    while not stop.is_set():
        time.sleep(1.0 / DET_HZ)
        now = time.time()
        cap_ts = now - DET_LATENCY
        if camera.speed(cap_ts - camera.t0) > DET_BLIND_SPEED:
            continue
        cx, cy = camera.pos(cap_ts - camera.t0)
        dt = cap_ts - obj.last_seen
        if 0.0 < dt < 0.5:
            ox = (obj.box[0] + obj.box[2]) / 2
            oy = (obj.box[1] + obj.box[3]) / 2
            obj.vx = 0.35 * obj.vx + 0.65 * (cx - ox) / dt
            obj.vy = 0.35 * obj.vy + 0.65 * (cy - oy) / dt
        # blurry detections come back inflated, so put 30% background inside
        half = TEX / 2 * 1.3
        obj.box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
        mask = np.zeros((H, W), dtype=bool)
        mask[max(0, int(cy - TEX / 2)):int(cy + TEX / 2),
             max(0, int(cx - TEX / 2)):int(cx + TEX / 2)] = True
        obj.mask = mask
        obj.mask_box = obj.box
        obj.mask_t = cap_ts
        obj.last_seen = cap_ts
        obj.last_det = cap_ts


def old_path_center(obj, now: float) -> tuple[float, float]:
    """The OLD display path: stale box + detection velocity * age."""
    dt = min(max(now - obj.last_seen, 0.0), config.EXTRAPOLATE_MAX_S)
    cx = (obj.box[0] + obj.box[2]) / 2 + obj.vx * dt
    cy = (obj.box[1] + obj.box[3]) / 2 + obj.vy * dt
    return cx, cy


def run_scenario(name: str, path, duration_s: float, bound_px: float,
                 ratio: float = 0.6) -> None:
    camera = SyntheticCamera(path)
    camera.start()
    while camera.latest()[1] is None:
        time.sleep(0.01)
    registry = ObjectRegistry()
    cx, cy = camera.pos(0)
    obj = registry.add("square", (int(cx - TEX / 2), int(cy - TEX / 2),
                                  int(cx + TEX / 2), int(cy + TEX / 2)), 0.9)
    mask = np.zeros((H, W), dtype=bool)
    mask[int(cy - TEX / 2):int(cy + TEX / 2),
         int(cx - TEX / 2):int(cx + TEX / 2)] = True
    obj.mask = mask
    obj.mask_box = obj.box
    obj.last_seen = obj.last_det = time.time()

    stop = threading.Event()
    threading.Thread(target=detector_sim, args=(camera, obj, stop),
                     daemon=True).start()
    tracker = SmoothTracker(camera, registry)
    tracker.start()

    time.sleep(1.0)  # settle
    err_new, err_old = [], []
    t_end = time.time() + duration_s
    while time.time() < t_end:
        time.sleep(1.0 / FPS)
        seq, _, ts = camera.latest()
        # mirror the display loop: wait for the tracker to process this frame
        deadline = time.perf_counter() + 0.012
        while tracker.processed_seq < seq and time.perf_counter() < deadline:
            time.sleep(0.001)
        tx, ty = camera.pos(ts - camera.t0)  # ground truth on displayed frame

        x1, y1, x2, y2 = _display_box(obj, ts, W, H)  # PRODUCTION path
        err_new.append(math.hypot((x1 + x2) / 2 - tx, (y1 + y2) / 2 - ty))
        ex, ey = old_path_center(obj, ts)
        err_old.append(math.hypot(ex - tx, ey - ty))

    stop.set()
    tracker.stop()
    camera.stop()
    time.sleep(0.1)

    mean_n = float(np.mean(err_new))
    p95_n = float(np.percentile(err_new, 95))
    mean_o = float(np.mean(err_old))

    print(f"[{name}] samples {len(err_new)}  "
          f"flow-lock mean {mean_n:5.1f} px  p95 {p95_n:5.1f} px  |  "
          f"old path mean {mean_o:6.1f} px")
    assert mean_n < bound_px, (
        f"{name}: flow-lock mean {mean_n:.1f} px exceeds bound {bound_px} px")
    assert mean_n < ratio * mean_o, (
        f"{name}: flow-lock ({mean_n:.1f} px) not clearly better than "
        f"old path ({mean_o:.1f} px)")


def main() -> None:
    run_scenario("wave", wave_path, 5.0, bound_px=15.0)
    # shake is exposure-bound: the smear at ~1900 px/s is ~60 px/frame and
    # flow tracks the visible smear, so ~50 px is the floor here
    run_scenario("shake", shake_path, 5.0, bound_px=60.0, ratio=0.75)
    print("PASSED")


if __name__ == "__main__":
    main()
