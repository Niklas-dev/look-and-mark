"""End-to-end motion tracking test against ground truth. No webcam needed.

A photo object (bus.jpg crop) moves over a noisy background with exposure
blur rendered into every frame, and the full pipeline runs against it:
detection, SAM masks, association, SmoothTracker, and the renderer's
_display_box. Phases cover the motion types that matter: drift, sweep with
hard turnarounds, zoom, circle, wave, shake, and an occlusion pass.

Per phase: mean/p95 center error, jitter (frame-to-frame change of the error
vector, i.e. visible wobble), and size error for zoom.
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
from perception.engine import PerceptionEngine
from perception.registry import ObjectRegistry
from perception.render import _display_box
from perception.smooth import SmoothTracker

from ultralytics.utils import ASSETS

W, H, FPS = 1280, 720, 30.0
BASE = (W * 0.5, H * 0.55)


def _tri0(u: float, period: float) -> float:
    """Triangle wave in [-1, 1] that STARTS at 0 (rising)."""
    ph = (u / period + 0.25) % 1.0
    return 4 * ph - 1 if ph < 0.5 else 3 - 4 * ph


# each phase: (name, duration_s, fn(local_u) -> (dx, dy, scale)) as offsets
# from BASE. Phases are bridged smoothly at runtime (a hand moving an object
# is continuous) and the first BRIDGE_SKIP_S of each phase is excluded from
# stats so each movement type is measured in steady state.
PHASES = [
    ("drift", 3.0, lambda u: (70 * math.sin(math.pi * u / 3.0),
                              50 * math.sin(math.pi * u / 3.0), 1.0)),
    ("sweep", 4.0, lambda u: (300 * _tri0(u, 2.0), 0.0, 1.0)),
    ("zoom", 4.0, lambda u: (70 * math.sin(2 * math.pi * u / 4.0), 0.0,
                             1.0 + 0.42 * math.sin(2 * math.pi * u / 4.0))),
    ("circle", 3.0, lambda u: (230 * math.sin(2.0 * u),
                               95 * (1 - math.cos(2.0 * u)), 1.0)),
    ("wave", 4.0, lambda u: (360 * math.sin(1.6 * u),
                             110 * math.sin(2.3 * u), 1.0)),
    ("shake", 4.0, lambda u: (68 * math.sin(2 * math.pi * 3.5 * u),
                              24 * math.sin(2 * math.pi * 2.7 * u), 1.0)),
    ("occlude", 5.0, lambda u: (300 * math.sin(1.2 * u), 0.0, 1.0)),
]

BRIDGE_S = 0.4        # smooth hand-off between phases
BRIDGE_SKIP_S = 0.6   # samples excluded from stats at each phase start

# offset each phase ends at (start point of the next bridge)
_PHASE_END = [fn(dur) for _, dur, fn in PHASES]

# bounds: (mean center err px, mean jitter px); occlude is judged on
# recovery instead. Set from measured values on a downclocked GPU (engine
# ~14 fps) plus margin.
BOUNDS = {
    "drift": (7.0, 2.5),
    "sweep": (20.0, 5.0),
    "zoom": (12.0, 4.0),
    "circle": (12.0, 3.5),
    "wave": (15.0, 3.5),
    "shake": (65.0, 32.0),
}
ZOOM_SIZE_ERR_MAX = 0.08      # mean relative size error during zoom
OCCLUDE_RECOVER_ERR = 30.0    # mean err over the LAST second of occlude phase

OCC_X1, OCC_X2 = int(W * 0.5) - 55, int(W * 0.5) + 55  # static occluder bar


class MotionCamera(threading.Thread):
    """Renders 30 fps frames of the object moving through the phases, with
    exposure blur (average of sub-positions across the frame interval)."""

    def __init__(self, obj_img: np.ndarray):
        super().__init__(daemon=True, name="e2e-camera")
        rng = np.random.default_rng(3)
        self.bg = rng.integers(30, 130, (H, W, 3), dtype=np.uint8).astype(np.uint8)
        # static occluder bar, textured so it contributes flow features
        occ = rng.integers(120, 220, (H, OCC_X2 - OCC_X1, 3), dtype=np.uint8)
        self.bg[:, OCC_X1:OCC_X2] = occ
        self.obj = obj_img.astype(np.float32)
        self.oh, self.ow = obj_img.shape[:2]
        self.t0 = time.time()
        self.fps = FPS
        self.motion_start: float | None = None   # camera-relative seconds
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._ts = 0.0
        self._stop = threading.Event()
        self.error = None

    def pose(self, t: float) -> tuple[float, float, float, str | None]:
        """Ground truth (cx, cy, scale, phase_name) at camera-relative t.
        Adjacent phases are blended over BRIDGE_S so the path is continuous."""
        m = self.motion_start
        if m is None or t <= m:
            return BASE[0], BASE[1], 1.0, None
        u = t - m
        for i, (name, dur, fn) in enumerate(PHASES):
            if u < dur:
                dx, dy, s = fn(u)
                if i > 0 and u < BRIDGE_S:  # hand-off from the previous phase
                    pdx, pdy, ps = _PHASE_END[i - 1]
                    a = 0.5 - 0.5 * math.cos(math.pi * u / BRIDGE_S)  # smooth
                    dx = a * dx + (1 - a) * pdx
                    dy = a * dy + (1 - a) * pdy
                    s = a * s + (1 - a) * ps
                return BASE[0] + dx, BASE[1] + dy, s, name
            u -= dur
        dx, dy, s = _PHASE_END[-1]
        return BASE[0] + dx, BASE[1] + dy, s, "done"

    def run(self) -> None:
        last = -1
        subs = 5
        while not self._stop.is_set():
            t = time.time() - self.t0
            seq = int(t * FPS)
            if seq == last:
                time.sleep(0.002)
                continue
            last = seq
            ft = seq / FPS
            acc = self.bg.astype(np.float32)
            in_occlude = self.pose(ft)[3] == "occlude"
            for k in range(subs):
                cx, cy, s, _ = self.pose(ft - (k / subs) * (1.0 / FPS))
                ow, oh = max(8, int(self.ow * s)), max(8, int(self.oh * s))
                img = cv2.resize(self.obj, (ow, oh),
                                 interpolation=cv2.INTER_AREA)
                x1, y1 = int(cx - ow / 2), int(cy - oh / 2)
                # edge-safe paste (clip both frame region and object image)
                fx1, fy1 = max(0, x1), max(0, y1)
                fx2, fy2 = min(W, x1 + ow), min(H, y1 + oh)
                if fx2 <= fx1 or fy2 <= fy1:
                    continue
                region = acc[fy1:fy2, fx1:fx2]
                region *= (1.0 - 1.0 / subs)
                region += img[fy1 - y1:fy2 - y1, fx1 - x1:fx2 - x1] / subs
            if in_occlude:  # bar drawn over the object
                acc[:, OCC_X1:OCC_X2] = self.bg[:, OCC_X1:OCC_X2]
            frame = np.clip(acc, 0, 255).astype(np.uint8)
            with self._lock:
                self._frame = frame
                self._seq = seq
                self._ts = self.t0 + seq / FPS

    def read(self):
        with self._lock:
            if self._frame is None:
                return self._seq, None
            return self._seq, self._frame.copy()

    def latest(self):
        with self._lock:
            if self._frame is None:
                return self._seq, None, 0.0
            return self._seq, self._frame.copy(), self._ts

    def stop(self) -> None:
        self._stop.set()


def main() -> None:
    bus = cv2.imread(str(ASSETS / "bus.jpg"))
    crop = bus[232:731, 0:810]                    # the bus itself
    obj_img = cv2.resize(crop, (280, 172), interpolation=cv2.INTER_AREA)

    camera = MotionCamera(obj_img)
    camera.start()
    while camera.latest()[1] is None:
        time.sleep(0.01)
    registry = ObjectRegistry()
    engine = PerceptionEngine(camera, registry)
    engine.start()
    print("loading models ...")
    engine.ready.wait(timeout=900)
    assert engine.error is None, engine.error
    smooth = SmoothTracker(camera, registry)
    smooth.start()

    found = engine.find_and_mark("bus", max_results=1)
    assert found, "engine failed to mark the stationary object"
    obj = found[0]
    print(f"marked #{obj.object_id} bus conf={obj.confidence:.2f}")
    time.sleep(1.0)  # settle: SAM mask, stable velocity

    camera.motion_start = time.time() - camera.t0
    total_s = sum(d for _, d, _ in PHASES)
    data: dict[str, tuple[list, list, list, list]] = {
        name: ([], [], [], []) for name, _, _ in PHASES}  # errs, vecs, sizes, us
    lost_frames = 0
    total_frames = 0
    last_seq = -1
    while True:
        seq, _, ts = camera.latest()
        if seq == last_seq:
            time.sleep(0.002)
            continue
        last_seq = seq
        # mirror the display loop: wait for the tracker to process this frame
        deadline = time.perf_counter() + 0.012
        while smooth.processed_seq < seq and time.perf_counter() < deadline:
            time.sleep(0.001)

        u_total = (ts - camera.t0) - camera.motion_start
        if u_total < 0.1:
            continue
        if u_total >= total_s:
            break
        tx, ty, tscale, phase = camera.pose(ts - camera.t0)
        if phase is None or phase == "done":
            continue
        u_local = u_total
        for _name, _dur, _ in PHASES:
            if u_local < _dur:
                break
            u_local -= _dur
        if u_local < BRIDGE_SKIP_S:
            continue  # phase hand-off, not this movement type's steady state

        x1, y1, x2, y2 = _display_box(obj, ts, W, H)
        dx, dy = (x1 + x2) / 2 - tx, (y1 + y2) / 2 - ty
        errs, vecs, sizes, us = data[phase]
        errs.append(math.hypot(dx, dy))
        vecs.append((dx, dy))
        true_w = 280 * tscale
        sizes.append(abs((x2 - x1) - true_w) / true_w)
        us.append(u_total)
        total_frames += 1
        if obj.status != "tracked":
            lost_frames += 1

    print(f"engine {engine.fps:.1f} fps | det {engine.det_ms:.0f}ms "
          f"sam {engine.sam_ms:.0f}ms | lost frames: {lost_frames}/{total_frames}")

    smooth.stop()
    engine.stop()
    camera.stop()
    time.sleep(0.3)

    failures = []
    for name, dur, _ in PHASES:
        errs, vecs, sizes, us = data[name]
        if not errs:
            failures.append(f"{name}: no samples")
            continue
        mean_e = float(np.mean(errs))
        p95_e = float(np.percentile(errs, 95))
        jit = [math.hypot(vecs[i][0] - vecs[i - 1][0],
                          vecs[i][1] - vecs[i - 1][1])
               for i in range(1, len(vecs))]
        mean_j = float(np.mean(jit)) if jit else 0.0
        extra = ""
        if name == "zoom":
            size_err = float(np.mean(sizes))
            extra = f"  size-err {size_err:.1%}"
            if size_err > ZOOM_SIZE_ERR_MAX:
                failures.append(f"zoom: size error {size_err:.1%}")
        if name == "occlude":
            u_end = max(us)
            tail = [e for e, u in zip(errs, us) if u > u_end - 1.0]
            rec = float(np.mean(tail))
            extra = f"  recovery-err {rec:5.1f} px"
            if rec > OCCLUDE_RECOVER_ERR:
                failures.append(f"occlude: recovery error {rec:.1f} px")
        else:
            be, bj = BOUNDS[name]
            if mean_e > be:
                failures.append(f"{name}: err {mean_e:.1f} px (bound {be})")
            if mean_j > bj:
                failures.append(f"{name}: jitter {mean_j:.1f} px (bound {bj})")
        print(f"[{name:7s}] err mean {mean_e:5.1f} px  p95 {p95_e:5.1f} px  "
              f"jitter {mean_j:4.1f} px{extra}  ({len(errs)} samples)")

    assert lost_frames < 0.15 * total_frames, \
        f"track lost {lost_frames}/{total_frames} frames"
    assert not failures, "FAILURES:\n  " + "\n  ".join(failures)
    print("E2E MOTION TEST PASSED")


if __name__ == "__main__":
    main()
