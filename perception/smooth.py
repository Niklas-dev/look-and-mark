"""Per-frame flow tracker for display boxes.

Detections arrive late (inference latency) and only at engine rate, so boxes
drawn straight from them trail moving objects. This thread measures each
object's pixel motion between consecutive camera frames with sparse LK flow
and keeps a smooth_box per object. Detections rebase it, carried forward by
the flow measured since their capture time, so drift stays bounded. The
renderer prefers smooth_box while it is fresh.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

import cv2
import numpy as np

import config
from .camera import CaptureThread
from .registry import ObjectRegistry, TrackedObject


def object_feature_mask(obj: TrackedObject, cw: int, ch: int) -> np.ndarray:
    """Crop-sized uint8 mask limiting flow features to the object's own
    pixels. Without it, features land on background inside the box and the
    median flow reads as static. Falls back to the inner 60% of the box."""
    if obj.mask is not None and obj.mask_box is not None:
        fh, fw = obj.mask.shape[:2]
        sx1, sy1, sx2, sy2 = [int(v) for v in obj.mask_box]
        sx1, sy1 = max(0, sx1), max(0, sy1)
        sx2, sy2 = min(fw, sx2), min(fh, sy2)
        if sx2 - sx1 >= 2 and sy2 - sy1 >= 2:
            crop = obj.mask[sy1:sy2, sx1:sx2].astype(np.uint8) * 255
            m = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_NEAREST)
            # erode so no feature window straddles the object boundary
            it = max(1, min(cw, ch) // 30)
            m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=it)
            if int(np.count_nonzero(m)) >= 30:
                return m
    m = np.zeros((ch, cw), np.uint8)
    mx, my = int(cw * 0.2), int(ch * 0.2)
    m[my:ch - my, mx:cw - mx] = 255
    return m


class SmoothTracker(threading.Thread):
    def __init__(self, camera: CaptureThread, registry: ObjectRegistry):
        super().__init__(daemon=True, name="smooth")
        self.camera = camera
        self.registry = registry
        self._stop = threading.Event()
        self.processed_seq = -1     # last camera seq processed, display syncs on it
        # per-object deque of (capture_ts, span_s, dx, dy) flow steps, used to
        # carry late detections forward to the present
        self._hist: dict[int, deque] = {}

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        last_seq = -1
        prev: np.ndarray | None = None
        prev_ts = 0.0
        has_ts = hasattr(self.camera, "latest")
        s = config.SMOOTH_SCALE

        while not self._stop.is_set():
            if has_ts:
                seq, frame, ts = self.camera.latest()
            else:
                seq, frame = self.camera.read()
                ts = time.time()
            if frame is None or seq == last_seq:
                time.sleep(0.002)
                continue
            last_seq = seq

            gray = cv2.cvtColor(
                cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY)

            objects = self.registry.all()
            live_ids = {o.object_id for o in objects}
            for oid in [k for k in self._hist if k not in live_ids]:
                del self._hist[oid]

            for obj in objects:
                if obj.status != "tracked":
                    obj.smooth_box = None
                    self._hist.pop(obj.object_id, None)
                    continue
                try:
                    self._step(obj, prev, gray, ts, ts - prev_ts)
                except Exception:
                    obj.smooth_box = None
            prev = gray
            prev_ts = ts
            self.processed_seq = seq

    def _step(self, obj: TrackedObject, prev: np.ndarray | None,
              gray: np.ndarray, ts: float, span: float) -> None:
        s = config.SMOOTH_SCALE

        # rebase on a fresh detection
        hist = self._hist.setdefault(obj.object_id, deque(maxlen=64))
        if obj.smooth_box is None or obj.last_det > obj.smooth_det_ts:
            bx1, by1, bx2, by2 = obj.box
            det_cx, det_cy = (bx1 + bx2) / 2, (by1 + by2) / 2
            # the detection describes the frame captured at last_det; bring it
            # to the present using the flow measured since then (the step
            # straddling last_det counts fractionally). Velocity fallback when
            # no flow history covers the interval.
            covered = False
            for t, sp, hdx, hdy in hist:
                if t <= obj.last_det:
                    continue
                f = min(1.0, (t - obj.last_det) / sp) if sp > 0 else 1.0
                det_cx += f * hdx
                det_cy += f * hdy
                covered = True
            if not covered:
                dt = min(max(ts - obj.last_seen, 0.0), config.EXTRAPOLATE_MAX_S)
                det_cx += obj.vx * dt
                det_cy += obj.vy * dt
            bw, bh = bx2 - bx1, by2 - by1
            if obj.smooth_box is None:
                cx, cy, w_, h_ = det_cx, det_cy, bw, bh
                obj.smooth_vx, obj.smooth_vy = obj.vx, obj.vy
            else:
                sx1, sy1, sx2, sy2 = obj.smooth_box
                cur_cx, cur_cy = (sx1 + sx2) / 2, (sy1 + sy2) / 2
                cur_w, cur_h = sx2 - sx1, sy2 - sy1
                ex, ey = det_cx - cur_cx, det_cy - cur_cy
                err = math.hypot(ex, ey)
                if err < config.SMOOTH_DEADBAND_PX:
                    cx, cy = cur_cx, cur_cy   # detector jitter
                elif err > 1.5 * math.hypot(cur_w, cur_h):
                    cx, cy = det_cx, det_cy   # way off, snap
                else:
                    # low-conf detections have sloppy boxes, correct gently
                    a = config.SMOOTH_REBASE_BLEND * min(
                        1.0, max(0.35, obj.confidence / config.CONF_THRESHOLD))
                    cx, cy = cur_cx + a * ex, cur_cy + a * ey
                # size follows slowly, blurred detections come back inflated
                b = config.SMOOTH_SIZE_BLEND
                w_ = (1 - b) * cur_w + b * bw
                h_ = (1 - b) * cur_h + b * bh
            obj.smooth_box = (cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2)
            obj.smooth_det_ts = obj.last_det
            obj.smooth_ts = ts

        if prev is None or prev.shape != gray.shape:
            return

        # flow step, prev frame -> current
        gh, gw = gray.shape[:2]
        x1 = max(0, int(obj.smooth_box[0] * s))
        y1 = max(0, int(obj.smooth_box[1] * s))
        x2 = min(gw, int(obj.smooth_box[2] * s))
        y2 = min(gh, int(obj.smooth_box[3] * s))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return

        crop = prev[y1:y2, x1:x2]
        # qualityLevel is low on purpose, blur flattens corner responses
        fmask = object_feature_mask(obj, x2 - x1, y2 - y1)
        pts = cv2.goodFeaturesToTrack(crop, maxCorners=40, qualityLevel=0.005,
                                      minDistance=3, mask=fmask)
        if pts is None or len(pts) < config.SMOOTH_MIN_POINTS:
            return
        pts = (pts.reshape(-1, 2) + np.array([x1, y1], dtype=np.float32)
               ).reshape(-1, 1, 2)

        # seed the search with the expected displacement; the seed points the
        # wrong way right after a reversal, so retry unseeded on failure
        guess = pts + np.array([obj.smooth_vx * span * s,
                                obj.smooth_vy * span * s], dtype=np.float32)
        step = (self._lk(prev, gray, pts, guess)
                or self._lk(prev, gray, pts, None))
        if step is None:
            return
        dx, dy, scale = step

        dx, dy = dx / s, dy / s
        sx1, sy1, sx2, sy2 = obj.smooth_box
        cx, cy = (sx1 + sx2) / 2 + dx, (sy1 + sy2) / 2 + dy
        w_, h_ = (sx2 - sx1) * scale, (sy2 - sy1) * scale
        obj.smooth_box = (cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2)
        obj.smooth_ts = ts
        span_c = max(span, 1.0 / 240.0)
        obj.smooth_vx = 0.35 * obj.smooth_vx + 0.65 * (dx / span_c)
        obj.smooth_vy = 0.35 * obj.smooth_vy + 0.65 * (dy / span_c)
        hist.append((ts, max(0.0, span), dx, dy))

    @staticmethod
    def _lk(prev: np.ndarray, gray: np.ndarray, pts: np.ndarray,
            guess: np.ndarray | None) -> tuple[float, float, float] | None:
        """One LK attempt -> coherent median (dx, dy, scale), or None."""
        if guess is not None:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                prev, gray, pts, guess.copy(), winSize=(25, 25), maxLevel=3,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        else:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                prev, gray, pts, None, winSize=(25, 25), maxLevel=3)
        good = st.ravel() == 1
        if good.sum() < config.SMOOTH_MIN_POINTS:
            return None
        p0 = pts[good].reshape(-1, 2)
        p1 = nxt[good].reshape(-1, 2)
        deltas = p1 - p0
        dx, dy = np.median(deltas, axis=0)
        spread = np.median(np.abs(deltas - [dx, dy]), axis=0)
        # gate scales with motion size, fast rigid objects spread more
        gate = max(config.SMOOTH_MAX_MAD, 0.15 * float(np.hypot(dx, dy)))
        if spread.max() > gate:
            return None

        # scale from the point cloud's expansion about its centroid, clamped
        # hard since per-frame scale beyond a few percent is noise
        scale = 1.0
        if good.sum() >= 8:
            r0 = np.hypot(*(p0 - p0.mean(axis=0)).T)
            r1 = np.hypot(*(p1 - p1.mean(axis=0)).T)
            valid = r0 > 2.0
            if valid.sum() >= 6:
                scale = float(np.clip(np.median(r1[valid] / r0[valid]),
                                      0.94, 1.06))
        return float(dx), float(dy), scale
