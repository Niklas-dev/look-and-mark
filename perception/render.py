"""Overlay rendering. Runs on the display thread at camera rate."""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

import config
from .registry import TrackedObject

_MIN_SPEED = 15.0  # px/s below which we don't extrapolate, avoids idle jitter


def _iou(a: tuple, b: tuple) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _display_box(obj: TrackedObject, now: float, w: int, h: int) -> tuple[int, int, int, int]:
    """Flow-tracked box when fresh, velocity extrapolation as fallback."""
    sb = obj.smooth_box
    if (obj.status == "tracked" and sb is not None
            and now - obj.smooth_ts < config.SMOOTH_MAX_AGE_S):
        dt = min(max(now - obj.smooth_ts, 0.0), config.SMOOTH_EXTRAP_MAX_S)
        # saturating coast so a reversal mid-coast doesn't overshoot far
        tau = config.SMOOTH_COAST_TAU_S
        eff = tau * (1.0 - math.exp(-dt / tau))
        dx, dy = obj.smooth_vx * eff, obj.smooth_vy * eff
        diag = math.hypot(sb[2] - sb[0], sb[3] - sb[1])
        d = math.hypot(dx, dy)
        if d > 0.4 * diag:
            dx, dy = dx * 0.4 * diag / d, dy * 0.4 * diag / d
        x1 = int(max(0, min(sb[0] + dx, w - 2)))
        y1 = int(max(0, min(sb[1] + dy, h - 2)))
        x2 = int(max(x1 + 1, min(sb[2] + dx, w)))
        y2 = int(max(y1 + 1, min(sb[3] + dy, h)))
        return x1, y1, x2, y2

    x1, y1, x2, y2 = obj.box
    if obj.status == "tracked" and (abs(obj.vx) > _MIN_SPEED or abs(obj.vy) > _MIN_SPEED):
        dt = min(max(now - obj.last_seen, 0.0), config.EXTRAPOLATE_MAX_S)
        dx, dy = obj.vx * dt, obj.vy * dt
        x1, x2 = x1 + dx, x2 + dx
        y1, y2 = y1 + dy, y2 + dy
    x1 = int(max(0, min(x1, w - 2)))
    y1 = int(max(0, min(y1, h - 2)))
    x2 = int(max(x1 + 1, min(x2, w)))
    y2 = int(max(y1 + 1, min(y2, h)))
    return x1, y1, x2, y2


def _aligned_mask(obj: TrackedObject, disp_box: tuple, w: int, h: int) -> np.ndarray | None:
    """Warp the stored mask from its segmentation-time box to the display box."""
    if obj.mask is None:
        return None
    mask = obj.mask
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    src_box = obj.mask_box or obj.box
    if tuple(src_box) == tuple(disp_box):
        return mask

    sx1, sy1, sx2, sy2 = [int(v) for v in src_box]
    sx1, sy1 = max(0, sx1), max(0, sy1)
    sx2, sy2 = min(w, sx2), min(h, sy2)
    if sx2 - sx1 < 2 or sy2 - sy1 < 2:
        return mask
    crop = mask[sy1:sy2, sx1:sx2]

    dx1, dy1, dx2, dy2 = disp_box
    dw, dh = dx2 - dx1, dy2 - dy1
    if dw < 2 or dh < 2:
        return None
    warped = cv2.resize(crop.astype(np.uint8), (dw, dh),
                        interpolation=cv2.INTER_NEAREST)
    out = np.zeros((h, w), dtype=bool)
    out[dy1:dy2, dx1:dx2] = warped.astype(bool)
    return out


def draw_overlay(
    frame: np.ndarray,
    objects: list[TrackedObject],
    header: str = "",
    counts: list[dict] | None = None,
    count_boxes: list[tuple] | None = None,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    now = time.time()

    disp: list[tuple[TrackedObject, tuple]] = [
        (obj, _display_box(obj, now, w, h)) for obj in objects
    ]

    # hide a mask when the object lacks recent evidence, or when the mask
    # itself went stale while the object moves fast (warping an old mask onto
    # a fast mover paints whatever it passed by)
    def _mask_ok(o: TrackedObject) -> bool:
        if o.mask is None or o.status != "tracked":
            return False
        if now - max(o.last_seen, o.smooth_ts) >= config.MASK_HIDE_AFTER_S:
            return False
        speed = max((o.vx ** 2 + o.vy ** 2) ** 0.5,
                    (o.smooth_vx ** 2 + o.smooth_vy ** 2) ** 0.5)
        age = now - o.mask_t
        # a settled object's mask never refreshes (motion-gated), so an old
        # mask still anchored to the current box stays valid
        anchored = o.mask_box is not None and _iou(o.mask_box, o.box) > 0.85
        # hysteresis so a borderline speed/age can't blink the mask
        if o.mask_shown:
            if (speed > config.MASK_FAST_SPEED
                    and age > config.MASK_STALE_FAST_S and not anchored):
                o.mask_shown = False
        else:
            if (anchored or age < 0.6 * config.MASK_STALE_FAST_S
                    or speed < 0.7 * config.MASK_FAST_SPEED):
                o.mask_shown = True
        return o.mask_shown

    masked = [(o, b) for o, b in disp if _mask_ok(o)]
    if masked:
        color_img = out.copy()
        for obj, box in masked:
            m = _aligned_mask(obj, box, w, h)
            if m is not None:
                color_img[m] = obj.color
        out = cv2.addWeighted(out, 0.55, color_img, 0.45, 0)

    for box in count_boxes or []:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)

    for obj, (x1, y1, x2, y2) in disp:
        lost = obj.status == "lost"
        color = (128, 128, 128) if lost else obj.color
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        tag = f"#{obj.object_id} {obj.label}"
        tag += " (lost)" if lost else f" {obj.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(y1 - 8, th + 4)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
        cv2.putText(out, tag, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)

    # status bar
    cv2.rectangle(out, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(out, header, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 128), 1, cv2.LINE_AA)

    # count panel
    y = 52
    for c in counts or []:
        if c.get("running"):
            line = f"counting '{c['query']}': {c['count']}"
            if "time_left_s" in c:
                m, s = divmod(c["time_left_s"], 60)
                line += f"  ({m:02d}:{s:02d} left)"
        else:
            line = f"count #{c['count_id']} '{c['query']}' done: {c['count']}"
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (6, y - th - 6), (tw + 18, y + 8), (0, 0, 0), -1)
        cv2.putText(out, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 220, 255), 2, cv2.LINE_AA)
        y += th + 18
    return out
