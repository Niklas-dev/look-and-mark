"""Thread-safe registry of tracked objects."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

# Distinct BGR colors cycled across objects
PALETTE = [
    (244, 133, 66),   # blue-ish
    (55, 68, 219),    # red
    (0, 180, 244),    # yellow
    (88, 157, 15),    # green
    (188, 71, 171),   # purple
    (193, 172, 0),    # cyan
    (67, 112, 255),   # orange
    (200, 200, 60),   # teal
]


@dataclass
class TrackedObject:
    object_id: int
    label: str                              # the query that found it
    box: tuple[int, int, int, int]          # xyxy in frame pixels
    confidence: float
    color: tuple[int, int, int]
    mask: np.ndarray | None = None          # bool HxW, frame-sized
    mask_box: tuple | None = None           # box at the time the mask was computed
    mask_t: float = 0.0
    mask_coarse: bool = False               # detector mask vs crisp SAM mask
    vx: float = 0.0                         # center velocity, px/s
    vy: float = 0.0
    status: str = "tracked"                 # "tracked" | "lost"
    last_seen: float = field(default_factory=time.time)   # last evidence, det or flow
    last_det: float = field(default_factory=time.time)    # last actual detection
    smooth_box: tuple | None = None         # flow-tracked display box (smooth.py)
    smooth_ts: float = 0.0                  # capture ts of the last flow step
    smooth_det_ts: float = 0.0              # last_det already folded into smooth_box
    smooth_vx: float = 0.0                  # flow-measured velocity, px/s
    smooth_vy: float = 0.0
    mask_shown: bool = True                 # renderer hysteresis state

    def to_dict(self) -> dict:
        return {
            "object_id": self.object_id,
            "label": self.label,
            "box_xyxy": [int(v) for v in self.box],
            "confidence": round(float(self.confidence), 3),
            "status": self.status,
        }


class ObjectRegistry:
    def __init__(self, max_objects: int = 12):
        self._lock = threading.Lock()
        self._objects: dict[int, TrackedObject] = {}
        self._next_id = 1
        self.max_objects = max_objects

    def add(self, label: str, box: tuple[int, int, int, int], confidence: float) -> TrackedObject:
        with self._lock:
            obj = TrackedObject(
                object_id=self._next_id,
                label=label,
                box=box,
                confidence=confidence,
                color=PALETTE[(self._next_id - 1) % len(PALETTE)],
            )
            self._objects[obj.object_id] = obj
            self._next_id += 1
            return obj

    def remove(self, object_id: int) -> bool:
        with self._lock:
            return self._objects.pop(object_id, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._objects.clear()

    def get(self, object_id: int) -> TrackedObject | None:
        with self._lock:
            return self._objects.get(object_id)

    def all(self) -> list[TrackedObject]:
        with self._lock:
            return list(self._objects.values())

    def active_labels(self) -> set[str]:
        with self._lock:
            return {o.label for o in self._objects.values()}

    def count(self) -> int:
        with self._lock:
            return len(self._objects)

    @property
    def full(self) -> bool:
        return self.count() >= self.max_objects
