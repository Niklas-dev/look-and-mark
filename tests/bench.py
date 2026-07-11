"""Benchmark the perception engine: FPS + per-stage latency.

Run:  python tests/bench.py
"""

from __future__ import annotations

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from perception.engine import PerceptionEngine  # noqa: E402
from perception.registry import ObjectRegistry  # noqa: E402
from smoke_perception import FakeCamera  # noqa: E402


class JitterCamera(FakeCamera):
    """Static image with optional per-frame translation to simulate motion."""

    def __init__(self, frame, jitter: int = 0):
        super().__init__(frame)
        self.jitter = jitter

    def read(self):
        self._seq += 1
        if not self.jitter:
            return self._seq, self._frame.copy()
        dx = int(self.jitter * np.sin(self._seq / 5.0))
        m = np.float32([[1, 0, dx], [0, 1, 0]])
        moved = cv2.warpAffine(self._frame, m,
                               (self._frame.shape[1], self._frame.shape[0]))
        return self._seq, moved


def bench(jitter: int, seconds: float = 6.0) -> None:
    from ultralytics.utils import ASSETS

    frame = cv2.imread(str(ASSETS / "bus.jpg"))
    camera = JitterCamera(frame, jitter=jitter)
    registry = ObjectRegistry()
    engine = PerceptionEngine(camera, registry)
    engine.start()
    engine.ready.wait(timeout=900)
    assert engine.error is None, engine.error

    engine.find_and_mark("bus", 1)
    engine.find_and_mark("person", 4)
    time.sleep(1.0)  # settle

    t0 = time.time()
    time.sleep(seconds)
    label = "static scene" if jitter == 0 else f"moving scene (jitter {jitter}px)"
    print(f"  {label}: {engine.fps:5.1f} fps | det {engine.det_ms:5.1f} ms "
          f"| sam {engine.sam_ms:5.1f} ms | {registry.count()} objects")
    engine.stop()
    time.sleep(0.5)


if __name__ == "__main__":
    print("benchmarking (5 tracked objects = worst case) ...")
    bench(jitter=0)
    bench(jitter=12)
