"""Counting smoke test. No webcam or API key needed.

Alternates bus.jpg (4 people visible) with a blank frame every 2 s. A count on
"person" should count 4 on the first appearance, expire the instances while
blank, and count 4 again on re-entry -> ~8 total. Also verifies duration
timers auto-finish.

Run:  python tests/smoke_count.py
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


class SlideshowCamera:
    """Alternates between scenes on a fixed period."""

    def __init__(self, scenes, period_s: float = 2.0):
        self.scenes = scenes
        self.period = period_s
        self._seq = 0
        self._t0 = time.time()
        self.fps = 30.0
        self.error = None

    def read(self):
        self._seq += 1
        idx = int((time.time() - self._t0) / self.period) % len(self.scenes)
        return self._seq, self.scenes[idx].copy()

    def stop(self):
        pass


def main() -> int:
    from ultralytics.utils import ASSETS

    bus = cv2.imread(str(ASSETS / "bus.jpg"))
    blank = np.full_like(bus, 40)  # dark empty scene

    camera = SlideshowCamera([bus, blank], period_s=2.0)
    registry = ObjectRegistry()
    engine = PerceptionEngine(camera, registry)
    engine.start()
    print("waiting for models ...")
    engine.ready.wait(timeout=900)
    assert engine.error is None, engine.error

    # 1) open-ended count over two appearances of the scene
    task = engine.counts.start("person")
    print(f"counting 'person' (count_id={task.count_id}) across scene cycles ...")
    time.sleep(8.5)  # bus visible 0-2s, 4-6s, 8-8.5s -> three appearances
    engine.counts.stop(task.count_id)
    final = engine.counts.get(task.count_id)
    print(f"  open-ended count result: {final.count} "
          "(expected ~12: 4 people x 3 appearances)")
    assert 8 <= final.count <= 16, f"count out of range: {final.count}"
    assert not [t for t in engine.counts.snapshot() if t["running"]], "count still running"

    # 2) timed count auto-finishes
    task2 = engine.counts.start("person", duration_s=3.0)
    time.sleep(4.5)
    result = engine.counts.get(task2.count_id)
    print(f"  timed count: finished={result.finished} count={result.count}")
    assert result.finished, "timed count did not auto-finish"

    # 3) overlay renders with count panel
    snap = engine.snapshot(annotated=True)
    assert snap is not None
    out = pathlib.Path(__file__).parent / "smoke_count_output.jpg"
    cv2.imwrite(str(out), snap)
    print(f"  overlay saved to {out}")

    engine.stop()
    print("COUNT SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
