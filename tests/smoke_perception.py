"""Perception smoke test. No webcam or API key needed.

Feeds ultralytics' bundled bus.jpg through the full engine (detector +
association + SAM masks) and asserts objects get found, marked, and masked.

Run:  python tests/smoke_perception.py
"""

from __future__ import annotations

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import cv2  # noqa: E402

from perception.engine import PerceptionEngine  # noqa: E402
from perception.registry import ObjectRegistry  # noqa: E402


class FakeCamera:
    """Duck-typed CaptureThread replacement feeding one static image."""

    def __init__(self, frame):
        self._frame = frame
        self._seq = 0
        self.fps = 30.0
        self.error = None

    def read(self):
        self._seq += 1
        return self._seq, self._frame.copy()

    def stop(self):
        pass


def main() -> int:
    from ultralytics.utils import ASSETS

    frame = cv2.imread(str(ASSETS / "bus.jpg"))
    assert frame is not None, "could not load ultralytics asset bus.jpg"

    camera = FakeCamera(frame)
    registry = ObjectRegistry()
    engine = PerceptionEngine(camera, registry)
    engine.start()

    print("waiting for models (first run downloads weights) ...")
    engine.ready.wait(timeout=900)
    assert engine.error is None, f"engine error: {engine.error}"

    buses = engine.find_and_mark("bus", max_results=1)
    assert buses, "expected to find a bus in bus.jpg"
    print(f"  found: {buses[0].to_dict()}")

    people = engine.find_and_mark("person", max_results=4)
    assert people, "expected to find people in bus.jpg"
    print(f"  found {len(people)} person(s)")

    time.sleep(1.5)  # let a few frames of masks compute

    masked = sum(1 for o in registry.all() if o.mask is not None)
    snap = engine.snapshot(annotated=True)
    assert snap is not None, "no annotated snapshot"
    out = pathlib.Path(__file__).parent / "smoke_output.jpg"
    cv2.imwrite(str(out), snap)

    print(f"  objects: {registry.count()}, with masks: {masked}, "
          f"engine fps: {engine.fps:.1f}")
    print(f"  annotated frame saved to {out}")
    assert masked >= 1, "expected at least one SAM mask"

    engine.stop()
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
