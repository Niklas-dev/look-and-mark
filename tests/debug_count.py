"""Diagnostic: watch count instances live across slideshow cycles."""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent))

import cv2
import numpy as np

from perception.engine import PerceptionEngine
from perception.registry import ObjectRegistry
from smoke_count import SlideshowCamera

from ultralytics.utils import ASSETS

bus = cv2.imread(str(ASSETS / "bus.jpg"))
blank = np.full_like(bus, 40)
camera = SlideshowCamera([bus, blank], period_s=2.0)
registry = ObjectRegistry()
engine = PerceptionEngine(camera, registry)
engine.start()
engine.ready.wait(timeout=900)
assert engine.error is None, engine.error

task = engine.counts.start("person")
t0 = time.time()
for _ in range(20):
    time.sleep(0.5)
    with engine.counts._lock:
        t = engine.counts._tasks[task.count_id]
        insts = [(iid, i.counted, i.frames_seen, round(time.time() - i.last_seen, 2))
                 for iid, i in t.instances.items()]
    idx = int((time.time() - camera._t0) / camera.period) % 2
    scene = "BUS " if idx == 0 else "dark"
    print(f"t={time.time()-t0:4.1f} scene={scene} count={t.count} "
          f"instances={insts}")
engine.counts.stop(task.count_id)
print("final:", engine.counts.get(task.count_id).count)
engine.stop()
