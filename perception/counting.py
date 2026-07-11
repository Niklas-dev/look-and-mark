"""Unique-instance counting.

Per frame, detections matching a task's query are greedy-IoU matched to its
known live instances. An unmatched detection becomes a pending instance and
is counted once seen for a few frames (filters one-frame false positives).
Instances unseen for the TTL are dropped, so an object that leaves and
re-enters counts again.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass
class _Instance:
    box: tuple
    last_seen: float
    frames_seen: int = 1
    counted: bool = False


@dataclass
class CountTask:
    count_id: int
    query: str
    started_at: float
    duration: float | None                  # seconds; None = until stopped
    count: int = 0
    finished: bool = False
    finished_at: float | None = None
    instances: dict[int, _Instance] = field(default_factory=dict)
    _next_inst: int = 1

    def time_left(self, now: float | None = None) -> float | None:
        if self.duration is None:
            return None
        return max(0.0, self.started_at + self.duration - (now or time.time()))

    def to_dict(self) -> dict:
        now = time.time()
        d = {
            "count_id": self.count_id,
            "query": self.query,
            "count": self.count,
            "running": not self.finished,
            "elapsed_s": int((self.finished_at or now) - self.started_at),
        }
        if self.duration is not None:
            d["duration_s"] = int(self.duration)
            if not self.finished:
                d["time_left_s"] = int(self.time_left(now))
        return d


class CountManager:
    """Thread-safe owner of count tasks. `update()` runs on the engine thread."""

    def __init__(self, conf_min: float, debounce_frames: int, instance_ttl: float):
        self._lock = threading.Lock()
        self._tasks: dict[int, CountTask] = {}
        self._next_id = 1
        self.conf_min = conf_min
        self.debounce = debounce_frames
        self.ttl = instance_ttl

    # ---- any thread ----------------------------------------------------------

    def start(self, query: str, duration_s: float | None = None) -> CountTask:
        with self._lock:
            task = CountTask(
                count_id=self._next_id,
                query=query.lower().strip(),
                started_at=time.time(),
                duration=duration_s,
            )
            self._tasks[task.count_id] = task
            self._next_id += 1
            return task

    def stop(self, count_id: int) -> CountTask | None:
        with self._lock:
            task = self._tasks.get(count_id)
            if task and not task.finished:
                task.finished = True
                task.finished_at = time.time()
            return task

    def get(self, count_id: int) -> CountTask | None:
        with self._lock:
            return self._tasks.get(count_id)

    def snapshot(self, running_only: bool = False) -> list[dict]:
        with self._lock:
            tasks = self._tasks.values()
            return [t.to_dict() for t in tasks if not (running_only and t.finished)]

    def display_snapshot(self, finished_linger_s: float = 15.0) -> list[dict]:
        """Running tasks + tasks finished within the last few seconds (for overlay)."""
        now = time.time()
        with self._lock:
            return [
                t.to_dict() for t in self._tasks.values()
                if not t.finished or (t.finished_at and now - t.finished_at < finished_linger_s)
            ]

    def active_boxes(self) -> list[tuple]:
        """Boxes of live counted instances, for the overlay."""
        with self._lock:
            return [
                inst.box
                for t in self._tasks.values() if not t.finished
                for inst in t.instances.values() if inst.counted
            ]

    def active_queries(self) -> set[str]:
        with self._lock:
            return {t.query for t in self._tasks.values() if not t.finished}

    # ---- engine thread -------------------------------------------------------

    def update(self, detections, iou_fn, now: float | None = None) -> list[CountTask]:
        """Feed one frame's detections. Returns tasks that just finished (timer)."""
        now = now or time.time()
        just_finished: list[CountTask] = []

        with self._lock:
            for task in self._tasks.values():
                if task.finished:
                    continue
                if task.duration is not None and now >= task.started_at + task.duration:
                    task.finished = True
                    task.finished_at = now
                    task.instances.clear()
                    just_finished.append(task)
                    continue

                dets = [d for d in detections
                        if d.label == task.query and d.conf >= self.conf_min]

                # greedy IoU match: detection -> existing instance
                unmatched = []
                used: set[int] = set()
                for det in dets:
                    best_id, best_v = None, 0.30
                    for iid, inst in task.instances.items():
                        if iid in used:
                            continue
                        v = iou_fn(det.box, inst.box)
                        if v > best_v:
                            best_id, best_v = iid, v
                    if best_id is not None:
                        used.add(best_id)
                        inst = task.instances[best_id]
                        inst.box = det.box
                        inst.last_seen = now
                        inst.frames_seen += 1
                        if not inst.counted and inst.frames_seen >= self.debounce:
                            inst.counted = True
                            task.count += 1
                    else:
                        unmatched.append(det)

                for det in unmatched:
                    task.instances[task._next_inst] = _Instance(
                        box=det.box, last_seen=now)
                    task._next_inst += 1

                # drop instances that left the view
                gone = [iid for iid, inst in task.instances.items()
                        if now - inst.last_seen > self.ttl]
                for iid in gone:
                    del task.instances[iid]

        return just_finished
