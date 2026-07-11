"""Camera capture thread. Holds only the latest frame, stale frames are dropped."""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np


class CaptureThread(threading.Thread):
    """Continuously reads from a webcam or video file.

    Consumers call .read() to get (seq, frame). seq increments per new frame so
    consumers can detect "no new frame yet". Video files loop forever (useful
    for testing without a webcam).
    """

    def __init__(self, source: int | str = 0, width: int = 1280, height: int = 720,
                 fps_request: int = 60):
        super().__init__(daemon=True, name="camera")
        self.source = source
        self.width = width
        self.height = height
        self.fps_request = fps_request
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts = 0.0                       # capture wall-clock time of _frame
        self._seq = 0
        self._stop = threading.Event()
        self._is_file = isinstance(source, str)
        self.fps = 0.0
        self.error: str | None = None

    def _configure(self, cap: cv2.VideoCapture) -> None:
        """Request MJPG + target fps: raw YUY2 caps many webcams at low fps."""
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps_request)

    def run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        if not self._is_file:
            self._configure(cap)
        if not cap.isOpened():
            self.error = f"could not open camera source {self.source!r}"
            return
        if not self._is_file:
            got = cap.get(cv2.CAP_PROP_FPS)
            print(f"[camera] {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                  f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {got:.0f} fps "
                  f"(requested {self.fps_request})")

        file_fps = cap.get(cv2.CAP_PROP_FPS) if self._is_file else 0
        last_t = time.perf_counter()
        smoothed = 0.0

        fail_streak = 0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                if self._is_file:  # loop video files
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                fail_streak += 1
                if fail_streak < 10:
                    time.sleep(0.05)
                    continue
                # webcam wedged -> try to reopen a few times before giving up
                cap.release()
                reopened = False
                for attempt in range(3):
                    time.sleep(0.5 * (attempt + 1))
                    cap = cv2.VideoCapture(self.source)
                    self._configure(cap)
                    if cap.isOpened() and cap.read()[0]:
                        print("[camera] reconnected")
                        reopened = True
                        fail_streak = 0
                        break
                if reopened:
                    continue
                self.error = "camera read failed (reconnect attempts exhausted)"
                break
            fail_streak = 0

            with self._lock:
                self._frame = frame
                self._ts = time.time()
                self._seq += 1

            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            if dt > 0:
                smoothed = 0.9 * smoothed + 0.1 * (1.0 / dt)
                self.fps = smoothed

            if self._is_file and file_fps > 0:
                time.sleep(1.0 / file_fps)  # play files at native speed

        cap.release()

    def read(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            if self._frame is None:
                return self._seq, None
            return self._seq, self._frame.copy()

    def latest(self) -> tuple[int, np.ndarray | None, float]:
        """Like read() but includes the frame's capture timestamp, so tracking
        state can carry capture time instead of processing time."""
        with self._lock:
            if self._frame is None:
                return self._seq, None, 0.0
            return self._seq, self._frame.copy(), self._ts

    def stop(self) -> None:
        self._stop.set()
