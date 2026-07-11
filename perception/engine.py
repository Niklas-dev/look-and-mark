"""Perception engine: the GPU loop.

Owns the open-vocabulary detector and SAM. Per newest camera frame: detect
the active labels, associate detections with tracked objects, resolve pending
find_and_mark() requests, refresh masks. All GPU work stays on this thread;
other threads use find_and_mark() and the registry.
"""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

import config
from .camera import CaptureThread
from .counting import CountManager
from .registry import ObjectRegistry, TrackedObject
from .render import draw_overlay
from .smooth import object_feature_mask


# ---------------------------------------------------------------- helpers ----

def iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def jpeg_b64(frame: np.ndarray, max_side: int = 1024, quality: int = 80) -> str:
    """Downscale + JPEG-encode a frame to base64 for the Claude API."""
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.standard_b64encode(buf.tobytes()).decode("ascii")


@dataclass
class _Detection:
    label: str
    box: tuple[float, float, float, float]
    conf: float
    claimed: bool = False
    mask_data: object = None    # torch (H,W) mask at frame res (YOLOE -seg models)


@dataclass
class _FindRequest:
    query: str
    max_results: int
    deadline: float
    event: threading.Event = field(default_factory=threading.Event)
    results: list[TrackedObject] = field(default_factory=list)
    error: str | None = None


# ----------------------------------------------------------------- engine ----

class PerceptionEngine(threading.Thread):
    def __init__(self, camera: CaptureThread, registry: ObjectRegistry):
        super().__init__(daemon=True, name="perception")
        self.camera = camera
        self.registry = registry
        self._stop = threading.Event()
        self.ready = threading.Event()          # set once models are loaded
        self.error: str | None = None

        self._req_lock = threading.Lock()
        self._find_requests: list[_FindRequest] = []

        self.counts = CountManager(
            conf_min=config.COUNT_CONF,
            debounce_frames=config.COUNT_DEBOUNCE_FRAMES,
            instance_ttl=config.COUNT_INSTANCE_TTL,
        )

        self.fps = 0.0
        self.det_ms = 0.0                       # detector latency (EMA)
        self.sam_ms = 0.0                       # SAM latency when it runs (EMA)
        self._current_classes: tuple[str, ...] = ()
        self._consec_errors = 0
        self._prev_gray: np.ndarray | None = None   # for optical-flow bridging

    # ---- public API (any thread) --------------------------------------------

    def find_and_mark(self, query: str, max_results: int = 3,
                      timeout: float | None = None) -> list[TrackedObject]:
        """Blocking: scan upcoming frames for `query`, mark matches, return them."""
        if self.error:
            raise RuntimeError(f"perception engine is down: {self.error}")
        timeout = timeout or config.FIND_TIMEOUT_SECONDS
        req = _FindRequest(
            query=query.lower().strip(),
            max_results=max(1, min(max_results, 8)),
            deadline=time.time() + timeout,
        )
        with self._req_lock:
            self._find_requests.append(req)
        if not req.event.wait(timeout + 2.0):
            self._finish(req)  # engine stalled or died mid-request
            if self.error:
                raise RuntimeError(f"perception engine is down: {self.error}")
        if req.error:
            raise RuntimeError(req.error)
        return req.results

    def snapshot(self, annotated: bool = True) -> np.ndarray | None:
        """Render the current camera frame with overlays, on demand. Cheap
        (CPU only), called from the display thread and agent tools."""
        _, frame = self.camera.read()
        if frame is None:
            return None
        if not annotated:
            return frame

        labels = self.registry.active_labels() | self.counts.active_queries()
        header = (f"cam {self.camera.fps:4.1f} | engine {self.fps:4.1f} | "
                  f"det {self.det_ms:.0f}ms sam {self.sam_ms:.0f}ms")
        header += f" | looking for: {', '.join(sorted(labels))}" if labels else " | idle"
        return draw_overlay(
            frame,
            self.registry.all(),
            header,
            counts=self.counts.display_snapshot(),
            count_boxes=self.counts.active_boxes() if config.COUNT_DRAW_BOXES else None,
        )

    def object_crop(self, object_id: int, pad: float = 0.35) -> np.ndarray | None:
        """Padded crop of a tracked object from the latest annotated frame."""
        obj = self.registry.get(object_id)
        frame = self.snapshot(annotated=True)
        if obj is None or frame is None:
            return None
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = obj.box
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    def stop(self) -> None:
        self._stop.set()

    # ---- engine thread -------------------------------------------------------

    def run(self) -> None:
        try:
            self._run_loop()
        except Exception as e:  # surface fatal errors instead of dying silently
            self.error = f"{type(e).__name__}: {e}"
            self.ready.set()
            self._fail_pending(self.error)
            raise

    def _run_loop(self) -> None:
        import torch
        from ultralytics import SAM, YOLO

        device = config.DEVICE if torch.cuda.is_available() else "cpu"
        self._quantize = 16 if device != "cpu" else None  # FP16 on GPU
        if device == "cpu":
            print("[engine] WARNING: CUDA not available, running on CPU (slow)")
        # don't enable cudnn.benchmark, it caused a ~57s autotune stall on
        # first inference here

        print(f"[engine] loading {config.DETECTOR_WEIGHTS} + {config.SAM_WEIGHTS} on {device} ...")
        self._is_yoloe = "yoloe" in config.DETECTOR_WEIGHTS.lower()
        if self._is_yoloe:
            from ultralytics import YOLOE
            from ultralytics.utils import ops as _uops

            # ultralytics 8.4.91: retina_masks + fp16 crashes in
            # process_mask_native (Half x float matmul), cast both sides
            if not getattr(_uops.process_mask_native, "_lm_patched", False):
                _orig_pmn = _uops.process_mask_native

                def _pmn_fp16_safe(protos, masks_in, bboxes, shape):
                    return _orig_pmn(protos.float(), masks_in.float(), bboxes, shape)

                _pmn_fp16_safe._lm_patched = True
                _uops.process_mask_native = _pmn_fp16_safe

            detector = YOLOE(config.DETECTOR_WEIGHTS)
        else:
            detector = YOLO(config.DETECTOR_WEIGHTS)
        sam = SAM(config.SAM_WEIGHTS)
        detector.to(device)
        sam.to(device)

        # warm up on a real camera frame with production arguments so the
        # first-shape/kernel latency is paid before ready
        warm = None
        deadline = time.time() + 30
        while warm is None and time.time() < deadline and not self._stop.is_set():
            _, warm = self.camera.read()
            if warm is None:
                time.sleep(0.05)
        if warm is None:
            warm = np.zeros((480, 640, 3), dtype=np.uint8)
        if self._is_yoloe:
            # build + cache the MobileCLIP text encoder now (first encode pays
            # ~5s of kernel init), then pop it out of _modules so the
            # predictor's model.half() can't touch it; get_text_pe still finds
            # it via plain attribute lookup
            m = detector.model
            m.get_text_pe(["warmup"], cache_clip_model=True)
            clip = m._modules.pop("clip_model", None)
            if clip is not None:
                m.__dict__["clip_model"] = clip
            m.get_text_pe(["warmup"], cache_clip_model=True)  # re-warm post-config
        self._set_classes(detector, ["warmup"])
        # conf~0 + max_det=1 forces at least one detection so the mask decode
        # path warms up too (it only runs when a detection exists)
        detector.predict(warm, conf=0.001, max_det=1, imgsz=config.DET_IMGSZ,
                         verbose=False, quantize=self._quantize,
                         retina_masks=self._is_yoloe)
        h, w = warm.shape[:2]
        sam(warm, bboxes=[[w // 4, h // 4, w // 2, h // 2]],
            imgsz=config.SAM_IMGSZ, verbose=False, quantize=self._quantize)
        self._current_classes = ("warmup",)
        print("[engine] models ready")
        self.ready.set()

        last_seq = -1
        frame_i = 0
        last_t = time.perf_counter()

        has_ts = hasattr(self.camera, "latest")
        while not self._stop.is_set():
            if has_ts:
                seq, frame, frame_ts = self.camera.latest()
            else:  # test fakes: capture time ~= now
                seq, frame = self.camera.read()
                frame_ts = time.time()
            if frame is None or seq == last_seq:
                time.sleep(0.003)
                continue
            last_seq = seq
            frame_i += 1

            with self._req_lock:
                pending = list(self._find_requests)

            labels = (self.registry.active_labels()
                      | {r.query for r in pending}
                      | self.counts.active_queries())

            try:
                if labels:
                    self._process_frame(detector, sam, frame, frame_ts,
                                        frame_i, labels, pending)
                else:
                    # nothing to look for; expire stale find requests defensively
                    self._resolve_finds(pending, [])
                self._consec_errors = 0
            except Exception as e:
                # transient inference errors must not kill the loop
                self._consec_errors += 1
                print(f"[engine] frame error ({self._consec_errors}): "
                      f"{type(e).__name__}: {e}")
                if self._consec_errors > config.MAX_CONSECUTIVE_ERRORS:
                    raise  # persistent failure -> surface via self.error

            # loop-rate bookkeeping (rendering happens on the display thread)
            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            if dt > 0:
                self.fps = 0.85 * self.fps + 0.15 * (1.0 / dt)

    # ---- per-frame steps -----------------------------------------------------

    def _set_classes(self, detector, names: list[str]) -> None:
        """Set the open-vocabulary class list.

        fp16 predicts call model.half(), which also halves the cached text
        encoder whose LayerNorm needs fp32, so re-float it before encoding.
        """
        clip_m = getattr(getattr(detector, "model", None), "clip_model", None)
        if clip_m is not None:
            clip_m.float()
        if self._is_yoloe:
            # the head's text projection only runs in get_text_pe, keep fp32
            head = detector.model.model[-1]
            if hasattr(head, "reprta") and head.reprta is not None:
                head.reprta.float()
            # cache_clip_model=True matters: the yoloe default reloads
            # MobileCLIP from disk on every class change (seconds of stall).
            # yoloe also doesn't cast embeddings at predict time, so match
            # the model dtype/device here.
            pe = detector.model.get_text_pe(names, cache_clip_model=True)
            p = next(detector.model.parameters())
            detector.set_classes(names, pe.to(device=p.device, dtype=p.dtype))
        else:
            detector.set_classes(names)
        self._current_classes = tuple(names)

    def _detect(self, detector, frame: np.ndarray):
        """One detector pass at the low threshold; weak blurry detections
        still keep existing tracks alive, new marks filter stronger."""
        # ultralytics persists predictor args across calls, so every arg any
        # call ever set (e.g. warmup's max_det=1) has to be re-passed here
        return detector.predict(
            frame, conf=config.ASSOC_CONF, imgsz=config.DET_IMGSZ,
            max_det=config.DET_MAX_DET,
            verbose=False, quantize=self._quantize,
            retina_masks=self._is_yoloe)[0]

    def _process_frame(self, detector, sam, frame: np.ndarray, frame_ts: float,
                       frame_i: int, labels: set[str],
                       pending: list[_FindRequest]) -> None:
        classes = tuple(sorted(labels))
        if classes != self._current_classes:
            self._set_classes(detector, list(classes))

        t0 = time.perf_counter()
        result = self._detect(detector, frame)
        self.det_ms = 0.8 * self.det_ms + 0.2 * (time.perf_counter() - t0) * 1000

        detections: list[_Detection] = []
        names = result.names
        if result.boxes is not None:
            det_masks = result.masks.data if getattr(result, "masks", None) is not None else None
            for i, (box, conf, cls) in enumerate(zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
                result.boxes.cls.cpu().numpy(),
            )):
                detections.append(_Detection(
                    label=str(names[int(cls)]),
                    box=tuple(float(v) for v in box),
                    conf=float(conf),
                    mask_data=det_masks[i] if det_masks is not None else None,
                ))

        unmatched = self._associate(detections, frame_ts)
        unmatched = self._flow_bridge(unmatched, frame, frame_ts)
        self._settle_unmatched(unmatched, detections, frame_ts)
        self._resolve_finds(pending, detections)

        # counting sees every detection, marked objects still count
        for task in self.counts.update(detections, iou, now=frame_ts):
            print(f"\n[count #{task.count_id}] '{task.query}' finished, "
                  f"total: {task.count}")

        if frame_i % max(1, config.MASK_EVERY_N_FRAMES) == 0:
            self._update_masks(sam, frame, frame_ts)

    def _associate(self, detections: list[_Detection], now: float) -> list[TrackedObject]:
        """Greedy match detections to tracked objects, returns the unmatched
        objects. `now` is the frame capture timestamp so velocities and
        last_seen compensate for inference latency."""
        objects = self.registry.all()

        # pass 1: best IoU against the object's velocity-predicted position
        unmatched: list[TrackedObject] = []
        for obj in sorted(objects, key=lambda o: o.status != "tracked"):
            pred = self._predicted_box(obj, now)
            best, best_iou = None, config.IOU_MATCH_THRESHOLD
            for det in detections:
                if det.claimed or det.label != obj.label:
                    continue
                v = iou(pred, det.box)
                if v > best_iou:
                    best, best_iou = det, v
            if best is not None:
                best.claimed = True
                self._apply_match(obj, best, now)
            else:
                unmatched.append(obj)

        # pass 2: distance-gated rescue. A fast object can jump further than
        # its own size between engine updates (IoU 0), take the nearest
        # same-label detection within a speed-scaled radius
        for obj in unmatched[:]:
            px1, py1, px2, py2 = self._predicted_box(obj, now)
            pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
            diag = ((px2 - px1) ** 2 + (py2 - py1) ** 2) ** 0.5
            speed = (obj.vx ** 2 + obj.vy ** 2) ** 0.5
            gap = min(now - obj.last_seen, 1.0)
            gate = 1.5 * diag + speed * gap + 60.0

            best, best_d = None, gate
            for det in detections:
                if det.claimed or det.label != obj.label:
                    continue
                dcx = (det.box[0] + det.box[2]) / 2
                dcy = (det.box[1] + det.box[3]) / 2
                d = ((dcx - pcx) ** 2 + (dcy - pcy) ** 2) ** 0.5
                if d < best_d:
                    best, best_d = det, d
            if best is not None:
                best.claimed = True
                self._apply_match(obj, best, now)
                unmatched.remove(obj)

        return unmatched

    def _flow_bridge(self, objects: list[TrackedObject], frame: np.ndarray,
                     now: float) -> list[TrackedObject]:
        """Carry detection-less tracks with optical flow (survives the motion
        blur that blinds the detector). Bounded by FLOW_MAX_BRIDGE_S without a
        real detection so flow can't drift onto background forever. Returns
        objects flow couldn't carry."""
        scale = 0.5
        gray = cv2.cvtColor(
            cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY)
        prev, self._prev_gray = self._prev_gray, gray
        if prev is None or prev.shape != gray.shape or not objects:
            return objects

        gh, gw = gray.shape[:2]
        h, w = frame.shape[:2]
        remaining: list[TrackedObject] = []

        for obj in objects:
            if obj.status != "tracked" or now - obj.last_det > config.FLOW_MAX_BRIDGE_S:
                remaining.append(obj)
                continue

            # the camera-rate flow tracker already carried this object, adopt
            # its result instead of duplicating the LK work here
            if obj.smooth_box is not None and abs(now - obj.smooth_ts) < 0.15:
                b = obj.smooth_box
                obj.box = (max(0, int(b[0])), max(0, int(b[1])),
                           min(w, int(b[2])), min(h, int(b[3])))
                obj.vx, obj.vy = obj.smooth_vx, obj.smooth_vy
                obj.last_seen = max(obj.last_seen, obj.smooth_ts)
                continue

            x1 = max(0, int(obj.box[0] * scale))
            y1 = max(0, int(obj.box[1] * scale))
            x2 = min(gw, int(obj.box[2] * scale))
            y2 = min(gh, int(obj.box[3] * scale))
            if x2 - x1 < 8 or y2 - y1 < 8:
                remaining.append(obj)
                continue

            # limit features to the object's own pixels; box-wide features
            # mostly hit static background and the median reads as no motion
            roi = np.zeros_like(prev)
            roi[y1:y2, x1:x2] = object_feature_mask(obj, x2 - x1, y2 - y1)
            pts = cv2.goodFeaturesToTrack(prev, maxCorners=40, qualityLevel=0.01,
                                          minDistance=4, mask=roi)
            if pts is None or len(pts) < 6:
                remaining.append(obj)
                continue

            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                prev, gray, pts, None, winSize=(21, 21), maxLevel=3)
            good = st.ravel() == 1
            if good.sum() < 6:
                remaining.append(obj)
                continue

            deltas = (nxt[good] - pts[good]).reshape(-1, 2)
            dx, dy = np.median(deltas, axis=0)
            spread = np.median(np.abs(deltas - [dx, dy]), axis=0)
            if spread.max() > 6.0:  # incoherent flow, probably occlusion
                remaining.append(obj)
                continue

            dx, dy = float(dx) / scale, float(dy) / scale
            bx1, by1, bx2, by2 = obj.box
            nx1 = max(0, min(int(bx1 + dx), w - 2))
            ny1 = max(0, min(int(by1 + dy), h - 2))
            nx2 = max(nx1 + 1, min(int(bx2 + dx), w))
            ny2 = max(ny1 + 1, min(int(by2 + dy), h))

            dt = now - obj.last_seen
            if 0.0 < dt < 0.5:
                obj.vx = 0.35 * obj.vx + 0.65 * (dx / dt)
                obj.vy = 0.35 * obj.vy + 0.65 * (dy / dt)
            obj.box = (nx1, ny1, nx2, ny2)
            obj.last_seen = now  # flow counts as evidence, bounded by last_det

        return remaining

    def _settle_unmatched(self, unmatched: list[TrackedObject],
                          detections: list[_Detection], now: float) -> None:
        # past the grace period, re-acquire anywhere in frame or flag lost
        for obj in unmatched:
            if now - obj.last_seen <= config.LOST_GRACE_SECONDS:
                continue  # brief miss, keep status
            candidates = [d for d in detections if not d.claimed and d.label == obj.label]
            if candidates:
                best = max(candidates, key=lambda d: d.conf)
                best.claimed = True
                obj.vx = obj.vy = 0.0  # stale velocity after a gap
                self._apply_match(obj, best, now)
            else:
                obj.status = "lost"
                obj.mask = None
                obj.mask_box = None
                obj.smooth_box = None
                obj.vx = obj.vy = 0.0

    @staticmethod
    def _predicted_box(obj: TrackedObject, now: float) -> tuple:
        dt = min(max(now - obj.last_seen, 0.0), 0.5)
        if dt <= 0 or (abs(obj.vx) < 1 and abs(obj.vy) < 1):
            return obj.box
        x1, y1, x2, y2 = obj.box
        dx, dy = obj.vx * dt, obj.vy * dt
        return (x1 + dx, y1 + dy, x2 + dx, y2 + dy)

    @staticmethod
    def _apply_match(obj: TrackedObject, det: _Detection, now: float) -> None:
        """Update box + smoothed center velocity from a matched detection."""
        dt = now - obj.last_seen
        if 0.0 < dt < 0.5:
            ox = (obj.box[0] + obj.box[2]) / 2
            oy = (obj.box[1] + obj.box[3]) / 2
            nx = (det.box[0] + det.box[2]) / 2
            ny = (det.box[1] + det.box[3]) / 2
            obj.vx = 0.35 * obj.vx + 0.65 * (nx - ox) / dt
            obj.vy = 0.35 * obj.vy + 0.65 * (ny - oy) / dt
        elif dt >= 0.5:
            obj.vx = obj.vy = 0.0  # gap too long, old velocity is meaningless
        obj.box = tuple(int(v) for v in det.box)
        obj.confidence = det.conf
        obj.status = "tracked"
        obj.last_seen = now
        obj.last_det = now

        # adopt the detector's own mask (-seg models) when there's no mask
        # yet, the current one is coarse, or the object is moving fast enough
        # that a fresh rough mask beats a stale crisp one
        if det.mask_data is not None:
            speed = (obj.vx ** 2 + obj.vy ** 2) ** 0.5
            if obj.mask is None or obj.mask_coarse or speed > config.MASK_FAST_SPEED:
                m = det.mask_data
                obj.mask = (m.cpu().numpy() if hasattr(m, "cpu") else np.asarray(m)) > 0.5
                obj.mask_box = obj.box
                obj.mask_t = now
                obj.mask_coarse = True

    def _resolve_finds(self, pending: list[_FindRequest],
                       detections: list[_Detection]) -> None:
        now = time.time()
        for req in pending:
            if req.event.is_set():
                continue
            candidates = sorted(
                (d for d in detections if not d.claimed and d.label == req.query
                 and d.conf >= config.CONF_THRESHOLD),
                key=lambda d: d.conf, reverse=True,
            )[: req.max_results]

            if candidates:
                for det in candidates:
                    if self.registry.full:
                        req.error = (f"registry full ({self.registry.max_objects} objects), "
                                     "unmark something first")
                        break
                    det.claimed = True
                    obj = self.registry.add(
                        req.query, tuple(int(v) for v in det.box), det.conf)
                    req.results.append(obj)
                self._finish(req)
            elif now > req.deadline:
                self._finish(req)  # timed out -> empty results

    def _finish(self, req: _FindRequest) -> None:
        with self._req_lock:
            if req in self._find_requests:
                self._find_requests.remove(req)
        req.event.set()

    def _fail_pending(self, message: str) -> None:
        with self._req_lock:
            pending, self._find_requests = self._find_requests, []
        for req in pending:
            req.error = message
            req.event.set()

    def _update_masks(self, sam, frame: np.ndarray, frame_ts: float) -> None:
        """Motion-gated segmentation: SAM only runs for objects whose box
        moved since the last segmentation or that have no mask yet."""
        tracked = [o for o in self.registry.all() if o.status == "tracked"]
        now = time.time()

        def needs_mask(o: TrackedObject) -> bool:
            # don't segment a box that isn't anchored by a fresh detection;
            # during blur dropout it's flow-carried and full of background
            if now - o.last_det > 0.35:
                return False
            if o.mask is None or o.mask_box is None:
                return True
            # include flow velocity, detection velocity is stale during blur
            speed = max((o.vx * o.vx + o.vy * o.vy) ** 0.5,
                        (o.smooth_vx ** 2 + o.smooth_vy ** 2) ** 0.5)
            if o.mask_coarse:
                # rough detector mask in place, re-crisp once movement settles
                return speed <= config.MASK_FAST_SPEED
            if iou(o.box, o.mask_box) >= config.MASK_REFRESH_IOU:
                return False  # hasn't moved, mask still valid
            if speed > config.MASK_FAST_SPEED:
                if self._is_yoloe:
                    return False  # per-frame detector masks cover fast movers
                return now - o.mask_t > config.MASK_FAST_REFRESH_S
            return True

        stale = [o for o in tracked if needs_mask(o)]
        if not stale:
            return

        t0 = time.perf_counter()
        boxes = [list(o.box) for o in stale]
        result = sam(frame, bboxes=boxes, imgsz=config.SAM_IMGSZ,
                     verbose=False, quantize=self._quantize)[0]
        self.sam_ms = 0.8 * self.sam_ms + 0.2 * (time.perf_counter() - t0) * 1000

        if result.masks is None:
            return
        masks = result.masks.data.cpu().numpy()  # (N, h, w)
        h, w = frame.shape[:2]
        for obj, mask in zip(stale, masks):
            m = mask.astype(np.uint8)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            obj.mask = m.astype(bool)
            obj.mask_box = obj.box
            obj.mask_t = now
            obj.mask_coarse = False

            # refit the box to the mask: weak-vocabulary detections come with
            # sloppy boxes, the mask knows the object's actual extent.
            # Sanity-gated so a bad mask can't hijack the track.
            x, y, bw, bh = cv2.boundingRect(m)
            if bw >= 8 and bh >= 8:
                new_box = (float(x), float(y), float(x + bw), float(y + bh))
                ow, oh = obj.box[2] - obj.box[0], obj.box[3] - obj.box[1]
                area_ratio = (bw * bh) / max(1.0, ow * oh)
                if iou(new_box, obj.box) >= 0.25 and 0.35 <= area_ratio <= 2.5:
                    obj.box = tuple(int(v) for v in new_box)
                    obj.mask_box = obj.box
                    obj.last_det = frame_ts   # flow tracker rebases onto this
                    obj.last_seen = max(obj.last_seen, frame_ts)
