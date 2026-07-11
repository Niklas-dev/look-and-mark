import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent

# perception
DEVICE = "cuda"
# open-vocab detector, auto-downloads. yoloe-26*-seg detects and segments in
# one pass; yolov8*-worldv2 weights also work.
DETECTOR_WEIGHTS = os.environ.get("LM_DETECTOR", "yoloe-26m-seg.pt")
SAM_WEIGHTS = "sam2.1_s.pt"

CONF_THRESHOLD = 0.25                 # min conf to mark a new object
ASSOC_CONF = 0.10                     # min conf to keep tracking one (blur lowers conf)
IOU_MATCH_THRESHOLD = 0.30
MASK_HIDE_AFTER_S = 0.6               # hide mask if object unseen this long
MASK_STALE_FAST_S = 0.35              # hide masks older than this while moving fast
LOST_GRACE_SECONDS = 1.5
FIND_TIMEOUT_SECONDS = 4.0
MAX_TRACKED_OBJECTS = 20

# counting
COUNT_DRAW_BOXES = False
COUNT_CONF = 0.35
COUNT_DEBOUNCE_FRAMES = 3
COUNT_INSTANCE_TTL = 1.0

# performance
DET_IMGSZ = 640
DET_MAX_DET = 100
SAM_IMGSZ = 512                       # ~4x faster than 1024, masks look the same
MASK_REFRESH_IOU = 0.90               # re-segment only once the box has moved
FLOW_MAX_BRIDGE_S = 0.8               # max time flow may carry a track without a detection
MASK_EVERY_N_FRAMES = 1
MASK_FAST_SPEED = 120.0               # px/s above which mask refresh is rate limited
MASK_FAST_REFRESH_S = 0.25
MAX_CONSECUTIVE_ERRORS = 30
EXTRAPOLATE_MAX_S = 0.25

# flow tracker (perception/smooth.py)
SMOOTH_SCALE = 0.5                    # flow runs on downscaled frames
SMOOTH_MAX_AGE_S = 0.25               # renderer trusts a smooth box this long
SMOOTH_REBASE_BLEND = 0.45            # detection weight when correcting position
SMOOTH_DEADBAND_PX = 3.0              # corrections below this are detector jitter
SMOOTH_SIZE_BLEND = 0.25              # box size follows detections slowly
SMOOTH_MAX_MAD = 4.0                  # flow coherence gate, px at SMOOTH_SCALE
SMOOTH_MIN_POINTS = 6
SMOOTH_EXTRAP_MAX_S = 0.12            # coast on flow velocity at most this long
SMOOTH_COAST_TAU_S = 0.06             # coast saturation time constant

# camera
CAMERA_SOURCE = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 60                       # requested; most webcams cap lower

# agent
AGENT_MODEL = "claude-haiku-4-5"
AGENT_MAX_TOKENS = 1024
FRAME_JPEG_MAX_SIDE = 1024
CROP_JPEG_MAX_SIDE = 512
JPEG_QUALITY = 80

WINDOW_NAME = "Look & Mark"


def load_env(path: Path | None = None) -> None:
    """Minimal .env loader (KEY=VALUE lines)."""
    env_file = path or PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())
