"""Tool definitions and executors bridging Claude to the perception engine.
Executors return content blocks (text/image dicts) so tool results can carry
annotated frames back for verification."""

from __future__ import annotations

import json

import config
from perception.engine import PerceptionEngine, jpeg_b64
from perception.registry import ObjectRegistry

TOOLS = [
    {
        "name": "look",
        "description": (
            "Get the current camera view (with tracking overlays) plus the list of "
            "currently marked objects. Use this whenever you need to see the scene."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "find_and_mark",
        "description": (
            "Search the live view for objects matching a short generic noun phrase "
            "(e.g. 'red mug', 'keys', 'person') and mark them with tracked overlays. "
            "Returns the new objects and an annotated frame so you can verify the "
            "right thing was marked. Scans for a few seconds before giving up. "
            "ONLY for explicit mark/find/show requests — NEVER for counting "
            "(counting requests use start_count alone, with no visual marking)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Short generic object description. No spatial language.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max instances to mark (default 3).",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "unmark",
        "description": "Remove a marked object's overlay and stop tracking it.",
        "input_schema": {
            "type": "object",
            "properties": {"object_id": {"type": "integer"}},
            "required": ["object_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect",
        "description": (
            "Get a zoomed-in crop of a marked object for a closer look "
            "(reading labels, checking details, disambiguating)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"object_id": {"type": "integer"}},
            "required": ["object_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_objects",
        "description": "List all currently marked objects (no image).",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "start_count",
        "description": (
            "Start counting unique objects matching a query as they appear in the "
            "camera view (each distinct instance counts once; if it leaves and "
            "re-enters it counts again). Runs until stopped, or for "
            "duration_seconds if given. Attribute queries like 'yellow car' work. "
            "Progress is shown live on the video overlay."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "Short generic noun phrase, e.g. 'car', 'yellow car'."},
                "duration_seconds": {
                    "type": "integer",
                    "description": "Optional. Auto-stop after this many seconds "
                                   "(e.g. 600 for '10 minutes', 3600 for 'an hour').",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "stop_count",
        "description": "Stop a running count and get its final total.",
        "input_schema": {
            "type": "object",
            "properties": {"count_id": {"type": "integer"}},
            "required": ["count_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_counts",
        "description": "Status of all counts: running (with progress/time left) and finished (with totals).",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


def _image_block(frame, max_side: int) -> dict:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": jpeg_b64(frame, max_side=max_side, quality=config.JPEG_QUALITY),
        },
    }


def _text(s: str) -> dict:
    return {"type": "text", "text": s}


class ToolExecutor:
    def __init__(self, engine: PerceptionEngine, registry: ObjectRegistry):
        self.engine = engine
        self.registry = registry

    def execute(self, name: str, args: dict) -> tuple[list[dict], bool]:
        """Returns (content_blocks, is_error)."""
        try:
            handler = getattr(self, f"_tool_{name}", None)
            if handler is None:
                return [_text(f"unknown tool: {name}")], True
            return handler(**args), False
        except Exception as e:
            return [_text(f"tool error: {type(e).__name__}: {e}")], True

    # ---- handlers ------------------------------------------------------------

    def _tool_look(self) -> list[dict]:
        frame = self.engine.snapshot(annotated=True)
        if frame is None:
            return [_text("no camera frame available yet")]
        objects = [o.to_dict() for o in self.registry.all()]
        return [
            _text(json.dumps({"marked_objects": objects}, indent=None)),
            _image_block(frame, config.FRAME_JPEG_MAX_SIDE),
        ]

    def _tool_find_and_mark(self, query: str, max_results: int = 3) -> list[dict]:
        created = self.engine.find_and_mark(query, max_results=max_results)
        if not created:
            return [_text(json.dumps({
                "found": [],
                "note": f"no '{query}' detected within {config.FIND_TIMEOUT_SECONDS}s; "
                        "try a synonym, a broader term, or call look to see the scene",
            }))]
        blocks: list[dict] = [_text(json.dumps({
            "found": [o.to_dict() for o in created],
            "note": "verify against the annotated frame below",
        }))]
        frame = self.engine.snapshot(annotated=True)
        if frame is not None:
            blocks.append(_image_block(frame, config.FRAME_JPEG_MAX_SIDE))
        return blocks

    def _tool_unmark(self, object_id: int) -> list[dict]:
        removed = self.registry.remove(int(object_id))
        return [_text(json.dumps(
            {"removed": removed, "object_id": int(object_id)}))]

    def _tool_inspect(self, object_id: int) -> list[dict]:
        obj = self.registry.get(int(object_id))
        if obj is None:
            return [_text(f"no object #{object_id}")]
        crop = self.engine.object_crop(int(object_id))
        if crop is None or crop.size == 0:
            return [_text(f"object #{object_id} exists ({obj.label}, {obj.status}) "
                          "but no crop is available right now")]
        return [
            _text(json.dumps(obj.to_dict())),
            _image_block(crop, config.CROP_JPEG_MAX_SIDE),
        ]

    def _tool_list_objects(self) -> list[dict]:
        return [_text(json.dumps(
            {"marked_objects": [o.to_dict() for o in self.registry.all()]}))]

    def _tool_start_count(self, query: str, duration_seconds: int | None = None) -> list[dict]:
        task = self.engine.counts.start(query, duration_s=duration_seconds)
        return [_text(json.dumps(task.to_dict()))]

    def _tool_stop_count(self, count_id: int) -> list[dict]:
        task = self.engine.counts.stop(int(count_id))
        if task is None:
            return [_text(f"no count #{count_id}")]
        return [_text(json.dumps(task.to_dict()))]

    def _tool_get_counts(self) -> list[dict]:
        return [_text(json.dumps({"counts": self.engine.counts.snapshot()}))]
