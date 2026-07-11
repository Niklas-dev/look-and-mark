"""Claude agent loop. Manual tool-use loop so tool results can carry images.
Conversation history persists across turns; old images are pruned from it to
keep token costs down."""

from __future__ import annotations

import anthropic

import config
from perception.engine import PerceptionEngine, jpeg_b64
from perception.registry import ObjectRegistry
from .prompts import SYSTEM_PROMPT
from .tools import TOOLS, ToolExecutor

MAX_TOOL_ROUNDS = 12


class AgentSession:
    def __init__(self, engine: PerceptionEngine, registry: ObjectRegistry):
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self.executor = ToolExecutor(engine, registry)
        self.engine = engine
        self.messages: list[dict] = []

    # ---- public ---------------------------------------------------------------

    def handle(self, user_text: str) -> str:
        """Run one user command through Claude; returns the final text reply."""
        self._prune_old_images()

        content: list[dict] = []
        frame = self.engine.snapshot(annotated=True)
        if frame is not None:
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": jpeg_b64(frame, config.FRAME_JPEG_MAX_SIDE,
                                     config.JPEG_QUALITY),
                },
            })
        content.append({"type": "text", "text": user_text})
        self.messages.append({"role": "user", "content": content})

        final_text = ""
        for _ in range(MAX_TOOL_ROUNDS):
            response = self.client.messages.create(
                model=config.AGENT_MODEL,
                max_tokens=config.AGENT_MAX_TOKENS,
                system=[{
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }],
                tools=TOOLS,
                messages=self.messages,
            )

            # store assistant turn as plain dicts (keeps history serializable/prunable)
            assistant_content = [b.model_dump(exclude_none=True) for b in response.content]
            self.messages.append({"role": "assistant", "content": assistant_content})

            texts = [b.text for b in response.content if b.type == "text"]
            if texts:
                final_text = "\n".join(texts).strip()

            if response.stop_reason != "tool_use":
                break

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                print(f"  [tool] {block.name}({_short(block.input)})")
                blocks, is_error = self.executor.execute(block.name, dict(block.input))
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": blocks,
                    **({"is_error": True} if is_error else {}),
                })
            self.messages.append({"role": "user", "content": tool_results})
        else:
            final_text = final_text or "(stopped: too many tool rounds)"

        return final_text or "(no reply)"

    def reset(self) -> None:
        self.messages.clear()

    # ---- internals --------------------------------------------------------------

    def _prune_old_images(self) -> None:
        """Replace image blocks from previous turns with text placeholders."""
        for message in self.messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for i, block in enumerate(content):
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "image":
                    content[i] = {"type": "text",
                                  "text": "[frame from an earlier turn omitted]"}
                elif block.get("type") == "tool_result":
                    inner = block.get("content")
                    if isinstance(inner, list):
                        for j, ib in enumerate(inner):
                            if isinstance(ib, dict) and ib.get("type") == "image":
                                inner[j] = {"type": "text",
                                            "text": "[image from an earlier turn omitted]"}


def _short(obj, limit: int = 80) -> str:
    s = str(obj)
    return s if len(s) <= limit else s[: limit - 3] + "..."
