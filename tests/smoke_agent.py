"""Full-chain smoke test: Claude Haiku -> tools -> perception. Needs ANTHROPIC_API_KEY.

Feeds bus.jpg as the "camera" and asks the agent to mark the bus.

Run:  python tests/smoke_agent.py
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import config  # noqa: E402

config.load_env()

import cv2  # noqa: E402

from perception.engine import PerceptionEngine  # noqa: E402
from perception.registry import ObjectRegistry  # noqa: E402
from smoke_perception import FakeCamera  # noqa: E402


def main() -> int:
    from ultralytics.utils import ASSETS

    frame = cv2.imread(str(ASSETS / "bus.jpg"))
    camera = FakeCamera(frame)
    registry = ObjectRegistry()
    engine = PerceptionEngine(camera, registry)
    engine.start()
    print("waiting for models ...")
    engine.ready.wait(timeout=900)
    assert engine.error is None, f"engine error: {engine.error}"

    from agent import AgentSession

    agent = AgentSession(engine, registry)
    print("asking Claude to mark the bus ...")
    reply = agent.handle("Mark the bus in the scene.")
    print(f"claude> {reply}")

    labels = {o.label for o in registry.all()}
    assert any("bus" in lbl for lbl in labels), f"no bus marked; labels={labels}"

    print("follow-up: asking how many people are visible ...")
    reply2 = agent.handle("How many people can you see? Mark them too.")
    print(f"claude> {reply2}")

    out = pathlib.Path(__file__).parent / "smoke_agent_output.jpg"
    snap = engine.snapshot(annotated=True)
    if snap is not None:
        cv2.imwrite(str(out), snap)
        print(f"annotated frame saved to {out}")

    engine.stop()
    print("AGENT SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
