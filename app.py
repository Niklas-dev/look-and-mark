"""Look & Mark: realtime vision agent.

Usage:
    python app.py                     # webcam 0 + Claude agent
    python app.py --source video.mp4  # run against a video file
    python app.py --no-agent          # perception only (no API key needed)

Console commands:
    anything else        -> sent to the Claude agent
    /find <query>        -> direct detector query, no LLM
    /unmark <id> | /unmark all
    /objects             -> list marked objects
    /count <query> [minutes]   -> start counting unique objects (e.g. /count car 10)
    /stopcount <id>      -> stop a running count
    /counts              -> show all counts
    /reset               -> clear agent conversation history
    /quit                -> exit (or press q in the video window)
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import config

config.load_env()

import cv2  # noqa: E402

from perception import (CaptureThread, ObjectRegistry, PerceptionEngine,  # noqa: E402
                        SmoothTracker)


def display_loop(engine: PerceptionEngine, camera: CaptureThread,
                 smooth: SmoothTracker, stop: threading.Event) -> None:
    """Single thread owns all cv2 GUI calls, renders at camera rate."""
    cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
    last_seq = -1
    while not stop.is_set():
        seq, _ = camera.read()
        if seq != last_seq:
            last_seq = seq
            # let the flow tracker finish this frame so the overlay matches
            # the frame being shown, not the previous one
            deadline = time.perf_counter() + 0.012
            while smooth.processed_seq < seq and time.perf_counter() < deadline:
                time.sleep(0.001)
            frame = engine.snapshot(annotated=True)
            if frame is not None:
                cv2.imshow(config.WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            stop.set()
            break
    cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="Look & Mark vision agent")
    parser.add_argument("--source", default=str(config.CAMERA_SOURCE),
                        help="webcam index (0,1,..) or video file path")
    parser.add_argument("--no-agent", action="store_true",
                        help="perception only; skip Claude (no API key needed)")
    parser.add_argument("--no-show", action="store_true",
                        help="headless: no video window")
    args = parser.parse_args()

    source: int | str = int(args.source) if args.source.isdigit() else args.source

    print("[app] starting camera ...")
    camera = CaptureThread(source, config.CAMERA_WIDTH, config.CAMERA_HEIGHT,
                           fps_request=config.CAMERA_FPS)
    camera.start()

    registry = ObjectRegistry(config.MAX_TRACKED_OBJECTS)
    engine = PerceptionEngine(camera, registry)
    engine.start()
    print("[app] loading models (first run downloads weights) ...")
    engine.ready.wait(timeout=600)
    if engine.error:
        print(f"[app] engine failed: {engine.error}")
        return 1

    deadline = time.time() + 10
    while camera.read()[1] is None and camera.error is None and time.time() < deadline:
        time.sleep(0.1)
    if camera.error:
        print(f"[app] camera failed: {camera.error}")
        print("      tip: pass --source 1 (other webcam) or --source video.mp4")
        return 1

    smooth = SmoothTracker(camera, registry)
    smooth.start()

    stop = threading.Event()
    if not args.no_show:
        threading.Thread(target=display_loop, args=(engine, camera, smooth, stop),
                         daemon=True, name="display").start()

    agent = None
    if not args.no_agent:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("[app] ANTHROPIC_API_KEY not set (put it in .env), agent disabled")
        else:
            from agent import AgentSession
            agent = AgentSession(engine, registry)
            print(f"[app] agent ready ({config.AGENT_MODEL})")

    print("\nLook & Mark ready. Type a request (or /help). Press q in the window to quit.\n")

    try:
        while not stop.is_set():
            try:
                line = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue

            if line in ("/quit", "/exit"):
                break
            elif line == "/help":
                print(__doc__)
            elif line == "/objects":
                objs = registry.all()
                if not objs:
                    print("  (nothing marked)")
                for o in objs:
                    print(f"  #{o.object_id} {o.label} [{o.status}] conf={o.confidence:.2f}")
            elif line.startswith("/unmark"):
                arg = line.removeprefix("/unmark").strip()
                if arg == "all":
                    registry.clear()
                    print("  cleared all")
                elif arg.isdigit():
                    print("  removed" if registry.remove(int(arg)) else "  no such id")
                else:
                    print("  usage: /unmark <id> | /unmark all")
            elif line.startswith("/find"):
                query = line.removeprefix("/find").strip()
                if not query:
                    print("  usage: /find <query>")
                    continue
                print(f"  scanning for '{query}' ...")
                found = engine.find_and_mark(query)
                if found:
                    for o in found:
                        print(f"  marked #{o.object_id} {o.label} conf={o.confidence:.2f}")
                else:
                    print("  nothing found")
            elif line.startswith("/count"):
                # /count <query> [minutes]   e.g.  /count yellow car 10
                parts = line.removeprefix("/count").strip().rsplit(" ", 1)
                if not parts or not parts[0]:
                    print("  usage: /count <query> [minutes]")
                    continue
                if len(parts) == 2 and parts[1].replace(".", "", 1).isdigit():
                    query, minutes = parts[0], float(parts[1])
                    task = engine.counts.start(query, duration_s=minutes * 60)
                    print(f"  count #{task.count_id}: '{task.query}' for {minutes:g} min")
                else:
                    query = line.removeprefix("/count").strip()
                    task = engine.counts.start(query)
                    print(f"  count #{task.count_id}: '{task.query}' until /stopcount {task.count_id}")
            elif line.startswith("/stopcount"):
                arg = line.removeprefix("/stopcount").strip()
                if arg.isdigit() and (t := engine.counts.stop(int(arg))):
                    print(f"  count #{t.count_id} '{t.query}' final: {t.count}")
                else:
                    print("  usage: /stopcount <id>   (see /counts)")
            elif line == "/counts":
                counts = engine.counts.snapshot()
                if not counts:
                    print("  (no counts)")
                for c in counts:
                    state = "running" if c["running"] else "done"
                    print(f"  #{c['count_id']} '{c['query']}': {c['count']} [{state}]")
            elif line == "/reset":
                if agent:
                    agent.reset()
                print("  agent history cleared")
            elif agent is None:
                print("  agent disabled; use /find, /unmark, /objects, or restart with an API key")
            else:
                try:
                    reply = agent.handle(line)
                    print(f"claude> {reply}")
                except Exception as e:
                    print(f"  agent error: {type(e).__name__}: {e}")
    finally:
        stop.set()
        smooth.stop()
        engine.stop()
        camera.stop()
        time.sleep(0.3)

    return 0


if __name__ == "__main__":
    sys.exit(main())
