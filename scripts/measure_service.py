"""What does serving cost? Run the real service and connect 0, 1 or 3 WebSocket viewers.

For each setting: processing time per frame, the share of captured frames dropped, frame age
when published (capture -> snapshot) and when RECEIVED by a viewer (adds JPEG transfer and the
browser-side queue), and the frame rate each viewer actually gets.

The 120 FPS run replays the clip faster than the model can process it, to show the one-slot
mailbox at work: frames are dropped, but their age stays bounded.
"""

import argparse
import asyncio
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import websockets


def make_fast_copy(src: str, fps: float, out: str) -> str:
    cap = cv2.VideoCapture(src)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    writer.release()
    return out


async def viewer(port: int, seconds: float, ages: list, counts: list) -> None:
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=2**24) as ws:
        end = time.time() + seconds
        frames, captured = 0, None
        while time.time() < end:
            msg = await ws.recv()
            if isinstance(msg, str):
                meta = json.loads(msg)
                captured = meta.get("captured_wall") if meta["type"] == "frame" else None
            elif captured is not None:  # the JPEG that belongs to the last metadata
                ages.append((time.time() - captured) * 1000)
                frames += 1
                await ws.send("ack")      # like the dashboard: ready for the next frame
        counts.append(frames / seconds)


def get(port: int, path: str) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
        return json.loads(r.read())


async def measure(port: int, clients: int, seconds: float) -> dict:
    before = get(port, "/api/stats")
    started = time.monotonic()
    ages, counts = [], []
    if clients:
        await asyncio.gather(*(viewer(port, seconds, ages, counts) for _ in range(clients)))
    else:
        await asyncio.sleep(seconds)
    after = get(port, "/api/stats")
    elapsed = time.monotonic() - started  # includes connecting, so not exactly `seconds`
    captured = after["frames_captured"] - before["frames_captured"]
    dropped = after["frames_dropped"] - before["frames_dropped"]
    return {
        "viewers": clients,
        "processing_ms_p50": after["processing_ms"]["p50_ms"],
        "processing_ms_p95": after["processing_ms"]["p95_ms"],
        "processed_fps": round((captured - dropped) / elapsed, 1),
        "drop_rate": round(dropped / max(captured, 1), 3),
        "age_published_ms_p50": after["frame_age_ms"]["p50_ms"],
        "age_published_ms_p95": after["frame_age_ms"]["p95_ms"],
        "age_received_ms_p50": round(float(np.percentile(ages, 50)), 1) if ages else None,
        "age_received_ms_p95": round(float(np.percentile(ages, 95)), 1) if ages else None,
        "viewer_fps": round(float(np.mean(counts)), 1) if counts else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/videos/test_pan.mp4")
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--tag", default="service_load")
    args = ap.parse_args()

    fast = make_fast_copy(args.source, 120.0, "outputs/test_pan_120fps.mp4")
    power = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
    battery = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    report = {
        "seconds": args.seconds,
        "power": "battery" if "Battery Power" in battery else "AC",
        "low_power_mode": any(
            line.split()[-1] == "1" for line in power.splitlines() if "lowpowermode" in line
        ),
        "runs": [],
    }
    print(report)
    for source, fps in ((args.source, 30), (fast, 120)):
        server = subprocess.Popen(
            [sys.executable, "-m", "ppe_guard.cli", "serve", "-c", "configs/ppe.yaml",
             "-s", source, "--port", str(args.port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(120):  # wait for model load + warm-up
                try:
                    if get(args.port, "/health")["frames_processed"] > 30:
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            for clients in (0, 1, 3):
                row = {"source_fps": fps, **asyncio.run(measure(args.port, clients, args.seconds))}
                report["runs"].append(row)
                print(row, flush=True)
        finally:
            server.terminate()
            server.wait(timeout=10)
    Path(f"benchmarks/{args.tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
