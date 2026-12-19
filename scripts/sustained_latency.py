"""Median latency per 10-second window over a few minutes, per model.

The MacBook Air has no fan, so a short benchmark can hide slowdown as the chip heats up.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ppe_guard.benchmark import load_frames, power_source
from ppe_guard.config import ModelConfig
from ppe_guard.detector import Detector


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", nargs="+")
    ap.add_argument("--seconds", type=int, default=180)
    ap.add_argument("--cooldown", type=int, default=60, help="Pause between models")
    ap.add_argument("--source", default="data/datasets/ppe5/images/val")
    ap.add_argument("--tag", default="export_sustained")
    args = ap.parse_args()

    frames = load_frames(args.source, 200)
    out: dict = {"power": power_source(), "seconds": args.seconds}
    for i, weights in enumerate(args.weights):
        if i:
            time.sleep(args.cooldown)
        det = Detector(ModelConfig(weights=weights, image_size=960, conf_threshold=0.25))
        det.warmup(10)
        windows, window, n = [], [], 0
        start = time.perf_counter()
        while time.perf_counter() - start < args.seconds:
            t = time.perf_counter()
            det.predict(frames[n % len(frames)])
            window.append((time.perf_counter() - t) * 1000)
            n += 1
            if sum(window) > 10_000:
                windows.append(round(float(np.median(window)), 2))
                window = []
        out[weights] = {"frames": n, "median_ms_per_10s_window": windows}
        print(weights, windows, flush=True)
    Path(f"benchmarks/{args.tag}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
