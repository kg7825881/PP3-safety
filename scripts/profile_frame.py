"""Where does one frame's time go? Decode, detector stages, tracking + rules, drawing, JPEG.

Runs single-threaded on every frame of a video (no dropping), so stages are measured alone.
In Docker:
  docker run --rm -v "$PWD/weights:/app/weights:ro" -v "$PWD/data/videos:/videos:ro" \
    -v "$PWD/scripts:/app/scripts:ro" --entrypoint python ppe-guard scripts/profile_frame.py
"""

import argparse
import json
import time

import cv2
import numpy as np

from ppe_guard.config import load_config
from ppe_guard.monitor import Monitor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-c", "--config", default="configs/docker.yaml")
    ap.add_argument("-s", "--source", default="/videos/test_pan.mp4")
    ap.add_argument("-w", "--weights", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--frames", type=int, default=150)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.weights:
        cfg.model.weights = args.weights
    if args.threads:
        cfg.model.threads = args.threads
    monitor = Monitor(cfg)
    monitor.detector.warmup(5)
    cap = cv2.VideoCapture(args.source)
    t = {k: [] for k in ("decode", "preprocess", "model", "nms_decode", "rules", "draw", "jpeg")}
    for i in range(args.frames):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        t1 = time.perf_counter()
        out = monitor.process(frame, i, i / 30, annotate=True)
        t2 = time.perf_counter()
        cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        t3 = time.perf_counter()
        r = monitor.last_timings
        t["decode"].append((t1 - t0) * 1000)
        t["preprocess"].append(r.preprocess_ms)
        t["model"].append(r.inference_ms)
        t["nms_decode"].append(r.postprocess_ms)
        t["rules"].append(out.logic_ms)
        t["draw"].append((t2 - t1) * 1000 - out.model_ms - out.logic_ms)
        t["jpeg"].append((t3 - t2) * 1000)
    row = {k: round(float(np.median(v)), 1) for k, v in t.items()}
    row["total_p50"] = round(sum(row.values()), 1)
    print(json.dumps({"weights": cfg.model.weights, "threads": cfg.model.threads, "ms_p50": row}))


if __name__ == "__main__":
    main()
