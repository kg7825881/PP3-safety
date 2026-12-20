"""CPU (ONNX Runtime) speed: square 960x960 input vs dynamic shape (960x544 for 16:9 video).

Times the whole Detector.predict (letterbox, model, NMS, decode) on frames of a video.
"""

import argparse
import itertools
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from ppe_guard.config import ModelConfig
from ppe_guard.detector import Detector
from ppe_guard.video import VideoSource


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="data/videos/test_pan.mp4")
    ap.add_argument("--models", nargs="+", default=[
        "weights/ppe_yolo26n_960_nms_fp32.onnx", "weights/ppe_yolo26n_960_nms_fp32_dyn.onnx"])
    ap.add_argument("--threads", type=int, nargs="+", default=[0], help="0 = ORT default")
    ap.add_argument("--tag", default="cpu_input_shape")
    args = ap.parse_args()

    with VideoSource(args.source) as src:
        frames = list(src)
    report = {"source": args.source, "frame_size": list(frames[0].shape[1::-1]), "models": {}}
    battery = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    report["power"] = "battery" if "Battery Power" in battery else "AC"
    for weights, threads in itertools.product(args.models, args.threads):
        det = Detector(ModelConfig(
            weights=weights, image_size=960, device="cpu", threads=threads or None))
        det.warmup(5)
        ms = []
        for f in frames:
            t = time.perf_counter()
            det.predict(f)
            ms.append((time.perf_counter() - t) * 1000)
        row = {"p50_ms": round(float(np.median(ms)), 1),
               "p95_ms": round(float(np.percentile(ms, 95)), 1),
               "fps": round(1000 / float(np.mean(ms)), 1)}
        report["models"][f"{weights}@threads={threads or 'default'}"] = row
        print(weights, threads or "default", row, flush=True)
    Path(f"benchmarks/{args.tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
