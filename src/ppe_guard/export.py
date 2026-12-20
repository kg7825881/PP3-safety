"""Export the trained PyTorch model to deployment formats.

Run this in the EXPORT environment, not the main one:

    .venv-export/bin/python -m ppe_guard.export

coremltools is tested only up to torch 2.7 and fails with NumPy >= 2.3, so exports use a
separate environment pinned in requirements-export.txt. The runtime (main environment)
only LOADS the exported files, which works with the newer versions.

YOLO26 has two heads. `--head e2e` exports the NMS-free one (at most 300 final boxes);
`--head nms` exports the one-to-many head, whose candidates need NMS (done in backends.py).
Ultralytics' own PyTorch predict and val use the one-to-many head by default.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

# name suffix -> (format, quantize). quantize: None = FP32, 16 = FP16 weights and compute,
# 8 = 8-bit k-means palettized WEIGHTS (compute is still FP16; the file gets smaller).
# "dyn" = dynamic input shape: the runtime pads only to a multiple of 32 instead of a square.
VARIANTS: dict[str, tuple[str, int | None]] = {
    "fp32.mlpackage": ("coreml", None),
    "fp16.mlpackage": ("coreml", 16),
    "w8.mlpackage": ("coreml", 8),
    "fp32.onnx": ("onnx", None),
    "fp32_dyn.onnx": ("onnx", None),
}


def export(
    weights: str, image_size: int, variants: list[str], head: str = "nms", out_dir: str = "weights"
) -> dict:
    """Export each variant to <out_dir>/<stem>_<head>_<variant>. Returns {path: seconds}."""
    from ultralytics import YOLO  # lazy: keeps `--help` fast

    stem = Path(weights).stem
    if not stem.endswith(f"_{image_size}") and not (stem == "ppe_yolo26n" and image_size == 640):
        stem += f"_at{image_size}"  # e.g. the 960-trained model exported at 640
    done = {}
    for variant in variants:
        fmt, quantize = VARIANTS[variant]
        target = Path(out_dir) / f"{stem}_{head}_{variant}"
        start = time.perf_counter()
        # Ultralytics writes next to the .pt file under a fixed name; move it to a unique one.
        produced = Path(
            # nms=False selects the NMS-free head; None exports raw one-to-many candidates.
            YOLO(weights).export(
                format=fmt, imgsz=image_size, nms=False if head == "e2e" else None,
                quantize=quantize, **({"dynamic": True} if "dyn" in variant else {}),
            )
        )
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        shutil.move(str(produced), target)
        done[str(target)] = round(time.perf_counter() - start, 1)
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-w", "--weights", default="weights/ppe_yolo26n_960.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    ap.add_argument("--head", nargs="+", choices=["nms", "e2e"], default=["nms", "e2e"])
    args = ap.parse_args()
    done = {}
    for head in args.head:
        done |= export(args.weights, args.imgsz, args.variants, head)
    for path, seconds in done.items():
        print(f"{path}  ({seconds} s)")


if __name__ == "__main__":
    main()
