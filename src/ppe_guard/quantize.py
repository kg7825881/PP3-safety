"""INT8 static quantization of an exported ONNX model, for the CPU path.

    .venv/bin/python -m ppe_guard.quantize -w weights/ppe_yolo26n_960_nms_fp32_dyn.onnx

FP32 -> INT8 weights AND activations (static: activation ranges are measured once on
calibration images, so no range is computed at run time). Integer convolutions do about 4x
more work per instruction on CPUs with int8 dot-product units (ARM `sdot`, x86 VNNI).

Choices:
  * Only convolutions are quantized: they are almost all of the compute. The SiLU activations
    (Sigmoid x Mul) stay FP32 between them; quantizing everything costs more accuracy.
  * The head's final 1x1 convolutions (box coordinates and class scores) stay FP32. Box
    coordinates in pixels need more precision than 256 levels over the input.
  * Weights per output channel (each filter gets its own scale), activations per tensor.
  * Calibration images are letterboxed exactly as at run time (dynamic shape: pad to 32).
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from ppe_guard.backends import letterbox


class _Images:
    """onnxruntime.quantization CalibrationDataReader over a folder of images."""

    def __init__(self, folder: str, size: int, count: int, input_name: str, seed: int = 0):
        paths = sorted(Path(folder).iterdir())
        random.Random(seed).shuffle(paths)
        self.paths = iter(paths[:count])
        self.size, self.input_name = size, input_name

    def get_next(self):
        path = next(self.paths, None)
        if path is None:
            return None
        image, _ = letterbox(cv2.imread(str(path)), self.size, auto=True)
        x = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        return {self.input_name: np.ascontiguousarray(x, dtype=np.float32) / 255.0}


def quantize(
    weights: str, out: str | None = None, images: str = "data/datasets/ppe5/images/train",
    count: int = 200, method: str = "minmax",
) -> str:
    import onnx
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    from ppe_guard.backends import OnnxBackend

    src = Path(weights)
    out = out or str(src.with_name(src.name.replace("fp32", f"int8_{method}")))
    info = OnnxBackend(weights)
    prepped = str(src.with_suffix(".prep.onnx"))
    try:
        # Graph cleanup + ONNX shape inference, as ORT advises. Its symbolic shape inference
        # fails on the dynamic-shape graph, and isn't needed for Conv-only quantization.
        quant_pre_process(weights, prepped, skip_symbolic_shape=True)
        model = onnx.load(prepped)
        # Final head convs end in ".../Conv" directly; the others are ".../conv/Conv".
        keep_fp32 = [n.name for n in model.graph.node
                     if n.op_type == "Conv" and "/model.23/" in n.name and "/conv/" not in n.name]
        quantize_static(
            prepped, out,
            _Images(images, info.image_size, count, info.input_name),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv"],
            nodes_to_exclude=keep_fp32,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method={"minmax": CalibrationMethod.MinMax,
                              "percentile": CalibrationMethod.Percentile}[method],
            extra_options={"CalibMovingAverage": True} if method == "minmax" else {},
        )
    finally:
        Path(prepped).unlink(missing_ok=True)  # also after a failure
    # Keep Ultralytics' metadata (class names, image size, head type): backends.py needs it.
    q = onnx.load(out)
    q.metadata_props.extend(onnx.load(weights).metadata_props)
    onnx.save(q, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-w", "--weights", required=True, help="FP32 ONNX model")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--images", default="data/datasets/ppe5/images/train")
    ap.add_argument("--count", type=int, default=200, help="calibration images")
    ap.add_argument("--method", choices=["minmax", "percentile"], default="minmax")
    args = ap.parse_args()
    print(quantize(args.weights, args.out, args.images, args.count, args.method))


if __name__ == "__main__":
    main()
