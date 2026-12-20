"""Run exported models (CoreML, ONNX) without PyTorch or Ultralytics.

Exported models contain only the network. Everything around it is ours:

    frame (BGR, any size)
      -> letterbox: resize keeping aspect ratio, pad with gray (114) to a square, or, for
         models with a dynamic input shape, only up to a multiple of 32 (a 16:9 frame at
         960 becomes 960x544: 43% fewer pixels than 960x960)
      -> model, one of two YOLO26 heads:
           NMS-free ("end2end"): (1, 300, 6) final rows x1, y1, x2, y2, score, class
           one-to-many: (1, 4 + classes, N) candidates cx, cy, w, h, score per class -> nms()
      -> decode: drop low scores, undo the letterbox, clip to the frame

The letterbox must match training exactly (same padding color and rounding), or accuracy
drops silently. `scripts/check_export.py` compares every backend against PyTorch.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ppe_guard.schema import Detection

COMPUTE_UNITS = ("all", "cpu_only", "cpu_and_gpu", "cpu_and_ne")


@dataclass(frozen=True, slots=True)
class Letterbox:
    """How a frame was mapped into the model input, so boxes can be mapped back."""

    scale: float
    pad_x: int
    pad_y: int


def letterbox(
    frame: np.ndarray, size: int, auto: bool = False, stride: int = 32
) -> tuple[np.ndarray, Letterbox]:
    """Resize the longer side to `size`, keep the aspect ratio, center it on gray padding.

    auto=False pads to a size x size square (fixed-shape models). auto=True pads each side
    only to the next multiple of `stride`, as Ultralytics does for rectangular inference.
    Rounding follows Ultralytics' LetterBox so inputs match what the model saw in training.
    """
    h, w = frame.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = round(w * scale), round(h * scale)
    if (new_w, new_h) != (w, h):
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - new_w), (size - new_h)
    if auto:
        dw, dh = dw % stride, dh % stride
    dw, dh = dw / 2, dh / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    out = cv2.copyMakeBorder(
        frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return out, Letterbox(scale, left, top)


def nms(raw: np.ndarray, conf: float, iou: float, max_det: int = 300) -> np.ndarray:
    """One-to-many head output (1, 4 + C, N) -> (K, 6) rows like the NMS-free head's.

    Each candidate keeps its best class (as Ultralytics does at predict time). Suppression
    is per class: a helmet box never removes an overlapping person box.
    """
    candidates = raw[0].T  # (N, 4 + C)
    scores = candidates[:, 4:]
    cls = scores.argmax(1)
    best = scores[np.arange(len(cls)), cls]
    keep = best >= conf  # filter first: NMS cost grows with candidate count
    cxcywh, best, cls = candidates[keep, :4], best[keep], cls[keep]
    if not len(best):
        return np.zeros((0, 6), dtype=np.float32)
    xywh = cxcywh.copy()
    xywh[:, :2] -= xywh[:, 2:] / 2  # center -> top-left, as OpenCV expects
    idx = cv2.dnn.NMSBoxesBatched(
        xywh.tolist(), best.tolist(), cls.tolist(), conf, iou, top_k=max_det
    )
    idx = np.asarray(idx, dtype=int).reshape(-1)
    idx = idx[np.argsort(-best[idx], kind="stable")][:max_det]
    x1y1 = xywh[idx, :2]
    return np.column_stack([x1y1, x1y1 + xywh[idx, 2:], best[idx], cls[idx]]).astype(np.float32)


def decode(
    rows: np.ndarray,
    box: Letterbox,
    frame_shape: tuple[int, ...],
    conf: float,
    names: dict[int, str],
    classes: list[int] | None = None,
) -> list[Detection]:
    """Turn raw (N, 6) model rows into Detections in original-frame pixels."""
    rows = rows.reshape(-1, 6)
    keep = rows[:, 4] >= conf
    if classes is not None:
        keep &= np.isin(rows[:, 5].astype(int), classes)
    rows = rows[keep]
    h, w = frame_shape[:2]
    xyxy = rows[:, :4].copy()
    xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - box.pad_x) / box.scale).clip(0, w)
    xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - box.pad_y) / box.scale).clip(0, h)
    return [
        Detection(
            x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
            confidence=float(score), class_id=int(cls), label=names.get(int(cls), str(int(cls))),
        )
        for (x1, y1, x2, y2), score, cls in zip(xyxy, rows[:, 4], rows[:, 5], strict=True)
    ]


def _parse_names(raw: str | None) -> dict[int, str]:
    """Ultralytics stores class names in metadata as the text of a Python dict."""
    return {int(k): str(v) for k, v in ast.literal_eval(raw).items()} if raw else {}


class CoreMLBackend:
    """CoreML .mlpackage. `compute_units` decides where it may run:
    cpu_only, cpu_and_gpu, cpu_and_ne (Neural Engine), or all (CoreML picks per layer).
    """

    def __init__(self, path: str, compute_units: str = "all") -> None:
        import coremltools as ct  # lazy: only macOS needs it

        if compute_units not in COMPUTE_UNITS:
            raise ValueError(f"compute_units must be one of {COMPUTE_UNITS}")
        self.model = ct.models.MLModel(
            path, compute_units=getattr(ct.ComputeUnit, compute_units.upper())
        )
        meta = self.model.user_defined_metadata
        if meta.get("args", "").find("'nms': True") >= 0:
            raise ValueError(f"{path} has NMS built in; export with nms=False or default")
        self.end2end = meta.get("end2end") == "True"
        self.names = _parse_names(meta.get("names"))
        spec = self.model.get_spec().description
        self.input_name = spec.input[0].name
        self.output_name = spec.output[0].name
        self.image_size = spec.input[0].type.imageType.width
        self.dynamic = False
        self.device = f"coreml:{compute_units}"

    def __call__(self, image_rgb: np.ndarray) -> np.ndarray:
        from PIL import Image  # the model's input is an image type, scaled to 0-1 inside

        out = self.model.predict({self.input_name: Image.fromarray(image_rgb)})
        return np.asarray(out[self.output_name])


class OnnxBackend:
    """ONNX Runtime on CPU: the portable path (Linux, Docker, CI)."""

    def __init__(self, path: str, threads: int | None = None) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("args", "").find("'nms': True") >= 0:
            raise ValueError(f"{path} has NMS built in; export with nms=False or default")
        self.end2end = meta.get("end2end") == "True"
        self.names = _parse_names(meta.get("names"))
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # Dynamic export: height/width are symbolic names; the trained size is in metadata.
        self.dynamic = not isinstance(inp.shape[2], int)
        self.image_size = (
            max(ast.literal_eval(meta["imgsz"])) if self.dynamic else int(inp.shape[2])
        )
        self.device = "onnxruntime:cpu"

    def __call__(self, image_rgb: np.ndarray) -> np.ndarray:
        # HWC uint8 -> NCHW float 0-1, as the network expects.
        x = image_rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return self.session.run(None, {self.input_name: np.ascontiguousarray(x)})[0]


def is_exported(weights: str) -> bool:
    return Path(weights).suffix in {".mlpackage", ".onnx"}


def load_backend(weights: str, compute_units: str = "all", threads: int | None = None):
    suffix = Path(weights).suffix
    if suffix == ".mlpackage":
        return CoreMLBackend(weights, compute_units)
    if suffix == ".onnx":
        return OnnxBackend(weights, threads)
    raise ValueError(f"Not an exported model: {weights}")
