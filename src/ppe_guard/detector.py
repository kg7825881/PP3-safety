"""Object detector: wraps a YOLO model behind a small, stable interface.

The rest of the system only calls `Detector.predict(frame) -> FrameResult`.
The weights file decides the backend:
  * .pt         -> Ultralytics/PyTorch on CPU or MPS (the GPU)
  * .mlpackage  -> CoreML; `compute_units` picks CPU, GPU and/or Neural Engine
  * .onnx       -> ONNX Runtime on CPU (portable: Linux, Docker)
Exported backends use our own letterbox/decode (backends.py), so they need no PyTorch.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from ppe_guard import backends
from ppe_guard.config import ModelConfig
from ppe_guard.schema import Detection, FrameResult, StageTimings


class Detector:
    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.backend = None
        if backends.is_exported(cfg.weights):
            self.backend = backends.load_backend(cfg.weights, cfg.compute_units, cfg.threads)
            if self.backend.image_size != cfg.image_size:
                raise ValueError(
                    f"{cfg.weights} was exported at {self.backend.image_size} px, "
                    f"config says {cfg.image_size}"
                )
            self.class_names = self.backend.names
            self.device = self.backend.device
            self.half = False
            return

        from ultralytics import YOLO  # lazy: the exported path must not need PyTorch

        from ppe_guard.devices import resolve_device

        self.device = resolve_device(cfg.device)
        # YOLO() downloads official weights by name (e.g. "yolo11n.pt") on first use,
        # or loads a local file (our fine-tuned PPE model later).
        self.model = YOLO(cfg.weights)
        self.class_names: dict[int, str] = self.model.names
        # FP16 helps on GPU; on CPU it is unsupported/slow, so silently disable.
        self.half = cfg.half and self.device != "cpu"

    def warmup(self, runs: int = 3) -> None:
        """Run a few dummy frames.

        The first inferences are slow (kernel compilation, memory allocation, Metal
        shader caching). Warming up keeps that one-time cost out of benchmarks and
        out of the first seconds of a live stream.
        """
        dummy = np.zeros((self.cfg.image_size, self.cfg.image_size, 3), dtype=np.uint8)
        for _ in range(runs):
            self.predict(dummy)

    def predict(self, frame: np.ndarray, frame_index: int = 0) -> FrameResult:
        """Detect objects in one BGR frame (OpenCV's channel order)."""
        if self.backend is not None:
            return self._predict_exported(frame, frame_index)
        kwargs: dict = {}
        if self.half:  # only pass when enabled; the flag is deprecated in Ultralytics 8.4
            kwargs["half"] = True
        result = self.model.predict(
            frame,
            imgsz=self.cfg.image_size,
            conf=self.cfg.conf_threshold,
            iou=self.cfg.iou_threshold,
            classes=self.cfg.classes,
            device=self.device,
            verbose=False,
            **kwargs,
        )[0]

        detections: list[Detection] = []
        boxes = result.boxes
        if boxes is not None and len(boxes):
            # One bulk GPU->CPU copy per tensor instead of one per box.
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, cls_ids, strict=True):
                detections.append(
                    Detection(
                        x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                        confidence=float(conf),
                        class_id=int(cls_id),
                        label=self.class_names.get(int(cls_id), str(cls_id)),
                    )
                )

        # Ultralytics measures each stage for us (milliseconds).
        speed = result.speed
        timings = StageTimings(
            preprocess_ms=speed.get("preprocess", 0.0),
            inference_ms=speed.get("inference", 0.0),
            postprocess_ms=speed.get("postprocess", 0.0),
        )
        return FrameResult(frame_index=frame_index, detections=detections, timings=timings)

    def _predict_exported(self, frame: np.ndarray, frame_index: int) -> FrameResult:
        # CoreML and ONNX Runtime calls block until results are ready, so unlike MPS
        # these stage timings are exact.
        t0 = time.perf_counter()
        image, box = backends.letterbox(frame, self.cfg.image_size, auto=self.backend.dynamic)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        rows = self.backend(image)
        t2 = time.perf_counter()
        if not self.backend.end2end:
            rows = backends.nms(rows, self.cfg.conf_threshold, self.cfg.iou_threshold)
        detections = backends.decode(
            rows, box, frame.shape, self.cfg.conf_threshold, self.class_names, self.cfg.classes
        )
        t3 = time.perf_counter()
        timings = StageTimings((t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)
        return FrameResult(frame_index=frame_index, detections=detections, timings=timings)
