"""Typed configuration loaded from YAML.

Why pydantic instead of a plain dict?
  * Typos fail loudly at startup ("conf_threshold: 1.5" -> validation error),
    not silently mid-stream.
  * One source of truth for defaults, readable in code and in configs/*.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

Device = Literal["auto", "cpu", "mps"]
ComputeUnits = Literal["all", "cpu_only", "cpu_and_gpu", "cpu_and_ne"]


class ModelConfig(BaseModel):
    weights: str = Field(
        "weights/yolo26n.pt",
        description="Local path; official model names are auto-downloaded to that path",
    )
    device: Device = "auto"
    image_size: int = Field(640, ge=32, description="Square input size; must be a multiple of 32")
    conf_threshold: float = Field(0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(0.5, ge=0.0, le=1.0, description="NMS overlap threshold")
    classes: list[int] | None = Field(
        None, description="Keep only these class ids (None = all)"
    )
    half: bool = Field(False, description="FP16 inference (ignored on CPU)")
    compute_units: ComputeUnits = Field(
        "all", description="CoreML only: where the model may run (cpu_and_ne = Neural Engine)"
    )
    threads: int | None = Field(
        None, ge=1,
        description="ONNX Runtime only: CPU threads (None = all cores). On CPUs with "
        "performance + efficiency cores, set it to the number of performance cores",
    )


class SourceConfig(BaseModel):
    uri: str = Field("0", description="Video file path, RTSP/HTTP URL, or webcam index")
    max_frames: int | None = Field(None, ge=1, description="Stop after N frames (None = all)")


class OutputConfig(BaseModel):
    display: bool = True
    save_path: str | None = None
    events_path: str | None = Field(None, description="Append alerts here as JSON lines")


class TrackerConfig(BaseModel):
    """ByteTrack thresholds (see tracking.py for what each step does)."""

    enabled: bool = True
    high_thresh: float = Field(0.5, ge=0, le=1, description="Confident detections")
    low_thresh: float = Field(0.1, ge=0, le=1, description="Weakest detection still used")
    new_track_thresh: float = Field(0.6, ge=0, le=1, description="Score needed to start an ID")
    match_iou: float = Field(0.2, ge=0, le=1, description="Min IoU, confident detections")
    low_match_iou: float = Field(0.5, ge=0, le=1, description="Min IoU, weak detections")
    tentative_match_iou: float = Field(0.3, ge=0, le=1)
    max_lost_frames: int = Field(30, ge=0, description="Keep a hidden person's ID this long")


class ZoneConfig(BaseModel):
    """A polygon in NORMALIZED image coordinates (0-1), so it survives resolution changes."""

    name: str
    polygon: list[tuple[float, float]] = Field(min_length=3)
    require: list[Literal["helmet", "vest"]] = ["helmet", "vest"]


class RulesConfig(BaseModel):
    """When does a missing helmet/vest become an alert? (rules.py)"""

    grace_seconds: float = Field(3.0, ge=0, description="Violation must last this long")
    clear_seconds: float = Field(1.0, ge=0, description="Compliant this long ends it")
    min_violation_ratio: float = Field(
        0.6, ge=0, le=1, description="Share of known frames that must show the violation"
    )
    forget_seconds: float = Field(2.0, ge=0, description="Close alerts of unseen people")
    head_region: tuple[float, float] = Field(
        (-0.1, 0.4), description="Head band, as fractions of person height from the top"
    )
    torso_region: tuple[float, float] = Field((0.05, 0.9), description="Torso band")
    min_overlap: float = Field(
        0.5, ge=0, le=1, description="Share of a PPE box that must lie inside the band"
    )
    zones: list[ZoneConfig] = Field(
        default_factory=list, description="Empty = whole frame, helmet and vest required"
    )


class ServiceConfig(BaseModel):
    """The web service's sources (service.py)."""

    allow_stream_urls: bool = Field(
        True,
        description="Let dashboard users connect CCTV / IP-camera URLs (rtsp, http). Turn OFF "
        "on a public server: users could make the server open any address (SSRF)",
    )
    max_upload_mb: int = Field(500, ge=1, description="Largest video a user may upload")
    demo_video: str | None = Field(
        "data/videos/test_pan.mp4", description="Offered as 'Demo video'; None hides it"
    )


class AppConfig(BaseModel):
    model: ModelConfig = ModelConfig()
    service: ServiceConfig = ServiceConfig()
    source: SourceConfig = SourceConfig()
    output: OutputConfig = OutputConfig()
    tracker: TrackerConfig = TrackerConfig()
    rules: RulesConfig = RulesConfig()


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load config from YAML; missing keys fall back to defaults."""
    if path is None:
        return AppConfig()
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return AppConfig.model_validate(data)
