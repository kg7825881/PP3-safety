# PPE Guard — Architecture

This document describes the whole system. Each phase has its own write-up in `docs/NN-*.md`;
the one part still marked _(planned)_ is a persistent event store.

## 1. Problem statement

Construction sites, warehouses and factories require helmets and high-visibility vests.
Compliance is checked manually, which is intermittent and expensive. PPE Guard turns
existing cameras into a continuous, automatic compliance monitor.

**Functional requirements**
1. Detect people, helmets and vests in live video.
2. Decide per person whether they are compliant (helmet on head, vest on torso).
3. Raise an alert only when a person is non-compliant **inside a hazard zone** for longer
   than a grace period (avoids alert spam from one bad frame).
4. Expose live annotated video, events and statistics through an API and dashboard.

**Non-functional requirements**
- Real-time: ≥ 25 FPS per stream on a laptop-class device (MacBook Air M3).
- Edge-first: runs fully on-device; video never has to leave the site (privacy, bandwidth).
- Observable: latency/FPS/alert metrics exported for monitoring.
- Reproducible: configs, pinned dependencies, benchmark results committed to git.

## 2. High-level data flow

```
 ┌──────────┐   frames   ┌──────────┐ detections ┌──────────┐  tracks   ┌──────────┐
 │  Video   │──────────▶│ Detector │───────────▶│ Tracker  │─────────▶│  Rules   │
 │  Source  │ (bounded   │ (YOLO on │            │(ByteTrack│ (stable   │ engine   │
 │ file/cam/│  queue)    │ CoreML / │            │ IDs over │  person   │ zones +  │
 │  RTSP    │            │ MPS/CPU) │            │  frames) │  IDs)     │ timers)  │
 └──────────┘            └──────────┘            └──────────┘           └────┬─────┘
                                                                             │ events
            ┌─────────────────────────────┬──────────────────────────────────┤
            ▼                             ▼                                  ▼
   ┌─────────────────┐         ┌────────────────────┐            ┌────────────────────┐
   │ Annotated video │         │  events.jsonl +    │            │ Metrics (Prometheus│
   │ (WebSocket MJPEG│         │  /api/events; DB / │            │ /metrics: frames,  │
   │  → dashboard)   │         │  queue (planned)   │            │ latency, alerts)   │
   └─────────────────┘         └────────────────────┘            └────────────────────┘
```

Every arrow carries a type from `src/ppe_guard/schema.py` (`Detection`, `FrameResult`,
later `Track` and `ComplianceEvent`). Stages never pass framework objects (torch tensors,
Ultralytics `Results`) to each other. **That is what makes backends swappable**: replacing
PyTorch with CoreML touches only the detector.

## 3. Components

| Stage | Module | Responsibility | Status |
|---|---|---|---|
| Config | `config.py` | Typed, validated YAML config (pydantic) | Day 1 ✅ |
| Source | `video.py` | Unified file / webcam / RTSP reader, MP4 writer | Day 1 ✅ |
| Detector | `detector.py` | Model wrapper: `predict(frame) -> FrameResult` | Day 1 ✅ (PyTorch) |
| Metrics | `metrics.py` | Rolling p50/p95 latency and FPS | Day 1 ✅ |
| Benchmark | `benchmark.py` | Reproducible model × device latency study | Day 1 ✅ |
| Pipeline | `monitor.py`, `pipeline.py` | Per-frame logic; CLI loop (every frame) | Day 1 ✅, refactored Day 9 |
| Live capture | `live.py` | Capture thread, one-slot mailbox, drops counted | Day 9–10 ✅ |
| Data | `dataset.py` | Audit labels, leak-resistant splits | Day 3–4 ✅ |
| Training | `train.py`, `evaluate.py` | Fine-tune, per-class metrics | Day 3–4 ✅ |
| Export | `export.py`, `backends.py` | CoreML / ONNX export; runtime without PyTorch | Day 5–6 ✅ |
| Tracker | `tracking.py` | ByteTrack: persistent person IDs | Day 7–8 ✅ |
| Rules | `rules.py` | PPE-to-person association, zones, timers, events | Day 7–8 ✅ |
| API | `service.py` | FastAPI REST, flow-controlled WebSocket, MJPEG | Day 9–10 ✅ |
| Dashboard | `dashboard/index.html` | Source picker, live view, people, alerts, report, guide | Day 9–10 ✅, sources added later |
| Sources + report | `service.py` (`SourceManager`), `summary.py` | Upload, browser camera, CCTV URL, demo; per-source report | ✅ (docs/07-sources.md) |
| Ops | `Dockerfile`, `.github/workflows/ci.yml`, `telemetry.py` | Packaging, CI, Prometheus metrics | Day 11–12 ✅ |

## 4. Key design decisions

### 4.1 Model: YOLO (one-stage detector), nano size
- **One-stage** detectors (YOLO, SSD) predict boxes in a single pass, so they are fast enough
  for real time. Two-stage detectors (Faster R-CNN) are more accurate on small objects
  but much slower.
- **Nano** variant: helmets/vests are mid-sized objects at CCTV distances, and the edge
  latency budget is tight. We will measure whether "small" is worth the extra cost.
- **960 px input**: most missed violations were small objects. On validation it raised mAP50 from
  0.831 (640 px) to 0.875, still above 25 FPS on MPS (`docs/02-training.md` section 5).
- **YOLO26 vs YOLO11**: YOLO26 has two output heads: an NMS-free one (one box per object)
  and a one-to-many one that needs NMS (Non-Maximum Suppression). Ultralytics 8.4.216 uses the
  one-to-many head by default, so our training metrics describe that head. On validation the
  NMS-free head found fewer violations at equal precision, so the deployed model keeps the
  one-to-many head and runs NMS on the CPU (`docs/03-export.md`).

### 4.2 Hardware target: Apple Silicon, three compute units
| Unit | Reached via | Expected role |
|---|---|---|
| CPU | PyTorch `cpu`, ONNX Runtime | Fallback, Docker/CI |
| GPU | PyTorch `mps` | Training, development inference |
| Neural Engine (ANE) | CoreML only | Production inference: 6.2 ms vs 17–25 ms PyTorch GPU (`docs/03-export.md`) |

Docker on macOS runs a Linux VM that cannot see the GPU or ANE, so the **containerized**
deployment uses ONNX Runtime on CPU, and the **native** deployment uses CoreML. This trade-off
is deliberate and documented in the benchmark results.

### 4.3 Compliance logic separate from detection
The model only answers "where are people / helmets / vests?". Whether a person is
*compliant* is decided by a rules engine (box association + zones + time). Benefits:
rules change without retraining; behavior is explainable and testable with plain unit tests.

### 4.4 Synchronous first, then a bounded queue
Day 1's loop is single-threaded to establish an honest baseline; the CLI still processes every
frame of a file. The service (Day 9–10) runs capture and inference on separate threads joined by
a **one-slot mailbox that drops the older frame**: with a live camera, processing a stale frame
is worse than skipping it. The same rule applies at the other end: each WebSocket viewer may have
at most 2 unacknowledged frames (`docs/05-service.md`).

## 5. Repository conventions
- `src/` layout, installable package, CLI entry point `ppe-guard`.
- Large binaries (weights, datasets, videos, outputs) are git-ignored.
- Benchmark results **are** committed: they are part of the project's claims.
- `ruff` for lint, `pytest` for tests; unit tests must not need model weights so CI is fast.
