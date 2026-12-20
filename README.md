# PPE Guard

**Real-time PPE (helmet / safety-vest) compliance detection, optimized for edge inference on Apple Silicon.**

PPE Guard watches a video feed (CCTV, RTSP stream, webcam or file), detects workers and
their protective equipment, tracks each person across frames, and raises an alert when
someone is in a hazard zone without the required PPE for longer than a grace period.

> Status: **All 12 days complete — detection, tracking, alerts, web service, Docker, CI and metrics.** See [Roadmap](#roadmap).

---

## Why this project is different

Most object-detection portfolio projects stop at "run YOLO on a webcam". PPE Guard is built
as a system, with every design decision measured:

| Typical demo | PPE Guard |
|---|---|
| Pretrained model, generic classes | Fine-tuned on a PPE dataset, evaluated with mAP and per-class recall |
| "It runs fast" | Reproducible benchmarks: p50/p95/p99 latency, per-stage breakdown, every backend |
| Runs wherever PyTorch runs | Exported to **CoreML** to use the Apple **Neural Engine** (edge deployment) |
| Boxes on a screen | Tracking + business rules: *"person without helmet in Zone A for > 3 s"* → alert |
| Script | Typed config, tests, CI, Docker, metrics (Prometheus), REST + WebSocket API, dashboard |

## Quick start

Requires macOS on Apple Silicon (Linux/CPU also works) and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
uv pip install -e ".[train,dev]"   # runtime only (serve exported models): uv pip install -e .

# Webcam (press q to quit)
.venv/bin/ppe-guard run

# A video file, headless, saving the annotated result
.venv/bin/ppe-guard run -s path/to/video.mp4 --no-display --save outputs/annotated.mp4

# Benchmark models x devices -> benchmarks/baseline.{json,md}
.venv/bin/ppe-guard benchmark

# Tests
.venv/bin/pytest
```

Official COCO weights download automatically into `weights/` on first use. The PPE model and
its CoreML export are not in git (large binaries): train them with docs/02-training.md, then
export with docs/03-export.md. `configs/ppe.yaml` runs the CoreML model:

```bash
.venv/bin/ppe-guard run -c configs/ppe.yaml -s path/to/video.mp4
```

## PPE model results (YOLO26n, 960 px, held-out test set of 120 images)

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| all | 0.949 | 0.891 | 0.930 |
| person | 0.983 | 0.975 | 0.984 |
| helmet | 0.949 | 0.890 | 0.939 |
| vest | 0.973 | 0.956 | 0.978 |
| no_helmet | 0.921 | 0.735 | 0.837 |
| no_vest | 0.918 | 0.898 | 0.913 |

Validation mAP50 is 0.875. Moving from 640 to 960 px raised test mAP50 from 0.888 to 0.930.
Model latency on the M3 GPU went from 10.4 to 16.1 ms. Known limits: small violations are still
often missed, the test set is small, and the dataset mixes real and generated images, so
real-site accuracy is unproven. Details: [docs/02-training.md](docs/02-training.md).

## Dashboard and API

```bash
.venv/bin/ppe-guard serve -c configs/ppe.yaml -s path/to/video.mp4   # http://127.0.0.1:8000
```

![PPE Guard dashboard](docs/images/dashboard.jpg)

REST (`/api/stats`, `/api/people`, `/api/alerts`, `/api/events`), a WebSocket stream with flow
control, and MJPEG (`/stream.mjpg`). At camera rate a viewer sees each frame about 20 ms after
capture; under overload old frames are dropped, so latency stays bounded.
Details: [docs/05-service.md](docs/05-service.md).

## Docker and monitoring (Linux, CPU)

```bash
docker compose up --build   # dashboard http://localhost:8000 · Prometheus http://localhost:9090
```

The image runs the ONNX model on CPU with no PyTorch (583 MB). Prometheus scrapes `/metrics`:
frame flow, latency and frame-age histograms, alerts by item and zone. CPU findings:
not padding 16:9 video to a square made the model 1.8× faster (mean AP50 −0.004); in
Docker, 4 ONNX threads were 3.2× faster than the default 8; and a 640 px INT8 profile
(`configs/docker-fast.yaml`) reaches **29.7 FPS on CPU** at −0.059 mean AP50.
Details: [docs/06-ops.md](docs/06-ops.md).

## Compliance alerts

People get stable IDs (ByteTrack); helmets and vests are attached to the right person; an alert
fires only when a violation inside a zone lasts 3 s and shows in most frames where the item is
visible. Alerts go to `outputs/events.jsonl`.

| Check (validation) | Result |
|---|---|
| Per worker, single frame: no_helmet recall / precision | 0.775 / 0.924 |
| Per worker, single frame: no_vest recall / precision | 0.724 / 0.948 |
| Simulated camera pan, 13,500 person-boxes: ID switches | 5 (98% keep one ID) |
| Same, 30% of detections dropped | 22 (95% keep one ID) |
| Tracking + rules cost per frame | 0.45 ms |

Not yet tested on real site video. Details: [docs/04-tracking-rules.md](docs/04-tracking-rules.md).

## Latency of the deployed model (MacBook Air M3, 16 GB, 960 px)

Mean per frame on 200 real validation images, including pre- and post-processing:

| Backend | mean ms | p99 ms | FPS |
|---|---|---|---|
| **CoreML FP16, Neural Engine (deployed)** | **6.2** | **6.7** | **160** |
| CoreML FP16, GPU | 10.0 | 10.3 | 100 |
| PyTorch, GPU (MPS) | 20.9 | 125.3 | 48 |
| PyTorch, CPU | 40.6 | 59.3 | 25 |
| ONNX Runtime, CPU (Linux/Docker path) | 55.4 | 56.9 | 18 |

Same accuracy as PyTorch (test mAP50 0.926 vs 0.930). Full loop on a synthetic clip: 106 FPS
vs 58 with PyTorch. Details: [docs/03-export.md](docs/03-export.md).

## Latency results (Day 1 baseline, MacBook Air M3, 16 GB)

Pretrained COCO models, 640×640 input, 300 timed runs after warm-up:

| Model | Device | mean ms | p95 ms | FPS |
|---|---|---|---|---|
| YOLO11n | CPU | 38.7 | 47.9 | 25.9 |
| YOLO11n | GPU (MPS) | 13.8 | 14.2 | 72.4 |
| YOLO26n | CPU | 35.7 | 42.3 | 28.0 |
| YOLO26n | GPU (MPS) | 15.9 | 26.6 | 62.8 |

Takeaways: the M3 GPU is **~2.5× faster** than CPU. YOLO11n vs YOLO26n is within run-to-run
noise in PyTorch on this fanless laptop; the comparison that matters comes after CoreML export.
Full table and methodology: [benchmarks/baseline.md](benchmarks/baseline.md) and
[docs/01-baseline.md](docs/01-baseline.md).

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — the whole system, data flow, and design decisions
- [Day 1 — Baseline pipeline](docs/01-baseline.md) — code walkthrough, benchmark method, interview Q&A
- [Days 3–4 — Training and evaluation](docs/02-training.md) — data audit, results, error analysis, interview Q&A
- [Days 5–6 — Export and backends](docs/03-export.md) — CoreML/ONNX, Neural Engine, YOLO26 heads, interview Q&A
- [Days 7–8 — Tracking and rules](docs/04-tracking-rules.md) — ByteTrack, PPE association, zones, alert timing, interview Q&A
- [Days 9–10 — Service and dashboard](docs/05-service.md) — threads, API, flow-controlled streaming, load test, interview Q&A
- [Days 11–12 — Docker, CI, metrics](docs/06-ops.md) — PyTorch-free image, faster CPU path, Prometheus, CI, interview Q&A

## Project layout

```
configs/         YAML runtime configs (ppe.yaml: Mac / CoreML, docker.yaml: Linux / ONNX CPU)
src/ppe_guard/   the package (one module per pipeline stage, service.py, dashboard/)
tests/           unit tests (no model weights or PyTorch needed -> fast in CI)
scripts/         measurement and evaluation scripts
deploy/          Prometheus config (used by docker-compose.yml)
.github/         CI workflow
benchmarks/      committed benchmark results (JSON + Markdown)
docs/            architecture and per-phase write-ups
weights/ data/ outputs/   large/local files, git-ignored
```

## Roadmap

- [x] **Day 1–2** Repo, architecture, baseline detector, benchmark harness
- [x] **Day 3–4** PPE dataset, fine-tune on MPS, evaluation (mAP, per-class recall)
- [x] **Day 5–6** CoreML (Neural Engine) + ONNX export, FP16 / 8-bit, benchmark every backend
- [x] **Day 7–8** Multi-object tracking (ByteTrack), zones, compliance rules, alerts
- [x] **Day 9–10** FastAPI service, WebSocket live stream, dashboard
- [x] **Day 11–12** Docker, GitHub Actions CI, Prometheus metrics, final docs

## Dataset credit

[Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe),
Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes: reduced to 5 of 12 classes, re-split, 2 near-duplicate images dropped.
