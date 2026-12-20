# PPE Guard

**Real-time helmet and safety-vest compliance monitoring from any video: an uploaded clip, your
camera, or a site's CCTV. It runs on a laptop, with no cloud required.**

![CI](https://github.com/kg7825881/PP3-safety/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Platform](https://img.shields.io/badge/runs%20on-Apple%20Silicon%20%7C%20Linux%20CPU-lightgrey)

PPE Guard finds every person in a video, follows each one from frame to frame, checks whether
they wear a **helmet** and a **high-visibility vest**, and raises an alert when someone in a
hazard zone is missing one for more than a few seconds. A web dashboard shows the live video
with boxes, the people in view and the alerts as they happen. When an uploaded video ends, it
shows a report with a verdict and a photo for every violation.

![PPE Guard dashboard](docs/images/dashboard.jpg)

| | |
|---|---|
| **160 FPS** model throughput | YOLO26n fine-tuned on PPE, exported to CoreML, on the M3 Neural Engine (6.2 ms per frame) |
| **0.930 mAP50** | On a held-out test set (helmet 0.939, vest 0.978) |
| **20 ms** camera-to-screen | At 30 FPS, a dashboard viewer sees each frame 20 ms after capture (p50) |
| **29.7 FPS on CPU** | Linux Docker image without PyTorch, using a 640 px INT8 ONNX model |
| **57 tests** | Run in CI with no model or GPU |

---

## Contents
- [What the project does](#what-the-project-does)
- [Features](#features)
- [Why it is different](#why-it-is-different)
- [Using the dashboard](#using-the-dashboard)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Run it locally](#run-it-locally)
- [Results: accuracy and latency](#results-accuracy-and-latency)
- [API](#api)
- [Project layout](#project-layout)
- [Documentation](#documentation)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Dataset credit and licences](#dataset-credit-and-licences)

---

## What the project does

Construction sites, warehouses and factories require helmets and high-visibility vests. Usually
a person checks compliance by walking around, which is intermittent and expensive. PPE Guard
turns cameras the site already has into a continuous, automatic check:

1. **Detect** people, helmets, vests, bare heads and missing vests in each frame (YOLO26n).
2. **Track** each person with a stable ID across frames (ByteTrack).
3. **Match** each helmet and vest to the person wearing it: a helmet on the head, a vest on the
   torso.
4. **Decide** when to alert. A person is flagged only if a violation inside a hazard zone lasts
   3 seconds and shows in most of the frames where the item is visible, so one bad frame never
   triggers an alarm.
5. **Report** the result to the live dashboard, an event log, a REST/WebSocket API and
   Prometheus metrics.

Everything runs on the device. The video never has to leave the site, which helps both privacy
and bandwidth.

## Features

**For the person using it**
- **Four video sources**, picked in the browser:
  - **Upload a video**: plays at normal speed with live boxes, then shows a report.
  - **Live camera**: your laptop or phone camera, analysed live.
  - **CCTV / IP camera**: any `rtsp://`, `http(s)://` or `rtmp://` stream.
  - **Demo video**: works out of the box.
- **Live annotated video**: a coloured box and a status per person. `H:OK` and `V:NO` show the
  helmet and vest state, and the colour shows compliant, alert, grace period, not fully
  visible, or outside the zones.
- **People in view and alerts**, updated live, with the item, zone, video time and duration.
- **Per-video report**:
  - everyone who appeared, with a verdict: *compliant*, *violation* or *unclear*
  - how often each item was seen worn
  - the compliance rate
  - a **photo of each alert**
  - download as JSON
- **Explanations built in**: an intro, a description per source, tooltips on every number, and
  a "How it works" guide that covers the method, the colours, the limits and privacy.

**Engineering**
- **Hardware-aware inference**: CoreML on the Apple Neural Engine, ONNX Runtime on CPU, or
  PyTorch, chosen by config. One model interface serves all three backends.
- **Bounded latency under load**: a one-slot "latest frame" mailbox drops old frames instead of
  queueing them, and viewers get frames under flow control (credits and acks).
- **Compliance rules engine**: hazard zones (polygons), a grace period, a share of frames
  needed to confirm, a cooldown between alerts and per-item rules, all set in YAML.
- **Security**:
  - Camera passwords are hidden in every message and log.
  - Opening stream URLs from the server can be switched off for public servers (SSRF).
  - Uploads are saved under random names and deleted when you stop.
- **Operations**:
  - Docker image without PyTorch (583 MB).
  - `docker compose` with Prometheus.
  - GitHub Actions CI (lint, tests, image build).
  - Typed config (pydantic).
  - Committed benchmark results.

## Why it is different

Most object-detection projects stop at "run YOLO on a webcam". PPE Guard is built as a system,
and every design decision is measured:

| Typical demo | PPE Guard |
|---|---|
| Pretrained model, generic classes | Fine-tuned on a PPE dataset; mAP, per-class recall and an error analysis |
| "It runs fast" | p50/p95/p99 latency for every backend, cost per stage, frame age end to end |
| Runs wherever PyTorch runs | Exported to **CoreML** (Neural Engine) and **ONNX** (CPU), with accuracy checked after export |
| Boxes on a screen | Tracking and rules: *"no helmet in Zone A for over 3 s"* → one alert, not one per frame |
| Laggy stream when overloaded | Old frames dropped by design; latency stays bounded at 120 FPS input |
| Script on a laptop | Web app with upload, camera and CCTV, report, API, Docker, CI, metrics, tests |
| "Works on my machine" | Results reproducible from committed configs and `benchmarks/*.json` |

## Using the dashboard

Start the server, open **http://127.0.0.1:8000** and pick a source:

| Tab | What to do | What you get |
|---|---|---|
| **Upload a video** | Drag in an MP4, MOV, AVI, MKV or WEBM file (up to 500 MB) | Live playback with boxes, then the final report. The file is deleted when you stop or switch source |
| **Live camera** | Click *Start camera* and allow access | Your camera analysed live. Needs `localhost` or HTTPS |
| **CCTV / IP camera** | Paste the stream address, e.g. `rtsp://user:pass@192.168.1.20:554/stream1` | The camera analysed live. The password is never shown |
| **Demo video** | Click *Play demo* | The bundled clip in a loop |

**Reading the screen**

| On the video | Meaning |
|---|---|
| Red box | Alert: a required item has been missing for over 3 s inside a zone |
| Orange box | Grace period: missing right now, not yet long enough to alert |
| Green box | Helmet and vest worn |
| Yellow box | Not fully visible: can't judge every item yet |
| Grey box | Outside every hazard zone (not checked) |
| `H:OK` / `H:NO` / `H:?` | Helmet worn / missing / can't tell (head not visible). `V:` is the same for the vest |
| `#3` | The person's tracking ID |

The KPI row shows the **analysed FPS**, the **model time** per frame, the **delay** (how old
a frame is when shown), the **people** in view and the **active alerts**. *Stop analysis* ends
the current source. For a finished upload, *Clear* deletes the file.

**The report** counts only people seen for at least 1 second:
- **violation**: at least one alert was raised for this person.
- **compliant**: no alert, and each item was seen worn more often than missing.
- **unclear**: an item was visible in under 30% of their frames, for example a back turned.

**Compliance** = compliant ÷ (compliant + violation).

## Architecture

### System overview

```mermaid
flowchart LR
    subgraph Sources
        U[Uploaded video]
        C["Browser camera<br/>(WebSocket JPEG)"]
        R["CCTV / IP camera<br/>(RTSP, HTTP)"]
        D[Demo clip]
    end

    subgraph Server["PPE Guard server (FastAPI)"]
        G["Frame grabber<br/>one-slot mailbox,<br/>drops old frames"]
        M["Monitor<br/>detect → track → rules"]
        S["Snapshot<br/>(latest result)"]
        SUM["Session summary<br/>report + alert photos"]
    end

    subgraph Outputs
        WS["Dashboard<br/>WebSocket, flow-controlled"]
        API["REST API<br/>/api/stats, /api/summary, …"]
        EV[events.jsonl]
        PROM["/metrics<br/>Prometheus"]
    end

    U --> G
    C --> G
    R --> G
    D --> G
    G --> M --> S
    M --> SUM
    S --> WS
    S --> API
    SUM --> API
    M --> EV
    S --> PROM
```

### What happens to each frame

```mermaid
flowchart LR
    F[Frame] --> P["Letterbox to 960 px<br/>(no square padding)"]
    P --> DET["YOLO26n<br/>CoreML · ONNX · PyTorch"]
    DET --> T["ByteTrack<br/>stable person IDs"]
    T --> A["Associate<br/>helmet → head<br/>vest → torso"]
    A --> Z{"In a hazard<br/>zone?"}
    Z -- no --> OK[Not checked]
    Z -- yes --> TM["Per-person timers<br/>3 s grace + vote"]
    TM -- violation confirmed --> AL["Alert event<br/>+ photo"]
    TM --> V[Draw boxes and status]
```

Measured cost on the M3 with CoreML: model about 6 ms, tracking and rules 0.45 ms, JPEG for
viewers about 2 ms.

### Threads and flow control (why latency stays bounded)

```mermaid
sequenceDiagram
    participant Cam as Capture thread
    participant Box as One-slot mailbox
    participant Mon as Analysis thread
    participant WS as Viewer WebSocket
    participant B as Browser
    Cam->>Box: put(frame) replaces any unread frame (counted as dropped)
    Mon->>Box: take latest frame
    Mon->>Mon: detect, track, rules, draw
    Mon-->>WS: publish snapshot
    WS->>B: JPEG (only if a credit is left)
    B-->>WS: ack after the image is shown (credit back)
```

There is a bounded queue at every hop. When the input is faster than the model, the oldest
frames are dropped, never queued, so the delay a viewer sees does not grow. The browser camera
uses the same idea: the page sends the next frame only after the server acknowledges the
previous one.

### Design decisions

| Decision | Why |
|---|---|
| YOLO26n (nano, one-stage) | Real time on a laptop. Fine-tuned at 960 px because missed violations were mostly small heads (+0.042 mAP50 vs 640 px) |
| CoreML on the Neural Engine | 6.2 ms vs 20.9 ms in PyTorch on the GPU, the same accuracy, and a steady p99 |
| Stages exchange plain dataclasses (`schema.py`) | Backends can be swapped; tests run with a fake detector and no PyTorch |
| Alerts need 3 s and a majority vote | One wrong frame must never page a supervisor |
| Browser captures the camera, not the server | A cloud server has no camera; the same code works locally and hosted |
| One shared model, one Monitor per source | Loading the model once saves memory; each source still gets its own IDs, timers and report |

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11–3.12, HTML/CSS/JavaScript (single-file dashboard, no framework) |
| Model | Ultralytics **YOLO26n**, fine-tuned with PyTorch (MPS backend on Apple Silicon) |
| Inference | **CoreML** (Apple Neural Engine, FP16), **ONNX Runtime** (CPU, FP32/INT8), PyTorch |
| Computer vision | OpenCV (video I/O, RTSP, drawing), NumPy |
| Tracking | ByteTrack (own implementation), SciPy (Hungarian matching) |
| Web service | **FastAPI**, Uvicorn, WebSockets, MJPEG, python-multipart (uploads) |
| Config | Pydantic + YAML, validated at start-up |
| Monitoring | Prometheus client (`/metrics`), Prometheus in `docker compose` |
| Packaging | **uv**, Docker (multi-stage, no PyTorch), Docker Compose |
| Quality | pytest (57 tests), Ruff, GitHub Actions CI |

## Run it locally

### 1. Install (macOS on Apple Silicon, or Linux)

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```bash
git clone https://github.com/kg7825881/PP3-safety.git
cd PP3-safety
uv venv --python 3.12              # first time only: re-running it EMPTIES an existing .venv
uv pip install -e ".[train,dev]"   # serving exported models only: uv pip install -e ".[dev]"
```

### 2. Get the model

The fine-tuned weights and their exports are large, so they are not in git. Train them with
[docs/02-training.md](docs/02-training.md), then export with [docs/03-export.md](docs/03-export.md).
They land in `weights/`. The pretrained COCO weights for the baseline download automatically.

### 3. Start the dashboard

```bash
.venv/bin/ppe-guard serve -c configs/ppe.yaml
```

Open http://127.0.0.1:8000 and pick a source. To start analysing straight away, add
`-s path/to/video.mp4` (or `-s rtsp://…`, or `-s 0` for the webcam).

### 4. Other commands

```bash
# Run on a video without the web UI and save the annotated result
.venv/bin/ppe-guard run -c configs/ppe.yaml -s path/to/video.mp4 --no-display --save outputs/annotated.mp4

# Webcam in a desktop window (press q to quit)
.venv/bin/ppe-guard run -c configs/ppe.yaml

# Latency benchmark: models × devices -> benchmarks/baseline.{json,md}
.venv/bin/ppe-guard benchmark
```

### 5. Docker (Linux / CPU, with Prometheus)

```bash
docker compose up --build   # dashboard http://localhost:8000 · Prometheus http://localhost:9090
```

The image uses the ONNX model on CPU. For 30 FPS on CPU, switch to `configs/docker-fast.yaml`;
`docker-compose.yml` has a comment showing how.

### 6. Tests and lint

```bash
.venv/bin/pytest -q
```

```bash
.venv/bin/ruff check .
```

The tests use a fake detector and synthetic frames, so they need no weights, GPU or PyTorch and
finish in about 5 seconds. They cover detection plumbing, export backends, tracking, rules,
the API, uploads, the browser camera, CCTV URL checks, password hiding and the report.

## Results: accuracy and latency

All measured on a **MacBook Air M3 (16 GB, fanless)**. Raw numbers are in [`benchmarks/`](benchmarks).

### Detection accuracy (YOLO26n, 960 px, held-out test set of 120 images)

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| **all** | **0.949** | **0.891** | **0.930** |
| person | 0.983 | 0.975 | 0.984 |
| helmet | 0.949 | 0.890 | 0.939 |
| vest | 0.973 | 0.956 | 0.978 |
| no_helmet | 0.921 | 0.735 | 0.837 |
| no_vest | 0.918 | 0.898 | 0.913 |

Going from 640 to 960 px input raised test mAP50 from 0.888 to 0.930. After export to CoreML
FP16, test mAP50 is 0.926 (0.930 in PyTorch).

### Model latency per frame (960 px, 200 real images, pre- and post-processing included)

| Backend | mean ms | p99 ms | FPS |
|---|---|---|---|
| **CoreML FP16, Neural Engine (deployed)** | **6.2** | **6.7** | **160** |
| CoreML FP16, GPU | 10.0 | 10.3 | 100 |
| PyTorch, GPU (MPS) | 20.9 | 125.3 | 48 |
| PyTorch, CPU | 40.6 | 59.3 | 25 |
| ONNX Runtime, CPU | 55.4 | 56.9 | 18 |

The Neural Engine is **3.4× faster than PyTorch on the GPU**, and its p99 is 19× lower. The
whole loop on a test clip (detect, track, rules, draw) ran at 106 FPS vs 58 FPS with PyTorch.

### Live service: frame delay end to end (CoreML, battery, Low Power Mode)

| Input | Viewers | Analysed FPS | Dropped | Delay when shown, p50 / p95 |
|---|---|---|---|---|
| 30 FPS camera | 1 | 30.1 | 0% | **20 / 22 ms** |
| 30 FPS camera | 3 | 29.8 each | 0% | 25 / 33 ms |
| 120 FPS (overload) | 1 | 84 | 30% | 35 / 42 ms |

Under overload, frames are dropped and the delay stays bounded. Before viewers had flow control,
the p95 delay reached 75 ms with 3 viewers; acknowledgements brought it to 42 ms.

### CPU only (Docker on the M3, 4 threads, battery, Low Power Mode)

| Profile | Model | Analysed FPS | Delay p50 / p95 | Alerts on test clip | Val mean AP50 |
|---|---|---|---|---|---|
| `docker.yaml` (accurate) | 960 px FP32 ONNX | 13.4 | 100 / 175 ms | 5 | 0.855 |
| `docker-fast.yaml` | 640 px INT8 ONNX | **29.7** | **27 / 41 ms** | 5 | 0.796 |

How the CPU got there:
- Not padding 16:9 video to a square made the model 1.8× faster.
- 4 ONNX threads instead of the default 8 was 3.2× faster in Docker.
- INT8 quantization added another 1.5×.

### Tracking and alerts (validation set)

| Check | Result |
|---|---|
| Per worker, one frame: no-helmet recall / precision | 0.775 / 0.924 |
| Per worker, one frame: no-vest recall / precision | 0.724 / 0.948 |
| Simulated camera pan, 13,500 person boxes: ID switches | 5 (98% of people keep one ID) |
| Same, with 30% of detections dropped | 22 (95% keep one ID) |
| Tracking and rules cost per frame | 0.45 ms |

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/health` | Liveness, and the current source |
| GET | `/api/capabilities` | Available sources, upload limit, rule timings |
| GET / POST | `/api/source`, `/api/source/{demo,upload,stream,stop}` | Show, start or stop the source |
| GET | `/api/stats` | FPS; model, processing and frame-age percentiles; drops; people; alerts |
| GET | `/api/people`, `/api/alerts`, `/api/events` | People in view, active alerts, alert history |
| GET | `/api/summary`, `/api/snapshots/{id}.jpg` | Report for the current source, alert photos |
| GET | `/api/config` | Zones and rules in use |
| WS | `/ws` | Live annotated frames and state, flow-controlled |
| WS | `/ws/camera` | Browser camera: JPEG in, ack out |
| GET | `/stream.mjpg` | Plain MJPEG stream, e.g. for VLC or an `<img>` tag |
| GET | `/metrics` | Prometheus metrics |

## Project layout

```
PP3-safety/
├── src/ppe_guard/
│   ├── cli.py            ppe-guard run | serve | benchmark | ...
│   ├── config.py         typed YAML config (pydantic)
│   ├── schema.py         Detection, FrameResult, Track, events: what stages pass around
│   ├── video.py          file / webcam / RTSP reader and writer, password redaction
│   ├── live.py           capture thread + one-slot mailbox; PushGrabber for browser frames
│   ├── detector.py       PyTorch detector
│   ├── backends.py       CoreML and ONNX Runtime backends (no PyTorch needed)
│   ├── monitor.py        per-frame pipeline: detect → track → rules → draw
│   ├── tracking.py       ByteTrack
│   ├── rules.py          PPE-to-person matching, zones, timers, alerts
│   ├── summary.py        per-source report and alert photos
│   ├── service.py        FastAPI app: sources, REST, WebSockets, MJPEG
│   ├── telemetry.py      Prometheus metrics
│   ├── visualize.py      boxes, labels and the overlay
│   ├── dataset.py        dataset audit, leak-resistant splits
│   ├── train.py, evaluate.py, export.py, quantize.py
│   ├── benchmark.py, metrics.py, devices.py, pipeline.py
│   └── dashboard/index.html   the whole web UI
├── configs/              ppe.yaml (Mac, CoreML) · docker.yaml · docker-fast.yaml · dataset config
├── tests/                57 tests, no model weights needed
├── scripts/              measurement scripts (latency, tracking, service load, profiling)
├── benchmarks/           committed results (JSON + Markdown)
├── docs/                 architecture and write-ups for each stage
├── deploy/prometheus.yml
├── Dockerfile · docker-compose.yml · .github/workflows/ci.yml
└── weights/ data/ outputs/   large or local files, git-ignored
```

## Documentation

| Document | What's inside |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | The whole system, data flow, design decisions |
| [01 Baseline](docs/01-baseline.md) | Detector, benchmark method, first latency numbers |
| [02 Training](docs/02-training.md) | Data audit, fine-tuning, results, error analysis |
| [03 Export](docs/03-export.md) | CoreML and ONNX, Neural Engine, accuracy after export |
| [04 Tracking and rules](docs/04-tracking-rules.md) | ByteTrack, PPE matching, zones, alert timing |
| [05 Service](docs/05-service.md) | Threads, API, flow-controlled streaming, load test |
| [06 Ops](docs/06-ops.md) | Docker without PyTorch, 30 FPS on CPU, Prometheus, CI |
| [07 Sources](docs/07-sources.md) | Upload, browser camera, CCTV, report, security |

Each document ends with interview questions and answers about its stage.

## Limitations and roadmap

**Known limits**
- The test set is small (120 images), and the dataset mixes real and generated images, so
  accuracy on real sites is **not yet proven**. Tracking was evaluated on simulated camera
  motion, not real site footage.
- Small or distant heads are the hardest case: no-helmet recall is 0.735. Hats can be mistaken
  for helmets.
- The server analyses one source at a time, shared by everyone who opens the page. That is fine
  locally; a public deployment needs a session per visitor (see
  [docs/07-sources.md §6](docs/07-sources.md)).
- It is a monitoring aid, not a safety certification.

**Next**
- [ ] Evaluate on real site video, and fine-tune on it
- [ ] A separate session for each visitor, then host on Hugging Face Spaces (Docker, HTTPS)
- [ ] Persistent event store and a Grafana dashboard
- [ ] Authentication and alert notifications (email, Slack)

## Dataset credit and licences

- **Dataset:** [Ultralytics Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe)
  by the Ultralytics team (November 2026), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made for this project: 5 of the
  12 classes used (person, helmet, vest, no_helmet, no_vest), the data re-split, and 2
  near-duplicate images removed. Details: [docs/02-training.md](docs/02-training.md).
- **Model:** [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics), licensed AGPL-3.0.
  The fine-tuned model is a derivative work, and this repository publishes its source code.
- **Tracking:** ByteTrack, from Zhang et al., *ByteTrack: Multi-Object Tracking by Associating
  Every Detection Box* (ECCV 2022), reimplemented here.
- **Demo footage:** the demo clip is a synthetic pan across `bus.jpg`, a sample image shipped
  with Ultralytics, made by `scripts/make_test_video.py`. It is for smoke tests only, not for
  judging accuracy.
