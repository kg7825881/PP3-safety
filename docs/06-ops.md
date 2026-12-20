# Days 11–12 — Docker, CI, Prometheus Metrics and the CPU Path

**Goal:** run PPE Guard on any Linux machine without Apple hardware or PyTorch, watch it with
standard monitoring tools, and check every change automatically.

```bash
docker compose up --build   # dashboard http://localhost:8000 · Prometheus http://localhost:9090
```

## 1. What changed and why

| Change | Files | Why |
|---|---|---|
| Runtime vs training dependencies | `pyproject.toml` | Serving needs only ONNX Runtime and OpenCV. PyTorch + Ultralytics moved to the `train` extra |
| Dynamic-shape ONNX model | `export.py` (`fp32_dyn.onnx`), `backends.py` | A 16:9 frame runs at 960×544 instead of 960×960: 43% fewer pixels |
| ONNX thread count | `config.py` (`model.threads`), `configs/docker.yaml` | In Docker on the M3, 4 threads was 3.2× faster than the default 8 |
| INT8 quantization | `quantize.py` | Static INT8 convolutions, calibrated on 200 training images |
| Fast profile | `configs/docker-fast.yaml` | 640 px INT8 model: 30 FPS on CPU, at an accuracy cost |
| Prometheus `/metrics` | `telemetry.py`, `service.py` | Standard monitoring: rates, histograms, alerts by item and zone |
| Docker image | `Dockerfile`, `.dockerignore` | Two-stage build, no PyTorch, headless OpenCV, non-root user, health check |
| Compose stack | `docker-compose.yml`, `deploy/prometheus.yml` | Service + Prometheus with one command, ports bound to localhost |
| CI | `.github/workflows/ci.yml` | Lint and tests without PyTorch or weights, then build the image and check it |

Install for development now needs the extra: `uv pip install -e ".[train,dev]"`.

## 2. A faster CPU path

The Neural Engine path (6 ms) only exists on Apple hardware. On a Linux server the model runs on
the CPU with ONNX Runtime, which at 960×960 is far too slow for 30 FPS.

### 2.1 Don't pad 16:9 video to a square
A square model input wastes 44% of its pixels on gray padding when the frame is 16:9. Exporting
with a **dynamic input shape** lets the runtime pad only to the next multiple of 32 (YOLO's
stride), as Ultralytics does in its own rectangular validation. The model is fully
convolutional, so any size that is a multiple of 32 works.

Measured on the Mac, natively, battery + Low Power Mode (`scripts/bench_cpu_input.py`,
`benchmarks/cpu_input_shape.json`; absolute numbers are slower than on mains power):

| Model input | p50 | FPS |
|---|---|---|
| 960×960 (fixed) | 107.6 ms | 9.2 |
| 960×544 (dynamic) | 58.6 ms | 16.5 |

**Accuracy cost** on the validation set (`scripts/check_export.py`,
`benchmarks/export_accuracy_val_dynamic.json`): mean AP50 0.859 → 0.855. The dataset's images
have mixed aspect ratios, so each one gets its own padded size.

### 2.2 Thread count inside Docker
ONNX Runtime uses one thread per core by default. Inside Docker Desktop's Linux VM (8 vCPUs on
an M3 with 4 performance + 4 efficiency cores), the model alone took
(`benchmarks/docker_cpu.json`):

| Threads | 2 | **4** | 8 (default) |
|---|---|---|---|
| p50 | 84.9 ms | **44.6 ms** | 151.3 ms |

Natively on macOS the thread count made no measurable difference. My hypothesis is that with 8
threads, every layer waits for the slowest thread, and threads that land on efficiency cores
(or vCPUs that the VM descheduled) are slow. I did not verify the cause. The lesson stands:
**measure thread counts on the target machine**; it is a config value (`model.threads`), not code.

### 2.3 The service in Docker (30 FPS source, battery + Low Power Mode)

| | Default threads | 4 threads |
|---|---|---|
| Frames processed per second | 6.2 | **12.0** |
| Frames dropped | 79% | 60% |
| Model p50 | 157 ms | 70 ms |
| Frame age p50 / p95 | – | 90 / 121 ms |
| Alerts raised on the test clip | 5 | 5 |

The model takes 70 ms inside the service vs 45 ms alone, because video decoding, drawing and JPEG
encoding share the same 4 cores. **This is not real time at 30 FPS** on this machine in this
power mode. But the design holds: with 60% of frames dropped, frames are still at most ~0.1 s old
and the same 5 alerts fire, because the rules' timers use video time, not frame counts.

### 2.4 Reaching 30 FPS on CPU: where the time goes, then what it costs

**Profile first** (`scripts/profile_frame.py`, in Docker, one frame at a time, p50): decode 0.6 ms,
letterbox 0.3, **model 60.1**, NMS + decode 0.6, tracking + rules 0.5, drawing 0.4, JPEG 2.5.
The model is 92% of the frame, so only a faster model can reach the 33 ms budget.

**Every option, measured the same way** (`scripts/bench_onnx_variants.py` in Docker, model only, 4
threads; accuracy on the validation set through our own pipeline; `benchmarks/docker_cpu_variants.json`):

| Model | Input | p50 | Val mean AP50 | no_helmet recall @ P0.9 |
|---|---|---|---|---|
| 960-trained, FP32 (default) | 960×544 | 59.2 ms | **0.855** | **0.698** |
| 960-trained, INT8 | 960×544 | 51.3 ms | 0.850 | 0.704 |
| 960-trained, FP32, run at 640 | 640×384 | 27.6 ms | 0.800 | 0.587 |
| 960-trained, INT8, run at 640 | 640×384 | 22.6 ms | 0.792 | 0.559 |
| 640-trained, FP32 | 640×384 | 28.1 ms | 0.800 | 0.648 |
| **640-trained, INT8 (fast profile)** | 640×384 | **18.6 ms** | 0.796 | 0.626 |

What it shows:
1. **Input size is the big lever:** 640 instead of 960 is 2.1× faster (2.25× fewer pixels).
2. **INT8 helps less than expected:** 13–34% faster for −0.004 to −0.008 AP50. Only convolutions are
   integer; the SiLU activations between them stay FP32 and are converted at every layer. I did not
   profile how much time those conversions take.
3. **At 640, use the model trained at 640:** same mean AP50 as the 960-trained one run at 640, but
   better at the safety-critical class (no_helmet recall 0.648 vs 0.587). A model performs best at
   the input size it was trained at.
4. **The price of real time on CPU:** mean AP50 −0.059 and no_helmet recall −0.072 vs the default. Small,
   distant heads are what a smaller input loses first.

**The service in Docker** (30 FPS source, battery + Low Power Mode):

| Config | Processed FPS | Dropped | Model p50 | Frame age p50 / p95 | Alerts on the clip |
|---|---|---|---|---|---|
| `docker.yaml` (accurate) | 13.4 | 56% | 77 ms | 100 / 175 ms | 5 |
| `docker-fast.yaml` | **29.7** | **1.4%** | 25 ms | **27 / 41 ms** | 5 |

Both are kept: the choice is a product decision, not a technical one. With a camera covering a
wide area, small heads matter and the accurate profile (fewer frames, but better detection) is
the safer choice; the alert rules need 3 s of evidence, and 13 FPS gives 40 frames of it. For close
shots, such as a gate where workers walk past one by one, the fast profile is enough. On mains power
or a faster CPU the accurate profile may itself reach 30 FPS; that was not measured.

Not tried: running detection every other frame. A pipelined detector would compete for the same 4
cores, and with a one-slot mailbox, a slow model already skips frames.

## 3. The Docker image

* **Two stages.** The build stage installs with uv into a virtualenv; the runtime stage copies
  only that virtualenv. Dependencies are installed before the source is copied, so a code
  change rebuilds in seconds.
* **No PyTorch** (checked in CI): 583 MB. With PyTorch the image would be several times bigger.
* **Headless OpenCV.** `opencv-python` needs X11/OpenGL libraries; a server has no screen.
* **Non-root user**, **HEALTHCHECK** on `/health` (which returns 503 when the camera fails, so
  Docker marks the container unhealthy and `restart: unless-stopped` can act).
* **Weights and videos are mounted, not baked in.** Weights aren't in git (licence and size), so
  CI could not build an image that includes them; it also lets you swap models without a rebuild.
* Inside the container the server listens on `0.0.0.0` (or the published port can't reach it);
  compose publishes it on `127.0.0.1` only, because there is no authentication yet.

## 4. Prometheus metrics (`GET /metrics`)

| Metric | Type | Meaning |
|---|---|---|
| `ppe_frames_captured_total` / `_dropped_total` / `_processed_total` | counter | Frame flow |
| `ppe_model_latency_seconds` | histogram | Detector time per frame |
| `ppe_frame_age_seconds` | histogram | Capture → result published |
| `ppe_alerts_total{item, zone}` | counter | Alerts raised |
| `ppe_people_in_view`, `ppe_active_alerts`, `ppe_viewers` | gauge | Current state |
| `ppe_source_up` | gauge | 1 while frames arrive; 0 after an error or the end of a file |

Counters and gauges are read from the service **when Prometheus scrapes** (a custom collector),
so there is one source of truth and nothing extra per frame. Only the two histograms and the alert
counter are updated per frame or event. Example queries:

```
rate(ppe_frames_dropped_total[5m]) / rate(ppe_frames_captured_total[5m])   # drop rate
histogram_quantile(0.95, rate(ppe_frame_age_seconds_bucket[5m]))           # p95 frame age
increase(ppe_alerts_total{item="helmet"}[1h])                              # helmet alerts per hour
```

Verified with the compose stack: Prometheus reported the target as `up` and returned the p95
frame age from the histogram.

**Why histograms rather than the percentiles the dashboard shows?** The dashboard's percentiles
cover the last 500 frames of one process. Histogram buckets are counters: Prometheus can compute
percentiles over any time window and **add them up across cameras**, which you can't do with
percentiles.

## 5. CI (`.github/workflows/ci.yml`)
1. **test:** install runtime + dev dependencies only (no PyTorch), headless OpenCV, `ruff`, `pytest`.
   The tests use a fake detector and synthetic frames, so no weights are needed.
2. **docker:** build the image (layer cache in GitHub Actions), assert PyTorch is absent, and run
   the CLI.

Each step was reproduced locally (a fresh virtualenv without PyTorch: 44 tests pass; the
image build and both checks pass). The workflow itself runs on GitHub after you push.

## 6. Limitations
1. On CPU, 30 FPS needs the fast profile (640 px INT8, −0.059 mean AP50); the accurate profile ran
   at 13 FPS. All measured on battery in Low Power Mode, not on mains power or an x86 server.
2. No authentication or TLS, as on Days 9–10.
3. No Grafana dashboard or alerting rules yet (Prometheus only).
4. The image is built for the machine's own architecture (arm64 here); a multi-arch build
   (`docker buildx --platform linux/amd64,linux/arm64`) was not set up.
5. On Linux hosts, the `outputs/` bind mount must be writable by uid 1000 (the container user).

## 7. Interview questions
**Q: Why is PyTorch not in your production image?** It is only needed to train and export. The
deployed model is ONNX, run by ONNX Runtime: a smaller image, faster start, fewer
vulnerabilities to patch. CI asserts it stays out.

**Q: How did you nearly double CPU speed without retraining?** Video is 16:9, but the model input
was square, so 44% of the pixels were padding. A dynamic-shape export pads only to a multiple
of 32: 960×544. 1.8× faster for −0.004 mean AP50.

**Q: Tell me about a performance surprise.** In Docker, ONNX Runtime's default (one thread per
vCPU) was 3.2× slower than 4 threads, but natively it made no difference. I didn't assume; I
measured 2, 4 and 8 threads and made it a config value. My hypothesis is the slowest thread
(efficiency cores or a descheduled vCPU) holding up each layer.

**Q: Why mount weights instead of baking them into the image?** They're not in git, so CI couldn't
build the image otherwise, and swapping a model shouldn't need a rebuild. The trade-off: the
image alone isn't runnable; production would pull weights from a model registry at start.

**Q: Why histograms and not averages?** Averages hide the slow frames that cause missed alerts, and
percentiles can't be combined across processes. Histogram buckets can be summed and turned into
any percentile, over any window, for any number of cameras.

**Q: Your accurate container processes 13 of 30 frames per second. Is it broken?** No, it degrades as
designed: it always works on the newest frame, counts what it drops, and fires the same alerts,
because rules use video time.

**Q: How did you get to 30 FPS on CPU?** Profile first: the model was 92% of each frame, so nothing
else was worth optimizing. Then I measured six variants for speed and accuracy. Input size was the big
lever (2.1×); INT8 added 1.5× on the 640 model. The fast profile runs at 29.7 FPS with 1.4% drops, at
−0.059 mean AP50. I kept both profiles, because which one is right depends on the camera.

**Q: Why did INT8 help so little at 960?** Only convolutions are integer; activations between them
stay FP32, so every layer converts back and forth. Converting the SiLU activations too, or a
quantization-aware model, may do better; I measured what I built rather than assuming the
textbook 2–4×.
