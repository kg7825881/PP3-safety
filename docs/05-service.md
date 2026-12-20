# Days 9–10 — Web Service, Live Stream and Dashboard

**Goal:** make the monitor usable by people who never open a terminal: a live annotated video,
the people in view, alerts as they happen, and an API other systems can call.

```bash
.venv/bin/ppe-guard serve -c configs/ppe.yaml -s data/videos/test_pan.mp4
# open http://127.0.0.1:8000
```

![Dashboard](images/dashboard.jpg)

## 1. Architecture: three threads, one direction of data

```
 camera / file                     processor thread                      asyncio event loop
┌──────────────┐  newest frame  ┌───────────────────────┐  Snapshot    ┌──────────────────────┐
│ frame-grabber│──(1 slot)─────▶│ Monitor.process        │─(immutable)─▶│ REST  /api/*          │
│ paces files, │  older frame   │ detect→track→rules→draw│  + wake-up   │ WS    /ws  (acked)    │
│ counts drops │  is DROPPED    │ JPEG only if watched   │              │ MJPEG /stream.mjpg    │
└──────────────┘                └───────────────────────┘              │ GET / (dashboard)     │
                                         │ events                       └──────────────────────┘
                                         └──▶ outputs/events.jsonl
```

| Piece | File | Job |
|---|---|---|
| `Monitor` | `monitor.py` | One frame in → people, events, annotated frame out. Shared by CLI and service |
| `FrameGrabber` | `live.py` | Capture thread with a one-slot mailbox; paces files like a camera |
| `LiveService` | `service.py` | Processor thread, snapshots, event log, stats |
| `create_app` | `service.py` | FastAPI routes; the service can be injected (tests use a fake detector) |
| Dashboard | `dashboard/index.html` | Plain HTML + JavaScript, no build step or CDN (works offline on site) |

### Decisions and why
1. **Refactor first (`Monitor`).** The CLI loop and the service run the exact same per-frame code,
   so the API can't drift from what was benchmarked and tested. The refactor reproduced the same
   5 alerts on the test clip.
2. **One-slot mailbox, drop the oldest frame.** A camera doesn't wait. With an unbounded queue, a
   slow moment makes every later frame later: latency grows without limit. With one slot, the
   processor always takes the newest frame, and drops are *counted* and shown on the dashboard.
3. **Video time survives drops.** Each captured frame keeps its own index and timestamp, so the
   rules' 3-second timers stay right even when frames in between are skipped.
4. **Immutable snapshots.** The processor builds a new `Snapshot` (JPEG + metadata) per frame and
   swaps a reference; the event loop only reads. Detection never waits for a client; clients
   never see half-updated state.
5. **JPEG only when someone watches.** Encoding costs about 2 ms per frame (below); with no viewer
   it is skipped.
6. **Flow-controlled WebSocket.** Each viewer may have at most 2 unacknowledged frames; the
   browser acks after decoding each image. My first version simply pushed every frame: at 120 FPS
   frames queued in network buffers and the p95 age at 3 viewers was 75 ms. With acks it was
   42 ms. A slow viewer now gets fewer frames, but recent ones.
7. **Events are never dropped.** Frames may be skipped; events are not. Each viewer tracks the last
   event id it received, and every frame message carries all newer events.
8. **Localhost by default.** There is no authentication yet, and the stream shows people. `--host`
   must be set explicitly to expose it.

## 2. API

| Method | Path | Returns |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/health` | `{"status": "ok"}`; **503** if capture failed (e.g. camera unplugged) |
| GET | `/api/stats` | FPS, model / processing / frame-age percentiles, drops, people, alerts, viewers |
| GET | `/api/people` | People in view: id, box, zone, helmet, vest, alerting, pending |
| GET | `/api/alerts` | Alerts currently open |
| GET | `/api/events?limit=50&after_id=0` | Recent events, newest first; `after_id` for polling |
| GET | `/api/config` | Rules, zones, tracker and model settings |
| GET | `/stream.mjpg` | MJPEG video (an `<img>` tag, VLC or curl can show it) |
| WS | `/ws` | Text: JSON `hello`, `frame` (people, new events, stats twice a second), `stats`. Binary: the JPEG after each `frame`. Client sends `ack` after each image |

FastAPI also serves interactive docs at `/docs` (OpenAPI).

## 3. Measurements (`scripts/measure_service.py`)

**Conditions:** MacBook Air M3 on **battery with Low Power Mode on** (recorded in the JSON). Absolute
speeds are therefore lower than in `03-export.md`; comparisons within the table are fair. The
viewers are a Python script on the same machine. Frame age = time since the frame was read from
the source.

| Source | Viewers | Processing p50 | Dropped | Age when published p50 / p95 | Age when received p50 / p95 | FPS per viewer |
|---|---|---|---|---|---|---|
| 30 FPS | 0 | 14.7 ms | 0% | 15 / 20 ms | – | – |
| 30 FPS | 1 | 13.9 ms | 0% | 14 / 15 ms | 20 / 22 ms | 30.1 |
| 30 FPS | 3 | 13.4 ms | 0% | 14 / 15 ms | 25 / 33 ms | 29.8 |
| 120 FPS | 0 | 9.2 ms | 11% | 11 / 18 ms | – | – |
| 120 FPS | 1 | 11.5 ms | 30% | 15 / 16 ms | 35 / 42 ms | 83.9 |
| 120 FPS | 3 | 11.4 ms | 30% | 15 / 16 ms | 35 / 42 ms | 28.2 |

What it shows:
1. **At camera rate (30 FPS) nothing is dropped**, and a viewer sees each frame 20 ms after
   capture (p50), 22 ms p95. Three viewers add a few milliseconds.
2. **Overload is handled as designed.** At 120 FPS, faster than the model can go, 30% of frames are
   dropped, yet frames are still only ~15 ms old when published: latency stays bounded.
3. **JPEG encoding costs about 2 ms per frame** (120 FPS: 9.2 ms with no viewer vs 11.5 ms with one).
4. **Per-frame time is higher at 30 FPS than at 120 FPS** (14 vs 9–11 ms). A likely cause is that the
   chips clock down while idle between frames; not verified.
5. **With 3 viewers each got ~28 FPS at 120 FPS.** The three viewers share one Python process, whose
   own overhead is included; a browser was not measured this way.

## 4. Testing without model weights (`tests/test_service.py`)
A `FakeDetector` always sees one worker without a helmet; a `FakeSource` yields gray frames. Tests:
health, stats, the alert reaching `/api/events`, `/api/alerts` and `/api/people`; WebSocket order
(metadata then JPEG) and that no event is lost; a viewer that never acks gets exactly 2 frames;
`/health` returns 503 when the camera fails; the grabber keeps only the newest frame. 42 tests
in total run in about 2 seconds.

## 5. Limitations
1. **No authentication or TLS.** Bind to localhost, or put it behind a reverse proxy with auth.
2. **One camera per process.** Several cameras would need one `LiveService` each (and a model shared
   between them, or more compute).
3. **Events live in memory** (last 1000) and in `events.jsonl`; there is no database or retention
   policy yet.
4. Measured on battery in Low Power Mode, with Python viewers, on one machine; not across a network.
5. JPEG over WebSocket is simple but uses bandwidth (about 4 MB/s at 30 FPS for 960×540). For many
   remote viewers, a video codec (H.264 over WebRTC) would be the next step.

## 6. Interview questions
**Q: Why a separate capture thread?** So reading never waits for inference. Combined with a one-slot
mailbox, the processor always works on the newest frame; under overload we drop frames instead of
falling behind, and we count the drops.

**Q: Why not an `asyncio` pipeline?** Detection is CPU/accelerator-bound and calls native code; on
the event loop it would block every request. A dedicated thread keeps the loop free for clients.
OpenCV releases the GIL during heavy work; I did not verify this for coremltools, but the
measured frame ages show clients and detection did not block each other noticeably.

**Q: How do you stop a slow client from slowing everything down?** The processor never waits for
clients; it publishes immutable snapshots. Each WebSocket viewer gets the newest snapshot and at
most 2 unacknowledged frames, so slow viewers skip frames instead of building a backlog.

**Q: You found a bug in your own design. What was it?** I first pushed every frame to each viewer.
Under load, frames piled up in socket buffers, so the viewer saw older and older frames (p95 75 ms
at 3 viewers). Acknowledgements bounded it to 42 ms. The lesson: a bounded queue at every hop, not
just the first one.

**Q: Why can events not be dropped when frames can?** A frame is replaced by the next one a few
milliseconds later; a missed alert is gone. Frames are best-effort, events are reliable: each
viewer tracks the last event id it received.

**Q: Why MJPEG and WebSocket both?** MJPEG works anywhere (an `<img>` tag, VLC) with zero code. The
WebSocket carries video *and* metadata in order with flow control, which the dashboard needs.

**Q: How would you scale to 50 cameras?** One capture + processor per camera, batched inference on
a shared accelerator, events to a message queue and database, and H.264/WebRTC instead of JPEG for
viewers. Measure the model's throughput first: at ~6 ms per frame, one Neural Engine could serve
only about 5 cameras at 30 FPS.
