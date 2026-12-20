# Sources: Upload, Live Camera, CCTV, Demo; and the Report

**Goal:** anyone can use PPE Guard from the dashboard, without a terminal: upload a video and
get a report, point their own camera at people, or connect a site's CCTV camera.

```bash
.venv/bin/ppe-guard serve -c configs/ppe.yaml     # open http://127.0.0.1:8000, pick a source
```

![Dashboard](images/dashboard.jpg)

## 1. The four sources

| Source | How frames arrive | Timing | Notes |
|---|---|---|---|
| **Upload a video** | File saved under a random name in a temp folder; read by the frame grabber | Played once at its own frame rate; video time | Deleted when you stop or switch source |
| **Live camera** | The **browser** opens the camera and sends JPEG frames over `/ws/camera` | Live: seconds since the first frame | Works the same when the server is in the cloud |
| **CCTV / IP camera** | The server opens the URL (`rtsp://`, `http(s)://`, `rtmp://`) | Live | Only if `service.allow_stream_urls`; 8 s connect timeout |
| **Demo video** | `service.demo_video`, looped | Video time | Hidden if the file is missing |

`ppe-guard serve` starts **idle**; `-s <file|url|index>` still starts a source at once (scripts,
Docker, kiosks).

### Why the browser opens the camera, not the server
On a laptop both would work, but a server in the cloud has no camera, so it can't open the
visitor's camera. Capturing in the browser (`getUserMedia`) and sending frames works locally
and in the cloud with the same code. Browsers allow camera access only on `https://` pages
or `http://localhost`.

### Flow control for the camera: one frame in flight
The page sends one JPEG, the server puts it in the same one-slot mailbox a camera thread
would use, and **acks once that frame is analysed**; only then does the page send the next.
So the camera never builds a backlog, whatever the network or model speed; it simply sends
fewer frames. Frames over 1280 px are scaled down in the browser first (less upload).

### Why CCTV URLs are switchable
A camera URL makes the **server** open a network connection to an address the user typed. On
a public server that is a server-side request forgery (SSRF) risk: anyone could make it probe
its internal network or cloud metadata endpoints. CCTV cameras are also usually on a private
network that a cloud server can't reach. So `service.allow_stream_urls` is on for local and
on-site use, and must be **off** on a public server; the dashboard then explains why.
Even when on, only network schemes are accepted (no `file://`, paths or device numbers).

**Passwords in camera URLs** (`rtsp://user:password@…`) are replaced by `***` everywhere they
are shown or logged, including OpenCV's own error messages, which repeat the full URL
(found in testing; there is a test for it).

## 2. One model, one source at a time
`SourceManager` owns one loaded model (`SharedDetector`, calls serialized with a lock) and the
source being analysed. Switching source stops the old one (deleting an uploaded file) and
starts a new `LiveService` with a **fresh Monitor**: new tracker IDs, new alert timers, new
report. Viewers' WebSockets follow the switch automatically: they get a `{"type": "source"}`
message and the page resets.

Bug found while testing: when the source switched, the page dropped the old source's frames,
so the acks the server was waiting for never came, and the viewer stalled with the new source
running. Fix: a viewer's frame credit resets on every switch.

## 3. The report (`summary.py`, `GET /api/summary`)
Fed every analysed frame. Per person (track ID), over the frames inside a zone, it counts how
often the helmet and vest were seen worn, missing or not visible.

| Verdict | Rule |
|---|---|
| violation | at least one alert was raised for this person |
| compliant | no alert, and each required item was seen worn more often than missing |
| unclear | no alert, but an item was visible in under 30% of the frames (back turned, cut off) |

People seen for under 1 s are left out (usually detector flicker). **Compliance** = compliant /
(compliant + violation); unclear people are not counted either way. Each alert keeps a JPEG
crop of the person at that moment (`/api/snapshots/{id}.jpg`, at most 200 kept, in memory only).
The dashboard shows the report live while a source runs, final when an upload ends, and can
download it as JSON.

On the demo clip: 4 people, 3 with alerts (2 helmet, 3 vest), 1 unclear; the same 5 alerts as
every earlier run.

## 4. The dashboard's explanations
* A one-paragraph intro, and a text for each source tab: what happens, what is kept.
* Every KPI label has a tooltip; the legend names each box colour in plain words.
* "How it works": detect → follow → match equipment to the person → decide when to alert,
  what `H:`/`V:` and `OK`/`NO`/`?` mean, what each number means, **limits** (an assistant, not a
  certification; small or back-turned heads; hats mistaken for helmets) and **privacy**.

## 5. Measurements and what is not verified
* Upload, demo, CCTV error path and the browser camera were tested in the browser with the
  real CoreML model.
* **Camera test used a stand-in**, not a real webcam: a canvas stream showing a demo frame, so
  no camera was switched on during testing. Server time per camera frame: 12 ms. End to end it
  reached **11 FPS** in the app's embedded browser. The limit was the browser's JPEG encoder:
  usually 7 ms, but about once every two seconds it stalled for 0.8–1 s. `canvas.toBlob` was
  worse (0.6 s spikes); the page now uses `OffscreenCanvas.convertToBlob`. WebP never stalled
  but took 62 ms a frame. **Chrome and Safari were not measured**: the Delay and FPS KPIs show
  the real numbers when you try it.
* A real RTSP camera was not available; tested: invalid URLs, a disabled server, an
  unreachable camera (fails after 8 s with a readable, password-free message).
* The "reconnecting…" pill seen once in Docker was not reproduced (90 s with the Docker CPU
  build, 0 disconnects). Most likely the container was restarted while the page was open: the
  page then keeps the last frame and retries every ≤5 s.

## 6. Before making it public (not done; hosting was postponed)
The code is ready for one user at a time. A public site also needs:
1. **One source per visitor.** Today one source is analysed at a time and everyone sees it:
   one visitor's upload replaces another's. Needed: a session per visitor (ID in a cookie), a
   `SourceManager` per session, a limit on concurrent sessions (the CPU fits ~1–2 live streams),
   and idle sessions closed after a timeout.
2. `allow_stream_urls: false`, a smaller `max_upload_mb`, a limit on video length.
3. **HTTPS** (browsers refuse camera access otherwise; hosts like Hugging Face Spaces provide it).
4. Rate limiting, and a short privacy notice. Uploaded videos show people: they are already
   deleted on stop, but a public site should also delete them after a maximum age.
5. Hosting: a container platform, not serverless (Vercel can't keep a model loaded or hold the
   WebSocket video connections). Hugging Face Spaces (Docker, free CPU tier) fits best.
6. Licence: Ultralytics YOLO is AGPL-3.0; serving it publicly requires offering the source
   code, which the public GitHub repository does.

## 7. API added
| Method | Path | Does |
|---|---|---|
| GET | `/api/capabilities` | Which sources exist here, upload limit, rule timings |
| GET | `/api/source` | Current source: kind, label, state (`running`/`finished`/`error`) |
| POST | `/api/source/demo` | Analyse the demo clip |
| POST | `/api/source/upload` | Multipart `file`; 415 wrong type, 413 too large, 422 unreadable |
| POST | `/api/source/stream` | `{"url": …}`; 400 not a camera URL, 403 turned off |
| POST | `/api/source/stop` | Stop, and delete an uploaded file |
| GET | `/api/summary` | The report |
| GET | `/api/snapshots/{id}.jpg` | Photo for alert `{id}` |
| WS | `/ws/camera` | Browser camera: JPEG in, `{"type": "ack"}` out |

Tests: `tests/test_sources.py` (12 tests, fake model and frames): idle start, demo + report +
snapshot, upload deleted after stop, wrong type / too large, URL checks, password hiding (also
in a real OpenCV failure), CCTV turned off, browser camera frames, viewers following a switch,
report verdicts.

## 8. Interview questions
**Q: Why does the browser capture the camera instead of the server?** The server may be in the
cloud, where it has no camera. Browser capture works in both places with one code path; the
server only ever sees frames, exactly like from any other source.

**Q: How do you stop a fast camera from flooding a slow server?** One frame in flight: the
page sends the next frame only after the server acks the previous one as analysed. The
throughput adapts to whichever side is slower, and there is never a queue.

**Q: What's the security risk of "connect your CCTV"?** The server opens an address the user
types: on a public server that's SSRF. So it is a setting (off for public deployments),
only network schemes are accepted, and passwords in URLs are never shown or logged. Testing
found OpenCV's own error message leaking the password; the fix redacts it at the source.

**Q: How would you make this multi-user?** A session per visitor with its own SourceManager
(tracker, rules, report) but one shared model, a cap on concurrent live sessions sized from the
measured per-frame cost, idle timeouts, and per-session upload storage with a maximum age.
