# Days 5–6 — Export to CoreML and ONNX, and Benchmarking Every Backend

**Goal:** run the 960 px PPE model on the hardware that suits it best, without losing accuracy,
and back every claim with a measurement.

```
                        .venv-export (torch 2.7, coremltools 9.0)
ppe_yolo26n_960.pt ──▶ python -m ppe_guard.export ──▶ *_nms_fp16.mlpackage   (deployed)
                                                  ├─▶ *_nms_fp32 / _w8 .mlpackage
                                                  ├─▶ *_e2e_*.mlpackage   (NMS-free head)
                                                  └─▶ *.onnx              (Linux / Docker)

                        .venv (runtime, no PyTorch needed for exported models)
frame ─▶ letterbox ─▶ CoreML or ONNX Runtime ─▶ NMS (CPU, ~0.3 ms) ─▶ decode ─▶ Detections
```

**Result:** CoreML FP16 on the Neural Engine runs the model in **6.2 ms**, against 17–25 ms for
PyTorch on the GPU, with the same accuracy. On the synthetic clip the full loop went from 58 to
**106 FPS**.

## 1. Tech stack added

| Tool | What it is | Why |
|---|---|---|
| **CoreML** | Apple's on-device inference framework | The only way to reach the **Neural Engine (ANE)** |
| **coremltools** | Converts PyTorch models to CoreML; also loads them from Python | Export and runtime on macOS |
| **`.mlpackage`** | CoreML "ML Program" format | Supports FP16 compute and weight compression |
| **ONNX** | Open, vendor-neutral model format | Runs anywhere; our Linux/Docker path |
| **ONNX Runtime** | Microsoft's inference engine for ONNX | Fast CPU inference, no PyTorch needed |
| **Compute units** | CoreML setting: `cpu_only`, `cpu_and_gpu`, `cpu_and_ne`, `all` | Lets us measure each chip separately |

## 2. Decisions and why

### 2.1 A separate export environment
coremltools 9.0 failed to convert with torch 2.15 (it is tested up to 2.7) and with NumPy 2.3
(it calls `int()` on one-element arrays, which NumPy 2.3 rejects). Downgrading the main
environment would affect training and everything else. Instead, exports run in `.venv-export`,
pinned in `requirements-export.txt`. The main environment only *loads* exported files, which works
with the newer versions. This is a common production pattern: pin the build toolchain separately
from the runtime.

### 2.2 Our own pre- and post-processing
An exported file contains only the network. `backends.py` does the rest:
- **letterbox**: resize keeping aspect ratio and center on gray (114) padding, with the same
  rounding as Ultralytics. A mismatch here silently costs accuracy.
- **NMS**: for the one-to-many head (below), with OpenCV's per-class `NMSBoxesBatched`.
- **decode**: undo the letterbox and clip boxes to the frame.

Benefits: the ONNX path needs no PyTorch (a much smaller Docker image), and every step is
unit-tested without weights (`tests/test_backends.py`). Check: on the same input our ONNX
decoding matches Ultralytics' own ONNX predictions to 4 decimals.

### 2.3 Which YOLO26 head: an unexpected finding
YOLO26 has **two heads**: an **NMS-free** one-to-one head (one box per object, at most 300) and a
**one-to-many** head whose overlapping candidates need NMS. Ultralytics 8.4.216 uses the
**one-to-many head + NMS by default** for `.pt` predict and validation. So every metric in
Days 3–4 describes that head. Exporting with `nms=False` switches to the other head.

Measured on validation through our pipeline (`scripts/check_export.py`; AP50 is our COCO-style
implementation, so compare rows with each other, not with Ultralytics' 0.875):

| Model | Mean AP50 | no_helmet AP50 / recall at P ≥ 0.9 | no_vest AP50 / recall at P ≥ 0.9 |
|---|---|---|---|
| PyTorch `.pt` (reference) | 0.856 | 0.762 / 0.693 | 0.738 / 0.715 |
| one-to-many + NMS, ONNX FP32 | 0.859 | 0.762 / 0.698 | 0.736 / 0.723 |
| one-to-many + NMS, CoreML FP32 (GPU) | 0.859 | 0.762 / 0.698 | 0.736 / 0.723 |
| **one-to-many + NMS, CoreML FP16 (ANE)** | **0.862** | **0.769 / 0.704** | **0.745 / 0.723** |
| one-to-many + NMS, CoreML 8-bit weights (ANE) | 0.862 | 0.770 / 0.693 | 0.740 / 0.723 |
| NMS-free, ONNX FP32 | 0.868 | 0.752 / 0.637 | 0.786 / 0.669 |
| NMS-free, CoreML FP16 (ANE) | 0.868 | 0.750 / 0.631 | 0.785 / 0.654 |
| NMS-free, CoreML 8-bit weights (ANE) | 0.866 | 0.740 / 0.620 | 0.784 / 0.638 |

Reading it:
1. **Export is faithful.** One-to-many ONNX FP32 is within 0.003 of PyTorch; the small gap is
   square padding (exported, fixed 960×960) against PyTorch's rectangular padding.
2. **FP16 and 8-bit weights cost nothing measurable.** Detection is robust to this rounding.
3. **The NMS-free head finds fewer violations at our operating point** (no_helmet recall at
   P ≥ 0.9: 0.637 vs 0.698), despite a slightly higher mean AP50. We chose the model on
   violation recall, so we **keep the one-to-many head and run NMS ourselves**. With about 180
   no_helmet objects in validation the gap is plausible but not certain; we did not compute an
   interval for it.

### 2.4 FP16, not FP32 or 8-bit
- The **ANE computes only in FP16**. FP32 models fall back to the GPU or CPU (see the 34 ms
  `cpu_and_ne` FP32 row below: it never reached the ANE).
- "8-bit" in CoreML here means **k-means palettized weights**: each weight is an index into
  256 values. Activations and math stay FP16, so it halves the file (2.6 vs 4.9 MB) but is no
  faster on the ANE, and slower on the GPU (13–14 vs 10 ms) because weights are decompressed.
  For a 5 MB model the size saving doesn't matter, so FP16 is simpler.

## 3. Latency

MacBook Air M3, on mains power, Low Power Mode off. 200 real validation images (2048×1536),
960 px model, 10 warm-up runs. Mean ms per frame, model including pre- and post-processing.
Two complete runs back to back (`benchmarks/export_run1.md`, `export_run2.md`):

| Backend | Run 1 mean / p99 | Run 2 mean / p99 | FPS (run 2) |
|---|---|---|---|
| PyTorch, CPU | 45.1 / 65.4 | 40.6 / 59.3 | 25 |
| PyTorch, GPU (MPS) | 25.5 / 134.9 | 20.9 / 125.3 | 48 |
| ONNX Runtime, CPU, one-to-many | 54.5 / 68.6 | 55.4 / 56.9 | 18 |
| CoreML FP32, `all` (runs on GPU) | 11.5 / 12.2 | 11.4 / 11.7 | 87 |
| CoreML FP32, `cpu_and_ne` | 34.4 / 36.2 | 34.3 / 35.1 | 29 |
| CoreML FP16, `cpu_only` | 20.5 / 21.8 | 20.4 / 20.6 | 49 |
| CoreML FP16, `cpu_and_gpu` | 10.0 / 10.4 | 10.0 / 10.3 | 100 |
| **CoreML FP16, `cpu_and_ne`** | **6.2 / 6.4** | **6.3 / 6.8** | **160** |
| CoreML FP16, `all` | 6.2 / 6.5 | 6.2 / 6.7 | 160 |
| CoreML 8-bit, `cpu_and_ne` | 6.3 / 6.6 | 6.2 / 6.5 | 161 |
| CoreML 8-bit, `cpu_and_gpu` | 13.8 / 20.6 | 14.2 / 20.6 | 70 |
| CoreML FP16 NMS-free, `cpu_and_ne` | 6.3 / 6.7 | 6.2 / 6.6 | 161 |

What this shows:
1. **ANE is ~3× faster than PyTorch on the GPU, and far steadier.** PyTorch/MPS p99 is over
   120 ms (occasional stalls); CoreML on the ANE has p99 within 0.5 ms of its mean.
2. **`all` = `cpu_and_ne` for FP16.** CoreML already puts the whole model on the ANE.
3. **NMS costs about 0.3 ms** (post 0.36 ms vs 0.05 ms for the NMS-free head). So the
   one-to-many head's accuracy advantage is essentially free.
4. **Stage timings are exact here.** CoreML and ONNX Runtime calls block until done, unlike MPS
   (see `01-baseline.md`).
5. **ONNX on CPU is slowest (55 ms, 18 FPS).** That is the Docker path, and it misses the
   25 FPS target at 960 px. Options for Day 11–12: the 640 px model, a 16:9 export (fewer pixels
   than a square), or static INT8 quantization. Not yet tested.

**Full loop** (read + detect + draw + encode, synthetic 960×540 clip, two runs each):
PyTorch MPS 57.5–58.4 FPS, **CoreML FP16 106.2 FPS** in both runs. PyTorch had the advantage of
rectangular input here (960×544); the exported model always processes 960×960.

**Sustained 3 minutes** (`scripts/sustained_latency.py`, median per 10 s window): CoreML ANE
6.18–6.46 ms, PyTorch MPS 17.2–17.9 ms. Both drifted up about 3%, with no sign of thermal throttling.
Longer runs are untested.

## 4. Final check on test (scored once, after choosing)
Ultralytics' validator (an independent implementation of pre/post-processing) on the deployed
`ppe_yolo26n_960_nms_fp16.mlpackage`: **mAP50 0.926, mAP50-95 0.738**, against 0.930 / 0.740
for PyTorch. Per class in `benchmarks/eval_test_coreml_fp16.md`; no_vest dropped most
(0.913 → 0.893) but has only 50 test objects.

## 5. Limitations
1. Speed was measured on one machine, one session, plugged in. Battery and Low Power Mode will
   be slower; the benchmark JSON now records the power source.
2. coremltools 9.0 is used outside its tested torch version only for *loading*, which worked;
   conversion uses the tested pins.
3. The deployed CoreML model needs macOS. Linux uses ONNX (slower; see 3.5).
4. One trained model and validation set: the head comparison has no confidence interval.

## 6. Code walkthrough
- `export.py`: `VARIANTS` maps a file suffix to (format, quantization); `--head nms|e2e` picks
  the YOLO26 head through Ultralytics' `nms` argument (`False` = NMS-free, default = raw).
- `backends.py`: `letterbox`, `nms`, `decode`, and `CoreMLBackend` / `OnnxBackend`, each a
  callable from an RGB image to the raw output. Metadata embedded at export (class names,
  head type) is read back, so a file carries what it needs.
- `detector.py`: the file suffix chooses the backend; the rest of the system is unchanged.
  That is the payoff of passing only our own types between stages (`ARCHITECTURE.md`).
- `benchmark.py`: `.mlpackage` is measured once per compute-unit setting; `--source` accepts an
  image folder; the power source is recorded.
- `scripts/check_export.py`: AP50 and recall at P ≥ 0.9 for any list of backends.

## 7. Reproduce
```bash
uv venv .venv-export --python 3.12
uv pip install --python .venv-export/bin/python -r requirements-export.txt
uv pip install --python .venv-export/bin/python -e . --no-deps
.venv-export/bin/python -m ppe_guard.export          # 8 files in weights/

W=weights/ppe_yolo26n_960
.venv/bin/python scripts/check_export.py --targets $W.pt ${W}_nms_fp16.mlpackage@cpu_and_ne ${W}_e2e_fp16.mlpackage@cpu_and_ne
.venv/bin/ppe-guard benchmark --imgsz 960 --runs 200 -s data/datasets/ppe5/images/val -d mps cpu \
  -w $W.pt ${W}_nms_fp32.mlpackage ${W}_nms_fp16.mlpackage ${W}_nms_w8.mlpackage \
     ${W}_e2e_fp16.mlpackage ${W}_nms_fp32.onnx ${W}_e2e_fp32.onnx --tag export_run1
.venv/bin/python scripts/sustained_latency.py ${W}_nms_fp16.mlpackage $W.pt
.venv/bin/ppe-guard run -c configs/ppe.yaml -s data/videos/test_pan.mp4 --no-display
```

## 8. Interview questions
**Q: What is the Neural Engine and how do you use it?** A dedicated matrix-math accelerator on
Apple chips. It's not reachable from PyTorch; you convert to CoreML and allow it with compute
units. It only computes in FP16, so an FP32 model never runs on it.

**Q: How do you know the export didn't break accuracy?** I scored every exported variant on
validation through the same deployed code and compared it with PyTorch (within 0.003 AP50).
I also checked my decoding against Ultralytics' on identical input, and scored the final file
once on test with an independent validator.

**Q: What's the difference between FP16 and INT8 here?** FP16 halves the precision of both
weights and math; the ANE runs it natively. Our "8-bit" is weight palettization: smaller
file, same FP16 math, so no speed gain on this chip. True INT8 math needs activation
quantization and calibration data, and hardware that speeds it up.

**Q: YOLO26 is NMS-free; why do you run NMS?** It has both heads. Ultralytics uses the
NMS head by default, and on my validation data the NMS-free head found fewer violations at
90% precision. NMS costs 0.3 ms on the CPU, so I kept the more accurate head.

**Q: Why is the GPU p99 so bad in PyTorch?** Occasional frames stall for 100+ ms. I did not
isolate the cause; likely suspects are memory allocation and the GPU being shared with the
display. CoreML on the ANE runs a compiled model on a dedicated unit, and its p99 stays within
0.5 ms of the mean. For live video, steadiness matters as much as speed.

**Q: Why not just ship the PyTorch model?** About 3× slower, less steady, and it needs the
large PyTorch install at runtime. The CoreML file is 4.9 MB, faster, and leaves the GPU free.

**Q: Why two Python environments?** The converter supports older torch/NumPy than the trainer.
Pinning the export toolchain separately keeps both working, and the runtime only loads files.

**Q: What would you do for the Linux/Docker deployment?** ONNX Runtime on CPU, currently 18 FPS
at 960 px. To reach 25: a 16:9 input shape, the 640 px model, or calibrated INT8. I would
measure each against the same validation metrics before choosing.
