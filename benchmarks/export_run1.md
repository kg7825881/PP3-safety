| Model | Device | imgsz | mean ms | p50 | p95 | p99 | max | FPS | pre | infer | post |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ppe_yolo26n_960.pt | mps | 960 | 25.49 | 19.65 | 36.78 | 134.86 | 168.5 | 39.2 | 2.14 | 19.32 | 4.03 |
| ppe_yolo26n_960.pt | cpu | 960 | 45.09 | 42.88 | 64.48 | 65.37 | 65.89 | 22.2 | 1.12 | 43.68 | 0.28 |
| ppe_yolo26n_960_nms_fp32.mlpackage | coreml:cpu_only | 960 | 35.91 | 35.86 | 36.45 | 37.39 | 41.32 | 27.8 | 0.43 | 35.1 | 0.38 |
| ppe_yolo26n_960_nms_fp32.mlpackage | coreml:cpu_and_gpu | 960 | 16.6 | 15.71 | 22.46 | 27.24 | 61.04 | 60.2 | 0.61 | 15.47 | 0.52 |
| ppe_yolo26n_960_nms_fp32.mlpackage | coreml:cpu_and_ne | 960 | 34.39 | 34.33 | 34.97 | 36.21 | 36.98 | 29.1 | 0.43 | 33.59 | 0.36 |
| ppe_yolo26n_960_nms_fp32.mlpackage | coreml:all | 960 | 11.45 | 11.4 | 11.69 | 12.17 | 12.51 | 87.3 | 0.4 | 10.71 | 0.34 |
| ppe_yolo26n_960_nms_fp16.mlpackage | coreml:cpu_only | 960 | 20.51 | 20.44 | 20.88 | 21.8 | 22.06 | 48.7 | 0.41 | 19.74 | 0.36 |
| ppe_yolo26n_960_nms_fp16.mlpackage | coreml:cpu_and_gpu | 960 | 10.04 | 10.02 | 10.22 | 10.39 | 10.88 | 99.6 | 0.4 | 9.3 | 0.34 |
| ppe_yolo26n_960_nms_fp16.mlpackage | coreml:cpu_and_ne | 960 | 6.23 | 6.2 | 6.39 | 6.44 | 7.17 | 160.5 | 0.42 | 5.45 | 0.36 |
| ppe_yolo26n_960_nms_fp16.mlpackage | coreml:all | 960 | 6.24 | 6.22 | 6.38 | 6.51 | 6.53 | 160.4 | 0.42 | 5.45 | 0.36 |
| ppe_yolo26n_960_nms_w8.mlpackage | coreml:cpu_only | 960 | 20.41 | 20.39 | 20.62 | 20.7 | 21.23 | 49.0 | 0.41 | 19.64 | 0.36 |
| ppe_yolo26n_960_nms_w8.mlpackage | coreml:cpu_and_gpu | 960 | 13.82 | 12.42 | 19.7 | 20.62 | 20.72 | 72.4 | 0.45 | 12.98 | 0.39 |
| ppe_yolo26n_960_nms_w8.mlpackage | coreml:cpu_and_ne | 960 | 6.25 | 6.23 | 6.46 | 6.61 | 7.39 | 160.0 | 0.43 | 5.46 | 0.37 |
| ppe_yolo26n_960_nms_w8.mlpackage | coreml:all | 960 | 6.25 | 6.22 | 6.47 | 6.75 | 7.2 | 160.0 | 0.43 | 5.45 | 0.36 |
| ppe_yolo26n_960_e2e_fp16.mlpackage | coreml:cpu_only | 960 | 20.35 | 20.32 | 20.56 | 20.66 | 20.8 | 49.1 | 0.42 | 19.88 | 0.05 |
| ppe_yolo26n_960_e2e_fp16.mlpackage | coreml:cpu_and_gpu | 960 | 11.4 | 10.07 | 17.75 | 20.49 | 21.15 | 87.7 | 0.48 | 10.86 | 0.07 |
| ppe_yolo26n_960_e2e_fp16.mlpackage | coreml:cpu_and_ne | 960 | 6.27 | 6.23 | 6.59 | 6.69 | 6.96 | 159.4 | 0.43 | 5.79 | 0.05 |
| ppe_yolo26n_960_e2e_fp16.mlpackage | coreml:all | 960 | 6.27 | 6.25 | 6.56 | 6.66 | 6.86 | 159.4 | 0.43 | 5.79 | 0.05 |
| ppe_yolo26n_960_nms_fp32.onnx | onnxruntime:cpu | 960 | 54.47 | 54.42 | 56.03 | 68.6 | 71.38 | 18.4 | 0.44 | 53.64 | 0.4 |
| ppe_yolo26n_960_e2e_fp32.onnx | onnxruntime:cpu | 960 | 56.35 | 55.92 | 59.46 | 65.41 | 70.2 | 17.7 | 0.45 | 55.85 | 0.06 |

_Environment: power: AC Power, machine: arm64, processor: arm, macos: 27.2.1, python: 3.12.16, torch: 2.15.0, ultralytics: 8.4.216_
