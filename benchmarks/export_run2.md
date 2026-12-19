| Model | Device | imgsz | mean ms | p50 | p95 | p99 | max | FPS | pre | infer | post |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ppe_yolo26n_960.pt | mps | 960 | 20.89 | 16.87 | 24.54 | 125.27 | 127.51 | 47.9 | 1.02 | 16.83 | 3.04 |
| ppe_yolo26n_960.pt | cpu | 960 | 40.6 | 38.41 | 59.09 | 59.29 | 59.46 | 24.6 | 0.79 | 39.57 | 0.24 |
| ppe_yolo26n_960_nms_fp32.mlpackage | coreml:cpu_only | 960 | 34.29 | 34.27 | 34.72 | 35.05 | 35.56 | 29.2 | 0.43 | 33.5 | 0.36 |
| ppe_yolo26n_960_nms_fp32.mlpackage | coreml:cpu_and_gpu | 960 | 11.43 | 11.4 | 11.64 | 11.69 | 11.71 | 87.5 | 0.4 | 10.69 | 0.34 |
| ppe_yolo26n_960_nms_fp32.mlpackage | coreml:cpu_and_ne | 960 | 34.32 | 34.3 | 34.67 | 35.12 | 35.62 | 29.1 | 0.44 | 33.52 | 0.36 |
| ppe_yolo26n_960_nms_fp32.mlpackage | coreml:all | 960 | 11.43 | 11.41 | 11.62 | 11.7 | 11.79 | 87.5 | 0.4 | 10.69 | 0.34 |
| ppe_yolo26n_960_nms_fp16.mlpackage | coreml:cpu_only | 960 | 20.38 | 20.35 | 20.55 | 20.6 | 21.1 | 49.1 | 0.42 | 19.61 | 0.36 |
| ppe_yolo26n_960_nms_fp16.mlpackage | coreml:cpu_and_gpu | 960 | 10.03 | 10.01 | 10.23 | 10.29 | 10.31 | 99.7 | 0.4 | 9.29 | 0.34 |
| ppe_yolo26n_960_nms_fp16.mlpackage | coreml:cpu_and_ne | 960 | 6.26 | 6.21 | 6.6 | 6.75 | 6.78 | 159.8 | 0.43 | 5.46 | 0.36 |
| ppe_yolo26n_960_nms_fp16.mlpackage | coreml:all | 960 | 6.24 | 6.21 | 6.41 | 6.66 | 6.94 | 160.3 | 0.43 | 5.45 | 0.36 |
| ppe_yolo26n_960_nms_w8.mlpackage | coreml:cpu_only | 960 | 20.44 | 20.4 | 20.69 | 20.85 | 21.2 | 48.9 | 0.42 | 19.67 | 0.36 |
| ppe_yolo26n_960_nms_w8.mlpackage | coreml:cpu_and_gpu | 960 | 14.23 | 12.44 | 20.11 | 20.6 | 20.9 | 70.3 | 0.47 | 13.37 | 0.4 |
| ppe_yolo26n_960_nms_w8.mlpackage | coreml:cpu_and_ne | 960 | 6.21 | 6.19 | 6.4 | 6.5 | 7.31 | 160.9 | 0.43 | 5.42 | 0.36 |
| ppe_yolo26n_960_nms_w8.mlpackage | coreml:all | 960 | 6.23 | 6.2 | 6.46 | 6.62 | 7.09 | 160.6 | 0.43 | 5.44 | 0.36 |
| ppe_yolo26n_960_e2e_fp16.mlpackage | coreml:cpu_only | 960 | 20.38 | 20.34 | 20.62 | 20.68 | 20.83 | 49.1 | 0.42 | 19.9 | 0.05 |
| ppe_yolo26n_960_e2e_fp16.mlpackage | coreml:cpu_and_gpu | 960 | 9.86 | 9.81 | 10.05 | 10.2 | 10.33 | 101.4 | 0.4 | 9.41 | 0.05 |
| ppe_yolo26n_960_e2e_fp16.mlpackage | coreml:cpu_and_ne | 960 | 6.23 | 6.17 | 6.59 | 6.63 | 7.17 | 160.6 | 0.42 | 5.75 | 0.05 |
| ppe_yolo26n_960_e2e_fp16.mlpackage | coreml:all | 960 | 6.18 | 6.16 | 6.37 | 6.48 | 6.54 | 161.7 | 0.42 | 5.71 | 0.05 |
| ppe_yolo26n_960_nms_fp32.onnx | onnxruntime:cpu | 960 | 55.42 | 55.58 | 56.39 | 56.88 | 57.49 | 18.0 | 0.44 | 54.58 | 0.4 |
| ppe_yolo26n_960_e2e_fp32.onnx | onnxruntime:cpu | 960 | 57.02 | 57.06 | 57.7 | 58.0 | 58.61 | 17.5 | 0.45 | 56.52 | 0.06 |

_Environment: power: AC Power, machine: arm64, processor: arm, macos: 27.2.1, python: 3.12.16, torch: 2.15.0, ultralytics: 8.4.216_
