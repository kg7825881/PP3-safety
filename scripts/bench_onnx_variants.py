"""Model-only CPU latency of ONNX variants on 16:9 input (as letterboxed at run time).

Meant to run inside the Docker image (the deployment target):
  docker run --rm -v "$PWD/weights:/app/weights:ro" -v "$PWD/scripts:/app/scripts:ro" \
    --entrypoint python ppe-guard scripts/bench_onnx_variants.py weights/a.onnx weights/b.onnx
"""

import json
import sys
import time

import numpy as np

from ppe_guard.backends import OnnxBackend, letterbox


def main() -> None:
    threads = 4
    frame = (np.random.default_rng(0).random((540, 960, 3)) * 255).astype(np.uint8)
    for path in sys.argv[1:]:
        model = OnnxBackend(path, threads=threads)
        image, _ = letterbox(frame, model.image_size, auto=model.dynamic)
        for _ in range(5):
            model(image)
        ms = []
        for _ in range(40):
            t = time.perf_counter()
            model(image)
            ms.append((time.perf_counter() - t) * 1000)
        print(json.dumps({"model": path, "input": list(image.shape[:2]), "threads": threads,
                          "p50_ms": round(float(np.median(ms)), 1),
                          "p95_ms": round(float(np.percentile(ms, 95)), 1)}), flush=True)


if __name__ == "__main__":
    main()
