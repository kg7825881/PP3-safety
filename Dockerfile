# PPE Guard: the live service on CPU (ONNX Runtime). No PyTorch, no CoreML.
# Model weights and videos are NOT baked in; mount them (see docker-compose.yml).
#
#   docker build -t ppe-guard .
#   docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/weights:/app/weights:ro" \
#              -v "$PWD/data/videos:/videos:ro" ppe-guard
# then choose a source in the dashboard (demo, upload, camera, CCTV URL).

# ---- build stage: resolve and install dependencies into a virtualenv ----
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app
RUN uv venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
# Dependencies first, in their own layer: code changes don't reinstall them.
COPY pyproject.toml README.md ./
RUN mkdir -p src/ppe_guard && touch src/ppe_guard/__init__.py \
 && uv pip install . \
 # A server needs no GUI: the headless OpenCV build avoids libGL and X11 in the image.
 && uv pip uninstall opencv-python \
 && uv pip install "opencv-python-headless>=4.10"
COPY src ./src
RUN uv pip install --no-deps --reinstall .

# ---- runtime stage: only the virtualenv and configs ----
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 ppe
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /app
COPY configs ./configs
RUN mkdir -p outputs weights && chown ppe:ppe outputs
USER ppe
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
# Inside a container the server must listen on all interfaces to be reachable through the
# published port. There is no authentication: publish it only on trusted networks.
ENTRYPOINT ["ppe-guard", "serve", "-c", "configs/docker.yaml", "--host", "0.0.0.0"]
