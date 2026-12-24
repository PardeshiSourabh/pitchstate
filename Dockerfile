# Two images from one file: "core" for everything that runs on the processor, "gpu" for reading the video.
FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN useradd --create-home app && mkdir -p /app/out && chown app /app/out
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

FROM base AS core
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY pitchstate pitchstate
COPY services services
USER app

FROM base AS gpu
COPY requirements-gpu.txt .
# The graphics libraries are about 3 GB. Finished downloads stay in a build cache, so a dropped connection costs little.
RUN --mount=type=cache,target=/root/.cache/pip pip install --cache-dir /root/.cache/pip --timeout 120 --retries 10 torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132
RUN --mount=type=cache,target=/root/.cache/pip pip install --cache-dir /root/.cache/pip --timeout 120 --retries 10 -r requirements-gpu.txt
# RF-DETR, which finds people, downloads its weights on the first start (about 400 MB). They stay in the "models" volume.
ENV RF_HOME=/models
RUN mkdir -p /models && chown app /models
COPY pitchstate pitchstate
COPY services services
USER app
