FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/var/cache/huggingface \
    YOLO_CONFIG_DIR=/var/cache/ultralytics

WORKDIR /app
COPY backend ./backend
RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg colmap libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 \
      ca-certificates curl && \
    rm -rf /var/lib/apt/lists/* && \
    python -m pip install --upgrade pip && \
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install -r /app/backend/requirements.txt

# Ultralytics pulls torchvision from PyPI by default; that wheel may be CUDA-linked even when
# torch is CPU-only. Install the matching CPU wheel explicitly, then exercise its native NMS op.
RUN python -m pip install --no-deps --force-reinstall torchvision --index-url https://download.pytorch.org/whl/cpu && \
    python -c "import torch, torchvision; from torchvision.ops import nms; assert nms(torch.tensor([[0.,0.,1.,1.]]), torch.tensor([1.]), .5).tolist() == [0]"

COPY yolov8n-seg.pt ./yolov8n-seg.pt
COPY index.html ./index.html
COPY assets ./assets
RUN useradd --create-home --uid 10001 aero3d && \
    mkdir -p /var/data/aero3d /var/cache/huggingface /var/cache/ultralytics && \
    chown -R aero3d:aero3d /app /var/data/aero3d /var/cache/huggingface /var/cache/ultralytics
USER aero3d
WORKDIR /app/backend
EXPOSE 10000
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000}"]
