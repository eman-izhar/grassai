FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf-cache \
    SEG_ENGINE=auto \
    SEG_MODEL_ID=nvidia/segformer-b0-finetuned-ade-512-512

WORKDIR /code

# System libs for OpenCV headless runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# CPU-only PyTorch first (much smaller than the CUDA wheel), then the rest
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
 && pip install -r requirements.txt

COPY app ./app

EXPOSE 7860
# Hosts set $PORT (HF Spaces defaults to 7860, Render/Railway set their own)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
