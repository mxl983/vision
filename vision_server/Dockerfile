FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

COPY vision_server/requirements.txt /tmp/requirements.txt
# CPU PyTorch wheels (neural depth). GPU hosts: install CUDA torch instead or use --build-arg.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/requirements.txt

# Vendored upstream + weights (same paths as compose defaults /vda and /models — no bind mounts required).
COPY third_party/Video-Depth-Anything /vda
COPY vision_server/models /models

COPY vision_server/app /app/app

EXPOSE 8010

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010"]
