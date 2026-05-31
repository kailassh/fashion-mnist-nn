# ──────────────────────────────────────────────────────────────
# Fashion-MNIST Classifier — production image for Render
# ──────────────────────────────────────────────────────────────
# Uses Python 3.12 (stable torch CPU wheels) on a slim Debian base.
FROM python:3.12-slim

# Don't write .pyc files; stream stdout/stderr straight to the logs.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies first so this layer is cached across code changes.
# torch is pulled from the CPU-only index — the default wheel bundles CUDA
# and is multiple GB, which we don't need on Render's CPU instances.
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --extra-index-url https://download.pytorch.org/whl/cpu \
       -r requirements.txt

# Copy the application code, trained model, and sample images.
# (.dockerignore keeps the venv, raw data, and caches out of the image.)
COPY src/ ./src/
COPY app/ ./app/
COPY models/model_pytorch.pt ./models/model_pytorch.pt

# Render routes external traffic to this port.
EXPOSE 10000

# Bind to 0.0.0.0 so the container is reachable; honor $PORT if Render sets
# it, otherwise default to 10000.
CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-10000}"]
