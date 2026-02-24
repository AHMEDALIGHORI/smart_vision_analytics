# ===========================================================
# Smart Vision Analytics Platform - Dockerfile
# ===========================================================
# Multi-stage build optimized for GPU inference
# ===========================================================

# ---------- Stage 1: Builder ----------
FROM python:3.10-slim AS builder

WORKDIR /build

# System dependencies for OpenCV, dlib, and building wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config \
        libglib2.0-0 libsm6 libxext6 libxrender-dev \
        libgl1-mesa-glx libglib2.0-dev \
        libavcodec-dev libavformat-dev libswscale-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ---------- Stage 2: Runtime ----------
FROM python:3.10-slim AS runtime

LABEL maintainer="SVAP Team" \
      description="Smart Vision Analytics Platform" \
      version="1.0.0"

WORKDIR /app

# Runtime dependencies for OpenCV and media
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 libsm6 libxext6 libxrender1 \
        libgl1-mesa-glx libglib2.0-0 \
        libavcodec-dev libavformat-dev libswscale-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p logs models data

# Non-root user
RUN groupadd -r svap && useradd --no-log-init -r -g svap svap \
    && chown -R svap:svap /app
USER svap

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/status || exit 1

# Default: run API server
ENTRYPOINT ["python", "main.py"]
CMD ["--mode", "api", "--host", "0.0.0.0", "--port", "8000"]
