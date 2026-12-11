ARG BASE_IMAGE=ultralytics/ultralytics:8.4.227
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

# Install FFmpeg (with libx264) and curl for healthchecks without altering base CUDA PyTorch
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend

# Install pinned FastAPI/Uvicorn/Pydantic dependencies without overwriting PyTorch or Ultralytics
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy backend source and immutable core ML package
COPY backend/ /app/backend/
COPY core/ /app/core/

# Non-root user compatible with persistent volume mounts (/app/models, /app/backend/data, /app/backend/workspace)
RUN groupadd --gid 10001 --system appuser \
    && useradd --uid 10001 --gid 10001 --system --create-home --home-dir /home/appuser appuser \
    && mkdir -p /app/backend/data /app/backend/workspace /app/models /tmp/Ultralytics \
    && sed -i 's/\r$//' /app/backend/entrypoint.sh \
    && chmod 0755 /app/backend/entrypoint.sh \
    && chmod -R a+rX,a-w /app/core \
    && chown -R appuser:appuser /app/backend /app/models /home/appuser /tmp/Ultralytics

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

ENTRYPOINT ["/app/backend/entrypoint.sh"]
