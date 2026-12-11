#!/usr/bin/env sh
set -eu

CORE_PT="/app/core/queue-parking-analytics/yolo11m.pt"
MODELS_DIR="/app/models"
ENGINE_PATH="${MODELS_DIR}/yolo11m_1280_fp16.engine"

mkdir -p "${MODELS_DIR}" /app/backend/data /app/backend/workspace

CUDA_AVAILABLE="0"
if python3 -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    CUDA_AVAILABLE="1"
fi

if [ "${ENABLE_TENSORRT:-false}" = "true" ] && [ "${CUDA_AVAILABLE}" = "1" ]; then
    if [ ! -f "${ENGINE_PATH}" ]; then
        echo "[entrypoint] Exporting FP16 TensorRT engine from ${CORE_PT}..."
        STAGE_PT="${MODELS_DIR}/yolo11m.pt"
        cp "${CORE_PT}" "${STAGE_PT}"
        if yolo export model="${STAGE_PT}" format=engine half=True imgsz=1280 && [ -f "${MODELS_DIR}/yolo11m.engine" ]; then
            mv "${MODELS_DIR}/yolo11m.engine" "${ENGINE_PATH}"
            rm -f "${STAGE_PT}" "${MODELS_DIR}/yolo11m.onnx"
            echo "[entrypoint] Exported TensorRT engine to ${ENGINE_PATH}."
        else
            rm -f "${STAGE_PT}" "${MODELS_DIR}/yolo11m.onnx" "${MODELS_DIR}/yolo11m.engine"
            echo "[entrypoint] WARNING: TensorRT export failed; falling back to ${CORE_PT}."
        fi
    fi

    if [ -f "${ENGINE_PATH}" ]; then
        export YOLO_MODEL_PATH="${ENGINE_PATH}"
    else
        export YOLO_MODEL_PATH="${CORE_PT}"
    fi
else
    echo "[entrypoint] Using PyTorch weights ${CORE_PT} (ENABLE_TENSORRT=${ENABLE_TENSORRT:-false}, CUDA=${CUDA_AVAILABLE})."
    export YOLO_MODEL_PATH="${CORE_PT}"
fi

exec uvicorn app.main:app --host 0.0.0.0 --port 8000
