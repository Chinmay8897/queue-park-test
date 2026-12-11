"""Structured JSON logging with strict RTSP/HTTP credential masking."""
import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from app.services.frame_source import mask_credentials

STRUCTURED_EXTRA_FIELDS = (
    "stream_id",
    "job_id",
    "mode",
    "p95_ms",
    "reconnect_count",
    "fps_actual",
    "frames_processed",
)


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return mask_credentials(value)
    if isinstance(value, dict):
        return {k: _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(v) for v in value]
    return value


class CredentialMaskingFilter(logging.Filter):
    """Mask RTSP/HTTP credentials on log records before formatting."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = mask_credentials(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(_sanitize_value(arg) for arg in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: _sanitize_value(v) for k, v in record.args.items()}
        for field in STRUCTURED_EXTRA_FIELDS:
            if hasattr(record, field):
                setattr(record, field, _sanitize_value(getattr(record, field)))
        return True


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON with telemetry/stream context."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": mask_credentials(record.getMessage()),
        }
        for field in STRUCTURED_EXTRA_FIELDS:
            if hasattr(record, field):
                val = getattr(record, field)
                if val is not None:
                    payload[field] = _sanitize_value(val)

        if record.exc_info:
            payload["exception"] = mask_credentials(self.formatException(record.exc_info))

        return json.dumps(payload, default=str)


def configure_logging(log_level: str = "INFO", log_format: str = "json") -> None:
    """Configure application logger with JSON formatter and credential masking."""
    app_logger = logging.getLogger("queue_parking_studio")
    level = getattr(logging, log_level.upper(), logging.INFO)
    app_logger.setLevel(level)

    # Avoid duplicate handlers across reloads/tests
    for existing in list(app_logger.handlers):
        if getattr(existing, "_studio_configured", False):
            app_logger.removeHandler(existing)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler._studio_configured = True  # type: ignore[attr-defined]
    handler.addFilter(CredentialMaskingFilter())
    if log_format.lower() == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )

    app_logger.addHandler(handler)
    # Keep propagation enabled so pytest caplog captures LogRecords cleanly.
    app_logger.propagate = True
