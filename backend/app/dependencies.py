"""Shared FastAPI dependencies including optional bearer/API-key authentication."""
import hmac
from typing import Any

from fastapi import HTTPException, Request, WebSocket, status

from app.config import settings

MEDIA_QUERY_TOKEN_SUFFIXES = ("/mjpeg", "/video", "/frame0", "/events.csv")


def _extract_token_from_headers(headers: Any) -> str | None:
    """Extract bearer token or X-API-Key from request/websocket headers."""
    auth_header = headers.get("authorization", "")
    if auth_header:
        scheme, _, token = auth_header.strip().partition(" ")
        if scheme.lower() == "bearer" and token.strip():
            return token.strip()

    api_key = headers.get("x-api-key", "")
    if api_key and api_key.strip():
        return api_key.strip()

    return None


def _is_valid_token(provided: str | None) -> bool:
    """Verify token using constant-time comparison; fail closed if unconfigured."""
    expected = settings.api_access_token
    if not expected or not provided:
        return False
    return hmac.compare_digest(provided, expected)


def require_api_auth(request: Request) -> None:
    """Enforce bearer / X-API-Key authentication on protected routes when AUTH_ENABLED=True."""
    if not settings.auth_enabled:
        return

    token = _extract_token_from_headers(request.headers)
    if token is None and request.method == "GET" and request.url.path.endswith(MEDIA_QUERY_TOKEN_SUFFIXES):
        query_token = request.query_params.get("token", "").strip()
        if query_token:
            token = query_token

    if not _is_valid_token(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def verify_websocket_auth(websocket: WebSocket) -> bool:
    """Validate WebSocket client authentication when AUTH_ENABLED=True."""
    if not settings.auth_enabled:
        return True

    token = _extract_token_from_headers(websocket.headers)
    if token is None:
        query_token = websocket.query_params.get("token", "").strip()
        if query_token:
            token = query_token

    return _is_valid_token(token)
