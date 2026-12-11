"""Regression and security validation tests for production Docker, Caddy, and MediaMTX configs."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class _ComposeYamlLoader(yaml.SafeLoader):
    """YAML SafeLoader supporting Docker Compose !reset override tags."""


def _construct_reset(loader: yaml.SafeLoader, node: yaml.Node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    return None


_ComposeYamlLoader.add_constructor("!reset", _construct_reset)


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.load(f, Loader=_ComposeYamlLoader)
    assert isinstance(data, dict), f"Expected mapping in {path}"
    return data


def _extract_caddy_block(text: str, matcher: str) -> str:
    """Extract the brace-delimited Caddy handle block starting with `handle <matcher>`."""
    pattern = re.compile(rf"handle\s+{re.escape(matcher)}\s*\{{")
    match = pattern.search(text)
    assert match is not None, f"Missing Caddy handle block for {matcher}"
    depth = 1
    idx = match.end()
    while idx < len(text) and depth > 0:
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
        idx += 1
    assert depth == 0, f"Unclosed Caddy handle block for {matcher}"
    return text[match.start() : idx]


def test_docker_compose_no_latest_tags_and_hardening():
    """Verify Compose services pin versions (no :latest), set restart policy, log rotation, and private MediaMTX."""
    compose = _load_yaml(REPO_ROOT / "docker-compose.yml")
    cpu_compose = _load_yaml(REPO_ROOT / "docker-compose.cpu.yml")

    services = compose.get("services", {})
    assert {"caddy", "frontend", "backend", "mediamtx"} <= set(services.keys())

    for name, svc in services.items():
        assert svc.get("restart") == "unless-stopped", f"{name} missing restart: unless-stopped"

        image = svc.get("image")
        if image:
            assert ":latest" not in image and not image.endswith(":latest"), (
                f"Service {name} must not use :latest tag: {image}"
            )
            assert ":" in image, f"Service {name} image must pin an explicit tag: {image}"

        logging_cfg = svc.get("logging", {})
        assert logging_cfg.get("driver") == "json-file", f"{name} must use json-file logging"
        opts = logging_cfg.get("options", {})
        assert opts.get("max-size") == "20m", f"{name} log max-size must be 20m"
        assert str(opts.get("max-file")) == "5", f"{name} log max-file must be 5"

    # Verify MediaMTX pinned >= 1.22.1 and never exposed publicly on host ports
    mediamtx = services["mediamtx"]
    mtx_image = mediamtx["image"]
    assert mtx_image.startswith("bluenviron/mediamtx:")
    version_str = mtx_image.split(":", 1)[1].lstrip("v")
    version_tuple = tuple(int(part) for part in version_str.split(".")[:3])
    assert version_tuple >= (1, 22, 1), f"MediaMTX version too old: {mtx_image}"
    assert "ports" not in mediamtx, "MediaMTX must not publish public host ports"

    # Backend must mount persistent models, data, workspace and reserve NVIDIA GPU
    backend = services["backend"]
    assert backend.get("ipc") == "host"
    volume_targets = {str(v).split(":", 1)[1].split(":")[0] for v in backend.get("volumes", [])}
    assert {"/app/models", "/app/backend/data", "/app/backend/workspace"} <= volume_targets
    devices = backend["deploy"]["resources"]["reservations"]["devices"]
    assert any(d.get("driver") == "nvidia" for d in devices)

    # CPU override must switch BASE_IMAGE to -cpu and clear GPU reservation
    cpu_backend = cpu_compose["services"]["backend"]
    assert cpu_backend["build"]["args"]["BASE_IMAGE"] == "ultralytics/ultralytics:8.4.227-cpu"
    assert cpu_backend["deploy"]["resources"]["reservations"]["devices"] == []


def test_caddyfile_routing_streaming_and_limits():
    """Verify deploy/Caddyfile enforces HTTPS domain, 512MB upload cap, zero-buffer MJPEG, and timeouts."""
    caddy_text = (REPO_ROOT / "deploy" / "Caddyfile").read_text(encoding="utf-8")

    assert "{$DOMAIN:localhost}" in caddy_text or "${DOMAIN:-localhost}" in caddy_text

    mjpeg_block = _extract_caddy_block(caddy_text, "/api/streams/*/mjpeg")
    assert "reverse_proxy backend:8000" in mjpeg_block
    assert "flush_interval -1" in mjpeg_block
    assert "read_timeout 3600s" in mjpeg_block

    ws_block = _extract_caddy_block(caddy_text, "/api/streams/*/telemetry")
    assert "reverse_proxy backend:8000" in ws_block
    assert "read_timeout 3600s" in ws_block

    upload_block = _extract_caddy_block(caddy_text, "/api/jobs/upload")
    assert "max_size 512MB" in upload_block
    assert "reverse_proxy backend:8000" in upload_block

    api_block = _extract_caddy_block(caddy_text, "/api/*")
    assert "reverse_proxy backend:8000" in api_block
    assert "read_timeout 600s" in api_block

    assert "reverse_proxy frontend:3000" in caddy_text


def test_mediamtx_config_disables_control_api_and_public_protocols():
    """Verify deploy/mediamtx.yml keeps api: no and disables unused public protocols."""
    mtx_path = REPO_ROOT / "deploy" / "mediamtx.yml"
    raw = mtx_path.read_text(encoding="utf-8")
    assert re.search(r"(?m)^api:\s*no\s*$", raw), "mediamtx.yml must explicitly set `api: no`"

    cfg = _load_yaml(mtx_path)
    assert cfg.get("api") is False
    assert cfg.get("rtsp") is True
    assert cfg.get("rtspAddress") == ":8554"
    for disabled_key in ("metrics", "pprof", "playback", "rtmp", "hls", "webrtc", "srt"):
        assert cfg.get(disabled_key) is False, f"{disabled_key} should be disabled in mediamtx.yml"


def test_dockerfiles_entrypoint_and_ignore_hygiene():
    """Verify Dockerfiles pin non-latest tags, run as non-root, define HEALTHCHECK, and configure TensorRT entrypoint."""
    backend_df = (REPO_ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    frontend_df = (REPO_ROOT / "frontend" / "Dockerfile").read_text(encoding="utf-8")
    entrypoint = (REPO_ROOT / "backend" / "entrypoint.sh").read_text(encoding="utf-8")
    reqs = (REPO_ROOT / "backend" / "requirements.txt").read_text(encoding="utf-8")
    root_ignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    frontend_ignore = (REPO_ROOT / "frontend" / ".dockerignore").read_text(encoding="utf-8")

    # No :latest tags in Dockerfiles
    for name, df in (("backend/Dockerfile", backend_df), ("frontend/Dockerfile", frontend_df)):
        assert ":latest" not in df, f"{name} must not reference :latest"
        assert "HEALTHCHECK" in df, f"{name} must define a HEALTHCHECK"
        assert re.search(r"(?m)^USER\s+(?!root\b)\S+", df), f"{name} must switch to a non-root USER"

    # Backend Dockerfile specifics
    assert "ARG BASE_IMAGE=ultralytics/ultralytics:8.4.227" in backend_df
    assert "ffmpeg" in backend_df
    assert "curl" in backend_df
    assert "requirements.txt" in backend_df
    assert "127.0.0.1:8000/health" in backend_df

    # Frontend Dockerfile specifics
    assert "FROM node:22.14.0-alpine AS deps" in frontend_df
    assert "AS builder" in frontend_df
    assert "AS runner" in frontend_df
    assert "USER nextjs" in frontend_df
    assert "3000" in frontend_df
    assert 'CMD ["npm", "run", "start"]' in frontend_df

    # Entrypoint TensorRT + graceful fallback + exec uvicorn
    assert "ENABLE_TENSORRT" in entrypoint
    assert "torch.cuda.is_available()" in entrypoint
    assert "yolo11m_1280_fp16.engine" in entrypoint
    assert "yolo export" in entrypoint
    assert "format=engine half=True imgsz=1280" in entrypoint
    assert "yolo11m.pt" in entrypoint
    assert "exec uvicorn app.main:app --host 0.0.0.0 --port 8000" in entrypoint

    # Pinned requirements without torch/ultralytics overwrite
    assert "fastapi==" in reqs
    assert "uvicorn[standard]==" in reqs
    assert not re.search(r"(?m)^(torch|torchvision|torchaudio|ultralytics)\b", reqs)

    # Dockerignore hygiene
    for pattern in ("node_modules", "frontend/.next", ".git", ".pytest_cache", ".ruff_cache", "backend/workspace/*", "backend/data/*", "*.mp4", ".env"):
        assert pattern in root_ignore
    for pattern in ("node_modules", ".next", ".git", ".env"):
        assert pattern in frontend_ignore


def test_docker_compose_cli_syntax_when_installed():
    """Validate merged GPU + CPU Compose files via `docker compose config --quiet` if Docker CLI exists."""
    if shutil.which("docker") is None:
        pytest.skip("docker CLI not installed in this environment")

    res = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            str(REPO_ROOT / "docker-compose.yml"),
            "-f",
            str(REPO_ROOT / "docker-compose.cpu.yml"),
            "config",
            "--quiet",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"docker compose config failed: {res.stderr}"
