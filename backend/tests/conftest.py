"""Pytest configuration and fixtures for backend integration tests."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parents[1]
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.main import app


@pytest.fixture
def client():
    """FastAPI / httpx TestClient fixture."""
    with TestClient(app) as test_client:
        yield test_client
