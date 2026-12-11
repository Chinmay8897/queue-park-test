"""Pytest configuration and fixtures for backend integration tests."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

backend_dir = Path(__file__).resolve().parents[1]
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from app.config import settings
from app.main import app


@pytest.fixture(autouse=True, scope="session")
def isolate_test_db(tmp_path_factory: pytest.TempPathFactory):
    """Ensure test suite never writes to production backend/data/studio.db."""
    orig_db_path = settings.db_path
    settings.db_path = tmp_path_factory.mktemp("db") / "test_studio.db"
    yield
    settings.db_path = orig_db_path


@pytest.fixture
def client():
    """FastAPI / httpx TestClient fixture."""
    with TestClient(app) as test_client:
        yield test_client
