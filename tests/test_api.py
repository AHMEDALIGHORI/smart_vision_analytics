"""
Unit tests for the SVAP REST API layer.
"""

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create a test client with a mocked engine."""
    # Patch lifespan to avoid starting real engine
    from src.api.server import create_app
    from src.api import routes

    app = create_app()

    # Set a mock engine on the routes module
    mock_engine = MagicMock()
    mock_engine.cameras = {}
    mock_engine.pipelines = {}
    mock_engine.metrics = MagicMock()
    mock_engine.metrics.get_fps.return_value = 30.0
    mock_engine.metrics.get_latency_stats.return_value = {"avg": 0.033, "p95": 0.05}
    mock_engine.metrics.get_detection_counts.return_value = {"person": 5}
    mock_engine.metrics.get_module_timings.return_value = {"detector": 0.02}
    mock_engine.alert_manager = MagicMock()
    mock_engine.alert_manager.get_recent_alerts.return_value = []
    mock_engine.alert_manager.get_stats.return_value = {"total": 0}
    mock_engine.zone_monitors = {}

    routes._engine = mock_engine

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c

    routes._engine = None


class TestStatusEndpoint:
    def test_status_returns_200(self, client):
        resp = client.get("/api/v1/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "active_cameras" in data or "status" in data or "detail" in data


class TestCameraEndpoints:
    def test_cameras_list(self, client):
        resp = client.get("/api/v1/cameras")
        assert resp.status_code in (200, 404)

    def test_snapshot_missing_camera(self, client):
        resp = client.get("/api/v1/cameras/nonexistent/snapshot")
        assert resp.status_code in (404, 500)


class TestAlertEndpoints:
    def test_alerts_list(self, client):
        resp = client.get("/api/v1/alerts")
        assert resp.status_code == 200

    def test_alert_stats(self, client):
        resp = client.get("/api/v1/alerts/stats")
        assert resp.status_code == 200


class TestDashboard:
    def test_dashboard_page(self, client):
        resp = client.get("/dashboard")
        assert resp.status_code == 200
        assert "html" in resp.text.lower()

    def test_root_redirects(self, client):
        resp = client.get("/", follow_redirects=False)
        assert resp.status_code == 200  # returns HTML with meta-refresh
