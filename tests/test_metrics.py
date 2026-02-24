"""
Unit tests for the SVAP utility modules.
"""

import time
import numpy as np
import pytest
from src.utils.metrics import MetricsCollector


class TestMetricsCollector:
    def test_record_and_retrieve_fps(self):
        mc = MetricsCollector()
        for _ in range(5):
            mc.record_frame("cam1")
            time.sleep(0.01)
        fps = mc.get_fps("cam1")
        assert fps >= 0  # Should be a non-negative number

    def test_record_latency(self):
        mc = MetricsCollector()
        mc.record_latency("cam1", 0.033)
        mc.record_latency("cam1", 0.040)
        stats = mc.get_latency_stats("cam1")
        assert stats["avg"] > 0
        assert stats["p95"] >= stats["avg"]

    def test_detection_counts(self):
        mc = MetricsCollector()
        mc.record_detections("cam1", {"person": 3, "car": 2})
        mc.record_detections("cam1", {"person": 1})
        counts = mc.get_detection_counts("cam1")
        assert counts.get("person", 0) >= 1
        assert counts.get("car", 0) >= 1

    def test_module_timing(self):
        mc = MetricsCollector()
        mc.record_module_time("cam1", "detector", 0.025)
        mc.record_module_time("cam1", "tracker", 0.010)
        timings = mc.get_module_timings("cam1")
        assert "detector" in timings
        assert "tracker" in timings

    def test_unknown_camera_returns_defaults(self):
        mc = MetricsCollector()
        assert mc.get_fps("nonexistent") == 0.0
        assert mc.get_latency_stats("nonexistent")["avg"] == 0.0
