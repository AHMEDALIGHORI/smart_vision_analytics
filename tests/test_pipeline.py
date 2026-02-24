"""
Unit tests for the SVAP core pipeline module.
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from src.core.pipeline import (
    Detection, FaceInfo, PoseInfo, TextRegion, AnomalyEvent,
    FrameResult, BaseModule, Pipeline,
)


# ------------------------------------------------------------------
# Data-class tests
# ------------------------------------------------------------------

class TestDetection:
    def test_creation(self):
        d = Detection(
            bbox=[10, 20, 100, 200],
            confidence=0.85,
            class_id=0,
            class_name="person",
        )
        assert d.class_name == "person"
        assert d.confidence == 0.85
        assert d.track_id is None

    def test_with_track_id(self):
        d = Detection(
            bbox=[0, 0, 50, 50],
            confidence=0.9,
            class_id=2,
            class_name="car",
            track_id=42,
        )
        assert d.track_id == 42


class TestFrameResult:
    def test_defaults(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameResult(frame=frame, camera_id="cam1")
        assert fr.camera_id == "cam1"
        assert len(fr.detections) == 0
        assert len(fr.faces) == 0
        assert len(fr.poses) == 0
        assert len(fr.texts) == 0
        assert len(fr.anomalies) == 0

    def test_add_detection(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameResult(frame=frame, camera_id="cam1")
        fr.detections.append(
            Detection(bbox=[0, 0, 1, 1], confidence=0.5, class_id=0, class_name="person")
        )
        assert len(fr.detections) == 1


# ------------------------------------------------------------------
# BaseModule tests
# ------------------------------------------------------------------

class DummyModule(BaseModule):
    """Concrete stub for testing BaseModule ABC."""

    def __init__(self, name="dummy", enabled=True):
        super().__init__(name=name, enabled=enabled)
        self.call_count = 0

    def process(self, result: FrameResult) -> FrameResult:
        self.call_count += 1
        result.detections.append(
            Detection(bbox=[0, 0, 1, 1], confidence=1.0, class_id=0, class_name="test")
        )
        return result


class TestBaseModule:
    def test_enabled_processing(self):
        mod = DummyModule()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameResult(frame=frame, camera_id="cam1")
        out = mod(fr)
        assert mod.call_count == 1
        assert len(out.detections) == 1

    def test_disabled_skips(self):
        mod = DummyModule(enabled=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameResult(frame=frame, camera_id="cam1")
        out = mod(fr)
        assert mod.call_count == 0
        assert len(out.detections) == 0


# ------------------------------------------------------------------
# Pipeline tests
# ------------------------------------------------------------------

class TestPipeline:
    def test_empty_pipeline(self):
        pipe = Pipeline(modules=[])
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameResult(frame=frame, camera_id="cam1")
        out = pipe.run(fr)
        assert out.camera_id == "cam1"

    def test_single_module(self):
        mod = DummyModule()
        pipe = Pipeline(modules=[mod])
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameResult(frame=frame, camera_id="cam1")
        out = pipe.run(fr)
        assert len(out.detections) == 1

    def test_chained_modules(self):
        m1 = DummyModule(name="m1")
        m2 = DummyModule(name="m2")
        pipe = Pipeline(modules=[m1, m2])
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameResult(frame=frame, camera_id="cam1")
        out = pipe.run(fr)
        assert len(out.detections) == 2
        assert m1.call_count == 1
        assert m2.call_count == 1

    def test_disabled_module_skipped(self):
        m1 = DummyModule(name="m1", enabled=True)
        m2 = DummyModule(name="m2", enabled=False)
        m3 = DummyModule(name="m3", enabled=True)
        pipe = Pipeline(modules=[m1, m2, m3])
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fr = FrameResult(frame=frame, camera_id="cam1")
        out = pipe.run(fr)
        assert len(out.detections) == 2  # m2 was skipped
        assert m2.call_count == 0
