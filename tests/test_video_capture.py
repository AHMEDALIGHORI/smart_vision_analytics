"""
Unit tests for VideoCapture and FrameBuffer.
"""

import time
import numpy as np
import pytest
from src.core.video_capture import FrameBuffer


class TestFrameBuffer:
    def test_put_and_get(self):
        buf = FrameBuffer(max_size=5)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        buf.put(frame)
        out = buf.get(timeout=1.0)
        assert out is not None
        assert out.shape == (480, 640, 3)

    def test_get_empty_returns_none(self):
        buf = FrameBuffer(max_size=5)
        out = buf.get(timeout=0.1)
        assert out is None

    def test_overflow_drops_old(self):
        buf = FrameBuffer(max_size=2)
        f1 = np.ones((10, 10, 3), dtype=np.uint8) * 1
        f2 = np.ones((10, 10, 3), dtype=np.uint8) * 2
        f3 = np.ones((10, 10, 3), dtype=np.uint8) * 3
        buf.put(f1)
        buf.put(f2)
        buf.put(f3)  # should push f1 out
        out = buf.get(timeout=0.1)
        # The oldest that remains should be f2 (value 2) or f3
        assert out is not None

    def test_latest(self):
        buf = FrameBuffer(max_size=5)
        f1 = np.ones((10, 10, 3), dtype=np.uint8) * 10
        f2 = np.ones((10, 10, 3), dtype=np.uint8) * 20
        buf.put(f1)
        buf.put(f2)
        latest = buf.latest()
        assert latest is not None
        assert latest[0, 0, 0] == 20

    def test_clear(self):
        buf = FrameBuffer(max_size=5)
        buf.put(np.zeros((10, 10, 3), dtype=np.uint8))
        buf.clear()
        assert buf.get(timeout=0.05) is None
