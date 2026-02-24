"""
Smart Vision Analytics Platform - Video Capture Engine
======================================================
Thread-safe, multi-source video capture with automatic reconnection
and frame buffering for real-time processing pipelines.
"""

import cv2
import time
import threading
import numpy as np
from typing import Optional, Tuple, Callable
from dataclasses import dataclass, field
from enum import Enum
from loguru import logger


class CameraState(Enum):
    """Camera connection states."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass
class CameraInfo:
    """Camera source metadata."""
    id: str
    name: str
    source: str | int
    type: str
    resolution: Optional[Tuple[int, int]] = None
    fps: Optional[int] = None
    buffer_size: int = 128
    enabled: bool = True
    pipeline: list = field(default_factory=list)


class FrameBuffer:
    """
    Thread-safe circular frame buffer for decoupling capture and processing.
    
    Uses a lock-free design with atomic index updates for high throughput.
    Drops oldest frames when the buffer is full to maintain real-time behavior.
    """

    def __init__(self, max_size: int = 128):
        self._max_size = max(1, max_size)
        self._buffer: list[Optional[np.ndarray]] = [None] * self._max_size
        self._timestamps: list[float] = [0.0] * self._max_size
        self._write_idx = 0
        self._read_idx = 0
        self._count = 0
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._total_written = 0
        self._total_dropped = 0

    def put(self, frame: np.ndarray, timestamp: Optional[float] = None) -> bool:
        """Add a frame to the buffer. Drops oldest if full."""
        ts = timestamp or time.time()
        with self._lock:
            if self._count == self._max_size:
                # Buffer full — drop oldest frame
                self._read_idx = (self._read_idx + 1) % self._max_size
                self._count -= 1
                self._total_dropped += 1

            self._buffer[self._write_idx] = frame
            self._timestamps[self._write_idx] = ts
            self._write_idx = (self._write_idx + 1) % self._max_size
            self._count += 1
            self._total_written += 1
            self._not_empty.notify()
        return True

    def get(self, timeout: float = 1.0) -> Optional[Tuple[np.ndarray, float]]:
        """Retrieve the next frame from the buffer. Blocks until available or timeout."""
        with self._not_empty:
            if self._count == 0:
                self._not_empty.wait(timeout=timeout)
            if self._count == 0:
                return None

            frame = self._buffer[self._read_idx]
            timestamp = self._timestamps[self._read_idx]
            self._buffer[self._read_idx] = None  # Release reference
            self._read_idx = (self._read_idx + 1) % self._max_size
            self._count -= 1
            return (frame, timestamp)

    def get_latest(self) -> Optional[Tuple[np.ndarray, float]]:
        """Get the most recent frame, discarding all older frames."""
        with self._lock:
            if self._count == 0:
                return None
            # Jump to the latest frame
            latest_idx = (self._write_idx - 1) % self._max_size
            frame = self._buffer[latest_idx]
            timestamp = self._timestamps[latest_idx]
            # Clear entire buffer
            self._read_idx = self._write_idx
            self._count = 0
            return (frame, timestamp)

    @property
    def size(self) -> int:
        with self._lock:
            return self._count

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return self._count == 0

    @property
    def stats(self) -> dict:
        with self._lock:
            return {
                "current_size": self._count,
                "max_size": self._max_size,
                "total_written": self._total_written,
                "total_dropped": self._total_dropped,
                "drop_rate": (self._total_dropped / max(1, self._total_written)) * 100
            }

    def clear(self):
        with self._lock:
            self._buffer = [None] * self._max_size
            self._timestamps = [0.0] * self._max_size
            self._write_idx = 0
            self._read_idx = 0
            self._count = 0


class VideoCapture:
    """
    High-performance video capture with automatic reconnection.
    
    Features:
    - Thread-safe frame acquisition
    - Automatic reconnection on stream failure
    - Resolution and FPS configuration
    - Frame timestamping
    - Capture statistics tracking
    """

    def __init__(self, camera_info: CameraInfo, on_state_change: Optional[Callable] = None):
        self.camera_info = camera_info
        self._cap: Optional[cv2.VideoCapture] = None
        self._buffer = FrameBuffer(max_size=camera_info.buffer_size)
        self._capture_thread: Optional[threading.Thread] = None
        self._state = CameraState.DISCONNECTED
        self._running = False
        self._on_state_change = on_state_change
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 10
        self._reconnect_delay = 2.0
        self._lock = threading.Lock()

        # Performance metrics
        self._frame_count = 0
        self._start_time = 0.0
        self._fps_actual = 0.0
        self._last_fps_calc = 0.0
        self._fps_frame_count = 0

    @property
    def state(self) -> CameraState:
        return self._state

    @property
    def buffer(self) -> FrameBuffer:
        return self._buffer

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def actual_fps(self) -> float:
        return self._fps_actual

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def _set_state(self, new_state: CameraState):
        old_state = self._state
        self._state = new_state
        if self._on_state_change and old_state != new_state:
            try:
                self._on_state_change(self.camera_info.id, old_state, new_state)
            except Exception as e:
                logger.error(f"State change callback error: {e}")

    def _create_capture(self) -> Optional[cv2.VideoCapture]:
        """Create and configure a VideoCapture instance."""
        source = self.camera_info.source

        # Select appropriate backend
        if isinstance(source, int):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)  # DirectShow for Windows USB
        elif isinstance(source, str) and source.startswith("rtsp"):
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            return None

        # Configure resolution
        if self.camera_info.resolution:
            w, h = self.camera_info.resolution
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

        # Configure FPS
        if self.camera_info.fps:
            cap.set(cv2.CAP_PROP_FPS, self.camera_info.fps)

        # Optimize buffer size for lower latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)

        logger.info(
            f"Camera [{self.camera_info.id}] opened: "
            f"{actual_w}x{actual_h} @ {actual_fps:.1f} FPS"
        )
        return cap

    def start(self):
        """Start the capture thread."""
        if self._running:
            logger.warning(f"Camera [{self.camera_info.id}] is already running")
            return

        self._running = True
        self._start_time = time.time()
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name=f"capture-{self.camera_info.id}",
            daemon=True
        )
        self._capture_thread.start()
        logger.info(f"Camera [{self.camera_info.id}] capture started")

    def stop(self):
        """Stop the capture thread and release resources."""
        self._running = False
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=5.0)

        with self._lock:
            if self._cap:
                self._cap.release()
                self._cap = None

        self._buffer.clear()
        self._set_state(CameraState.STOPPED)
        logger.info(f"Camera [{self.camera_info.id}] stopped")

    def _capture_loop(self):
        """Main capture loop running in a dedicated thread."""
        while self._running:
            # Connect if needed
            if self._cap is None or not self._cap.isOpened():
                if not self._connect():
                    time.sleep(self._reconnect_delay)
                    continue

            # Read frame
            try:
                ret, frame = self._cap.read()
                if not ret or frame is None:
                    logger.warning(f"Camera [{self.camera_info.id}] failed to read frame")
                    self._handle_disconnect()
                    continue

                timestamp = time.time()
                self._buffer.put(frame, timestamp)
                self._frame_count += 1
                self._update_fps()
                self._reconnect_attempts = 0

            except Exception as e:
                logger.error(f"Camera [{self.camera_info.id}] capture error: {e}")
                self._handle_disconnect()

    def _connect(self) -> bool:
        """Attempt to connect to the video source."""
        self._set_state(CameraState.CONNECTING)
        self._reconnect_attempts += 1

        if self._reconnect_attempts > self._max_reconnect_attempts:
            logger.error(
                f"Camera [{self.camera_info.id}] max reconnection attempts "
                f"({self._max_reconnect_attempts}) exceeded"
            )
            self._set_state(CameraState.ERROR)
            self._running = False
            return False

        logger.info(
            f"Camera [{self.camera_info.id}] connecting... "
            f"(attempt {self._reconnect_attempts})"
        )

        with self._lock:
            self._cap = self._create_capture()

        if self._cap is None:
            logger.warning(f"Camera [{self.camera_info.id}] connection failed")
            self._set_state(CameraState.ERROR)
            return False

        self._set_state(CameraState.CONNECTED)
        return True

    def _handle_disconnect(self):
        """Handle a camera disconnection."""
        with self._lock:
            if self._cap:
                self._cap.release()
                self._cap = None
        self._set_state(CameraState.DISCONNECTED)

    def _update_fps(self):
        """Calculate rolling FPS."""
        now = time.time()
        self._fps_frame_count += 1
        elapsed = now - self._last_fps_calc
        if elapsed >= 1.0:
            self._fps_actual = self._fps_frame_count / elapsed
            self._fps_frame_count = 0
            self._last_fps_calc = now

    def get_frame(self, latest: bool = True) -> Optional[Tuple[np.ndarray, float]]:
        """
        Get a frame from the buffer.
        
        Args:
            latest: If True, get only the most recent frame (skip older ones).
                    If False, get frames in order (FIFO).
        """
        if latest:
            return self._buffer.get_latest()
        return self._buffer.get(timeout=0.1)

    def get_stats(self) -> dict:
        """Get capture performance statistics."""
        uptime = time.time() - self._start_time if self._start_time else 0
        return {
            "camera_id": self.camera_info.id,
            "camera_name": self.camera_info.name,
            "state": self._state.value,
            "fps_actual": round(self._fps_actual, 1),
            "total_frames": self._frame_count,
            "uptime_seconds": round(uptime, 1),
            "reconnect_attempts": self._reconnect_attempts,
            "buffer": self._buffer.stats
        }


class MultiCameraCapture:
    """
    Manages multiple VideoCapture instances for simultaneous
    multi-camera video acquisition.
    """

    def __init__(self):
        self._captures: dict[str, VideoCapture] = {}
        self._state_callbacks: list[Callable] = []

    def add_camera(self, camera_info: CameraInfo) -> str:
        """Add a camera source. Returns camera ID."""
        if camera_info.id in self._captures:
            raise ValueError(f"Camera ID '{camera_info.id}' already exists")

        capture = VideoCapture(
            camera_info=camera_info,
            on_state_change=self._on_camera_state_change
        )
        self._captures[camera_info.id] = capture
        logger.info(f"Added camera: {camera_info.id} ({camera_info.name})")
        return camera_info.id

    def remove_camera(self, camera_id: str):
        """Remove and stop a camera."""
        if camera_id in self._captures:
            self._captures[camera_id].stop()
            del self._captures[camera_id]
            logger.info(f"Removed camera: {camera_id}")

    def start_all(self):
        """Start all enabled cameras."""
        for cam_id, capture in self._captures.items():
            if capture.camera_info.enabled:
                capture.start()

    def stop_all(self):
        """Stop all cameras."""
        for capture in self._captures.values():
            capture.stop()

    def get_capture(self, camera_id: str) -> Optional[VideoCapture]:
        return self._captures.get(camera_id)

    def get_all_captures(self) -> dict[str, VideoCapture]:
        return dict(self._captures)

    def get_all_stats(self) -> dict[str, dict]:
        return {
            cam_id: cap.get_stats()
            for cam_id, cap in self._captures.items()
        }

    def on_state_change(self, callback: Callable):
        """Register a state change callback."""
        self._state_callbacks.append(callback)

    def _on_camera_state_change(self, camera_id: str, old_state: CameraState, new_state: CameraState):
        logger.info(f"Camera [{camera_id}] state: {old_state.value} -> {new_state.value}")
        for callback in self._state_callbacks:
            try:
                callback(camera_id, old_state, new_state)
            except Exception as e:
                logger.error(f"State callback error: {e}")
