"""
Smart Vision Analytics Platform - Performance Metrics
======================================================
Real-time performance monitoring, statistics aggregation,
and optional Prometheus metrics export.
"""

import time
import threading
from collections import deque
from typing import Optional
from loguru import logger

from src.core.pipeline import FrameResult


class MetricsCollector:
    """
    Collects and aggregates performance metrics across all camera pipelines.
    
    Tracks:
    - Frames processed per camera
    - Processing FPS per camera
    - Module-level timing breakdown
    - Detection statistics
    - Alert counts
    - System resource utilization
    """

    def __init__(self, window_size: int = 300):
        self._window_size = window_size
        self._lock = threading.Lock()

        # Per-camera metrics
        self._fps_history: dict[str, deque] = {}
        self._latency_history: dict[str, deque] = {}
        self._detection_counts: dict[str, deque] = {}
        self._frame_counts: dict[str, int] = {}
        self._alert_counts: dict[str, int] = {}
        self._module_times: dict[str, dict[str, deque]] = {}

        # Global metrics
        self._start_time = time.time()
        self._total_frames = 0
        self._total_alerts = 0

    def record_frame(self, camera_id: str, result: FrameResult):
        """Record metrics for a processed frame."""
        with self._lock:
            # Initialize camera metrics if needed
            if camera_id not in self._fps_history:
                self._fps_history[camera_id] = deque(maxlen=self._window_size)
                self._latency_history[camera_id] = deque(maxlen=self._window_size)
                self._detection_counts[camera_id] = deque(maxlen=self._window_size)
                self._frame_counts[camera_id] = 0
                self._alert_counts[camera_id] = 0
                self._module_times[camera_id] = {}

            # FPS
            self._fps_history[camera_id].append(
                (time.time(), result.processing_fps)
            )

            # Latency
            self._latency_history[camera_id].append(
                result.total_processing_time * 1000  # ms
            )

            # Detection count
            self._detection_counts[camera_id].append(len(result.detections))

            # Frame count
            self._frame_counts[camera_id] += 1
            self._total_frames += 1

            # Alert count
            if result.anomalies:
                self._alert_counts[camera_id] += len(result.anomalies)
                self._total_alerts += len(result.anomalies)

            # Module timing
            for module_name, proc_time in result.processing_times.items():
                if module_name not in self._module_times[camera_id]:
                    self._module_times[camera_id][module_name] = deque(maxlen=self._window_size)
                self._module_times[camera_id][module_name].append(proc_time * 1000)  # ms

    def get_camera_metrics(self, camera_id: str) -> dict:
        """Get metrics for a specific camera."""
        with self._lock:
            if camera_id not in self._fps_history:
                return {}

            fps_data = self._fps_history[camera_id]
            latency_data = self._latency_history[camera_id]
            det_data = self._detection_counts[camera_id]

            avg_fps = 0.0
            if fps_data:
                avg_fps = sum(f for _, f in fps_data) / len(fps_data)

            avg_latency = 0.0
            p95_latency = 0.0
            if latency_data:
                latencies = list(latency_data)
                avg_latency = sum(latencies) / len(latencies)
                sorted_lat = sorted(latencies)
                p95_idx = int(len(sorted_lat) * 0.95)
                p95_latency = sorted_lat[min(p95_idx, len(sorted_lat) - 1)]

            avg_detections = 0.0
            if det_data:
                avg_detections = sum(det_data) / len(det_data)

            module_avg = {}
            for mod_name, times in self._module_times.get(camera_id, {}).items():
                if times:
                    module_avg[mod_name] = round(sum(times) / len(times), 2)

            return {
                "camera_id": camera_id,
                "total_frames": self._frame_counts.get(camera_id, 0),
                "avg_fps": round(avg_fps, 1),
                "avg_latency_ms": round(avg_latency, 2),
                "p95_latency_ms": round(p95_latency, 2),
                "avg_detections": round(avg_detections, 1),
                "total_alerts": self._alert_counts.get(camera_id, 0),
                "module_avg_ms": module_avg
            }

    def get_summary(self) -> dict:
        """Get overall system metrics summary."""
        with self._lock:
            uptime = time.time() - self._start_time
            camera_metrics = {}
            for cam_id in self._fps_history:
                camera_metrics[cam_id] = self.get_camera_metrics(cam_id)

            return {
                "uptime_seconds": round(uptime, 1),
                "total_frames_processed": self._total_frames,
                "total_alerts": self._total_alerts,
                "active_cameras": len(self._fps_history),
                "cameras": camera_metrics
            }

    def reset(self):
        """Reset all metrics."""
        with self._lock:
            self._fps_history.clear()
            self._latency_history.clear()
            self._detection_counts.clear()
            self._frame_counts.clear()
            self._alert_counts.clear()
            self._module_times.clear()
            self._total_frames = 0
            self._total_alerts = 0
            self._start_time = time.time()
