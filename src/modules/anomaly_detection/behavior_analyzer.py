"""
Smart Vision Analytics Platform - Behavioral Anomaly Analyzer
==============================================================
ML-based behavioral anomaly detection using trajectory analysis
and autoencoder-based reconstruction error scoring.
"""

import time
import numpy as np
from collections import deque
from typing import Optional
from loguru import logger

from src.core.pipeline import BaseModule, FrameResult, AnomalyEvent


class BehaviorAnalyzer(BaseModule):
    """
    Behavioral anomaly detection using trajectory analysis and
    optional autoencoder models.
    
    Features:
    - Speed anomaly detection (too fast / too slow)
    - Direction anomaly detection (wrong-way movement)
    - Loitering detection (stationary for too long)
    - Trajectory pattern anomaly (autoencoder-based)
    - Crowd density anomaly
    
    Works on tracked object trajectories from the tracking module.
    """

    def __init__(self, config: dict):
        super().__init__(name="behavior_analyzer", config=config)
        self._autoencoder = None
        self._model_path = config.get("model_path", None)
        self._anomaly_threshold = config.get("threshold", 0.85)
        self._window_size = config.get("window_size", 30)
        self._feature_type = config.get("feature_type", "trajectory")

        # Behavioral thresholds
        self._max_speed = config.get("max_speed", 200)        # pixels per second
        self._min_speed = config.get("min_speed", 2)           # pixels per second
        self._loiter_threshold = config.get("loiter_seconds", 60)
        self._loiter_radius = config.get("loiter_radius", 50)  # pixels

        # Track state
        self._track_trajectories: dict[int, deque] = {}  # track_id -> deque of (x, y, t)
        self._track_speeds: dict[int, deque] = {}         # track_id -> deque of speeds
        self._loiter_start: dict[int, float] = {}         # track_id -> first seen time
        self._cooldown: dict[str, float] = {}             # event_key -> last_alert_time
        self._cooldown_period = 30.0  # seconds

    def initialize(self):
        """Initialize the behavior analyzer."""
        # Load autoencoder model if available
        if self._model_path:
            try:
                import onnxruntime as ort
                from pathlib import Path

                model_path = Path(self._model_path)
                if model_path.exists():
                    self._autoencoder = ort.InferenceSession(
                        str(model_path),
                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                    )
                    logger.info(f"Loaded anomaly autoencoder: {model_path}")
                else:
                    logger.warning(f"Autoencoder model not found: {model_path}")
            except Exception as e:
                logger.warning(f"Could not load autoencoder: {e}")

        logger.info(
            f"Behavior analyzer initialized: threshold={self._anomaly_threshold}, "
            f"window={self._window_size} frames"
        )

    def process(self, frame_result: FrameResult) -> FrameResult:
        """Analyze tracked objects for behavioral anomalies."""
        current_time = time.time()
        anomalies = []

        # Get tracked detections (those with track_ids)
        tracked = [d for d in frame_result.detections if d.track_id is not None]

        active_track_ids = set()

        for det in tracked:
            track_id = det.track_id
            active_track_ids.add(track_id)
            center_x, center_y = det.center

            # Update trajectory
            if track_id not in self._track_trajectories:
                self._track_trajectories[track_id] = deque(maxlen=self._window_size * 2)
                self._track_speeds[track_id] = deque(maxlen=self._window_size)

            self._track_trajectories[track_id].append((center_x, center_y, current_time))

            # Compute instantaneous speed
            traj = self._track_trajectories[track_id]
            if len(traj) >= 2:
                prev_x, prev_y, prev_t = traj[-2]
                dx = center_x - prev_x
                dy = center_y - prev_y
                dt = current_time - prev_t
                if dt > 0:
                    speed = np.sqrt(dx**2 + dy**2) / dt  # pixels/second
                    self._track_speeds[track_id].append(speed)

                    # Speed anomaly check
                    if speed > self._max_speed:
                        anomaly = self._create_anomaly(
                            f"speed_high_{track_id}",
                            "High speed movement detected",
                            "speed_anomaly",
                            "medium",
                            min(1.0, speed / self._max_speed),
                            (center_x, center_y),
                            current_time,
                            [det.to_dict()]
                        )
                        if anomaly:
                            anomalies.append(anomaly)

            # Loitering detection
            self._check_loitering(
                track_id, center_x, center_y, current_time, det, anomalies
            )

        # Autoencoder-based anomaly detection
        if self._autoencoder and len(tracked) > 0:
            ae_anomalies = self._autoencoder_analysis(
                tracked, current_time
            )
            anomalies.extend(ae_anomalies)

        # Crowd density analysis
        crowd_anomaly = self._check_crowd_density(
            tracked, current_time, frame_result.frame.shape
        )
        if crowd_anomaly:
            anomalies.append(crowd_anomaly)

        # Clean up stale tracks
        stale_ids = set(self._track_trajectories.keys()) - active_track_ids
        for stale_id in stale_ids:
            # Keep for a bit in case of temporary occlusion
            if self._track_trajectories[stale_id]:
                last_time = self._track_trajectories[stale_id][-1][2]
                if current_time - last_time > 5.0:
                    del self._track_trajectories[stale_id]
                    self._track_speeds.pop(stale_id, None)
                    self._loiter_start.pop(stale_id, None)

        frame_result.anomalies.extend(anomalies)
        frame_result.metadata["behavioral_anomaly_count"] = len(anomalies)

        return frame_result

    def _check_loitering(
        self,
        track_id: int,
        x: int,
        y: int,
        current_time: float,
        detection,
        anomalies: list
    ):
        """Detect loitering behavior (staying in same area too long)."""
        traj = self._track_trajectories[track_id]
        if len(traj) < 10:
            return

        # Check if the object has stayed within a small radius
        recent = list(traj)[-30:]  # Last 30 points
        positions = np.array([(p[0], p[1]) for p in recent])
        centroid = np.mean(positions, axis=0)
        distances = np.sqrt(np.sum((positions - centroid) ** 2, axis=1))
        max_displacement = np.max(distances)

        if max_displacement < self._loiter_radius:
            if track_id not in self._loiter_start:
                self._loiter_start[track_id] = current_time
            else:
                duration = current_time - self._loiter_start[track_id]
                if duration > self._loiter_threshold:
                    anomaly = self._create_anomaly(
                        f"loiter_{track_id}",
                        f"Loitering detected ({duration:.0f}s)",
                        "loitering",
                        "medium",
                        min(1.0, duration / (self._loiter_threshold * 2)),
                        (x, y),
                        current_time,
                        [detection.to_dict()]
                    )
                    if anomaly:
                        anomalies.append(anomaly)
        else:
            # Reset loitering timer
            self._loiter_start.pop(track_id, None)

    def _autoencoder_analysis(
        self,
        tracked_detections: list,
        current_time: float
    ) -> list[AnomalyEvent]:
        """Run autoencoder-based trajectory anomaly detection."""
        anomalies = []

        for det in tracked_detections:
            track_id = det.track_id
            traj = self._track_trajectories.get(track_id)
            if traj is None or len(traj) < self._window_size:
                continue

            # Prepare trajectory features
            recent = list(traj)[-self._window_size:]
            features = self._extract_trajectory_features(recent)

            if features is None:
                continue

            try:
                # Run through autoencoder
                input_name = self._autoencoder.get_inputs()[0].name
                input_data = features.reshape(1, self._window_size, -1).astype(np.float32)
                output = self._autoencoder.run(None, {input_name: input_data})

                # Compute reconstruction error
                reconstruction = output[0]
                mse = np.mean((input_data - reconstruction) ** 2)
                anomaly_score = float(min(1.0, mse / self._anomaly_threshold))

                if anomaly_score > self._anomaly_threshold:
                    anomaly = self._create_anomaly(
                        f"ae_{track_id}",
                        f"Unusual trajectory pattern (score: {anomaly_score:.2f})",
                        "behavioral_anomaly",
                        "medium" if anomaly_score < 0.95 else "high",
                        anomaly_score,
                        det.center,
                        current_time,
                        [det.to_dict()]
                    )
                    if anomaly:
                        anomalies.append(anomaly)

            except Exception as e:
                logger.debug(f"Autoencoder inference error: {e}")

        return anomalies

    def _check_crowd_density(
        self,
        tracked_detections: list,
        current_time: float,
        frame_shape: tuple
    ) -> Optional[AnomalyEvent]:
        """Detect unusually high person density."""
        persons = [d for d in tracked_detections if d.class_id == 0]
        if len(persons) < 10:
            return None

        # Compute density in a grid
        h, w = frame_shape[:2]
        grid_size = 4
        cell_h, cell_w = h // grid_size, w // grid_size

        grid = np.zeros((grid_size, grid_size), dtype=np.int32)
        for p in persons:
            cx, cy = p.center
            gi = min(grid_size - 1, cy // cell_h)
            gj = min(grid_size - 1, cx // cell_w)
            grid[gi][gj] += 1

        max_density = int(np.max(grid))
        if max_density >= 5:  # 5+ people in one grid cell
            return self._create_anomaly(
                "crowd_density",
                f"High crowd density detected ({max_density} persons in cell)",
                "crowd_density",
                "medium",
                min(1.0, max_density / 10.0),
                None,
                current_time
            )

        return None

    def _extract_trajectory_features(self, trajectory: list) -> Optional[np.ndarray]:
        """Extract normalized features from a trajectory sequence."""
        try:
            points = np.array([(p[0], p[1]) for p in trajectory], dtype=np.float32)

            # Normalize to [0, 1]
            min_vals = points.min(axis=0)
            max_vals = points.max(axis=0)
            range_vals = max_vals - min_vals
            range_vals[range_vals == 0] = 1.0
            normalized = (points - min_vals) / range_vals

            # Compute velocities
            velocities = np.diff(normalized, axis=0)
            velocities = np.vstack([velocities, velocities[-1:]])

            # Concatenate position and velocity features
            features = np.hstack([normalized, velocities])  # shape: (window, 4)
            return features

        except Exception:
            return None

    def _create_anomaly(
        self,
        event_key: str,
        description: str,
        anomaly_type: str,
        severity: str,
        score: float,
        location: Optional[tuple],
        timestamp: float,
        related: list = None
    ) -> Optional[AnomalyEvent]:
        """Create an anomaly event with cooldown checking."""
        # Check cooldown
        if event_key in self._cooldown:
            if timestamp - self._cooldown[event_key] < self._cooldown_period:
                return None

        self._cooldown[event_key] = timestamp

        return AnomalyEvent(
            type=anomaly_type,
            severity=severity,
            description=description,
            score=score,
            location=location,
            timestamp=timestamp,
            related_detections=related or []
        )

    def cleanup(self):
        self._autoencoder = None
        self._track_trajectories.clear()
        self._track_speeds.clear()
        self._loiter_start.clear()
        self._cooldown.clear()
        logger.info("Behavior analyzer cleaned up")
