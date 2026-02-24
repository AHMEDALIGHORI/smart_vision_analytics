"""
Smart Vision Analytics Platform - DeepSORT Multi-Object Tracker
================================================================
Persistent multi-object tracking using Deep SORT algorithm with
appearance feature embeddings for re-identification.
"""

import numpy as np
from typing import Optional
from loguru import logger

from src.core.pipeline import BaseModule, FrameResult, Detection


class DeepSORTTracker(BaseModule):
    """
    DeepSORT-based multi-object tracking module.
    
    Combines Kalman filtering for motion prediction with deep
    appearance feature embeddings for robust track association.
    
    Features:
    - Persistent track IDs across frames
    - Handles occlusions and temporary disappearances
    - Re-identification via appearance embeddings
    - Configurable association thresholds
    """

    def __init__(self, config: dict):
        super().__init__(name="tracking", config=config)
        self._tracker = None
        self._max_age = config.get("max_age", 30)
        self._min_hits = config.get("min_hits", 3)
        self._iou_threshold = config.get("iou_threshold", 0.3)
        self._max_cosine_distance = config.get("max_cosine_distance", 0.4)
        self._nn_budget = config.get("nn_budget", 100)
        self._embedder = config.get("embedder", "mobilenet")

        # Track history for trajectory analysis
        self._track_history: dict[int, list[tuple[int, int]]] = {}
        self._max_history_length = 300  # frames

    def initialize(self):
        """Initialize the DeepSORT tracker."""
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort

            self._tracker = DeepSort(
                max_age=self._max_age,
                n_init=self._min_hits,
                max_iou_distance=1.0 - self._iou_threshold,
                max_cosine_distance=self._max_cosine_distance,
                nn_budget=self._nn_budget,
                embedder=self._embedder,
                half=True,
                today=None
            )

            logger.info(
                f"DeepSORT initialized: max_age={self._max_age}, "
                f"min_hits={self._min_hits}, embedder={self._embedder}"
            )

        except ImportError:
            raise ImportError(
                "deep-sort-realtime package is required. "
                "Install with: pip install deep-sort-realtime"
            )

    def process(self, frame_result: FrameResult) -> FrameResult:
        """Update tracker with current detections and assign track IDs."""
        frame = frame_result.frame
        detections = frame_result.detections

        if not detections:
            # Still update tracker to age out old tracks
            if self._tracker:
                self._tracker.update_tracks([], frame=frame)
            return frame_result

        # Convert detections to DeepSORT format
        # Format: [[x1, y1, w, h], confidence, class_name]
        raw_detections = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            w = x2 - x1
            h = y2 - y1
            raw_detections.append(
                ([x1, y1, w, h], det.confidence, det.class_name)
            )

        # Update tracker
        tracks = self._tracker.update_tracks(raw_detections, frame=frame)

        # Map track results back to detections
        tracked_detections = []
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()  # left, top, right, bottom

            if ltrb is None:
                continue

            x1, y1, x2, y2 = [int(c) for c in ltrb]

            # Find best matching detection
            best_match = self._find_best_match(
                (x1, y1, x2, y2), detections
            )

            if best_match:
                best_match.track_id = int(track_id)
                best_match.bbox = (x1, y1, x2, y2)
                tracked_detections.append(best_match)

                # Update track history
                center = best_match.center
                if track_id not in self._track_history:
                    self._track_history[track_id] = []
                self._track_history[track_id].append(center)

                # Trim history
                if len(self._track_history[track_id]) > self._max_history_length:
                    self._track_history[track_id] = \
                        self._track_history[track_id][-self._max_history_length:]

        frame_result.detections = tracked_detections
        frame_result.metadata["active_tracks"] = len(tracked_detections)
        frame_result.metadata["track_history"] = self._get_recent_trajectories()

        return frame_result

    def _find_best_match(
        self,
        track_bbox: tuple[int, int, int, int],
        detections: list[Detection]
    ) -> Optional[Detection]:
        """Find the detection with highest IoU overlap with the track bbox."""
        best_iou = 0.0
        best_det = None

        for det in detections:
            iou = self._compute_iou(track_bbox, det.bbox)
            if iou > best_iou:
                best_iou = iou
                best_det = det

        # Return a copy to avoid modifying original
        if best_det and best_iou > 0.1:
            return Detection(
                bbox=best_det.bbox,
                class_id=best_det.class_id,
                class_name=best_det.class_name,
                confidence=best_det.confidence,
                metadata=dict(best_det.metadata)
            )
        return None

    @staticmethod
    def _compute_iou(
        box1: tuple[int, int, int, int],
        box2: tuple[int, int, int, int]
    ) -> float:
        """Compute Intersection over Union between two bounding boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def _get_recent_trajectories(self, min_length: int = 5) -> dict:
        """Get trajectory data for active tracks."""
        trajectories = {}
        for track_id, history in self._track_history.items():
            if len(history) >= min_length:
                trajectories[track_id] = history[-60:]  # Last 60 points
        return trajectories

    def get_track_count(self) -> int:
        """Get the number of currently active tracks."""
        if self._tracker is None:
            return 0
        return len([t for t in self._tracker.tracker.tracks if t.is_confirmed()])

    def cleanup(self):
        """Release tracker resources."""
        self._tracker = None
        self._track_history.clear()
        logger.info("DeepSORT tracker cleaned up")
