"""
Smart Vision Analytics Platform - Visualization Utilities
==========================================================
Rich visualization overlays for detection boxes, tracks,
segmentation masks, faces, poses, zones, and analytics HUD.
"""

import cv2
import numpy as np
from typing import Optional

from src.core.pipeline import FrameResult, Detection, FaceInfo, PoseInfo, TextRegion


class Visualizer:
    """
    Comprehensive frame visualization engine.
    
    Draws all analytics results onto frames with configurable
    styling, colors, and information density.
    """

    # Distinct colors for different tracking IDs
    TRACK_COLORS = [
        (255, 64, 64), (64, 255, 64), (64, 64, 255),
        (255, 255, 64), (255, 64, 255), (64, 255, 255),
        (255, 128, 0), (128, 0, 255), (0, 255, 128),
        (255, 0, 128), (128, 255, 0), (0, 128, 255),
        (200, 100, 50), (50, 200, 100), (100, 50, 200),
        (200, 200, 100), (100, 200, 200), (200, 100, 200),
        (150, 75, 0), (75, 150, 0), (0, 75, 150),
    ]

    # Severity colors
    SEVERITY_COLORS = {
        "low": (0, 200, 0),
        "medium": (0, 200, 255),
        "high": (0, 80, 255),
        "critical": (0, 0, 255)
    }

    # Pose skeleton connections
    POSE_CONNECTIONS = [
        (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
        (24, 26), (26, 28)
    ]

    def __init__(self, config: dict = None):
        cfg = config or {}
        self.draw_detections = cfg.get("draw_detections", True)
        self.draw_tracks = cfg.get("draw_tracks", True)
        self.draw_labels = cfg.get("draw_labels", True)
        self.draw_confidence = cfg.get("draw_confidence", True)
        self.draw_fps = cfg.get("draw_fps", True)
        self.draw_zones = cfg.get("draw_zones", True)
        self.draw_masks = cfg.get("draw_masks", False)
        self.bbox_thickness = cfg.get("bbox_thickness", 2)
        self.font_scale = cfg.get("font_scale", 0.6)

    def draw(self, result: FrameResult) -> np.ndarray:
        """Draw all analytics overlays on the frame."""
        frame = result.frame.copy()

        # Layer 1: Segmentation masks
        if self.draw_masks and "mask_overlay" in result.metadata:
            mask_overlay = result.metadata["mask_overlay"]
            frame = cv2.addWeighted(frame, 1.0, mask_overlay, 0.4, 0)

        # Layer 2: Detection zones
        if self.draw_zones and "zones" in result.metadata:
            frame = self._draw_zones(frame, result.metadata["zones"], result.metadata.get("zone_occupancy", {}))

        # Layer 3: Detection bounding boxes and tracks
        if self.draw_detections:
            frame = self._draw_detections(frame, result.detections)

        # Layer 4: Track trajectories
        if self.draw_tracks and "track_history" in result.metadata:
            frame = self._draw_trajectories(frame, result.metadata["track_history"])

        # Layer 5: Face analysis
        if result.faces:
            frame = self._draw_faces(frame, result.faces)

        # Layer 6: Pose skeletons
        if result.poses:
            frame = self._draw_poses(frame, result.poses)

        # Layer 7: OCR text regions
        if result.texts:
            frame = self._draw_text_regions(frame, result.texts)

        # Layer 8: Anomaly indicators
        if result.anomalies:
            frame = self._draw_anomalies(frame, result.anomalies)

        # Layer 9: HUD overlay
        frame = self._draw_hud(frame, result)

        return frame

    def _draw_detections(self, frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Draw detection bounding boxes with labels."""
        for det in detections:
            x1, y1, x2, y2 = det.bbox

            # Color based on track ID or class
            if det.track_id is not None:
                color = self.TRACK_COLORS[det.track_id % len(self.TRACK_COLORS)]
            else:
                color = self._class_color(det.class_id)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.bbox_thickness)

            # Draw label
            if self.draw_labels:
                label_parts = []
                if det.track_id is not None:
                    label_parts.append(f"ID:{det.track_id}")
                label_parts.append(det.class_name)
                if self.draw_confidence:
                    label_parts.append(f"{det.confidence:.2f}")

                label = " ".join(label_parts)
                label_size, baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
                )

                # Background rectangle for label
                cv2.rectangle(
                    frame,
                    (x1, y1 - label_size[1] - baseline - 4),
                    (x1 + label_size[0] + 4, y1),
                    color,
                    -1
                )
                cv2.putText(
                    frame, label,
                    (x1 + 2, y1 - baseline - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

        return frame

    def _draw_trajectories(self, frame: np.ndarray, trajectories: dict) -> np.ndarray:
        """Draw object movement trajectories."""
        for track_id, points in trajectories.items():
            if len(points) < 2:
                continue

            color = self.TRACK_COLORS[int(track_id) % len(self.TRACK_COLORS)]

            for i in range(1, len(points)):
                pt1 = tuple(map(int, points[i - 1]))
                pt2 = tuple(map(int, points[i]))

                # Fading trail effect
                alpha = i / len(points)
                thickness = max(1, int(alpha * 3))
                faded_color = tuple(int(c * alpha) for c in color)

                cv2.line(frame, pt1, pt2, faded_color, thickness, cv2.LINE_AA)

        return frame

    def _draw_faces(self, frame: np.ndarray, faces: list[FaceInfo]) -> np.ndarray:
        """Draw face analysis results."""
        for face in faces:
            x1, y1, x2, y2 = face.bbox

            # Face bbox (green for recognized, yellow for unknown)
            if face.identity:
                color = (0, 255, 0)
            else:
                color = (0, 255, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw info labels below face
            info_lines = []
            if face.identity:
                info_lines.append(f"{face.identity} ({face.identity_confidence:.2f})")
            if face.age is not None:
                info_lines.append(f"Age: {face.age}")
            if face.gender:
                info_lines.append(f"{face.gender}")
            if face.emotion:
                info_lines.append(f"{face.emotion} ({face.emotion_confidence:.2f})")

            y_offset = y2 + 16
            for line in info_lines:
                cv2.putText(
                    frame, line,
                    (x1, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA
                )
                y_offset += 18

            # Draw face landmarks
            if face.landmarks is not None:
                for pt in face.landmarks:
                    px, py = int(pt[0]), int(pt[1])
                    cv2.circle(frame, (px, py), 2, (0, 255, 0), -1)

        return frame

    def _draw_poses(self, frame: np.ndarray, poses: list[PoseInfo]) -> np.ndarray:
        """Draw pose skeletons."""
        for pose in poses:
            kps = pose.keypoints

            # Draw skeleton connections
            for conn in self.POSE_CONNECTIONS:
                idx1, idx2 = conn
                if kps[idx1][2] > 0.3 and kps[idx2][2] > 0.3:
                    pt1 = (int(kps[idx1][0]), int(kps[idx1][1]))
                    pt2 = (int(kps[idx2][0]), int(kps[idx2][1]))
                    cv2.line(frame, pt1, pt2, (0, 255, 128), 2, cv2.LINE_AA)

            # Draw keypoints
            for i, kp in enumerate(kps):
                if kp[2] > 0.3:
                    x, y = int(kp[0]), int(kp[1])
                    # Different colors for different body parts
                    if i < 11:  # Face
                        color = (255, 200, 0)
                    elif i < 17:  # Arms
                        color = (0, 200, 255)
                    elif i < 23:  # Hands
                        color = (255, 100, 100)
                    else:  # Legs
                        color = (100, 255, 100)

                    cv2.circle(frame, (x, y), 4, color, -1)

        return frame

    def _draw_text_regions(self, frame: np.ndarray, texts: list[TextRegion]) -> np.ndarray:
        """Draw OCR text boundaries and recognized text."""
        for text_reg in texts:
            x1, y1, x2, y2 = text_reg.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)

            label = f"{text_reg.text} ({text_reg.confidence:.2f})"
            cv2.putText(
                frame, label,
                (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 165, 0), 1, cv2.LINE_AA
            )

        return frame

    def _draw_zones(self, frame: np.ndarray, zones: list[dict], occupancy: dict) -> np.ndarray:
        """Draw detection zones with transparency."""
        overlay = frame.copy()

        for zone in zones:
            if not zone.get("enabled", True):
                continue

            polygon = np.array(zone["polygon"], dtype=np.int32)
            color = tuple(zone.get("color", [0, 255, 255]))
            zone_id = zone["id"]

            # Semi-transparent fill
            cv2.fillPoly(overlay, [polygon], color)

            # Border
            cv2.polylines(frame, [polygon], True, color, 2)

            # Zone label
            centroid = polygon.mean(axis=0).astype(int)
            occ = occupancy.get(zone_id, 0)
            label = f"{zone['name']} [{occ}]"
            cv2.putText(
                frame, label,
                (centroid[0] - 50, centroid[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2, cv2.LINE_AA
            )

        # Blend overlay
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        return frame

    def _draw_anomalies(self, frame: np.ndarray, anomalies: list) -> np.ndarray:
        """Draw anomaly alert indicators."""
        h, w = frame.shape[:2]

        for i, anomaly in enumerate(anomalies):
            color = self.SEVERITY_COLORS.get(anomaly.severity, (0, 0, 255))

            # Alert banner at the top
            banner_y = 30 + i * 28
            cv2.rectangle(frame, (0, banner_y - 20), (w, banner_y + 5), (0, 0, 0), -1)

            alert_icon = "⚠" if anomaly.severity in ("high", "critical") else "ℹ"
            text = f"[{anomaly.severity.upper()}] {anomaly.description}"
            cv2.putText(
                frame, text,
                (10, banner_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 1, cv2.LINE_AA
            )

            # Draw circle at anomaly location if available
            if anomaly.location:
                cv2.circle(
                    frame,
                    (int(anomaly.location[0]), int(anomaly.location[1])),
                    30, color, 2
                )

        return frame

    def _draw_hud(self, frame: np.ndarray, result: FrameResult) -> np.ndarray:
        """Draw head-up display with performance metrics."""
        if not self.draw_fps:
            return frame

        h, w = frame.shape[:2]

        # Background panel
        panel_h = 80
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - 260, 0), (w, panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # FPS
        fps_text = f"Processing: {result.processing_fps:.1f} FPS"
        cv2.putText(
            frame, fps_text,
            (w - 250, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 1, cv2.LINE_AA
        )

        # Object count
        det_text = f"Objects: {len(result.detections)}"
        cv2.putText(
            frame, det_text,
            (w - 250, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 255), 1, cv2.LINE_AA
        )

        # Frame number
        frame_text = f"Frame: {result.frame_number}"
        cv2.putText(
            frame, frame_text,
            (w - 250, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (200, 200, 200), 1, cv2.LINE_AA
        )

        # Total processing time
        time_text = f"Latency: {result.total_processing_time * 1000:.1f}ms"
        cv2.putText(
            frame, time_text,
            (w - 250, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, (200, 200, 200), 1, cv2.LINE_AA
        )

        return frame

    @staticmethod
    def _class_color(class_id: int) -> tuple:
        """Generate a consistent color for a class ID."""
        np.random.seed(class_id * 42)
        return tuple(int(c) for c in np.random.randint(50, 255, 3))
