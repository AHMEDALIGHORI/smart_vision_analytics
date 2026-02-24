"""
Smart Vision Analytics Platform - Pose Estimation Module
=========================================================
Full-body human pose estimation using Google MediaPipe.
Detects 33 body landmarks for posture analysis, action
recognition, and gesture detection.
"""

import cv2
import numpy as np
from typing import Optional
from loguru import logger

from src.core.pipeline import BaseModule, FrameResult, PoseInfo


class PoseEstimator(BaseModule):
    """
    MediaPipe-based human pose estimation module.
    
    Features:
    - 33 body landmark detection (full body)
    - Multi-person support
    - Real-time pose tracking
    - Pose classification helpers (standing, sitting, etc.)
    - Joint angle computation
    
    Landmark indices (key points):
    0: nose, 11: left shoulder, 12: right shoulder,
    13: left elbow, 14: right elbow, 15: left wrist,
    16: right wrist, 23: left hip, 24: right hip,
    25: left knee, 26: right knee, 27: left ankle, 28: right ankle
    """

    # MediaPipe Pose landmark connections for drawing
    POSE_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 7),    # Face
        (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10),                               # Mouth
        (11, 12),                              # Shoulders
        (11, 13), (13, 15),                    # Left arm
        (12, 14), (14, 16),                    # Right arm
        (11, 23), (12, 24),                    # Torso
        (23, 24),                              # Hips
        (23, 25), (25, 27),                    # Left leg
        (24, 26), (26, 28),                    # Right leg
        (27, 29), (29, 31),                    # Left foot
        (28, 30), (30, 32),                    # Right foot
        (15, 17), (15, 19), (15, 21),          # Left hand
        (16, 18), (16, 20), (16, 22),          # Right hand
    ]

    def __init__(self, config: dict):
        super().__init__(name="pose_estimation", config=config)
        self._pose = None
        self._min_detection_confidence = config.get("min_detection_confidence", 0.5)
        self._min_tracking_confidence = config.get("min_tracking_confidence", 0.5)
        self._model_complexity = config.get("model_complexity", 1)
        self._enable_segmentation = config.get("enable_segmentation", False)
        self._max_persons = config.get("max_persons", 5)

    def initialize(self):
        """Initialize MediaPipe Pose."""
        try:
            import mediapipe as mp

            self._mp_pose = mp.solutions.pose
            self._mp_drawing = mp.solutions.drawing_utils

            self._pose = self._mp_pose.Pose(
                static_image_mode=False,
                model_complexity=self._model_complexity,
                smooth_landmarks=True,
                enable_segmentation=self._enable_segmentation,
                smooth_segmentation=True,
                min_detection_confidence=self._min_detection_confidence,
                min_tracking_confidence=self._min_tracking_confidence
            )

            logger.info(
                f"MediaPipe Pose initialized: complexity={self._model_complexity}, "
                f"det_conf={self._min_detection_confidence}"
            )

        except ImportError:
            raise ImportError(
                "mediapipe package is required. "
                "Install with: pip install mediapipe"
            )

    def process(self, frame_result: FrameResult) -> FrameResult:
        """Run pose estimation on the frame."""
        frame = frame_result.frame
        h, w = frame.shape[:2]

        # MediaPipe requires RGB input
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # For multi-person, we can use detection bboxes as ROIs
        person_detections = [
            d for d in frame_result.detections
            if d.class_id == 0  # person class
        ]

        poses = []

        if person_detections:
            # Process each detected person
            for i, det in enumerate(person_detections[:self._max_persons]):
                x1, y1, x2, y2 = det.bbox
                # Add padding
                pad = 20
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w, x2 + pad)
                y2 = min(h, y2 + pad)

                person_crop = rgb_frame[y1:y2, x1:x2]
                if person_crop.size == 0:
                    continue

                results = self._pose.process(person_crop)

                if results.pose_landmarks:
                    # Convert landmarks to absolute coordinates
                    crop_h, crop_w = person_crop.shape[:2]
                    keypoints = np.zeros((33, 3), dtype=np.float32)

                    for idx, landmark in enumerate(results.pose_landmarks.landmark):
                        # Scale back to full frame coordinates
                        abs_x = int(landmark.x * crop_w) + x1
                        abs_y = int(landmark.y * crop_h) + y1
                        visibility = landmark.visibility

                        keypoints[idx] = [abs_x, abs_y, visibility]

                    pose_info = PoseInfo(
                        keypoints=keypoints,
                        bbox=(x1, y1, x2, y2),
                        confidence=float(np.mean(keypoints[:, 2]))
                    )

                    # Compute additional pose features
                    pose_class = self._classify_pose(keypoints)
                    if det.track_id is not None:
                        pose_info_dict = {"track_id": det.track_id}
                    else:
                        pose_info_dict = {}
                    pose_info_dict["pose_class"] = pose_class
                    pose_info_dict["joint_angles"] = self._compute_joint_angles(keypoints)

                    # Store in detection metadata too
                    det.metadata["pose_class"] = pose_class

                    poses.append(pose_info)
        else:
            # No person detections — run on full frame
            results = self._pose.process(rgb_frame)
            if results.pose_landmarks:
                keypoints = np.zeros((33, 3), dtype=np.float32)
                for idx, landmark in enumerate(results.pose_landmarks.landmark):
                    keypoints[idx] = [
                        int(landmark.x * w),
                        int(landmark.y * h),
                        landmark.visibility
                    ]

                pose_info = PoseInfo(
                    keypoints=keypoints,
                    confidence=float(np.mean(keypoints[:, 2]))
                )
                poses.append(pose_info)

        frame_result.poses = poses
        frame_result.metadata["pose_count"] = len(poses)

        return frame_result

    def _classify_pose(self, keypoints: np.ndarray) -> str:
        """
        Classify the overall body pose based on landmark positions.
        
        Returns: standing | sitting | lying | bending | arms_raised | unknown
        """
        if np.mean(keypoints[:, 2]) < 0.3:  # Low visibility
            return "unknown"

        # Key landmarks
        nose_y = keypoints[0][1]
        l_shoulder_y = keypoints[11][1]
        r_shoulder_y = keypoints[12][1]
        l_hip_y = keypoints[23][1]
        r_hip_y = keypoints[24][1]
        l_knee_y = keypoints[25][1]
        r_knee_y = keypoints[26][1]
        l_ankle_y = keypoints[27][1]
        r_ankle_y = keypoints[28][1]
        l_wrist_y = keypoints[15][1]
        r_wrist_y = keypoints[16][1]

        shoulder_y = (l_shoulder_y + r_shoulder_y) / 2
        hip_y = (l_hip_y + r_hip_y) / 2
        knee_y = (l_knee_y + r_knee_y) / 2
        ankle_y = (l_ankle_y + r_ankle_y) / 2
        wrist_y = (l_wrist_y + r_wrist_y) / 2

        # Vertical distances
        torso_height = abs(hip_y - shoulder_y)
        leg_height = abs(ankle_y - hip_y)
        body_height = abs(ankle_y - nose_y)

        if body_height < 10:
            return "unknown"

        # Arms raised: both wrists above shoulders
        if wrist_y < shoulder_y - 30:
            return "arms_raised"

        # Lying: very small vertical body height relative to horizontal spread
        l_shoulder_x = keypoints[11][0]
        r_shoulder_x = keypoints[12][0]
        shoulder_width = abs(r_shoulder_x - l_shoulder_x)
        if torso_height > 0 and shoulder_width / max(1, torso_height) > 2.0:
            return "lying"

        # Sitting: hip-knee-ankle angle indicates bent legs
        if knee_y < ankle_y and abs(hip_y - knee_y) < torso_height * 0.5:
            return "sitting"

        # Bending: shoulders significantly below normal standing position
        if shoulder_y > hip_y - torso_height * 0.3:
            return "bending"

        # Standing (default upright pose)
        return "standing"

    def _compute_joint_angles(self, keypoints: np.ndarray) -> dict[str, float]:
        """Compute key joint angles in degrees."""
        angles = {}

        def angle_3pts(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
            """Compute angle at point b given points a-b-c."""
            ba = a[:2] - b[:2]
            bc = c[:2] - b[:2]
            cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            return float(np.degrees(np.arccos(cos_angle)))

        try:
            # Left elbow angle
            angles["left_elbow"] = angle_3pts(
                keypoints[11], keypoints[13], keypoints[15]
            )
            # Right elbow angle
            angles["right_elbow"] = angle_3pts(
                keypoints[12], keypoints[14], keypoints[16]
            )
            # Left knee angle
            angles["left_knee"] = angle_3pts(
                keypoints[23], keypoints[25], keypoints[27]
            )
            # Right knee angle
            angles["right_knee"] = angle_3pts(
                keypoints[24], keypoints[26], keypoints[28]
            )
            # Left shoulder angle
            angles["left_shoulder"] = angle_3pts(
                keypoints[13], keypoints[11], keypoints[23]
            )
            # Right shoulder angle
            angles["right_shoulder"] = angle_3pts(
                keypoints[14], keypoints[12], keypoints[24]
            )
            # Left hip angle
            angles["left_hip"] = angle_3pts(
                keypoints[11], keypoints[23], keypoints[25]
            )
            # Right hip angle
            angles["right_hip"] = angle_3pts(
                keypoints[12], keypoints[24], keypoints[26]
            )
        except Exception:
            pass

        return {k: round(v, 1) for k, v in angles.items()}

    def cleanup(self):
        """Release MediaPipe resources."""
        if self._pose:
            self._pose.close()
            self._pose = None
        logger.info("Pose estimator cleaned up")
