"""
Smart Vision Analytics Platform - Instance Segmentation
========================================================
Pixel-level instance segmentation using YOLOv8-seg models.
Generates per-object masks alongside bounding box detections.
"""

import cv2
import numpy as np
from loguru import logger

from src.core.pipeline import BaseModule, FrameResult, Detection


class InstanceSegmentor(BaseModule):
    """
    Instance segmentation module using YOLOv8-seg.
    
    Provides pixel-level object masks in addition to bounding boxes,
    enabling precise object boundary analysis, area measurement,
    and advanced overlay visualization.
    """

    def __init__(self, config: dict):
        super().__init__(name="segmentation", config=config)
        self._model = None
        self._model_name = config.get("model", "yolov8n-seg")
        self._confidence = config.get("confidence_threshold", 0.45)
        self._mask_alpha = config.get("mask_alpha", 0.4)
        self._gpu_enabled = config.get("gpu_enabled", False)
        self._class_names: dict[int, str] = {}

    def initialize(self):
        """Load the YOLOv8-seg model."""
        try:
            from ultralytics import YOLO

            logger.info(f"Loading segmentation model: {self._model_name}")
            self._model = YOLO(f"{self._model_name}.pt")

            if hasattr(self._model, "names"):
                self._class_names = self._model.names

            # Warm up
            device = "cuda:0" if self._gpu_enabled else "cpu"
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self._model.predict(dummy, conf=self._confidence, device=device, verbose=False)

            logger.info(f"Instance segmentation initialized: {self._model_name}")

        except ImportError:
            raise ImportError("ultralytics package required for segmentation")

    def process(self, frame_result: FrameResult) -> FrameResult:
        """Run instance segmentation on the frame."""
        frame = frame_result.frame
        device = "cuda:0" if self._gpu_enabled else "cpu"
        h, w = frame.shape[:2]

        results = self._model.predict(
            frame,
            conf=self._confidence,
            device=device,
            verbose=False,
            retina_masks=True
        )

        detections = []
        mask_overlay = np.zeros_like(frame)

        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes
            masks = result.masks

            if boxes is not None and masks is not None:
                for i in range(len(boxes)):
                    # Bounding box
                    xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = xyxy
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_name = self._class_names.get(cls_id, f"class_{cls_id}")

                    # Mask
                    mask = masks.data[i].cpu().numpy()
                    mask = cv2.resize(mask, (w, h))
                    mask_binary = (mask > 0.5).astype(np.uint8)

                    # Generate color for this instance
                    color = self._get_instance_color(i)
                    colored_mask = np.zeros_like(frame)
                    colored_mask[mask_binary == 1] = color
                    mask_overlay = cv2.addWeighted(
                        mask_overlay, 1.0,
                        colored_mask, self._mask_alpha,
                        0
                    )

                    detection = Detection(
                        bbox=(x1, y1, x2, y2),
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        mask=mask_binary,
                        metadata={
                            "mask_area": int(np.sum(mask_binary)),
                            "mask_ratio": float(np.sum(mask_binary) / (w * h))
                        }
                    )
                    detections.append(detection)

        # If segmentation is running standalone (not after detection)
        if not frame_result.detections:
            frame_result.detections = detections

        # Store mask overlay for visualization
        frame_result.metadata["mask_overlay"] = mask_overlay
        frame_result.metadata["segmentation_count"] = len(detections)

        return frame_result

    @staticmethod
    def _get_instance_color(index: int) -> tuple[int, int, int]:
        """Generate a distinct color for each instance."""
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 255), (255, 128, 0), (0, 128, 255),
            (128, 255, 0), (255, 0, 128), (0, 255, 128),
            (200, 100, 50), (50, 200, 100), (100, 50, 200),
            (200, 200, 50), (50, 200, 200), (200, 50, 200),
        ]
        return colors[index % len(colors)]

    def cleanup(self):
        self._model = None
        logger.info("Instance segmentation cleaned up")
