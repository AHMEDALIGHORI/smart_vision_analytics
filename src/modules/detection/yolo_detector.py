"""
Smart Vision Analytics Platform - YOLOv8 Object Detector
=========================================================
High-performance object detection using Ultralytics YOLOv8.
Supports multiple model sizes and GPU acceleration.
"""

import numpy as np
from typing import Optional
from loguru import logger

from src.core.pipeline import BaseModule, FrameResult, Detection


class YOLODetector(BaseModule):
    """
    YOLOv8-based object detection module.
    
    Features:
    - Multiple model variants (nano to extra-large)
    - GPU/CPU inference
    - Configurable confidence and NMS thresholds
    - Class filtering
    - Batch inference support
    """

    def __init__(self, config: dict):
        super().__init__(name="detection", config=config)
        self._model = None
        self._model_name = config.get("model", "yolov8n")
        self._confidence = config.get("confidence_threshold", 0.45)
        self._nms_threshold = config.get("nms_threshold", 0.5)
        self._target_classes = config.get("target_classes", None)
        self._max_detections = config.get("max_detections", 100)
        self._input_size = config.get("input_size", 640)
        self._gpu_enabled = config.get("gpu_enabled", False)
        self._class_names: dict[int, str] = {}

    def initialize(self):
        """Load the YOLOv8 model."""
        try:
            from ultralytics import YOLO

            model_path = f"{self._model_name}.pt"
            logger.info(f"Loading YOLOv8 model: {model_path}")

            self._model = YOLO(model_path)

            # Set device
            device = "cuda:0" if self._gpu_enabled else "cpu"
            logger.info(f"YOLOv8 device: {device}")

            # Cache class names
            if hasattr(self._model, "names"):
                self._class_names = self._model.names
            else:
                # Fallback to COCO names
                self._class_names = self._get_coco_names()

            # Warm up with a dummy inference
            dummy = np.zeros((self._input_size, self._input_size, 3), dtype=np.uint8)
            self._model.predict(
                dummy,
                conf=self._confidence,
                device=device,
                verbose=False
            )

            logger.info(
                f"YOLOv8 initialized: model={self._model_name}, "
                f"classes={len(self._class_names)}, device={device}"
            )

        except ImportError:
            raise ImportError(
                "ultralytics package is required. "
                "Install with: pip install ultralytics"
            )

    def process(self, frame_result: FrameResult) -> FrameResult:
        """Run object detection on the frame."""
        frame = frame_result.frame
        device = "cuda:0" if self._gpu_enabled else "cpu"

        # Run inference
        results = self._model.predict(
            frame,
            conf=self._confidence,
            iou=self._nms_threshold,
            max_det=self._max_detections,
            imgsz=self._input_size,
            device=device,
            verbose=False,
            classes=self._target_classes
        )

        # Parse results
        detections = []
        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    # Get bounding box coordinates
                    xyxy = boxes.xyxy[i].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = xyxy

                    # Get class and confidence
                    cls_id = int(boxes.cls[i].cpu().numpy())
                    conf = float(boxes.conf[i].cpu().numpy())
                    cls_name = self._class_names.get(cls_id, f"class_{cls_id}")

                    detection = Detection(
                        bbox=(x1, y1, x2, y2),
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf
                    )
                    detections.append(detection)

        frame_result.detections = detections
        frame_result.metadata["detection_count"] = len(detections)

        return frame_result

    def cleanup(self):
        """Release model resources."""
        self._model = None
        logger.info("YOLOv8 detector cleaned up")

    @staticmethod
    def _get_coco_names() -> dict[int, str]:
        """Return COCO dataset class names."""
        return {
            0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
            4: "airplane", 5: "bus", 6: "train", 7: "truck",
            8: "boat", 9: "traffic light", 10: "fire hydrant",
            11: "stop sign", 12: "parking meter", 13: "bench",
            14: "bird", 15: "cat", 16: "dog", 17: "horse",
            18: "sheep", 19: "cow", 20: "elephant", 21: "bear",
            22: "zebra", 23: "giraffe", 24: "backpack", 25: "umbrella",
            26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
            30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite",
            34: "baseball bat", 35: "baseball glove", 36: "skateboard",
            37: "surfboard", 38: "tennis racket", 39: "bottle",
            40: "wine glass", 41: "cup", 42: "fork", 43: "knife",
            44: "spoon", 45: "bowl", 46: "banana", 47: "apple",
            48: "sandwich", 49: "orange", 50: "broccoli", 51: "carrot",
            52: "hot dog", 53: "pizza", 54: "donut", 55: "cake",
            56: "chair", 57: "couch", 58: "potted plant", 59: "bed",
            60: "dining table", 61: "toilet", 62: "tv", 63: "laptop",
            64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone",
            68: "microwave", 69: "oven", 70: "toaster", 71: "sink",
            72: "refrigerator", 73: "book", 74: "clock", 75: "vase",
            76: "scissors", 77: "teddy bear", 78: "hair drier", 79: "toothbrush"
        }
