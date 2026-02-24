"""
Smart Vision Analytics Platform - OCR / Text Recognition Module
================================================================
Scene text detection and recognition using EasyOCR.
Extracts text from video frames in real-time for license plates,
signage, documents, and other text-bearing objects.
"""

import cv2
import numpy as np
from typing import Optional
from loguru import logger

from src.core.pipeline import BaseModule, FrameResult, TextRegion


class TextRecognizer(BaseModule):
    """
    Scene text recognition module using EasyOCR.
    
    Features:
    - Multi-language text detection and recognition
    - GPU-accelerated inference
    - Configurable detection and recognition thresholds
    - Paragraph grouping for structured text extraction
    - ROI-based text recognition (e.g., within detection bboxes)
    """

    def __init__(self, config: dict):
        super().__init__(name="ocr", config=config)
        self._reader = None
        self._languages = config.get("languages", ["en"])
        self._detection_threshold = config.get("detection_threshold", 0.5)
        self._recognition_threshold = config.get("recognition_threshold", 0.5)
        self._gpu = config.get("gpu_enabled", False)
        self._paragraph = config.get("paragraph", True)

        # Performance: skip frames to reduce load
        self._process_every_n = config.get("process_every_n", 5)
        self._frame_count = 0
        self._last_results: list[TextRegion] = []

    def initialize(self):
        """Initialize EasyOCR reader."""
        try:
            import easyocr

            logger.info(f"Initializing EasyOCR: languages={self._languages}, gpu={self._gpu}")
            self._reader = easyocr.Reader(
                self._languages,
                gpu=self._gpu,
                model_storage_directory="models/easyocr",
                download_enabled=True
            )
            logger.info("EasyOCR initialized successfully")

        except ImportError:
            raise ImportError(
                "easyocr package is required. "
                "Install with: pip install easyocr"
            )

    def process(self, frame_result: FrameResult) -> FrameResult:
        """Run OCR on the frame."""
        self._frame_count += 1

        # Skip frames for performance (OCR is slow)
        if self._frame_count % self._process_every_n != 0:
            frame_result.texts = self._last_results
            return frame_result

        frame = frame_result.frame

        # Run text detection and recognition
        try:
            results = self._reader.readtext(
                frame,
                detail=1,
                paragraph=self._paragraph,
                min_size=10,
                text_threshold=self._recognition_threshold,
                low_text=self._detection_threshold
            )

            text_regions = []
            for result in results:
                bbox_points, text, confidence = result

                if confidence < self._recognition_threshold:
                    continue

                # Convert polygon points to bounding box
                points = np.array(bbox_points, dtype=np.int32)
                x1 = int(np.min(points[:, 0]))
                y1 = int(np.min(points[:, 1]))
                x2 = int(np.max(points[:, 0]))
                y2 = int(np.max(points[:, 1]))

                text_region = TextRegion(
                    bbox=(x1, y1, x2, y2),
                    text=text.strip(),
                    confidence=float(confidence),
                    language=self._languages[0] if len(self._languages) == 1 else None
                )
                text_regions.append(text_region)

            self._last_results = text_regions

        except Exception as e:
            logger.error(f"OCR processing error: {e}")
            text_regions = self._last_results

        frame_result.texts = text_regions
        frame_result.metadata["text_count"] = len(text_regions)

        # Extract all text as a single string
        if text_regions:
            all_text = " | ".join([tr.text for tr in text_regions])
            frame_result.metadata["extracted_text"] = all_text

        return frame_result

    def read_text_from_region(
        self,
        frame: np.ndarray,
        bbox: tuple[int, int, int, int]
    ) -> list[TextRegion]:
        """
        Read text from a specific region of the frame.
        
        Useful for reading text within detected objects (e.g., license plates).
        """
        x1, y1, x2, y2 = bbox
        crop = frame[max(0, y1):y2, max(0, x1):x2]

        if crop.size == 0:
            return []

        try:
            results = self._reader.readtext(
                crop,
                detail=1,
                paragraph=False,
                text_threshold=self._recognition_threshold
            )

            text_regions = []
            for result in results:
                pts, text, confidence = result
                if confidence < self._recognition_threshold:
                    continue

                points = np.array(pts, dtype=np.int32)
                rx1 = int(np.min(points[:, 0])) + x1
                ry1 = int(np.min(points[:, 1])) + y1
                rx2 = int(np.max(points[:, 0])) + x1
                ry2 = int(np.max(points[:, 1])) + y1

                text_regions.append(TextRegion(
                    bbox=(rx1, ry1, rx2, ry2),
                    text=text.strip(),
                    confidence=float(confidence)
                ))

            return text_regions

        except Exception as e:
            logger.error(f"Region OCR error: {e}")
            return []

    def cleanup(self):
        """Release OCR resources."""
        self._reader = None
        self._last_results.clear()
        logger.info("OCR module cleaned up")
