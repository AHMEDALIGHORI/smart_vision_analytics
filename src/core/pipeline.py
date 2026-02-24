"""
Smart Vision Analytics Platform - Processing Pipeline
=====================================================
Configurable chain-of-responsibility pattern for composing
AI processing modules into coherent analysis pipelines.
"""

import time
import numpy as np
from abc import ABC, abstractmethod
from typing import Any, Optional
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class Detection:
    """Single object detection result."""
    bbox: tuple[int, int, int, int]      # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float
    track_id: Optional[int] = None
    mask: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None
    metadata: dict = field(default_factory=dict)

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    def to_dict(self) -> dict:
        return {
            "bbox": list(self.bbox),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 3),
            "track_id": self.track_id,
            "center": list(self.center),
            "area": self.area,
            "metadata": self.metadata
        }


@dataclass
class FaceInfo:
    """Face analysis result."""
    bbox: tuple[int, int, int, int]
    landmarks: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None
    identity: Optional[str] = None
    identity_confidence: float = 0.0
    age: Optional[int] = None
    gender: Optional[str] = None
    gender_confidence: float = 0.0
    emotion: Optional[str] = None
    emotion_confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "bbox": list(self.bbox),
            "identity": self.identity,
            "identity_confidence": round(self.identity_confidence, 3),
            "age": self.age,
            "gender": self.gender,
            "gender_confidence": round(self.gender_confidence, 3),
            "emotion": self.emotion,
            "emotion_confidence": round(self.emotion_confidence, 3)
        }


@dataclass
class PoseInfo:
    """Pose estimation result."""
    keypoints: np.ndarray                # Shape: (33, 3) for MediaPipe — x, y, visibility
    bbox: Optional[tuple[int, int, int, int]] = None
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "keypoints": self.keypoints.tolist() if self.keypoints is not None else None,
            "bbox": list(self.bbox) if self.bbox else None,
            "confidence": round(self.confidence, 3)
        }


@dataclass
class TextRegion:
    """OCR text recognition result."""
    bbox: tuple[int, int, int, int]
    text: str
    confidence: float
    language: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "bbox": list(self.bbox),
            "text": self.text,
            "confidence": round(self.confidence, 3),
            "language": self.language
        }


@dataclass
class AnomalyEvent:
    """Anomaly detection result."""
    type: str                            # zone_intrusion | behavioral | crowd
    severity: str                        # low | medium | high | critical
    description: str
    score: float
    location: Optional[tuple[int, int]] = None
    zone_id: Optional[str] = None
    related_detections: list = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "severity": self.severity,
            "description": self.description,
            "score": round(self.score, 3),
            "location": list(self.location) if self.location else None,
            "zone_id": self.zone_id,
            "timestamp": self.timestamp
        }


@dataclass
class FrameResult:
    """
    Complete analysis result for a single frame.
    Aggregates outputs from all pipeline modules.
    """
    frame: np.ndarray
    timestamp: float
    camera_id: str
    frame_number: int = 0
    detections: list[Detection] = field(default_factory=list)
    faces: list[FaceInfo] = field(default_factory=list)
    poses: list[PoseInfo] = field(default_factory=list)
    texts: list[TextRegion] = field(default_factory=list)
    anomalies: list[AnomalyEvent] = field(default_factory=list)
    processing_times: dict[str, float] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @property
    def total_processing_time(self) -> float:
        return sum(self.processing_times.values())

    @property
    def processing_fps(self) -> float:
        total = self.total_processing_time
        return 1.0 / total if total > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "frame_number": self.frame_number,
            "timestamp": self.timestamp,
            "detections": [d.to_dict() for d in self.detections],
            "faces": [f.to_dict() for f in self.faces],
            "poses": [p.to_dict() for p in self.poses],
            "texts": [t.to_dict() for t in self.texts],
            "anomalies": [a.to_dict() for a in self.anomalies],
            "processing_times": {k: round(v, 4) for k, v in self.processing_times.items()},
            "total_processing_time": round(self.total_processing_time, 4),
            "processing_fps": round(self.processing_fps, 1)
        }


class BaseModule(ABC):
    """
    Abstract base class for all processing pipeline modules.
    
    Every AI module (detection, tracking, segmentation, etc.) must inherit
    from this class and implement the `process` method.
    """

    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config
        self._enabled = config.get("enabled", True)
        self._initialized = False
        self._total_calls = 0
        self._total_time = 0.0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool):
        self._enabled = value

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def avg_processing_time(self) -> float:
        if self._total_calls == 0:
            return 0.0
        return self._total_time / self._total_calls

    @abstractmethod
    def initialize(self):
        """Load models, allocate resources. Called once before processing."""
        pass

    @abstractmethod
    def process(self, frame_result: FrameResult) -> FrameResult:
        """Process a frame and add results to FrameResult."""
        pass

    def cleanup(self):
        """Release resources. Called on shutdown."""
        pass

    def execute(self, frame_result: FrameResult) -> FrameResult:
        """Execute the module with timing and error handling."""
        if not self._enabled:
            return frame_result

        if not self._initialized:
            try:
                logger.info(f"Initializing module: {self.name}")
                self.initialize()
                self._initialized = True
                logger.info(f"Module {self.name} initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize module {self.name}: {e}")
                self._enabled = False
                return frame_result

        start_time = time.time()
        try:
            frame_result = self.process(frame_result)
        except Exception as e:
            logger.error(f"Module {self.name} processing error: {e}")
        finally:
            elapsed = time.time() - start_time
            self._total_calls += 1
            self._total_time += elapsed
            frame_result.processing_times[self.name] = elapsed

        return frame_result

    def get_stats(self) -> dict:
        return {
            "name": self.name,
            "enabled": self._enabled,
            "initialized": self._initialized,
            "total_calls": self._total_calls,
            "avg_time_ms": round(self.avg_processing_time * 1000, 2),
            "total_time_s": round(self._total_time, 2)
        }


class Pipeline:
    """
    Configurable processing pipeline that chains multiple AI modules.
    
    Modules are executed sequentially in the order they are added.
    Each module receives and enriches the FrameResult object.
    """

    def __init__(self, name: str = "default"):
        self.name = name
        self._modules: list[BaseModule] = []
        self._frame_counter = 0

    def add_module(self, module: BaseModule):
        """Add a processing module to the pipeline."""
        self._modules.append(module)
        logger.info(f"Pipeline [{self.name}]: Added module '{module.name}'")

    def remove_module(self, module_name: str):
        """Remove a module by name."""
        self._modules = [m for m in self._modules if m.name != module_name]

    def get_module(self, module_name: str) -> Optional[BaseModule]:
        """Get a module by name."""
        for module in self._modules:
            if module.name == module_name:
                return module
        return None

    def process(self, frame: np.ndarray, timestamp: float, camera_id: str) -> FrameResult:
        """
        Run the full pipeline on a single frame.
        
        Args:
            frame: Input BGR frame from OpenCV
            timestamp: Frame capture timestamp
            camera_id: Source camera identifier
            
        Returns:
            FrameResult with all analysis outputs
        """
        self._frame_counter += 1

        frame_result = FrameResult(
            frame=frame,
            timestamp=timestamp,
            camera_id=camera_id,
            frame_number=self._frame_counter
        )

        for module in self._modules:
            frame_result = module.execute(frame_result)

        return frame_result

    def initialize_all(self):
        """Pre-initialize all modules."""
        for module in self._modules:
            if module.enabled and not module.is_initialized:
                try:
                    module.initialize()
                    module._initialized = True
                    logger.info(f"Pre-initialized module: {module.name}")
                except Exception as e:
                    logger.error(f"Failed to pre-initialize {module.name}: {e}")
                    module.enabled = False

    def cleanup_all(self):
        """Cleanup all modules."""
        for module in self._modules:
            try:
                module.cleanup()
            except Exception as e:
                logger.error(f"Cleanup error for {module.name}: {e}")

    def get_stats(self) -> dict:
        return {
            "pipeline_name": self.name,
            "total_frames": self._frame_counter,
            "modules": [m.get_stats() for m in self._modules]
        }

    @property
    def module_names(self) -> list[str]:
        return [m.name for m in self._modules]
