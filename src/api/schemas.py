"""
Smart Vision Analytics Platform - API Data Schemas
====================================================
Pydantic models for API request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


# ──────────────────────────────────────────────
# Response Models
# ──────────────────────────────────────────────

class SystemStatus(BaseModel):
    """System health and status response."""
    name: str = "Smart Vision Analytics Platform"
    version: str = "1.0.0"
    status: str = "running"
    uptime_seconds: float
    active_cameras: int
    total_frames_processed: int
    total_alerts: int


class CameraStatus(BaseModel):
    """Camera status response."""
    camera_id: str
    camera_name: str
    state: str
    fps_actual: float
    total_frames: int
    uptime_seconds: float
    pipeline_modules: list[str] = []


class DetectionResult(BaseModel):
    """Single detection result."""
    bbox: list[int]
    class_id: int
    class_name: str
    confidence: float
    track_id: Optional[int] = None
    center: list[int] = []
    area: int = 0
    metadata: dict = {}


class FaceResult(BaseModel):
    """Face analysis result."""
    bbox: list[int]
    identity: Optional[str] = None
    identity_confidence: float = 0.0
    age: Optional[int] = None
    gender: Optional[str] = None
    emotion: Optional[str] = None
    emotion_confidence: float = 0.0


class FrameAnalysis(BaseModel):
    """Complete frame analysis response."""
    camera_id: str
    frame_number: int
    timestamp: float
    detections: list[DetectionResult] = []
    faces: list[FaceResult] = []
    processing_fps: float = 0.0
    total_processing_time: float = 0.0


class AlertEntry(BaseModel):
    """Alert entry response."""
    timestamp: float
    datetime: str
    camera_id: str
    type: str
    severity: str
    description: str
    score: float = 0.0
    zone_id: Optional[str] = None


class AnalyticsSummary(BaseModel):
    """Analytics summary response."""
    uptime_seconds: float
    total_frames_processed: int
    total_alerts: int
    active_cameras: int
    cameras: dict = {}


class MetricsResponse(BaseModel):
    """Camera metrics response."""
    camera_id: str
    total_frames: int
    avg_fps: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_detections: float
    total_alerts: int
    module_avg_ms: dict = {}


# ──────────────────────────────────────────────
# Request Models
# ──────────────────────────────────────────────

class AddCameraRequest(BaseModel):
    """Request to add a new camera source."""
    id: str = Field(..., description="Unique camera identifier")
    name: str = Field(..., description="Human-readable camera name")
    source: str = Field(..., description="Video source (URL, path, or device index)")
    type: str = Field(default="usb", description="Camera type: usb, ip, rtsp, file")
    resolution: Optional[list[int]] = Field(default=None, description="[width, height]")
    fps: Optional[int] = Field(default=30, description="Target FPS")
    pipeline: list[str] = Field(
        default=["detection", "tracking"],
        description="Processing pipeline modules"
    )


class AddZoneRequest(BaseModel):
    """Request to add a detection zone."""
    id: str = Field(..., description="Unique zone identifier")
    name: str = Field(..., description="Zone name")
    polygon: list[list[int]] = Field(..., description="Polygon points [[x,y], ...]")
    color: list[int] = Field(default=[0, 0, 255], description="BGR color")
    alert_classes: list[int] = Field(default=[0], description="COCO class IDs to monitor")
    max_occupancy: int = Field(default=0, description="Max occupancy (0 = no limit)")
    severity: str = Field(default="high", description="Alert severity")


class AnalyzeImageRequest(BaseModel):
    """Request metadata for image analysis."""
    modules: list[str] = Field(
        default=["detection"],
        description="AI modules to run"
    )
    confidence: float = Field(default=0.45, description="Detection confidence threshold")
