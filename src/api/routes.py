"""
Smart Vision Analytics Platform - API Routes
==============================================
RESTful API endpoints for system management, camera control,
analytics retrieval, and live video streaming.
"""

import cv2
import time
import numpy as np
from io import BytesIO
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from fastapi.responses import StreamingResponse, JSONResponse
from typing import Optional
from loguru import logger

from src.api.schemas import (
    SystemStatus, CameraStatus, DetectionResult, FaceResult,
    FrameAnalysis, AlertEntry, AnalyticsSummary, MetricsResponse,
    AddCameraRequest, AddZoneRequest, AnalyzeImageRequest
)

router = APIRouter(prefix="/api/v1", tags=["analytics"])

# Engine reference (set by server.py on startup)
_engine = None


def set_engine(engine):
    """Set the analytics engine reference."""
    global _engine
    _engine = engine


def get_engine():
    """Get the analytics engine, raising error if not initialized."""
    if _engine is None:
        raise HTTPException(status_code=503, detail="Analytics engine not initialized")
    return _engine


# ──────────────────────────────────────────────
# Engine Control
# ──────────────────────────────────────────────

@router.post("/engine/start")
async def start_engine():
    """Start camera processing (use when running in CPU mode without auto-start)."""
    engine = get_engine()
    if engine._running:
        return {"status": "already_running", "message": "Engine is already processing"}
    engine.start()
    return {"status": "started", "message": "Camera processing started"}


@router.post("/engine/stop")
async def stop_engine():
    """Stop camera processing."""
    engine = get_engine()
    if not engine._running:
        return {"status": "already_stopped", "message": "Engine is not running"}
    engine.stop()
    return {"status": "stopped", "message": "Camera processing stopped"}


# ──────────────────────────────────────────────
# System Status
# ──────────────────────────────────────────────

@router.get("/status", response_model=SystemStatus)
async def get_status():
    """Get system health and status."""
    engine = get_engine()
    stats = engine.get_engine_stats()
    metrics = stats.get("metrics", {})

    return SystemStatus(
        status="running" if engine._running else "stopped",
        uptime_seconds=metrics.get("uptime_seconds", 0),
        active_cameras=metrics.get("active_cameras", 0),
        total_frames_processed=metrics.get("total_frames_processed", 0),
        total_alerts=metrics.get("total_alerts", 0)
    )


# ──────────────────────────────────────────────
# Camera Management
# ──────────────────────────────────────────────

@router.get("/cameras", response_model=list[CameraStatus])
async def list_cameras():
    """List all active cameras and their status."""
    engine = get_engine()
    stats = engine.get_engine_stats()
    cameras = []

    for cam_id, cam_stats in stats.get("cameras", {}).items():
        pipeline_stats = stats.get("pipelines", {}).get(cam_id, {})
        modules = [m["name"] for m in pipeline_stats.get("modules", [])]

        cameras.append(CameraStatus(
            camera_id=cam_stats.get("camera_id", cam_id),
            camera_name=cam_stats.get("camera_name", cam_id),
            state=cam_stats.get("state", "unknown"),
            fps_actual=cam_stats.get("fps_actual", 0),
            total_frames=cam_stats.get("total_frames", 0),
            uptime_seconds=cam_stats.get("uptime_seconds", 0),
            pipeline_modules=modules
        ))

    return cameras


@router.get("/cameras/{camera_id}/feed")
async def camera_feed(camera_id: str):
    """
    Live MJPEG video stream for a specific camera.
    
    Use in HTML: <img src="/api/v1/cameras/{id}/feed">
    """
    engine = get_engine()

    def generate_frames():
        while True:
            frame = engine.get_latest_frame(camera_id)
            if frame is None:
                time.sleep(0.05)
                continue

            _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                frame_bytes +
                b"\r\n"
            )

            time.sleep(0.033)  # ~30 FPS

    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@router.get("/cameras/{camera_id}/snapshot")
async def camera_snapshot(camera_id: str):
    """Get a single JPEG snapshot from a camera."""
    engine = get_engine()
    frame = engine.get_latest_frame(camera_id)

    if frame is None:
        raise HTTPException(status_code=404, detail=f"No frame available for camera {camera_id}")

    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return StreamingResponse(
        BytesIO(buffer.tobytes()),
        media_type="image/jpeg"
    )


# ──────────────────────────────────────────────
# Analytics & Detections
# ──────────────────────────────────────────────

@router.get("/detections/{camera_id}", response_model=FrameAnalysis)
async def get_detections(camera_id: str):
    """Get the latest detection results for a camera."""
    engine = get_engine()
    result = engine.get_latest_result(camera_id)

    if result is None:
        raise HTTPException(status_code=404, detail=f"No results for camera {camera_id}")

    detections = [
        DetectionResult(
            bbox=list(d.bbox),
            class_id=d.class_id,
            class_name=d.class_name,
            confidence=round(d.confidence, 3),
            track_id=d.track_id,
            center=list(d.center),
            area=d.area,
            metadata=d.metadata
        )
        for d in result.detections
    ]

    faces = [
        FaceResult(
            bbox=list(f.bbox),
            identity=f.identity,
            identity_confidence=round(f.identity_confidence, 3),
            age=f.age,
            gender=f.gender,
            emotion=f.emotion,
            emotion_confidence=round(f.emotion_confidence, 3)
        )
        for f in result.faces
    ]

    return FrameAnalysis(
        camera_id=camera_id,
        frame_number=result.frame_number,
        timestamp=result.timestamp,
        detections=detections,
        faces=faces,
        processing_fps=round(result.processing_fps, 1),
        total_processing_time=round(result.total_processing_time, 4)
    )


@router.get("/analytics", response_model=AnalyticsSummary)
async def get_analytics():
    """Get analytics summary across all cameras."""
    engine = get_engine()
    metrics = engine._metrics.get_summary()

    return AnalyticsSummary(**metrics)


@router.get("/metrics/{camera_id}", response_model=MetricsResponse)
async def get_camera_metrics(camera_id: str):
    """Get detailed performance metrics for a camera."""
    engine = get_engine()
    metrics = engine._metrics.get_camera_metrics(camera_id)

    if not metrics:
        raise HTTPException(status_code=404, detail=f"No metrics for camera {camera_id}")

    return MetricsResponse(**metrics)


# ──────────────────────────────────────────────
# Alerts
# ──────────────────────────────────────────────

@router.get("/alerts", response_model=list[AlertEntry])
async def get_alerts(
    limit: int = Query(default=50, ge=1, le=500),
    severity: Optional[str] = Query(default=None)
):
    """Get recent alerts with optional severity filter."""
    engine = get_engine()

    if engine._alert_manager is None:
        return []

    alerts = engine._alert_manager.get_recent_alerts(limit=limit)

    if severity:
        alerts = [a for a in alerts if a.get("severity") == severity]

    return [AlertEntry(**a) for a in alerts]


@router.get("/alerts/stats")
async def get_alert_stats():
    """Get alert statistics."""
    engine = get_engine()

    if engine._alert_manager is None:
        return {"total_alerts": 0, "channels_active": []}

    return engine._alert_manager.get_alert_stats()


# ──────────────────────────────────────────────
# Image Analysis (Upload)
# ──────────────────────────────────────────────

@router.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    confidence: float = Query(default=0.45, ge=0.1, le=1.0)
):
    """
    Analyze an uploaded image with the detection pipeline.
    
    Returns detection results without requiring a camera source.
    """
    engine = get_engine()

    # Read uploaded image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Get a pipeline (use first available)
    cam_ids = engine.get_camera_ids()
    if not cam_ids:
        raise HTTPException(status_code=503, detail="No pipelines available")

    pipeline = engine._pipelines[cam_ids[0]]
    result = pipeline.process(image, time.time(), "upload")

    return result.to_dict()


# ──────────────────────────────────────────────
# Zone Management
# ──────────────────────────────────────────────

@router.post("/zones")
async def add_zone(zone: AddZoneRequest):
    """Add a new detection zone to all active zone monitors."""
    engine = get_engine()

    zone_config = {
        "id": zone.id,
        "name": zone.name,
        "polygon": zone.polygon,
        "color": zone.color,
        "alert_classes": zone.alert_classes,
        "max_occupancy": zone.max_occupancy,
        "severity": zone.severity,
        "enabled": True
    }

    # Add to all pipelines that have zone monitoring
    added = False
    for pipeline in engine._pipelines.values():
        module = pipeline.get_module("zone_monitor")
        if module:
            module.add_zone(zone_config)
            added = True

    if not added:
        raise HTTPException(status_code=404, detail="No zone monitor module found")

    return {"status": "ok", "message": f"Zone '{zone.id}' added successfully"}


@router.get("/zones")
async def list_zones():
    """List all configured detection zones."""
    engine = get_engine()

    for pipeline in engine._pipelines.values():
        module = pipeline.get_module("zone_monitor")
        if module and hasattr(module, "_zones"):
            return {"zones": module._zones, "stats": module.get_zone_stats()}

    return {"zones": [], "stats": {}}
