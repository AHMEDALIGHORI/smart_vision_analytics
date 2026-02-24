"""
Smart Vision Analytics Platform - Main Engine
==============================================
Orchestrates multi-camera capture, pipeline processing, visualization,
and output routing (API, dashboard, recording, alerts).
"""

import cv2
import time
import yaml
import threading
import numpy as np
from pathlib import Path
from typing import Optional, Callable
from loguru import logger

from src.core.video_capture import (
    MultiCameraCapture, VideoCapture, CameraInfo, CameraState
)
from src.core.pipeline import Pipeline, FrameResult, BaseModule

# Module imports
from src.modules.detection.yolo_detector import YOLODetector
from src.modules.tracking.deep_sort_tracker import DeepSORTTracker
from src.modules.segmentation.instance_segmentor import InstanceSegmentor
from src.modules.face_analysis.face_detector import FaceAnalyzer
from src.modules.pose_estimation.pose_estimator import PoseEstimator
from src.modules.ocr.text_recognizer import TextRecognizer
from src.modules.anomaly_detection.zone_monitor import ZoneMonitor
from src.modules.anomaly_detection.behavior_analyzer import BehaviorAnalyzer
from src.utils.drawing import Visualizer
from src.utils.metrics import MetricsCollector
from src.utils.alerts import AlertManager


class AnalyticsEngine:
    """
    Central orchestrator for the Smart Vision Analytics Platform.
    
    Manages:
    - Multi-camera video capture
    - Per-camera processing pipelines
    - Frame visualization
    - Real-time analytics aggregation
    - Alert dispatching
    - Output recording
    """

    def __init__(self, config_path: str = "configs/pipeline_config.yaml"):
        self._config_path = config_path
        self._config: dict = {}
        self._camera_manager = MultiCameraCapture()
        self._pipelines: dict[str, Pipeline] = {}
        self._visualizer = Visualizer()
        self._metrics = MetricsCollector()
        self._alert_manager: Optional[AlertManager] = None

        # Processing state
        self._running = False
        self._processing_threads: dict[str, threading.Thread] = {}
        self._latest_results: dict[str, FrameResult] = {}
        self._latest_frames: dict[str, np.ndarray] = {}
        self._result_lock = threading.Lock()

        # Callbacks
        self._on_result_callbacks: list[Callable] = []

        # Load configuration
        self._load_config()

    def _load_config(self):
        """Load and validate the pipeline configuration."""
        config_path = Path(self._config_path)
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}, using defaults")
            self._config = self._default_config()
            return

        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)

        logger.info(f"Configuration loaded from {config_path}")

    def _default_config(self) -> dict:
        """Return a minimal default configuration."""
        return {
            "system": {
                "name": "SVAP",
                "gpu_enabled": False,
                "gpu_device": 0,
                "log_level": "INFO"
            },
            "cameras": [{
                "id": "cam_01",
                "name": "Default Webcam",
                "source": 0,
                "type": "usb",
                "resolution": [640, 480],
                "fps": 30,
                "buffer_size": 64,
                "enabled": True,
                "pipeline": ["detection", "tracking"]
            }],
            "pipeline": {
                "detection": {"enabled": True, "model": "yolov8n", "confidence_threshold": 0.45},
                "tracking": {"enabled": True, "algorithm": "deepsort"},
                "segmentation": {"enabled": False},
                "face_analysis": {"enabled": False},
                "pose_estimation": {"enabled": False},
                "ocr": {"enabled": False},
                "anomaly_detection": {"enabled": False}
            },
            "visualization": {
                "draw_detections": True,
                "draw_tracks": True,
                "draw_labels": True,
                "draw_fps": True,
                "bbox_thickness": 2
            }
        }

    def setup(self):
        """Initialize all components: cameras, pipelines, alert system."""
        logger.info("=" * 60)
        logger.info("Smart Vision Analytics Platform - Starting Setup")
        logger.info("=" * 60)

        system_cfg = self._config.get("system", {})
        pipeline_cfg = self._config.get("pipeline", {})

        # Setup cameras
        for cam_cfg in self._config.get("cameras", []):
            if not cam_cfg.get("enabled", True):
                continue

            camera_info = CameraInfo(
                id=cam_cfg["id"],
                name=cam_cfg.get("name", cam_cfg["id"]),
                source=cam_cfg["source"],
                type=cam_cfg.get("type", "usb"),
                resolution=tuple(cam_cfg["resolution"]) if cam_cfg.get("resolution") else None,
                fps=cam_cfg.get("fps"),
                buffer_size=cam_cfg.get("buffer_size", 64),
                enabled=True,
                pipeline=cam_cfg.get("pipeline", ["detection"])
            )

            self._camera_manager.add_camera(camera_info)

            # Build pipeline for this camera
            pipeline = self._build_pipeline(
                cam_cfg["id"],
                cam_cfg.get("pipeline", []),
                pipeline_cfg,
                system_cfg
            )
            self._pipelines[cam_cfg["id"]] = pipeline

        # Setup alert manager
        alert_config_path = Path("configs/alert_config.yaml")
        if alert_config_path.exists():
            with open(alert_config_path, "r") as f:
                alert_cfg = yaml.safe_load(f)
            self._alert_manager = AlertManager(alert_cfg.get("alerts", {}))
            logger.info("Alert manager initialized")

        # Setup visualizer
        vis_cfg = self._config.get("visualization", {})
        self._visualizer = Visualizer(config=vis_cfg)

        logger.info(f"Setup complete: {len(self._pipelines)} camera pipeline(s) configured")

    def _build_pipeline(
        self,
        camera_id: str,
        module_names: list[str],
        pipeline_cfg: dict,
        system_cfg: dict
    ) -> Pipeline:
        """Build a processing pipeline from configuration."""
        pipeline = Pipeline(name=camera_id)
        gpu_enabled = system_cfg.get("gpu_enabled", False)

        module_builders = {
            "detection": lambda cfg: YOLODetector(
                config={**cfg, "gpu_enabled": gpu_enabled}
            ),
            "tracking": lambda cfg: DeepSORTTracker(config=cfg),
            "segmentation": lambda cfg: InstanceSegmentor(
                config={**cfg, "gpu_enabled": gpu_enabled}
            ),
            "face_analysis": lambda cfg: FaceAnalyzer(config=cfg),
            "pose_estimation": lambda cfg: PoseEstimator(config=cfg),
            "ocr": lambda cfg: TextRecognizer(
                config={**cfg, "gpu_enabled": gpu_enabled}
            ),
            "anomaly_detection": lambda cfg: self._build_anomaly_modules(cfg),
        }

        for module_name in module_names:
            module_cfg = pipeline_cfg.get(module_name, {})
            if not module_cfg.get("enabled", True):
                continue

            builder = module_builders.get(module_name)
            if builder is None:
                logger.warning(f"Unknown module: {module_name}")
                continue

            result = builder(module_cfg)
            if isinstance(result, list):
                for module in result:
                    pipeline.add_module(module)
            elif isinstance(result, BaseModule):
                pipeline.add_module(result)

        return pipeline

    def _build_anomaly_modules(self, config: dict) -> list[BaseModule]:
        """Build anomaly detection sub-modules."""
        modules = []

        zone_cfg = config.get("zones", {})
        if zone_cfg.get("enabled", False):
            modules.append(ZoneMonitor(config=zone_cfg))

        behavior_cfg = config.get("behavior", {})
        if behavior_cfg.get("enabled", False):
            modules.append(BehaviorAnalyzer(config=behavior_cfg))

        return modules

    def start(self):
        """Start the analytics engine: cameras + processing loops."""
        if self._running:
            logger.warning("Engine is already running")
            return

        self._running = True
        logger.info("Starting analytics engine...")

        # Start all cameras
        self._camera_manager.start_all()
        time.sleep(1.0)  # Brief warmup delay

        # Start processing threads for each camera
        for cam_id, pipeline in self._pipelines.items():
            capture = self._camera_manager.get_capture(cam_id)
            if capture and capture.is_running:
                thread = threading.Thread(
                    target=self._processing_loop,
                    args=(cam_id, capture, pipeline),
                    name=f"process-{cam_id}",
                    daemon=True
                )
                thread.start()
                self._processing_threads[cam_id] = thread
                logger.info(f"Processing thread started for camera [{cam_id}]")

        logger.info("Analytics engine started successfully")

    def stop(self):
        """Gracefully shut down the engine."""
        logger.info("Stopping analytics engine...")
        self._running = False

        # Wait for processing threads
        for cam_id, thread in self._processing_threads.items():
            thread.join(timeout=5.0)
            logger.info(f"Processing thread stopped for [{cam_id}]")

        # Cleanup pipelines
        for pipeline in self._pipelines.values():
            pipeline.cleanup_all()

        # Stop cameras
        self._camera_manager.stop_all()

        logger.info("Analytics engine stopped")

    def _processing_loop(self, camera_id: str, capture: VideoCapture, pipeline: Pipeline):
        """Main processing loop for a single camera."""
        logger.info(f"Processing loop started for camera [{camera_id}]")

        # Throttle: yield CPU time between frames so the API server can respond.
        # On CPU, YOLO inference holds the GIL; we must add explicit sleeps.
        gpu_enabled = self._config.get("system", {}).get("gpu_enabled", False)
        # On CPU: process ~2-3 FPS max to leave headroom for the API event loop
        min_loop_interval = 0.0 if gpu_enabled else 0.3  # 300ms pause on CPU

        while self._running:
            loop_start = time.time()

            # Yield GIL before heavy processing so the API event loop can run
            if not gpu_enabled:
                time.sleep(0.05)

            # Get latest frame
            frame_data = capture.get_frame(latest=True)
            if frame_data is None:
                time.sleep(0.01)
                continue

            frame, timestamp = frame_data

            # Run pipeline
            result = pipeline.process(frame, timestamp, camera_id)

            # Handle anomalies / alerts
            if self._alert_manager and result.anomalies:
                for anomaly in result.anomalies:
                    self._alert_manager.process_anomaly(anomaly, camera_id)

            # Visualize
            vis_frame = self._visualizer.draw(result)

            # Store latest results
            with self._result_lock:
                self._latest_results[camera_id] = result
                self._latest_frames[camera_id] = vis_frame

            # Update metrics
            self._metrics.record_frame(camera_id, result)

            # Notify callbacks
            for callback in self._on_result_callbacks:
                try:
                    callback(camera_id, result, vis_frame)
                except Exception as e:
                    logger.error(f"Result callback error: {e}")

            # Throttle to avoid starving the API server on CPU
            elapsed = time.time() - loop_start
            if elapsed < min_loop_interval:
                time.sleep(min_loop_interval - elapsed)

    def get_latest_result(self, camera_id: str) -> Optional[FrameResult]:
        """Get the most recent analysis result for a camera."""
        with self._result_lock:
            return self._latest_results.get(camera_id)

    def get_latest_frame(self, camera_id: str) -> Optional[np.ndarray]:
        """Get the most recent visualized frame for a camera."""
        with self._result_lock:
            return self._latest_frames.get(camera_id)

    def get_all_latest_frames(self) -> dict[str, np.ndarray]:
        """Get latest visualized frames for all cameras."""
        with self._result_lock:
            return dict(self._latest_frames)

    def on_result(self, callback: Callable):
        """Register a callback for new analysis results."""
        self._on_result_callbacks.append(callback)

    def get_camera_ids(self) -> list[str]:
        """Get list of active camera IDs."""
        return list(self._pipelines.keys())

    def get_engine_stats(self) -> dict:
        """Get comprehensive engine statistics."""
        return {
            "running": self._running,
            "cameras": self._camera_manager.get_all_stats(),
            "pipelines": {
                cam_id: pipeline.get_stats()
                for cam_id, pipeline in self._pipelines.items()
            },
            "metrics": self._metrics.get_summary()
        }

    def run_interactive(self, display: bool = True):
        """
        Run the engine with an interactive OpenCV display window.
        
        Press 'q' to quit, 's' to save a screenshot.
        """
        self.setup()
        self.start()

        try:
            while self._running:
                for cam_id in self.get_camera_ids():
                    frame = self.get_latest_frame(cam_id)
                    if frame is not None and display:
                        window_name = f"SVAP - {cam_id}"
                        cv2.imshow(window_name, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Quit signal received")
                    break
                elif key == ord('s'):
                    self._save_screenshot()

        except KeyboardInterrupt:
            logger.info("Keyboard interrupt received")
        finally:
            self.stop()
            cv2.destroyAllWindows()

    def _save_screenshot(self):
        """Save screenshots of all active camera feeds."""
        output_dir = Path(self._config.get("system", {}).get("output_dir", "data/output"))
        output_dir.mkdir(parents=True, exist_ok=True)

        for cam_id, frame in self.get_all_latest_frames().items():
            if frame is not None:
                filename = output_dir / f"screenshot_{cam_id}_{int(time.time())}.jpg"
                cv2.imwrite(str(filename), frame)
                logger.info(f"Screenshot saved: {filename}")
