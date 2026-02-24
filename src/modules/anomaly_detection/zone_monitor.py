"""
Smart Vision Analytics Platform - Zone Monitor
================================================
Rule-based intrusion detection using configurable polygonal zones.
Triggers alerts when specified object classes enter restricted areas.
"""

import cv2
import json
import time
import numpy as np
from pathlib import Path
from typing import Optional
from loguru import logger

from src.core.pipeline import BaseModule, FrameResult, AnomalyEvent


class ZoneMonitor(BaseModule):
    """
    Zone-based intrusion detection module.
    
    Features:
    - Configurable polygonal detection zones
    - Per-zone class filtering
    - Entry/exit detection with cooldown
    - Dwell time tracking
    - Count thresholds per zone
    """

    def __init__(self, config: dict):
        super().__init__(name="zone_monitor", config=config)
        self._zones: list[dict] = []
        self._zones_file = config.get("zones_file", "configs/zones.json")
        self._alert_on_entry = config.get("alert_on_entry", True)
        self._alert_classes = config.get("alert_classes", [0])  # Default: person
        self._cooldown_seconds = config.get("cooldown_seconds", 30)

        # State tracking
        self._zone_occupancy: dict[str, set[int]] = {}  # zone_id -> set of track_ids
        self._last_alert_time: dict[str, float] = {}
        self._dwell_times: dict[str, dict[int, float]] = {}  # zone_id -> {track_id: entry_time}

    def initialize(self):
        """Load zone configurations."""
        zones_path = Path(self._zones_file)
        if zones_path.exists():
            with open(zones_path, "r") as f:
                zones_data = json.load(f)
            self._zones = zones_data.get("zones", [])
            logger.info(f"Loaded {len(self._zones)} detection zones from {zones_path}")
        else:
            # Create default zone configuration
            self._zones = self._create_default_zones()
            self._save_zones(zones_path)
            logger.info("Created default zone configuration")

        # Initialize zone state
        for zone in self._zones:
            zone_id = zone["id"]
            self._zone_occupancy[zone_id] = set()
            self._dwell_times[zone_id] = {}
            self._last_alert_time[zone_id] = 0.0

    def _create_default_zones(self) -> list[dict]:
        """Create example zone definitions."""
        return [
            {
                "id": "restricted_1",
                "name": "Restricted Area 1",
                "polygon": [[100, 100], [400, 100], [400, 400], [100, 400]],
                "color": [0, 0, 255],
                "alert_classes": [0],
                "max_occupancy": 0,
                "severity": "high",
                "enabled": True
            },
            {
                "id": "monitoring_1",
                "name": "Monitoring Zone 1",
                "polygon": [[500, 100], [800, 100], [800, 400], [500, 400]],
                "color": [0, 255, 255],
                "alert_classes": [0, 2, 7],
                "max_occupancy": 5,
                "severity": "medium",
                "enabled": True
            }
        ]

    def _save_zones(self, path: Path):
        """Save zone configuration to file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"zones": self._zones}, f, indent=2)

    def process(self, frame_result: FrameResult) -> FrameResult:
        """Check if detected objects are within restricted zones."""
        detections = frame_result.detections
        current_time = time.time()
        anomalies = []

        for zone in self._zones:
            if not zone.get("enabled", True):
                continue

            zone_id = zone["id"]
            polygon = np.array(zone["polygon"], dtype=np.int32)
            alert_classes = zone.get("alert_classes", self._alert_classes)
            max_occupancy = zone.get("max_occupancy", 0)
            severity = zone.get("severity", "high")

            current_occupants: set[int] = set()

            for det in detections:
                if det.class_id not in alert_classes:
                    continue

                # Check if center point is inside the zone polygon
                center = det.center
                is_inside = cv2.pointPolygonTest(
                    polygon.reshape((-1, 1, 2)),
                    (float(center[0]), float(center[1])),
                    False
                ) >= 0

                if is_inside:
                    track_id = det.track_id or id(det)
                    current_occupants.add(track_id)

                    # Track dwell time
                    if track_id not in self._dwell_times[zone_id]:
                        self._dwell_times[zone_id][track_id] = current_time

                    # New entry detection
                    if track_id not in self._zone_occupancy[zone_id]:
                        if self._alert_on_entry:
                            # Check cooldown
                            if current_time - self._last_alert_time.get(zone_id, 0) > self._cooldown_seconds:
                                anomaly = AnomalyEvent(
                                    type="zone_intrusion",
                                    severity=severity,
                                    description=(
                                        f"{det.class_name} entered zone '{zone['name']}'"
                                    ),
                                    score=det.confidence,
                                    location=center,
                                    zone_id=zone_id,
                                    related_detections=[det.to_dict()],
                                    timestamp=current_time
                                )
                                anomalies.append(anomaly)
                                self._last_alert_time[zone_id] = current_time

            # Check occupancy threshold
            if max_occupancy > 0 and len(current_occupants) > max_occupancy:
                if current_time - self._last_alert_time.get(f"{zone_id}_crowd", 0) > self._cooldown_seconds:
                    anomaly = AnomalyEvent(
                        type="crowd_threshold",
                        severity="medium",
                        description=(
                            f"Zone '{zone['name']}' occupancy ({len(current_occupants)}) "
                            f"exceeds threshold ({max_occupancy})"
                        ),
                        score=float(len(current_occupants)) / max(1, max_occupancy),
                        zone_id=zone_id,
                        timestamp=current_time
                    )
                    anomalies.append(anomaly)
                    self._last_alert_time[f"{zone_id}_crowd"] = current_time

            # Clean up exited tracks
            exited = self._zone_occupancy[zone_id] - current_occupants
            for track_id in exited:
                if track_id in self._dwell_times[zone_id]:
                    del self._dwell_times[zone_id][track_id]

            self._zone_occupancy[zone_id] = current_occupants

        # Store zone overlay data for visualization
        frame_result.metadata["zones"] = self._zones
        frame_result.metadata["zone_occupancy"] = {
            zid: len(occ) for zid, occ in self._zone_occupancy.items()
        }

        # Merge anomalies
        frame_result.anomalies.extend(anomalies)

        return frame_result

    def add_zone(self, zone_config: dict):
        """Add a new detection zone at runtime."""
        zone_id = zone_config["id"]
        self._zones.append(zone_config)
        self._zone_occupancy[zone_id] = set()
        self._dwell_times[zone_id] = {}
        logger.info(f"Added detection zone: {zone_id}")

    def remove_zone(self, zone_id: str):
        """Remove a detection zone."""
        self._zones = [z for z in self._zones if z["id"] != zone_id]
        self._zone_occupancy.pop(zone_id, None)
        self._dwell_times.pop(zone_id, None)
        logger.info(f"Removed detection zone: {zone_id}")

    def get_zone_stats(self) -> dict:
        """Get current zone occupancy and dwell time statistics."""
        stats = {}
        current_time = time.time()

        for zone in self._zones:
            zone_id = zone["id"]
            dwell = self._dwell_times.get(zone_id, {})
            avg_dwell = 0.0
            if dwell:
                avg_dwell = np.mean([current_time - t for t in dwell.values()])

            stats[zone_id] = {
                "name": zone["name"],
                "occupancy": len(self._zone_occupancy.get(zone_id, set())),
                "avg_dwell_time": round(avg_dwell, 1),
                "total_alerts": sum(
                    1 for k, v in self._last_alert_time.items()
                    if k.startswith(zone_id)
                )
            }
        return stats

    def cleanup(self):
        self._zone_occupancy.clear()
        self._dwell_times.clear()
        logger.info("Zone monitor cleaned up")
