"""
Smart Vision Analytics Platform - Alert Notification System
=============================================================
Multi-channel alert dispatching with cooldown, deduplication,
and persistent storage of security events.
"""

import time
import json
import asyncio
import threading
from pathlib import Path
from datetime import datetime
from typing import Optional
from loguru import logger

from src.core.pipeline import AnomalyEvent


class AlertManager:
    """
    Manages alert dispatching across multiple notification channels.
    
    Channels:
    - Database (SQLite) — persistent alert storage
    - Email (SMTP) — email notifications
    - Webhook (HTTP POST) — Slack, Teams, custom endpoints
    - Console — log-based alerts
    
    Features:
    - Global and per-rule cooldown
    - Rate limiting
    - Alert deduplication
    - Async notification dispatch
    """

    def __init__(self, config: dict):
        self._config = config
        self._enabled = config.get("enabled", True)
        self._cooldown = config.get("cooldown_seconds", 60)
        self._max_per_minute = config.get("max_alerts_per_minute", 10)

        # Channels
        self._channels = config.get("channels", {})
        self._rules = config.get("rules", [])

        # State
        self._last_alert_times: dict[str, float] = {}
        self._alert_count_window: list[float] = []
        self._lock = threading.Lock()

        # Database
        self._db_engine = None
        self._init_database()

        # Alert history (in-memory recent alerts)
        self._recent_alerts: list[dict] = []
        self._max_recent = 1000

    def _init_database(self):
        """Initialize SQLite alert database."""
        db_config = self._channels.get("database", {})
        if not db_config.get("enabled", True):
            return

        try:
            from sqlalchemy import create_engine, text

            db_url = db_config.get("db_url", "sqlite:///data/output/alerts.db")

            # Ensure directory exists
            if "sqlite" in db_url:
                db_path = db_url.replace("sqlite:///", "")
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)

            self._db_engine = create_engine(db_url)

            # Create alerts table
            with self._db_engine.connect() as conn:
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS alerts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp REAL NOT NULL,
                        datetime TEXT NOT NULL,
                        camera_id TEXT,
                        alert_type TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        description TEXT,
                        score REAL,
                        zone_id TEXT,
                        location_x INTEGER,
                        location_y INTEGER,
                        metadata TEXT,
                        acknowledged INTEGER DEFAULT 0
                    )
                """))
                conn.commit()

            logger.info(f"Alert database initialized: {db_url}")

        except Exception as e:
            logger.error(f"Failed to initialize alert database: {e}")

    def process_anomaly(self, anomaly: AnomalyEvent, camera_id: str):
        """Process an anomaly event and dispatch alerts."""
        if not self._enabled:
            return

        with self._lock:
            # Check rate limit
            now = time.time()
            self._alert_count_window = [
                t for t in self._alert_count_window if now - t < 60
            ]
            if len(self._alert_count_window) >= self._max_per_minute:
                return

            # Check cooldown
            alert_key = f"{camera_id}:{anomaly.type}:{anomaly.zone_id or 'global'}"
            last_time = self._last_alert_times.get(alert_key, 0)
            if now - last_time < self._cooldown:
                return

            self._last_alert_times[alert_key] = now
            self._alert_count_window.append(now)

        # Build alert data
        alert_data = {
            "timestamp": anomaly.timestamp,
            "datetime": datetime.fromtimestamp(anomaly.timestamp).isoformat(),
            "camera_id": camera_id,
            "type": anomaly.type,
            "severity": anomaly.severity,
            "description": anomaly.description,
            "score": anomaly.score,
            "zone_id": anomaly.zone_id,
            "location": anomaly.location
        }

        # Store in memory
        self._recent_alerts.append(alert_data)
        if len(self._recent_alerts) > self._max_recent:
            self._recent_alerts = self._recent_alerts[-self._max_recent:]

        # Dispatch to channels (in background thread)
        dispatch_thread = threading.Thread(
            target=self._dispatch_alert,
            args=(alert_data,),
            daemon=True
        )
        dispatch_thread.start()

    def _dispatch_alert(self, alert_data: dict):
        """Dispatch alert to all configured channels."""
        # Console
        if self._channels.get("console", {}).get("enabled", True):
            self._alert_console(alert_data)

        # Database
        if self._channels.get("database", {}).get("enabled", True):
            self._alert_database(alert_data)

        # Webhook
        if self._channels.get("webhook", {}).get("enabled", False):
            self._alert_webhook(alert_data)

        # Email
        if self._channels.get("email", {}).get("enabled", False):
            self._alert_email(alert_data)

    def _alert_console(self, alert_data: dict):
        """Log alert to console."""
        severity = alert_data["severity"]
        msg = (
            f"🚨 ALERT [{severity.upper()}] "
            f"Camera: {alert_data['camera_id']} | "
            f"Type: {alert_data['type']} | "
            f"{alert_data['description']}"
        )
        if severity in ("high", "critical"):
            logger.warning(msg)
        else:
            logger.info(msg)

    def _alert_database(self, alert_data: dict):
        """Store alert in database."""
        if self._db_engine is None:
            return

        try:
            from sqlalchemy import text

            with self._db_engine.connect() as conn:
                conn.execute(
                    text("""
                        INSERT INTO alerts 
                        (timestamp, datetime, camera_id, alert_type, severity, 
                         description, score, zone_id, location_x, location_y, metadata)
                        VALUES 
                        (:timestamp, :datetime, :camera_id, :type, :severity,
                         :description, :score, :zone_id, :loc_x, :loc_y, :metadata)
                    """),
                    {
                        "timestamp": alert_data["timestamp"],
                        "datetime": alert_data["datetime"],
                        "camera_id": alert_data["camera_id"],
                        "type": alert_data["type"],
                        "severity": alert_data["severity"],
                        "description": alert_data["description"],
                        "score": alert_data.get("score", 0),
                        "zone_id": alert_data.get("zone_id"),
                        "loc_x": alert_data["location"][0] if alert_data.get("location") else None,
                        "loc_y": alert_data["location"][1] if alert_data.get("location") else None,
                        "metadata": json.dumps(alert_data)
                    }
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Database alert storage failed: {e}")

    def _alert_webhook(self, alert_data: dict):
        """Send alert via webhook (HTTP POST)."""
        webhook_cfg = self._channels.get("webhook", {})
        url = webhook_cfg.get("url")
        if not url:
            return

        try:
            import httpx

            payload = {
                "text": (
                    f"🚨 *{alert_data['severity'].upper()} Alert*\n"
                    f"Camera: {alert_data['camera_id']}\n"
                    f"Type: {alert_data['type']}\n"
                    f"Description: {alert_data['description']}\n"
                    f"Time: {alert_data['datetime']}"
                ),
                "alert": alert_data
            }

            headers = webhook_cfg.get("headers", {"Content-Type": "application/json"})
            timeout = webhook_cfg.get("timeout", 10)

            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, json=payload, headers=headers)
                if response.status_code >= 400:
                    logger.error(f"Webhook failed: {response.status_code}")

        except Exception as e:
            logger.error(f"Webhook alert failed: {e}")

    def _alert_email(self, alert_data: dict):
        """Send alert via email."""
        email_cfg = self._channels.get("email", {})
        if not email_cfg.get("enabled"):
            return

        try:
            import smtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart

            msg = MIMEMultipart()
            msg["From"] = email_cfg["from_address"]
            msg["To"] = ", ".join(email_cfg["to_addresses"])
            msg["Subject"] = (
                f"{email_cfg.get('subject_prefix', '[Alert]')} "
                f"{alert_data['severity'].upper()} - {alert_data['type']}"
            )

            body = (
                f"Security Alert\n"
                f"{'=' * 40}\n"
                f"Severity: {alert_data['severity'].upper()}\n"
                f"Camera: {alert_data['camera_id']}\n"
                f"Type: {alert_data['type']}\n"
                f"Description: {alert_data['description']}\n"
                f"Score: {alert_data.get('score', 'N/A')}\n"
                f"Time: {alert_data['datetime']}\n"
                f"Zone: {alert_data.get('zone_id', 'N/A')}\n"
            )
            msg.attach(MIMEText(body, "plain"))

            with smtplib.SMTP(email_cfg["smtp_host"], email_cfg["smtp_port"]) as server:
                if email_cfg.get("use_tls"):
                    server.starttls()
                server.login(email_cfg["username"], email_cfg["password"])
                server.send_message(msg)

            logger.info("Alert email sent successfully")

        except Exception as e:
            logger.error(f"Email alert failed: {e}")

    def get_recent_alerts(self, limit: int = 50) -> list[dict]:
        """Get recent alerts from memory."""
        return self._recent_alerts[-limit:]

    def get_alert_stats(self) -> dict:
        """Get alert statistics."""
        with self._lock:
            now = time.time()
            recent_minute = len([t for t in self._alert_count_window if now - t < 60])

            severity_counts = {"low": 0, "medium": 0, "high": 0, "critical": 0}
            for alert in self._recent_alerts:
                sev = alert.get("severity", "low")
                severity_counts[sev] = severity_counts.get(sev, 0) + 1

            return {
                "total_alerts": len(self._recent_alerts),
                "alerts_last_minute": recent_minute,
                "severity_breakdown": severity_counts,
                "channels_active": [
                    name for name, cfg in self._channels.items()
                    if cfg.get("enabled", False)
                ]
            }
