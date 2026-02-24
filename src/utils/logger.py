"""
Smart Vision Analytics Platform - Structured Logging
=====================================================
Centralized logging configuration using Loguru with
file rotation, structured output, and performance tracking.
"""

import sys
from pathlib import Path
from loguru import logger


def setup_logging(
    log_level: str = "INFO",
    log_dir: str = "logs",
    app_name: str = "svap",
    rotation: str = "50 MB",
    retention: str = "30 days",
    json_format: bool = False
):
    """
    Configure structured logging for the application.
    
    Args:
        log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        app_name: Application name prefix for log files
        rotation: Log file rotation policy
        retention: Log file retention policy
        json_format: Use JSON formatted logging
    """
    # Remove default handler
    logger.remove()

    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Console handler with color
    console_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )
    logger.add(
        sys.stderr,
        level=log_level,
        format=console_format,
        colorize=True,
        backtrace=True,
        diagnose=True
    )

    # File handler — general logs
    file_format = (
        "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
        "{name}:{function}:{line} | {message}"
    )
    logger.add(
        str(log_path / f"{app_name}.log"),
        level=log_level,
        format=file_format,
        rotation=rotation,
        retention=retention,
        compression="zip",
        enqueue=True
    )

    # Error-only file handler
    logger.add(
        str(log_path / f"{app_name}_errors.log"),
        level="ERROR",
        format=file_format,
        rotation=rotation,
        retention=retention,
        compression="zip",
        enqueue=True
    )

    # JSON handler (optional, for log aggregation systems)
    if json_format:
        logger.add(
            str(log_path / f"{app_name}_json.log"),
            level=log_level,
            serialize=True,
            rotation=rotation,
            retention=retention,
            compression="zip",
            enqueue=True
        )

    logger.info(f"Logging initialized: level={log_level}, dir={log_dir}")
