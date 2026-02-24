#!/usr/bin/env python3
"""
Smart Vision Analytics Platform (SVAP) - Main Entry Point
===========================================================
Usage:
    python main.py                           # Interactive OpenCV window
    python main.py --mode api                # Start REST API server
    python main.py --mode headless           # Headless processing (no GUI)
    python main.py --config configs/my.yaml  # Custom config file
"""

import argparse
import signal
import sys
from pathlib import Path

# Ensure project root is on the path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.utils.logger import setup_logging
from loguru import logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Smart Vision Analytics Platform - Real-time Video Analytics"
    )
    parser.add_argument(
        "--mode",
        choices=["interactive", "api", "headless"],
        default="interactive",
        help="Run mode: interactive (OpenCV GUI), api (REST server), headless (no display)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/pipeline_config.yaml",
        help="Path to the pipeline configuration YAML file"
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="API server bind address"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="API server port"
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging verbosity"
    )
    return parser.parse_args()


def run_interactive(config_path: str):
    """Launch with OpenCV real-time display."""
    from src.core.engine import AnalyticsEngine

    engine = AnalyticsEngine(config_path=config_path)
    engine.setup()

    def _shutdown(sig, frame):
        logger.info("Interrupt received, shutting down...")
        engine.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    logger.info("Starting interactive mode (press 'q' to quit)")
    engine.run_interactive()


def run_api(config_path: str, host: str, port: int):
    """Start the FastAPI REST server."""
    import os
    import uvicorn

    os.environ["SVAP_CONFIG"] = config_path
    logger.info(f"Starting API server on {host}:{port}")
    uvicorn.run(
        "src.api.server:app",
        host=host,
        port=port,
        reload=False,
        workers=1,
        log_level="info",
    )


def run_headless(config_path: str):
    """Run processing without GUI display."""
    from src.core.engine import AnalyticsEngine

    engine = AnalyticsEngine(config_path=config_path)
    engine.setup()
    engine.start()

    def _shutdown(sig, frame):
        logger.info("Interrupt received, shutting down...")
        engine.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    logger.info("Running in headless mode (Ctrl+C to stop)")
    try:
        signal.pause()
    except AttributeError:
        # Windows fallback (signal.pause not available)
        import time
        while True:
            time.sleep(1)


def main():
    args = parse_args()

    setup_logging(log_level=args.log_level)

    logger.info("=" * 60)
    logger.info("  Smart Vision Analytics Platform v1.0.0")
    logger.info(f"  Mode   : {args.mode}")
    logger.info(f"  Config : {args.config}")
    logger.info("=" * 60)

    if not Path(args.config).exists():
        logger.error(f"Config file not found: {args.config}")
        sys.exit(1)

    if args.mode == "interactive":
        run_interactive(args.config)
    elif args.mode == "api":
        run_api(args.config, args.host, args.port)
    elif args.mode == "headless":
        run_headless(args.config)


if __name__ == "__main__":
    main()
