"""
Smart Vision Analytics Platform - FastAPI Server
==================================================
Main API server with WebSocket support, CORS, static
file serving, and integrated monitoring dashboard.
"""

import os
import uvicorn
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from loguru import logger

from src.core.engine import AnalyticsEngine
from src.api.routes import router, set_engine
from src.utils.logger import setup_logging


# Global engine instance
engine: AnalyticsEngine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle manager."""
    global engine

    # Startup
    logger.info("Starting Smart Vision Analytics Platform API...")

    config_path = os.environ.get("SVAP_CONFIG", "configs/pipeline_config.yaml")
    engine = AnalyticsEngine(config_path=config_path)
    engine.setup()

    # Only auto-start camera processing if GPU is available.
    # On CPU, YOLO inference holds the GIL and blocks the API event loop.
    # Users can still POST images to /api/v1/analyze for on-demand detection.
    gpu_enabled = engine._config.get("system", {}).get("gpu_enabled", False)
    auto_start = os.environ.get("SVAP_AUTO_START", "").lower()
    
    if gpu_enabled or auto_start == "true":
        engine.start()
        logger.info("Camera processing started (GPU mode or forced)")
    else:
        logger.info(
            "Camera processing NOT auto-started (CPU mode). "
            "Use POST /api/v1/engine/start to start, or set SVAP_AUTO_START=true. "
            "Image analysis via POST /api/v1/analyze is always available."
        )

    set_engine(engine)

    logger.info("API server ready")
    yield

    # Shutdown
    logger.info("Shutting down...")
    if engine:
        engine.stop()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Smart Vision Analytics Platform",
        description=(
            "Industry-grade real-time video analytics API powered by "
            "OpenCV and deep learning. Provides object detection, tracking, "
            "face analysis, pose estimation, OCR, and anomaly detection."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # API routes
    app.include_router(router)

    # Static files for dashboard
    static_dir = Path("src/dashboard/static")
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Dashboard route
    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard():
        """Serve the monitoring dashboard."""
        template_path = Path("src/dashboard/templates/index.html")
        if template_path.exists():
            return template_path.read_text()
        return HTMLResponse(
            "<html><body><h1>Dashboard not found</h1>"
            "<p>Place index.html in src/dashboard/templates/</p></body></html>"
        )

    @app.get("/", response_class=HTMLResponse)
    async def root():
        """Root redirect to dashboard."""
        return HTMLResponse(
            '<html><head><meta http-equiv="refresh" content="0;url=/dashboard"></head></html>'
        )

    return app


# Create the app instance
app = create_app()


if __name__ == "__main__":
    setup_logging(log_level="INFO")

    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        log_level="info"
    )
