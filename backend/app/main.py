"""
FaceRecog Backend – FastAPI Application Entry Point
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import create_tables
from app.middleware.logging_middleware import RequestLoggingMiddleware
from app.routers import auth, person, recognition, alerts, analytics, training
from app.websocket_manager import ConnectionManager

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global WebSocket manager (imported by routers that need it)
# ---------------------------------------------------------------------------

connection_manager = ConnectionManager()


# ---------------------------------------------------------------------------
# AI service singletons (initialised at startup)
# ---------------------------------------------------------------------------

_face_service = None
_gait_service = None
_fusion_service = None


def get_face_service():
    return _face_service


def get_gait_service():
    return _gait_service


def get_fusion_service():
    return _fusion_service


# ---------------------------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle manager."""
    # ---- Startup ----
    logger.info("Starting FaceRecog backend...")

    # Ensure upload and model directories exist
    for directory in [settings.UPLOAD_DIR, settings.MODEL_DIR, "logs"]:
        os.makedirs(directory, exist_ok=True)
        os.makedirs(os.path.join(settings.UPLOAD_DIR, "photos"), exist_ok=True)
        os.makedirs(os.path.join(settings.UPLOAD_DIR, "videos"), exist_ok=True)
        os.makedirs(os.path.join(settings.UPLOAD_DIR, "datasets"), exist_ok=True)

    # Create database tables
    try:
        await create_tables()
        logger.info("Database tables ready")
    except Exception as e:
        logger.error(f"Database initialisation error: {e}")

    # Load AI models
    global _face_service, _gait_service, _fusion_service
    try:
        from app.services.face_recognition_service import FaceRecognitionService
        _face_service = FaceRecognitionService(
            model_dir=settings.MODEL_DIR,
            threshold=settings.FACE_RECOGNITION_THRESHOLD,
        )
        logger.info("Face recognition service initialised")
    except Exception as e:
        logger.error(f"Face service init error: {e}")

    try:
        from app.services.gait_recognition_service import GaitRecognitionService
        _gait_service = GaitRecognitionService(
            model_dir=settings.MODEL_DIR,
            threshold=settings.GAIT_RECOGNITION_THRESHOLD,
        )
        logger.info("Gait recognition service initialised")
    except Exception as e:
        logger.error(f"Gait service init error: {e}")

    try:
        from app.services.fusion_service import FusionService
        _fusion_service = FusionService(
            face_weight=settings.FUSION_WEIGHT_FACE,
            gait_weight=settings.FUSION_WEIGHT_GAIT,
        )
        logger.info("Fusion service initialised")
    except Exception as e:
        logger.error(f"Fusion service init error: {e}")

    # Register the WebSocket manager with the alert service
    try:
        from app.services.alert_service import set_websocket_manager
        set_websocket_manager(connection_manager)
        logger.info("Alert service WebSocket manager registered")
    except Exception as e:
        logger.error(f"Alert service setup error: {e}")

    logger.info("FaceRecog backend startup complete")

    yield  # Application runs here

    # ---- Shutdown ----
    logger.info("Shutting down FaceRecog backend...")

    # Release AI model resources
    global _face_service, _gait_service, _fusion_service
    _face_service = None
    _gait_service = None
    _fusion_service = None

    logger.info("FaceRecog backend shut down cleanly")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Face & Gait Recognition API",
    version="1.0.0",
    description=(
        "Deep Learning Approach for Face and Gait Recognition – "
        "MCA Project Backend API. Provides real-time biometric identification "
        "using FaceNet-based face recognition and CNN+LSTM gait analysis with "
        "score-level fusion."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# ---------------------------------------------------------------------------
# Middleware (order matters: first registered = outermost wrapper)
# ---------------------------------------------------------------------------

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# HTTP request/response logging
app.add_middleware(RequestLoggingMiddleware)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

app.include_router(auth.router)
app.include_router(person.router)
app.include_router(recognition.router)
app.include_router(alerts.router)
app.include_router(analytics.router)
app.include_router(training.router)

# ---------------------------------------------------------------------------
# Static file serving
# ---------------------------------------------------------------------------

os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=settings.UPLOAD_DIR), name="uploads")

# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health_check() -> dict:
    """Health check endpoint for load balancers and monitoring systems."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "services": {
            "face_recognition": _face_service is not None,
            "gait_recognition": _gait_service is not None,
            "fusion": _fusion_service is not None,
        },
        "websocket_connections": connection_manager.connection_count,
    }


@app.get("/", tags=["System"])
async def root() -> dict:
    """Root endpoint returning API information."""
    return {
        "name": "Face & Gait Recognition API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
