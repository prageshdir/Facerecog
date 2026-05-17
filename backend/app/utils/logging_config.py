"""Logging configuration for the FaceGait backend."""
import logging
import logging.handlers
import os
from datetime import datetime

LOG_DIR = os.getenv("LOG_DIR", "logs")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def setup_logging() -> None:
    """Configure application-wide logging."""
    os.makedirs(LOG_DIR, exist_ok=True)

    log_format = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)
    console_handler.setLevel(logging.INFO)
    root_logger.addHandler(console_handler)

    # Rotating file handler — app logs
    app_handler = logging.handlers.RotatingFileHandler(
        os.path.join(LOG_DIR, "app.log"),
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
    )
    app_handler.setFormatter(log_format)
    app_handler.setLevel(logging.DEBUG)
    root_logger.addHandler(app_handler)

    # Separate recognition log file
    recognition_handler = logging.handlers.RotatingFileHandler(
        os.path.join(LOG_DIR, "recognition.log"),
        maxBytes=50 * 1024 * 1024,  # 50 MB
        backupCount=10,
    )
    recognition_handler.setFormatter(log_format)
    recognition_handler.setLevel(logging.INFO)
    logging.getLogger("recognition").addHandler(recognition_handler)

    # Error-only file
    error_handler = logging.handlers.RotatingFileHandler(
        os.path.join(LOG_DIR, "errors.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
    )
    error_handler.setFormatter(log_format)
    error_handler.setLevel(logging.ERROR)
    root_logger.addHandler(error_handler)

    logging.getLogger("uvicorn.access").propagate = False
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
