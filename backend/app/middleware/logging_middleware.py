"""
HTTP Request / Response Logging Middleware
Logs method, path, status code, and response time to both stdout and a log file.
"""

import logging
import time
import os
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

# ---------------------------------------------------------------------------
# Logger setup
# ---------------------------------------------------------------------------

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger("facerecog.http")

if not logger.handlers:
    logger.setLevel(logging.INFO)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(console_handler)

    # File handler
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(log_dir, "http_requests.log"), encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(file_handler)

    # Prevent propagation to root logger to avoid duplicate lines
    logger.propagate = False


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every HTTP request with method, path, status code, and elapsed time."""

    async def dispatch(self, request: Request, call_next) -> Response:
        start_time = time.perf_counter()

        # Gather request metadata before forwarding
        method = request.method
        path = request.url.path
        query = str(request.url.query)
        client_ip = request.client.host if request.client else "unknown"

        try:
            response: Response = await call_next(request)
            status_code = response.status_code
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.error(
                f"{method} {path} - EXCEPTION after {elapsed_ms:.1f}ms | client={client_ip} | {exc}"
            )
            raise

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        log_parts = [
            f"{method}",
            f"{path}",
            f"→ {status_code}",
            f"{elapsed_ms:.1f}ms",
            f"client={client_ip}",
        ]
        if query:
            log_parts.append(f"query={query}")

        log_message = " | ".join(log_parts)

        if status_code >= 500:
            logger.error(log_message)
        elif status_code >= 400:
            logger.warning(log_message)
        else:
            logger.info(log_message)

        return response
