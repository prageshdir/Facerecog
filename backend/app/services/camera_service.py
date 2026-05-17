"""Camera management service."""
import asyncio
import logging
from typing import Dict, Optional, AsyncIterator
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraStream:
    """Manages a single camera stream with thread-safe frame access."""

    def __init__(self, camera_id: str, source: str | int):
        self.camera_id = camera_id
        self.source = source
        self.cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_count = 0

    def open(self) -> bool:
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            logger.error(f"Failed to open camera {self.camera_id}: {self.source}")
            return False
        # Optimize buffer size for low latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._running = True
        logger.info(f"Camera {self.camera_id} opened: {self.source}")
        return True

    def read_frame(self) -> Optional[np.ndarray]:
        if not self.cap or not self.cap.isOpened():
            return None
        ret, frame = self.cap.read()
        if ret:
            self._latest_frame = frame
            self._frame_count += 1
            return frame
        return None

    def get_latest_frame(self) -> Optional[np.ndarray]:
        return self._latest_frame

    @property
    def fps(self) -> float:
        if self.cap:
            return self.cap.get(cv2.CAP_PROP_FPS)
        return 0.0

    @property
    def resolution(self) -> tuple[int, int]:
        if self.cap:
            w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return w, h
        return 0, 0

    def release(self) -> None:
        self._running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        logger.info(f"Camera {self.camera_id} released")

    async def stream_frames(self) -> AsyncIterator[np.ndarray]:
        """Async generator for streaming frames."""
        while self._running:
            frame = self.read_frame()
            if frame is not None:
                yield frame
            await asyncio.sleep(1 / 30)  # ~30 FPS cap


class CameraManager:
    """Manages multiple camera streams."""

    def __init__(self):
        self._streams: Dict[str, CameraStream] = {}

    def add_camera(self, camera_id: str, source: str | int) -> bool:
        if camera_id in self._streams:
            logger.warning(f"Camera {camera_id} already registered")
            return False
        stream = CameraStream(camera_id, source)
        if stream.open():
            self._streams[camera_id] = stream
            return True
        return False

    def remove_camera(self, camera_id: str) -> None:
        if camera_id in self._streams:
            self._streams[camera_id].release()
            del self._streams[camera_id]

    def get_stream(self, camera_id: str) -> Optional[CameraStream]:
        return self._streams.get(camera_id)

    def get_frame(self, camera_id: str) -> Optional[np.ndarray]:
        stream = self._streams.get(camera_id)
        return stream.read_frame() if stream else None

    def list_cameras(self) -> list[dict]:
        return [
            {
                "camera_id": cid,
                "is_active": stream.cap is not None and stream.cap.isOpened(),
                "fps": stream.fps,
                "resolution": stream.resolution,
                "frame_count": stream._frame_count,
            }
            for cid, stream in self._streams.items()
        ]

    def release_all(self) -> None:
        for stream in self._streams.values():
            stream.release()
        self._streams.clear()


# Singleton instance
camera_manager = CameraManager()
