"""video_processor.py — Video capture, frame extraction, and circular buffer utilities."""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from threading import Lock
from typing import Deque, Iterator, List, Optional, Tuple

import cv2
import numpy as np


class VideoProcessor:
    """Wrapper around OpenCV VideoCapture for both live and file-based video.

    Example::

        vp = VideoProcessor(source=0)
        if vp.open():
            while True:
                frame = vp.read_frame()
                if frame is None:
                    break
                # process frame ...
            vp.release()
    """

    def __init__(
        self,
        source: int | str = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ):
        """
        Args:
            source: Camera index (int) or file path (str) or RTSP URL (str).
            width:  Desired frame width (applies to live cameras only).
            height: Desired frame height.
            fps:    Desired frames per second (live cameras only).
        """
        self.source = source
        self.width  = width
        self.height = height
        self.fps    = fps
        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> bool:
        """Open the video source.

        Returns:
            True if the source was opened successfully.
        """
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            self._cap = None
            return False

        if isinstance(self.source, int):
            # Live camera — set desired resolution/fps
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS,          self.fps)

        return True

    def release(self) -> None:
        """Release the video capture resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def is_opened(self) -> bool:
        """Return True if the capture is currently open."""
        return self._cap is not None and self._cap.isOpened()

    def __enter__(self) -> "VideoProcessor":
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.release()

    # ------------------------------------------------------------------
    # Frame access
    # ------------------------------------------------------------------

    def read_frame(self) -> Optional[np.ndarray]:
        """Read and return the next frame.

        Returns:
            (H, W, 3) BGR numpy array, or None at end-of-stream / error.
        """
        if not self.is_opened():
            return None
        ret, frame = self._cap.read()
        return frame if ret else None

    def frames(self) -> Iterator[np.ndarray]:
        """Generator that yields frames until the source is exhausted."""
        while self.is_opened():
            frame = self.read_frame()
            if frame is None:
                break
            yield frame

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    def get_frame_count(self) -> int:
        """Return total frame count (0 for live cameras or RTSP streams)."""
        if not self.is_opened():
            return 0
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def get_actual_fps(self) -> float:
        """Return the FPS reported by the capture source."""
        if not self.is_opened():
            return 0.0
        return float(self._cap.get(cv2.CAP_PROP_FPS))

    def get_resolution(self) -> Tuple[int, int]:
        """Return (width, height) of the captured frames."""
        if not self.is_opened():
            return (0, 0)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def get_duration(self) -> float:
        """Return duration in seconds (0 for live feeds)."""
        n_frames = self.get_frame_count()
        fps = self.get_actual_fps()
        if n_frames <= 0 or fps <= 0:
            return 0.0
        return n_frames / fps

    def seek(self, frame_index: int) -> bool:
        """Seek to a specific frame index (file sources only)."""
        if not self.is_opened():
            return False
        return self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    # ------------------------------------------------------------------
    # Batch extraction
    # ------------------------------------------------------------------

    def extract_frames(
        self,
        video_path: str,
        interval: int = 1,
        max_frames: Optional[int] = None,
        resize: Optional[Tuple[int, int]] = None,
        start_frame: int = 0,
    ) -> List[np.ndarray]:
        """Extract frames from a video file at a given frame interval.

        Args:
            video_path:  Path to the video file.
            interval:    Sample every ``interval``-th frame.
            max_frames:  Stop after collecting this many frames (None = all).
            resize:      If given, resize each frame to (width, height).
            start_frame: Index of the first frame to extract.

        Returns:
            List of BGR numpy arrays.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        frames: List[np.ndarray] = []
        frame_idx = 0

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_idx = start_frame

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if (frame_idx - start_frame) % interval == 0:
                if resize is not None:
                    frame = cv2.resize(frame, resize, interpolation=cv2.INTER_LINEAR)
                frames.append(frame)
                if max_frames is not None and len(frames) >= max_frames:
                    break

            frame_idx += 1

        cap.release()
        return frames

    def extract_frames_at_timestamps(
        self,
        video_path: str,
        timestamps_sec: List[float],
    ) -> List[np.ndarray]:
        """Extract frames at specific timestamps (in seconds).

        Args:
            video_path:       Path to the video file.
            timestamps_sec:   Sorted list of timestamps in seconds.

        Returns:
            List of BGR frames (one per timestamp, None if seek failed).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        frames: List[Optional[np.ndarray]] = []
        for ts in sorted(timestamps_sec):
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ret, frame = cap.read()
            frames.append(frame if ret else None)

        cap.release()
        return frames  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Circular frame buffer
# ---------------------------------------------------------------------------

class VideoBuffer:
    """Thread-safe circular buffer for collecting sliding-window frame sequences.

    Useful for real-time systems that need the last N frames for gait sequence
    analysis without blocking the camera thread.

    Example::

        buf = VideoBuffer(capacity=30)
        for frame in camera_stream:
            buf.push(frame)
            if buf.is_full():
                sequence = buf.get_sequence()
                gait_embedding = gait_model(sequence)
    """

    def __init__(self, capacity: int = 30):
        """
        Args:
            capacity: Maximum number of frames to hold.
        """
        self.capacity = capacity
        self._buffer: Deque[np.ndarray] = deque(maxlen=capacity)
        self._lock = Lock()

    def push(self, frame: np.ndarray) -> None:
        """Add a frame to the buffer (oldest frame is dropped when full).

        Args:
            frame: (H, W, C) numpy array.
        """
        with self._lock:
            self._buffer.append(frame)

    def get_sequence(self) -> List[np.ndarray]:
        """Return a copy of the current buffer contents as a list."""
        with self._lock:
            return list(self._buffer)

    def get_sequence_array(self) -> np.ndarray:
        """Return the buffer as a (N, H, W, C) numpy array.

        Returns:
            Array of shape (current_size, H, W, C).
        Raises:
            ValueError: If the buffer is empty.
        """
        with self._lock:
            if not self._buffer:
                raise ValueError("Buffer is empty")
            return np.stack(list(self._buffer), axis=0)

    def is_full(self) -> bool:
        """Return True when the buffer contains ``capacity`` frames."""
        with self._lock:
            return len(self._buffer) == self.capacity

    def current_size(self) -> int:
        """Return the current number of frames in the buffer."""
        with self._lock:
            return len(self._buffer)

    def clear(self) -> None:
        """Discard all frames in the buffer."""
        with self._lock:
            self._buffer.clear()

    def __len__(self) -> int:
        return self.current_size()


# ---------------------------------------------------------------------------
# Convenience: real-time processing loop
# ---------------------------------------------------------------------------

class RTSPVideoProcessor(VideoProcessor):
    """VideoProcessor subclass with automatic reconnection for RTSP streams."""

    def __init__(
        self,
        rtsp_url: str,
        reconnect_delay: float = 2.0,
        max_reconnects: int = 10,
        **kwargs,
    ):
        super().__init__(source=rtsp_url, **kwargs)
        self.reconnect_delay = reconnect_delay
        self.max_reconnects  = max_reconnects
        self._reconnect_count = 0

    def read_frame(self) -> Optional[np.ndarray]:
        """Read a frame, reconnecting on failure up to max_reconnects times."""
        frame = super().read_frame()
        if frame is not None:
            self._reconnect_count = 0
            return frame

        # Attempt to reconnect
        while self._reconnect_count < self.max_reconnects:
            self.release()
            time.sleep(self.reconnect_delay)
            if self.open():
                self._reconnect_count += 1
                frame = super().read_frame()
                if frame is not None:
                    return frame
            self._reconnect_count += 1

        return None
