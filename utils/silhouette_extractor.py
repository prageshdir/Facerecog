"""silhouette_extractor.py — MOG2-based person silhouette extraction utility."""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


class SilhouetteExtractor:
    """Extract binary person silhouettes from video frames using MOG2 background subtraction.

    Usage::

        extractor = SilhouetteExtractor()
        silhouette = extractor.extract(frame)           # single frame
        silhouettes = extractor.extract_batch(frames)  # list of frames
    """

    def __init__(
        self,
        history: int = 200,
        var_threshold: float = 50.0,
        detect_shadows: bool = True,
        output_size: Tuple[int, int] = (128, 128),
        min_contour_area: int = 500,
        morph_open_size: int = 5,
        morph_close_size: int = 11,
        morph_dilate_size: int = 7,
    ):
        """
        Args:
            history:           Number of frames used to build the background model.
            var_threshold:     Threshold on the squared Mahalanobis distance.
            detect_shadows:    If True, the subtractor marks shadow pixels as grey (127).
            output_size:       (width, height) of the output silhouette image.
            min_contour_area:  Minimum contour area (px²) to keep as a foreground blob.
            morph_open_size:   Kernel size for morphological opening (noise removal).
            morph_close_size:  Kernel size for morphological closing (fill holes).
            morph_dilate_size: Kernel size for dilation (expand silhouette slightly).
        """
        self.output_size = output_size
        self.min_contour_area = min_contour_area

        # MOG2 background subtractor
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )

        # Structuring elements
        self.kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_open_size, morph_open_size)
        )
        self.kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_close_size, morph_close_size)
        )
        self.kernel_dilate = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_dilate_size, morph_dilate_size)
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, frame: np.ndarray) -> np.ndarray:
        """Extract a binary silhouette from a single BGR or grayscale frame.

        Pipeline:
        1. Apply MOG2 → foreground mask.
        2. Threshold to remove shadow (grey) pixels.
        3. Morphological opening → remove salt-and-pepper noise.
        4. Morphological closing → fill small holes inside the person.
        5. Dilation → slightly expand the silhouette boundary.
        6. Find contours → keep only the largest contour (person).
        7. Draw filled contour onto clean canvas.
        8. Resize to ``output_size``.
        9. Normalise to [0, 1] float32.

        Args:
            frame: (H, W, 3) BGR frame or (H, W) grayscale frame.

        Returns:
            (128, 128) float32 binary silhouette, values in {0.0, 1.0}.
        """
        if frame is None or frame.size == 0:
            return np.zeros(self.output_size[::-1], dtype=np.float32)

        # Convert to BGR if needed for MOG2
        if frame.ndim == 2:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        else:
            frame_bgr = frame

        # Step 1: MOG2 foreground mask
        fg_mask = self.bg_subtractor.apply(frame_bgr)

        # Step 2: Remove shadow pixels (grey == 127 in MOG2 output)
        _, fg_binary = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # Step 3–5: Morphological operations
        cleaned = self._morph_cleanup(fg_binary)

        # Step 6–7: Largest contour → filled silhouette
        silhouette = self._largest_contour_mask(cleaned, frame_bgr.shape[:2])

        # Step 8: Resize
        # output_size is (width, height) — cv2.resize expects (width, height)
        resized = cv2.resize(silhouette, self.output_size, interpolation=cv2.INTER_NEAREST)

        # Step 9: Normalise
        return (resized / 255.0).astype(np.float32)

    def extract_batch(self, frames: List[np.ndarray]) -> np.ndarray:
        """Extract silhouettes from a list of frames.

        Args:
            frames: List of (H, W, 3) BGR or (H, W) grayscale frames.

        Returns:
            (N, H_out, W_out) float32 numpy array where N = len(frames).
        """
        silhouettes = [self.extract(f) for f in frames]
        return np.stack(silhouettes, axis=0)

    def extract_from_bbox(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        padding: int = 10,
    ) -> np.ndarray:
        """Extract a silhouette from a bounding-box crop of the frame.

        Args:
            frame:   (H, W, C) full frame.
            bbox:    (x1, y1, x2, y2) bounding box in pixel coordinates.
            padding: Extra pixels to include around the bounding box.

        Returns:
            (128, 128) float32 normalised silhouette.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)

        if x2 <= x1 or y2 <= y1:
            return np.zeros(self.output_size[::-1], dtype=np.float32)

        crop = frame[y1:y2, x1:x2]
        return self.extract(crop)

    def reset(self) -> None:
        """Reset the background model (useful when switching camera scenes)."""
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.bg_subtractor.getHistory(),
            varThreshold=self.bg_subtractor.getVarThreshold(),
            detectShadows=self.bg_subtractor.getDetectShadows(),
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _morph_cleanup(self, binary_mask: np.ndarray) -> np.ndarray:
        """Apply opening → closing → dilation."""
        opened  = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN,  self.kernel_open)
        closed  = cv2.morphologyEx(opened,      cv2.MORPH_CLOSE, self.kernel_close)
        dilated = cv2.dilate(closed, self.kernel_dilate, iterations=1)
        return dilated

    def _largest_contour_mask(
        self,
        binary_mask: np.ndarray,
        frame_shape: Tuple[int, int],
    ) -> np.ndarray:
        """Return a filled mask containing only the largest contour.

        Args:
            binary_mask: (H, W) uint8 foreground mask.
            frame_shape: (H, W) of the original frame (for canvas size).

        Returns:
            (H, W) uint8 mask with largest contour filled (255) or all zeros if
            no contour meets the minimum area threshold.
        """
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        canvas = np.zeros(frame_shape[:2], dtype=np.uint8)
        if not contours:
            return canvas

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self.min_contour_area:
            return canvas

        cv2.drawContours(canvas, [largest], -1, 255, thickness=cv2.FILLED)
        return canvas

    # ------------------------------------------------------------------
    # Static utilities
    # ------------------------------------------------------------------

    @staticmethod
    def compute_gei(silhouettes: np.ndarray) -> np.ndarray:
        """Compute Gait Energy Image (GEI) from a sequence of silhouettes.

        GEI is the temporal mean of the silhouette sequence, representing
        the average appearance of a walking person over one complete cycle.

        Args:
            silhouettes: (N, H, W) float32 array, values in [0, 1].

        Returns:
            (H, W) float32 GEI image.
        """
        if len(silhouettes) == 0:
            raise ValueError("Empty silhouette sequence")
        return silhouettes.mean(axis=0).astype(np.float32)

    @staticmethod
    def binarize(silhouette: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Convert a float silhouette to a strict binary {0, 1} image."""
        return (silhouette >= threshold).astype(np.float32)
