"""
Gait Recognition Service
Uses YOLO for person detection and a CNN+LSTM model for gait embedding extraction.
Falls back to background subtraction silhouette extraction when YOLO is unavailable.
"""

import logging
import os
from typing import List, Dict, Any, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
    logger.info("Ultralytics YOLO loaded successfully")
except ImportError:
    _YOLO_AVAILABLE = False
    logger.warning("Ultralytics YOLO not available; falling back to background subtraction")

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False
    logger.warning("PyTorch not available; gait embedding will use handcrafted features")


def _cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


# ---------------------------------------------------------------------------
# Lightweight CNN + LSTM in PyTorch (trained from scratch on silhouette seqs)
# ---------------------------------------------------------------------------
if _TORCH_AVAILABLE:
    import torch.nn as nn

    class _GaitCNNLSTM(nn.Module):
        """Simple CNN feature extractor followed by an LSTM sequence encoder."""

        def __init__(self, embed_dim: int = 256):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.lstm = nn.LSTM(
                input_size=128 * 4 * 4,
                hidden_size=embed_dim,
                num_layers=2,
                batch_first=True,
                dropout=0.3,
            )
            self.fc = nn.Linear(embed_dim, embed_dim)

        def forward(self, x):
            # x: (batch, seq_len, H, W)
            batch, seq_len, H, W = x.shape
            x = x.view(batch * seq_len, 1, H, W)
            cnn_out = self.cnn(x)
            cnn_out = cnn_out.view(batch, seq_len, -1)
            _, (hidden, _) = self.lstm(cnn_out)
            out = self.fc(hidden[-1])
            return out


class GaitRecognitionService:
    """Service for person detection, silhouette extraction, and gait recognition."""

    EMBEDDING_DIM = 256
    SEQUENCE_LENGTH = 30   # number of frames per gait sequence
    SILHOUETTE_SIZE = (64, 128)  # (width, height)

    def __init__(self, model_dir: str = "models", threshold: float = 0.7):
        self.threshold = threshold
        self.model_dir = model_dir
        self._yolo = None
        self._gait_model = None
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=False
        )
        self._device = "cpu"

        os.makedirs(model_dir, exist_ok=True)
        self._load_models()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_models(self) -> None:
        self._load_person_detector()
        self._load_gait_model()

    def _load_person_detector(self) -> None:
        if not _YOLO_AVAILABLE:
            logger.info("Using background-subtraction-based person detection (no YOLO)")
            return

        yolo_path = os.path.join(self.model_dir, "yolov8n.pt")
        try:
            # Download YOLOv8n if not cached
            self._yolo = YOLO(yolo_path if os.path.exists(yolo_path) else "yolov8n.pt")
            logger.info("YOLO person detector loaded")
        except Exception as e:
            logger.error(f"YOLO load error: {e}")
            self._yolo = None

    def _load_gait_model(self) -> None:
        if not _TORCH_AVAILABLE:
            logger.info("PyTorch unavailable; using handcrafted gait features")
            return

        weights_path = os.path.join(self.model_dir, "gait_cnn_lstm.pt")
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._device = device
            self._gait_model = _GaitCNNLSTM(embed_dim=self.EMBEDDING_DIM).to(device)
            if os.path.exists(weights_path):
                state = torch.load(weights_path, map_location=device)
                self._gait_model.load_state_dict(state)
                logger.info(f"Gait CNN+LSTM weights loaded from {weights_path}")
            else:
                logger.info(
                    "No pre-trained gait weights found; model initialised with random weights. "
                    "Train or provide weights for production use."
                )
            self._gait_model.eval()
        except Exception as e:
            logger.error(f"Gait model load error: {e}")
            self._gait_model = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_persons(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect persons in a BGR frame.

        Returns list of dicts:
          { 'bbox': (x1, y1, x2, y2), 'confidence': float }
        """
        if _YOLO_AVAILABLE and self._yolo is not None:
            return self._detect_persons_yolo(frame)
        return self._detect_persons_bg_subtraction(frame)

    def extract_silhouette(self, frame: np.ndarray, bbox: tuple) -> np.ndarray:
        """
        Extract and resize a person silhouette from a frame region.

        Returns a binary silhouette image of size SILHOUETTE_SIZE (W×H).
        """
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return np.zeros(self.SILHOUETTE_SIZE[::-1], dtype=np.uint8)

        fg_mask = self._bg_subtractor.apply(crop)
        _, binary = cv2.threshold(fg_mask, 127, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        silhouette = cv2.resize(binary, self.SILHOUETTE_SIZE, interpolation=cv2.INTER_AREA)
        return silhouette

    def extract_gait_sequence(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        Build a gait energy image (GEI) sequence from raw frames.

        Returns np.ndarray of shape (SEQUENCE_LENGTH, H, W) with silhouettes.
        """
        H, W = self.SILHOUETTE_SIZE[1], self.SILHOUETTE_SIZE[0]
        sequence = np.zeros((self.SEQUENCE_LENGTH, H, W), dtype=np.float32)

        for idx, frame in enumerate(frames[: self.SEQUENCE_LENGTH]):
            persons = self.detect_persons(frame)
            if persons:
                bbox = persons[0]["bbox"]
            else:
                bbox = (0, 0, frame.shape[1], frame.shape[0])

            silhouette = self.extract_silhouette(frame, bbox).astype(np.float32) / 255.0
            sequence[idx] = silhouette

        return sequence

    def extract_gait_embedding(self, sequence: np.ndarray) -> np.ndarray:
        """
        Extract a 256-dimensional gait embedding from a silhouette sequence.

        Parameters
        ----------
        sequence : np.ndarray of shape (seq_len, H, W)
        """
        if _TORCH_AVAILABLE and self._gait_model is not None:
            return self._extract_embedding_cnn_lstm(sequence)
        return self._extract_embedding_gei(sequence)

    def compare_gait_embeddings(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Return cosine similarity between two gait embeddings."""
        return _cosine_similarity(emb1, emb2)

    def find_gait_match(
        self,
        embedding: np.ndarray,
        database_embeddings: List[Dict[str, Any]],
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Find best matching person by gait embedding.

        Parameters
        ----------
        embedding : np.ndarray  query embedding
        database_embeddings : list of dicts
            Each dict must contain 'person_id', 'person_name', 'embedding'.
        threshold : float, optional

        Returns
        -------
        dict with person_id, person_name, confidence, is_match
        """
        if threshold is None:
            threshold = self.threshold

        best_score = -1.0
        best_match: Dict[str, Any] = {
            "person_id": None,
            "person_name": "Unknown",
            "confidence": 0.0,
            "is_match": False,
        }

        for record in database_embeddings:
            db_emb = np.array(record["embedding"], dtype=np.float32)
            score = _cosine_similarity(embedding, db_emb)
            if score > best_score:
                best_score = score
                best_match = {
                    "person_id": record.get("person_id"),
                    "person_name": record.get("person_name", "Unknown"),
                    "confidence": float(score),
                    "is_match": score >= threshold,
                }

        return best_match

    def process_frame_sequence(
        self,
        frames: List[np.ndarray],
        person_embeddings: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Process a sequence of frames and identify persons by gait.

        Returns list of recognition results.
        """
        results = []
        if not frames:
            return results

        try:
            sequence = self.extract_gait_sequence(frames)
            embedding = self.extract_gait_embedding(sequence)
            match = self.find_gait_match(embedding, person_embeddings)

            # Get bounding box from the last frame
            last_frame = frames[-1]
            persons = self.detect_persons(last_frame)
            bbox = persons[0]["bbox"] if persons else (0, 0, last_frame.shape[1], last_frame.shape[0])
            x1, y1, x2, y2 = bbox

            results.append(
                {
                    "person_id": match["person_id"],
                    "person_name": match["person_name"],
                    "gait_confidence": match["confidence"],
                    "is_identified": match["is_match"],
                    "bbox": {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1},
                    "embedding": embedding.tolist(),
                }
            )
        except Exception as e:
            logger.error(f"Error processing gait frame sequence: {e}")

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _detect_persons_yolo(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        try:
            results = self._yolo(frame, classes=[0], verbose=False)  # class 0 = person
            persons = []
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    if conf < 0.4:
                        continue
                    x1, y1, x2, y2 = [int(c) for c in box.xyxy[0]]
                    persons.append(
                        {"bbox": (x1, y1, x2, y2), "confidence": conf}
                    )
            return persons
        except Exception as e:
            logger.error(f"YOLO detection error: {e}")
            return self._detect_persons_bg_subtraction(frame)

    def _detect_persons_bg_subtraction(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Detect persons using background subtraction + contour analysis."""
        fg_mask = self._bg_subtractor.apply(frame)
        _, binary = cv2.threshold(fg_mask, 127, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_DILATE, kernel, iterations=2)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        persons = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 2000:  # filter out small blobs
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            # Aspect ratio filter: human silhouette is typically taller than wide
            if h / max(w, 1) < 1.2:
                continue
            persons.append(
                {"bbox": (x, y, x + w, y + h), "confidence": min(1.0, area / 20000)}
            )

        return persons

    def _extract_embedding_cnn_lstm(self, sequence: np.ndarray) -> np.ndarray:
        try:
            import torch

            seq_tensor = torch.from_numpy(sequence).float().unsqueeze(0).to(self._device)
            with torch.no_grad():
                embedding = self._gait_model(seq_tensor).cpu().numpy().squeeze()
            embedding = embedding.astype(np.float32)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            return embedding
        except Exception as e:
            logger.error(f"CNN+LSTM embedding error: {e}")
            return self._extract_embedding_gei(sequence)

    def _extract_embedding_gei(self, sequence: np.ndarray) -> np.ndarray:
        """
        Compute a Gait Energy Image (GEI) and extract a 256-dim feature vector.
        This is the fallback when PyTorch is unavailable.
        """
        if sequence.max() > 0:
            gei = sequence.mean(axis=0)
        else:
            gei = np.zeros((self.SILHOUETTE_SIZE[1], self.SILHOUETTE_SIZE[0]), dtype=np.float32)

        # Resize to fixed size and flatten to get base features
        gei_resized = cv2.resize(gei, (32, 64), interpolation=cv2.INTER_AREA).flatten()

        # Compute HOG features on the GEI
        gei_uint8 = (gei_resized * 255).astype(np.uint8).reshape(64, 32)
        win_size = (32, 64)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        hog_features = hog.compute(gei_uint8).flatten()

        # Combine and reduce/pad to 256 dims
        combined = np.concatenate([gei_resized, hog_features])
        if len(combined) >= self.EMBEDDING_DIM:
            embedding = combined[: self.EMBEDDING_DIM]
        else:
            embedding = np.pad(combined, (0, self.EMBEDDING_DIM - len(combined)))

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.astype(np.float32)
