"""
Face Recognition Service
Uses MTCNN for face detection and InceptionResnetV1 (FaceNet) for embedding extraction.
Falls back to OpenCV DNN Caffe face detector if facenet-pytorch is unavailable.
"""

import logging
import os
from typing import List, Dict, Any, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Attempt to import facenet-pytorch; gracefully fall back to OpenCV DNN
# ---------------------------------------------------------------------------
try:
    from facenet_pytorch import MTCNN, InceptionResnetV1
    import torch
    _FACENET_AVAILABLE = True
    logger.info("facenet-pytorch loaded successfully")
except ImportError:
    _FACENET_AVAILABLE = False
    logger.warning("facenet-pytorch not available; falling back to OpenCV DNN face detector")


def _cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


class FaceRecognitionService:
    """Service for face detection, embedding extraction, and recognition."""

    EMBEDDING_DIM = 512

    def __init__(self, model_dir: str = "models", threshold: float = 0.6):
        self.threshold = threshold
        self.model_dir = model_dir
        self._mtcnn = None
        self._resnet = None
        self._cv_detector = None
        self._device = "cpu"

        os.makedirs(model_dir, exist_ok=True)
        self._load_models()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_models(self) -> None:
        if _FACENET_AVAILABLE:
            self._load_facenet_models()
        else:
            self._load_opencv_dnn_detector()

    def _load_facenet_models(self) -> None:
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._device = device
            self._mtcnn = MTCNN(
                image_size=160,
                margin=20,
                min_face_size=20,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                post_process=True,
                device=device,
                keep_all=True,
            )
            self._resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)
            logger.info(f"FaceNet models loaded on device: {device}")
        except Exception as e:
            logger.error(f"Failed to load FaceNet models: {e}")
            self._load_opencv_dnn_detector()

    def _load_opencv_dnn_detector(self) -> None:
        """Load OpenCV DNN-based Caffe face detector as fallback."""
        prototxt_path = os.path.join(self.model_dir, "deploy.prototxt")
        weights_path = os.path.join(self.model_dir, "res10_300x300_ssd_iter_140000.caffemodel")

        if os.path.exists(prototxt_path) and os.path.exists(weights_path):
            self._cv_detector = cv2.dnn.readNetFromCaffe(prototxt_path, weights_path)
            logger.info("OpenCV DNN Caffe face detector loaded")
        else:
            logger.warning(
                "OpenCV DNN model files not found. Using Haar cascade as last resort fallback."
            )
            self._cv_detector = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_faces(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect faces in a BGR frame.

        Returns a list of dicts:
          {
            'bbox': (x1, y1, x2, y2),
            'confidence': float,
            'face_crop': np.ndarray  (160x160 BGR crop)
          }
        """
        if _FACENET_AVAILABLE and self._mtcnn is not None:
            return self._detect_faces_mtcnn(frame)
        return self._detect_faces_opencv(frame)

    def extract_embedding(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Extract a 512-dimensional face embedding from a face crop.

        Parameters
        ----------
        face_crop : np.ndarray  BGR image of the face (any size; will be resized)

        Returns
        -------
        np.ndarray of shape (512,)
        """
        if _FACENET_AVAILABLE and self._resnet is not None:
            return self._extract_embedding_facenet(face_crop)
        return self._extract_embedding_hog(face_crop)

    def compare_embeddings(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Return cosine similarity between two embeddings in [−1, 1]."""
        return _cosine_similarity(emb1, emb2)

    def find_match(
        self,
        embedding: np.ndarray,
        database_embeddings: List[Dict[str, Any]],
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Find the best matching person in the database.

        Parameters
        ----------
        embedding : np.ndarray  query embedding
        database_embeddings : list of dicts
            Each dict must contain:
              - 'person_id'
              - 'person_name'
              - 'embedding' (np.ndarray or list)
        threshold : float, optional  override self.threshold

        Returns
        -------
        dict with keys: person_id, person_name, confidence, is_match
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

    def process_frame(
        self,
        frame: np.ndarray,
        person_embeddings: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Detect all faces in a frame and identify each one.

        Returns list of recognition results (one per detected face).
        """
        results = []
        detected_faces = self.detect_faces(frame)

        for face_info in detected_faces:
            try:
                crop = face_info.get("face_crop")
                if crop is None:
                    x1, y1, x2, y2 = face_info["bbox"]
                    crop = frame[max(0, y1): max(0, y2), max(0, x1): max(0, x2)]

                if crop.size == 0:
                    continue

                embedding = self.extract_embedding(crop)
                match = self.find_match(embedding, person_embeddings)
                x1, y1, x2, y2 = face_info["bbox"]

                results.append(
                    {
                        "person_id": match["person_id"],
                        "person_name": match["person_name"],
                        "face_confidence": match["confidence"],
                        "is_identified": match["is_match"],
                        "bbox": {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1},
                        "embedding": embedding.tolist(),
                        "detection_confidence": face_info.get("confidence", 1.0),
                    }
                )
            except Exception as e:
                logger.error(f"Error processing detected face: {e}")

        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _detect_faces_mtcnn(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        try:
            import torch
            from PIL import Image as PILImage

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = PILImage.fromarray(rgb)

            boxes, probs = self._mtcnn.detect(pil_img)

            if boxes is None:
                return []

            results = []
            for box, prob in zip(boxes, probs):
                if prob is None or prob < 0.7:
                    continue
                x1, y1, x2, y2 = [int(c) for c in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2 = min(frame.shape[1], x2)
                y2 = min(frame.shape[0], y2)
                face_crop = frame[y1:y2, x1:x2]
                results.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "confidence": float(prob),
                        "face_crop": face_crop,
                    }
                )
            return results
        except Exception as e:
            logger.error(f"MTCNN detection error: {e}")
            return self._detect_faces_opencv(frame)

    def _detect_faces_opencv(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        results = []
        h, w = frame.shape[:2]

        if isinstance(self._cv_detector, cv2.dnn_Net):
            blob = cv2.dnn.blobFromImage(
                cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
            )
            self._cv_detector.setInput(blob)
            detections = self._cv_detector.forward()

            for i in range(detections.shape[2]):
                confidence = float(detections[0, 0, i, 2])
                if confidence < 0.5:
                    continue
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                face_crop = frame[y1:y2, x1:x2]
                results.append(
                    {"bbox": (x1, y1, x2, y2), "confidence": confidence, "face_crop": face_crop}
                )
        else:
            # Haar cascade fallback
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self._cv_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            for x, y, fw, fh in faces:
                face_crop = frame[y: y + fh, x: x + fw]
                results.append(
                    {
                        "bbox": (x, y, x + fw, y + fh),
                        "confidence": 0.85,
                        "face_crop": face_crop,
                    }
                )

        return results

    def _extract_embedding_facenet(self, face_crop: np.ndarray) -> np.ndarray:
        try:
            import torch
            from PIL import Image as PILImage

            rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            pil_img = PILImage.fromarray(rgb)
            # MTCNN returns a tensor; we process the crop directly
            face_tensor = self._mtcnn(pil_img)
            if face_tensor is None:
                # Resize manually and build tensor
                resized = cv2.resize(rgb, (160, 160))
                face_tensor = torch.from_numpy(
                    resized.transpose(2, 0, 1).astype(np.float32)
                ).unsqueeze(0).to(self._device) / 127.5 - 1.0
            else:
                if face_tensor.dim() == 3:
                    face_tensor = face_tensor.unsqueeze(0)
                face_tensor = face_tensor.to(self._device)

            with torch.no_grad():
                embedding = self._resnet(face_tensor).cpu().numpy().squeeze()

            return embedding.astype(np.float32)
        except Exception as e:
            logger.error(f"FaceNet embedding error: {e}")
            return self._extract_embedding_hog(face_crop)

    def _extract_embedding_hog(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Fallback HOG-based pseudo-embedding (512-dim).
        Not as accurate as FaceNet but functional when PyTorch is unavailable.
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
        resized = cv2.resize(gray, (64, 64))
        win_size = (64, 64)
        block_size = (16, 16)
        block_stride = (8, 8)
        cell_size = (8, 8)
        nbins = 9
        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
        descriptor = hog.compute(resized).flatten()
        # Pad or truncate to 512 dimensions
        if len(descriptor) >= self.EMBEDDING_DIM:
            embedding = descriptor[: self.EMBEDDING_DIM]
        else:
            embedding = np.pad(descriptor, (0, self.EMBEDDING_DIM - len(descriptor)))
        # L2-normalise
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding.astype(np.float32)
