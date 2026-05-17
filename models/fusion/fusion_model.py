from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import normalize


# ---------------------------------------------------------------------------
# Decision-level weighted fusion
# ---------------------------------------------------------------------------

class WeightedFusionModule:
    """Decision-level weighted fusion for face + gait recognition.

    Combines similarity scores from both modalities into a single fused score
    and makes an accept/reject decision using a configurable threshold.
    """

    def __init__(
        self,
        face_weight: float = 0.6,
        gait_weight: float = 0.4,
        threshold: float = 0.5,
    ):
        if abs(face_weight + gait_weight - 1.0) > 1e-6:
            raise ValueError("face_weight + gait_weight must equal 1.0")
        self.face_weight = face_weight
        self.gait_weight = gait_weight
        self.threshold = threshold

    def fuse(
        self,
        face_score: float = 0.0,
        gait_score: float = 0.0,
        face_available: bool = True,
        gait_available: bool = True,
    ) -> Dict:
        """Fuse modality scores into a single decision.

        Args:
            face_score:      Cosine similarity / confidence in [0, 1] for face.
            gait_score:      Cosine similarity / confidence in [0, 1] for gait.
            face_available:  Whether face data is available.
            gait_available:  Whether gait data is available.

        Returns:
            Dictionary with keys: score, face_score, gait_score, decision,
            method, confidence.
        """
        if face_available and gait_available:
            fused = self.face_weight * face_score + self.gait_weight * gait_score
            method = "weighted_fusion"
        elif face_available:
            fused = float(face_score)
            method = "face_only"
        elif gait_available:
            fused = float(gait_score)
            method = "gait_only"
        else:
            return {
                "score": 0.0,
                "face_score": None,
                "gait_score": None,
                "decision": "unknown",
                "method": "no_data",
                "confidence": 0.0,
            }

        decision = "identified" if fused >= self.threshold else "unknown"
        return {
            "score": float(fused),
            "face_score": float(face_score) if face_available else None,
            "gait_score": float(gait_score) if gait_available else None,
            "decision": decision,
            "method": method,
            "confidence": float(fused),
        }

    def update_weights(self, face_weight: float, gait_weight: float) -> None:
        if abs(face_weight + gait_weight - 1.0) > 1e-6:
            raise ValueError("face_weight + gait_weight must equal 1.0")
        self.face_weight = face_weight
        self.gait_weight = gait_weight

    def set_threshold(self, threshold: float) -> None:
        self.threshold = threshold


# ---------------------------------------------------------------------------
# Feature-level adaptive fusion (learned attention)
# ---------------------------------------------------------------------------

class AdaptiveFusionModule(nn.Module):
    """Learned adaptive fusion with cross-modal attention weights.

    Projects face and gait embeddings into a shared space, then uses an
    attention network to compute per-sample importance weights before
    combining the two representations.
    """

    def __init__(
        self,
        face_dim: int = 512,
        gait_dim: int = 256,
        output_dim: int = 256,
        num_classes: int = 2,
    ):
        super().__init__()
        self.face_proj = nn.Sequential(
            nn.Linear(face_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        )
        self.gait_proj = nn.Sequential(
            nn.Linear(gait_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(inplace=True),
        )
        # Attention network: produces 2 weights (one per modality)
        self.attention = nn.Sequential(
            nn.Linear(output_dim * 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
            nn.Softmax(dim=-1),
        )
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(output_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        face_emb: torch.Tensor,
        gait_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            face_emb: (N, face_dim) L2-normalised face embeddings.
            gait_emb: (N, gait_dim) L2-normalised gait embeddings.

        Returns:
            logits:  (N, num_classes) classification logits.
            attn:    (N, 2) attention weights for [face, gait].
        """
        f = self.face_proj(face_emb)                         # (N, output_dim)
        g = self.gait_proj(gait_emb)                         # (N, output_dim)
        attn = self.attention(torch.cat([f, g], dim=-1))     # (N, 2)
        fused = attn[:, 0:1] * f + attn[:, 1:2] * g         # (N, output_dim)
        logits = self.classifier(fused)                      # (N, num_classes)
        return logits, attn

    def get_fused_embedding(
        self,
        face_emb: torch.Tensor,
        gait_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Return the fused embedding (pre-classifier) for retrieval tasks."""
        f = self.face_proj(face_emb)
        g = self.gait_proj(gait_emb)
        attn = self.attention(torch.cat([f, g], dim=-1))
        fused = attn[:, 0:1] * f + attn[:, 1:2] * g
        return F.normalize(fused, p=2, dim=1)


# ---------------------------------------------------------------------------
# Embedding-level concatenation fusion
# ---------------------------------------------------------------------------

class ConcatFusionModule(nn.Module):
    """Simple concatenation fusion followed by a projection MLP."""

    def __init__(
        self,
        face_dim: int = 512,
        gait_dim: int = 256,
        output_dim: int = 256,
    ):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(face_dim + gait_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, output_dim),
            nn.BatchNorm1d(output_dim),
        )

    def forward(
        self,
        face_emb: torch.Tensor,
        gait_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            face_emb: (N, face_dim)
            gait_emb: (N, gait_dim)
        Returns:
            (N, output_dim) L2-normalised fused embedding.
        """
        concatenated = torch.cat([face_emb, gait_emb], dim=-1)
        projected = self.projector(concatenated)
        return F.normalize(projected, p=2, dim=1)


# ---------------------------------------------------------------------------
# Numpy utilities for score-level fusion
# ---------------------------------------------------------------------------

def cosine_similarity_np(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D numpy vectors."""
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a_norm, b_norm))


def score_level_fusion(
    face_scores: np.ndarray,
    gait_scores: np.ndarray,
    face_weight: float = 0.6,
    gait_weight: float = 0.4,
) -> np.ndarray:
    """Fuse arrays of face and gait similarity scores."""
    return face_weight * face_scores + gait_weight * gait_scores
