"""tests/backend/test_recognition.py — Pytest tests for recognition logic."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

# Ensure repo root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from models.fusion.fusion_model import (
    AdaptiveFusionModule,
    WeightedFusionModule,
    cosine_similarity_np,
)
from utils.embedding_database import EmbeddingDatabase


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_unit_vector(dim: int) -> np.ndarray:
    """Return a random L2-normalised float32 vector of length dim."""
    v = np.random.randn(dim).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-8
    return v


def _make_face_embedding(dim: int = 512) -> np.ndarray:
    return _random_unit_vector(dim)


def _make_gait_embedding(dim: int = 256) -> np.ndarray:
    return _random_unit_vector(dim)


# ---------------------------------------------------------------------------
# Face embedding extraction
# ---------------------------------------------------------------------------

class TestFaceEmbeddingExtraction:
    """Tests for embedding properties produced by the face model."""

    def test_face_embedding_extraction(self):
        """Face embedding should be a 512-D L2-normalised float32 vector."""
        import torch
        from models.face.facenet_model import FaceNetEmbedding

        model = FaceNetEmbedding(embedding_dim=512, pretrained=False)
        model.eval()

        dummy_input = torch.randn(2, 3, 112, 112)
        with torch.no_grad():
            embeddings = model(dummy_input)

        assert embeddings.shape == (2, 512)
        # L2 norm should be ~1 for each embedding
        norms = embeddings.norm(dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5), \
            f"Embeddings are not unit-normalised: norms={norms}"

    def test_face_embedding_is_float32(self):
        import torch
        from models.face.facenet_model import FaceNetEmbedding

        model = FaceNetEmbedding(embedding_dim=128, pretrained=False)
        model.eval()
        x = torch.randn(1, 3, 112, 112)
        with torch.no_grad():
            emb = model(x)
        assert emb.dtype == torch.float32

    def test_face_embedding_deterministic(self):
        """Same input should produce the same embedding in eval mode."""
        import torch
        from models.face.facenet_model import FaceNetEmbedding

        model = FaceNetEmbedding(embedding_dim=64, pretrained=False)
        model.eval()
        x = torch.randn(1, 3, 112, 112)
        with torch.no_grad():
            e1 = model(x)
            e2 = model(x)
        assert torch.allclose(e1, e2), "Non-deterministic embeddings in eval mode"


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------

class TestCosineSimilarity:
    def test_cosine_similarity_identical(self):
        """Cosine similarity of a vector with itself should be 1.0."""
        v = _make_face_embedding()
        sim = cosine_similarity_np(v, v)
        assert abs(sim - 1.0) < 1e-5, f"Expected 1.0, got {sim}"

    def test_cosine_similarity_orthogonal(self):
        """Orthogonal vectors should have cosine similarity ~0."""
        a = np.zeros(512, dtype=np.float32)
        b = np.zeros(512, dtype=np.float32)
        a[0] = 1.0
        b[1] = 1.0
        sim = cosine_similarity_np(a, b)
        assert abs(sim) < 1e-5, f"Expected ~0, got {sim}"

    def test_cosine_similarity_opposite(self):
        """Opposite vectors should have cosine similarity -1.0."""
        v = _make_face_embedding()
        sim = cosine_similarity_np(v, -v)
        assert abs(sim + 1.0) < 1e-5, f"Expected -1.0, got {sim}"

    def test_cosine_similarity_range(self):
        """Cosine similarity must be in [-1, 1] for any two unit vectors."""
        for _ in range(20):
            a = _random_unit_vector(256)
            b = _random_unit_vector(256)
            sim = cosine_similarity_np(a, b)
            assert -1.0 - 1e-6 <= sim <= 1.0 + 1e-6, \
                f"Cosine similarity out of range: {sim}"

    def test_cosine_similarity_zero_vector(self):
        """Zero vector should not cause division by zero."""
        a = np.zeros(128, dtype=np.float32)
        b = _random_unit_vector(128)
        sim = cosine_similarity_np(a, b)
        assert sim == 0.0


# ---------------------------------------------------------------------------
# Weighted fusion
# ---------------------------------------------------------------------------

class TestFusionWeighted:
    @pytest.fixture
    def fusion(self) -> WeightedFusionModule:
        return WeightedFusionModule(face_weight=0.6, gait_weight=0.4, threshold=0.5)

    def test_fusion_weighted_both_available(self, fusion):
        """Score should be weighted combination when both modalities are present."""
        result = fusion.fuse(face_score=0.8, gait_score=0.6,
                             face_available=True, gait_available=True)
        expected = 0.6 * 0.8 + 0.4 * 0.6
        assert abs(result["score"] - expected) < 1e-6
        assert result["method"] == "weighted_fusion"

    def test_fusion_weighted_face_only(self, fusion):
        """When only face is available, score equals face score."""
        result = fusion.fuse(face_score=0.75, gait_available=False)
        assert result["score"] == pytest.approx(0.75, abs=1e-6)
        assert result["method"] == "face_only"
        assert result["gait_score"] is None

    def test_fusion_weighted_gait_only(self, fusion):
        """When only gait is available, score equals gait score."""
        result = fusion.fuse(gait_score=0.65, face_available=False)
        assert result["score"] == pytest.approx(0.65, abs=1e-6)
        assert result["method"] == "gait_only"
        assert result["face_score"] is None

    def test_fusion_no_data(self, fusion):
        """When neither modality is available, decision is 'unknown'."""
        result = fusion.fuse(face_available=False, gait_available=False)
        assert result["decision"] == "unknown"
        assert result["method"] == "no_data"
        assert result["score"] == 0.0

    def test_fusion_decision_above_threshold(self, fusion):
        """Score above threshold should yield 'identified' decision."""
        result = fusion.fuse(face_score=0.9, gait_score=0.9)
        assert result["decision"] == "identified"

    def test_fusion_decision_below_threshold(self, fusion):
        """Score below threshold should yield 'unknown' decision."""
        result = fusion.fuse(face_score=0.2, gait_score=0.1)
        assert result["decision"] == "unknown"

    def test_fusion_weight_sum_constraint(self):
        """Constructor should raise if weights don't sum to 1.0."""
        with pytest.raises(ValueError):
            WeightedFusionModule(face_weight=0.7, gait_weight=0.5)


# ---------------------------------------------------------------------------
# Adaptive fusion
# ---------------------------------------------------------------------------

class TestFusionAdaptive:
    def test_fusion_adaptive_output_shape(self):
        """Adaptive fusion should produce logits of shape (N, num_classes)."""
        import torch
        model = AdaptiveFusionModule(face_dim=512, gait_dim=256, output_dim=128, num_classes=4)
        model.eval()

        batch_size = 8
        face_emb = torch.randn(batch_size, 512)
        gait_emb = torch.randn(batch_size, 256)

        with torch.no_grad():
            logits, attn = model(face_emb, gait_emb)

        assert logits.shape == (batch_size, 4), f"Unexpected logits shape: {logits.shape}"
        assert attn.shape   == (batch_size, 2), f"Unexpected attn shape: {attn.shape}"

    def test_fusion_adaptive_attention_sum_to_one(self):
        """Attention weights should sum to 1 (softmax output)."""
        import torch
        model = AdaptiveFusionModule(face_dim=512, gait_dim=256, output_dim=128)
        model.eval()
        face_emb = torch.randn(4, 512)
        gait_emb = torch.randn(4, 256)
        with torch.no_grad():
            _, attn = model(face_emb, gait_emb)
        sums = attn.sum(dim=1)
        assert torch.allclose(sums, torch.ones(4), atol=1e-5), \
            f"Attention weights don't sum to 1: {sums}"

    def test_fusion_adaptive_fused_embedding_normalised(self):
        """get_fused_embedding should return L2-normalised vectors."""
        import torch
        import torch.nn.functional as F
        model = AdaptiveFusionModule(face_dim=512, gait_dim=256, output_dim=64)
        model.eval()
        with torch.no_grad():
            fused = model.get_fused_embedding(torch.randn(3, 512), torch.randn(3, 256))
        norms = fused.norm(dim=1)
        assert torch.allclose(norms, torch.ones(3), atol=1e-5)


# ---------------------------------------------------------------------------
# Unknown person alert
# ---------------------------------------------------------------------------

class TestUnknownPersonAlert:
    """Simulate the scenario where a query doesn't match any known person."""

    def test_unknown_person_alert(self):
        """When cosine similarity is below threshold, person should be flagged as unknown."""
        db = EmbeddingDatabase()
        db._embeddings_dir = None  # in-memory only

        # Populate database with known persons
        known_persons: Dict[str, np.ndarray] = {
            f"person_{i:03d}": _random_unit_vector(512) for i in range(10)
        }
        db._face_embeddings = known_persons

        # Query that is dissimilar to all known embeddings
        # Create orthogonal-ish vector (very different direction)
        query = np.zeros(512, dtype=np.float32)
        query[0] = 1.0  # unit vector along first axis

        results = db.find_nearest_neighbors(query, known_persons, top_k=3, metric="cosine")
        assert len(results) > 0

        # Check that the fusion module correctly marks as unknown at a strict threshold
        fusion = WeightedFusionModule(face_weight=1.0, gait_weight=0.0, threshold=0.95)
        best_score = results[0]["score"]
        fused = fusion.fuse(face_score=best_score, gait_available=False)
        # With a very strict threshold (0.95) and random vectors, should be unknown
        if best_score < 0.95:
            assert fused["decision"] == "unknown"

    def test_known_person_identified(self):
        """When query matches a stored embedding exactly, person is identified."""
        db = EmbeddingDatabase()
        db._embeddings_dir = None

        known_emb = _random_unit_vector(512)
        db._face_embeddings = {"alice": known_emb.copy()}

        results = db.find_nearest_neighbors(known_emb, db._face_embeddings, top_k=1)
        assert results[0]["person_id"] == "alice"
        assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)

        fusion = WeightedFusionModule(face_weight=1.0, gait_weight=0.0, threshold=0.5)
        fused = fusion.fuse(face_score=results[0]["score"], gait_available=False)
        assert fused["decision"] == "identified"

    def test_empty_database_returns_no_results(self):
        """Searching an empty database should return an empty list."""
        db = EmbeddingDatabase()
        db._face_embeddings = {}
        results = db.find_nearest_neighbors(
            _random_unit_vector(512), db._face_embeddings, top_k=5
        )
        assert results == []
