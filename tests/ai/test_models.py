"""tests/ai/test_models.py — Pytest tests for AI model correctness."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from models.face.facenet_model import (
    ArcFaceHead,
    FaceNetEmbedding,
    TripletLoss,
)
from models.gait.gaitset_model import (
    GaitRecognitionModel,
    GaitTripletLoss,
    SilhouetteCNN,
    GaitLSTM,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand(shape, requires_grad=False):
    return torch.randn(*shape, requires_grad=requires_grad)


def _unit(shape):
    x = torch.randn(*shape)
    return nn.functional.normalize(x, p=2, dim=1)


# ---------------------------------------------------------------------------
# FaceNet tests
# ---------------------------------------------------------------------------

class TestFaceNetForwardPass:
    @pytest.mark.parametrize("batch_size", [1, 4, 8])
    def test_facenet_forward_pass(self, batch_size):
        """FaceNetEmbedding should process any batch size without error."""
        model = FaceNetEmbedding(embedding_dim=512, pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model(_rand([batch_size, 3, 112, 112]))
        assert out.shape == (batch_size, 512), f"Unexpected shape: {out.shape}"

    def test_facenet_different_image_sizes(self):
        """Model should handle different spatial input sizes (global avg pool)."""
        model = FaceNetEmbedding(embedding_dim=256, pretrained=False)
        model.eval()
        for h, w in [(112, 112), (160, 160), (224, 224)]:
            with torch.no_grad():
                out = model(_rand([2, 3, h, w]))
            assert out.shape == (2, 256)

    def test_facenet_no_grad_inference(self):
        """No gradients should flow through the model during inference."""
        model = FaceNetEmbedding(embedding_dim=64, pretrained=False)
        model.eval()
        x = _rand([2, 3, 112, 112])
        with torch.no_grad():
            out = model(x)
        assert out.grad_fn is None

    def test_facenet_train_mode(self):
        """Model should produce gradients in training mode."""
        model = FaceNetEmbedding(embedding_dim=64, pretrained=False)
        model.train()
        x = _rand([2, 3, 112, 112])
        out = model(x)
        loss = out.sum()
        loss.backward()  # should not raise


# ---------------------------------------------------------------------------
# Gait model tests
# ---------------------------------------------------------------------------

class TestGaitModelForwardPass:
    @pytest.mark.parametrize("batch_size,seq_len", [(1, 10), (4, 30), (2, 20)])
    def test_gait_model_forward_pass(self, batch_size, seq_len):
        """GaitRecognitionModel should produce embeddings for various batch/seq sizes."""
        model = GaitRecognitionModel(embedding_dim=256)
        model.eval()
        sequence = _rand([batch_size, seq_len, 1, 128, 128])
        with torch.no_grad():
            out = model(sequence)
        assert out.shape == (batch_size, 256), f"Unexpected shape: {out.shape}"

    def test_silhouette_cnn_feature_shape(self):
        """SilhouetteCNN should output (N, feature_dim) tensors."""
        cnn = SilhouetteCNN(in_channels=1, feature_dim=256)
        cnn.eval()
        x = _rand([8, 1, 128, 128])
        with torch.no_grad():
            out = cnn(x)
        assert out.shape == (8, 256)

    def test_gait_lstm_temporal_pooling(self):
        """GaitLSTM should collapse seq_len dimension via mean pooling."""
        lstm = GaitLSTM(input_dim=256, hidden_dim=128, num_layers=1, embedding_dim=64)
        lstm.eval()
        x = _rand([4, 30, 256])  # (batch, seq_len, input_dim)
        with torch.no_grad():
            out = lstm(x)
        assert out.shape == (4, 64)

    def test_gait_model_variable_seq_len(self):
        """Model should handle different sequence lengths."""
        model = GaitRecognitionModel(embedding_dim=128)
        model.eval()
        for seq_len in [10, 20, 50]:
            x = _rand([2, seq_len, 1, 64, 64])
            with torch.no_grad():
                out = model(x)
            assert out.shape == (2, 128)


# ---------------------------------------------------------------------------
# Triplet loss tests
# ---------------------------------------------------------------------------

class TestTripletLoss:
    def test_triplet_loss_zero_when_easy(self):
        """Loss should be 0 when negative is already far enough from anchor."""
        loss_fn = TripletLoss(margin=0.2)
        # anchor == positive, negative is orthogonal → d_ap=0, d_an=sqrt(2) ≈ 1.41
        anchor   = _unit([4, 64])
        positive = anchor.clone()
        # Make negative clearly dissimilar
        negative = -anchor  # cos similarity = -1 → Euclidean distance = 2
        loss = loss_fn(anchor, positive, negative)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_triplet_loss_positive_when_hard(self):
        """Loss should be > 0 for hard negatives (negative closer than positive)."""
        loss_fn = TripletLoss(margin=0.2)
        anchor   = _unit([4, 64])
        # Positive is far from anchor
        positive = _unit([4, 64])
        # Negative is identical to anchor → distance = 0 < distance(anchor, positive)
        negative = anchor.clone()
        loss = loss_fn(anchor, positive, negative)
        assert loss.item() > 0.0

    def test_triplet_loss_gradient_flows(self):
        """Gradients should flow through the triplet loss."""
        loss_fn = TripletLoss(margin=0.2)
        anchor   = _rand([4, 64], requires_grad=True)
        positive = _rand([4, 64], requires_grad=True)
        negative = _rand([4, 64], requires_grad=True)
        loss = loss_fn(
            nn.functional.normalize(anchor, p=2, dim=1),
            nn.functional.normalize(positive, p=2, dim=1),
            nn.functional.normalize(negative, p=2, dim=1),
        )
        loss.backward()
        assert anchor.grad is not None
        assert not torch.isnan(anchor.grad).any()

    def test_gait_triplet_loss_margin(self):
        """GaitTripletLoss with large margin should give positive loss even on easy triplets."""
        loss_fn = GaitTripletLoss(margin=10.0)  # very large margin
        anchor   = _unit([4, 64])
        positive = anchor.clone()
        negative = -anchor
        loss = loss_fn(anchor, positive, negative)
        # With margin=10 and d_ap=0, d_an~2: loss = relu(0 - 2 + 10) = 8
        assert loss.item() > 0.0

    def test_gait_triplet_loss_zero(self):
        """GaitTripletLoss should be 0 when margin is satisfied."""
        loss_fn = GaitTripletLoss(margin=0.0)
        anchor   = _unit([4, 64])
        positive = anchor.clone()  # d_ap = 0
        negative = -anchor          # d_an ≈ 2
        loss = loss_fn(anchor, positive, negative)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Embedding dimensionality tests
# ---------------------------------------------------------------------------

class TestEmbeddingDimensionality:
    @pytest.mark.parametrize("embedding_dim", [64, 128, 256, 512])
    def test_embedding_dimensionality_face(self, embedding_dim):
        """FaceNetEmbedding should honour the configured embedding_dim."""
        model = FaceNetEmbedding(embedding_dim=embedding_dim, pretrained=False)
        model.eval()
        with torch.no_grad():
            out = model(_rand([2, 3, 112, 112]))
        assert out.shape[1] == embedding_dim

    @pytest.mark.parametrize("embedding_dim", [64, 128, 256])
    def test_embedding_dimensionality_gait(self, embedding_dim):
        """GaitRecognitionModel should honour the configured embedding_dim."""
        model = GaitRecognitionModel(embedding_dim=embedding_dim)
        model.eval()
        with torch.no_grad():
            out = model(_rand([2, 20, 1, 64, 64]))
        assert out.shape[1] == embedding_dim

    def test_arcface_head_output_dim(self):
        """ArcFaceHead should output (N, num_classes) logits."""
        head = ArcFaceHead(embedding_dim=512, num_classes=100)
        head.eval()
        emb = _unit([4, 512])
        with torch.no_grad():
            out = head(emb)
        assert out.shape == (4, 100)


# ---------------------------------------------------------------------------
# Embedding normalisation tests
# ---------------------------------------------------------------------------

class TestEmbeddingNormalization:
    def test_embedding_normalization_face(self):
        """FaceNetEmbedding should return L2-unit embeddings."""
        model = FaceNetEmbedding(embedding_dim=512, pretrained=False)
        model.eval()
        with torch.no_grad():
            emb = model(_rand([8, 3, 112, 112]))
        norms = emb.norm(dim=1)
        assert torch.allclose(norms, torch.ones(8), atol=1e-5), \
            f"Non-unit norms: {norms}"

    def test_embedding_normalization_gait(self):
        """GaitRecognitionModel should return L2-unit embeddings."""
        model = GaitRecognitionModel(embedding_dim=256)
        model.eval()
        with torch.no_grad():
            emb = model(_rand([4, 20, 1, 64, 64]))
        norms = emb.norm(dim=1)
        assert torch.allclose(norms, torch.ones(4), atol=1e-5), \
            f"Non-unit norms: {norms}"

    def test_normalisation_invariant_to_scale(self):
        """Embeddings should be normalised regardless of input scale."""
        model = FaceNetEmbedding(embedding_dim=128, pretrained=False)
        model.eval()
        x_small = _rand([2, 3, 112, 112]) * 0.001
        x_large = _rand([2, 3, 112, 112]) * 100.0
        with torch.no_grad():
            e_small = model(x_small)
            e_large = model(x_large)
        assert torch.allclose(e_small.norm(dim=1), torch.ones(2), atol=1e-5)
        assert torch.allclose(e_large.norm(dim=1), torch.ones(2), atol=1e-5)

    def test_cosine_similarity_of_same_embedding(self):
        """Cosine similarity between identical embeddings should be ~1."""
        model = FaceNetEmbedding(embedding_dim=256, pretrained=False)
        model.eval()
        x = _rand([1, 3, 112, 112])
        with torch.no_grad():
            e = model(x)
        cos_sim = torch.nn.functional.cosine_similarity(e, e, dim=1)
        assert cos_sim.item() == pytest.approx(1.0, abs=1e-5)

    def test_different_inputs_produce_different_embeddings(self):
        """Two different random inputs should (almost certainly) produce different embeddings."""
        model = FaceNetEmbedding(embedding_dim=512, pretrained=False)
        model.eval()
        x1 = _rand([1, 3, 112, 112])
        x2 = _rand([1, 3, 112, 112])
        with torch.no_grad():
            e1 = model(x1)
            e2 = model(x2)
        cos_sim = torch.nn.functional.cosine_similarity(e1, e2, dim=1).item()
        # For random inputs, cosine similarity should not be exactly 1
        assert cos_sim < 0.9999, \
            "Two random inputs produced identical embeddings — model may be degenerate"
