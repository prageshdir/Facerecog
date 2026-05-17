import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FaceNetEmbedding(nn.Module):
    """InceptionResnetV1-inspired face embedding model using ResNet50 backbone."""

    def __init__(self, embedding_dim: int = 512, pretrained: bool = True):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        # Remove the final average-pool and fully-connected layers
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 3, H, W) RGB images, values in [0, 1] or normalised.
        Returns:
            L2-normalised embeddings of shape (N, embedding_dim).
        """
        features = self.backbone(x)  # (N, 2048, 1, 1)
        embeddings = self.embedding(features)  # (N, embedding_dim)
        return F.normalize(embeddings, p=2, dim=1)


class TripletLoss(nn.Module):
    """Online triplet loss with semi-hard mining support."""

    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = margin

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            anchor:   (N, D) L2-normalised anchor embeddings.
            positive: (N, D) L2-normalised positive embeddings.
            negative: (N, D) L2-normalised negative embeddings.
        Returns:
            Scalar mean triplet loss.
        """
        d_ap = F.pairwise_distance(anchor, positive, p=2)
        d_an = F.pairwise_distance(anchor, negative, p=2)
        losses = F.relu(d_ap - d_an + self.margin)
        return losses.mean()


class ArcFaceHead(nn.Module):
    """ArcFace additive angular margin classification head for face recognition.

    Reference: Deng et al., "ArcFace: Additive Angular Margin Loss for Deep
    Face Recognition", CVPR 2019.
    """

    def __init__(
        self,
        embedding_dim: int = 512,
        num_classes: int = 1000,
        scale: float = 64.0,
        margin: float = 0.5,
    ):
        super().__init__()
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (N, embedding_dim) L2-normalised face embeddings.
            labels:     (N,) long tensor of class indices (required during training).
        Returns:
            Scaled logits of shape (N, num_classes).
        """
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight))
        if labels is None:
            return cosine * self.scale

        theta = torch.acos(torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7))
        target_logit = torch.cos(theta + self.margin)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        output = one_hot * target_logit + (1.0 - one_hot) * cosine
        return output * self.scale


class FaceRecognitionModel(nn.Module):
    """Full face-recognition model: embedding backbone + ArcFace head."""

    def __init__(
        self,
        embedding_dim: int = 512,
        num_classes: int = 1000,
        pretrained: bool = True,
        scale: float = 64.0,
        margin: float = 0.5,
    ):
        super().__init__()
        self.embedding_model = FaceNetEmbedding(
            embedding_dim=embedding_dim, pretrained=pretrained
        )
        self.arcface_head = ArcFaceHead(
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            scale=scale,
            margin=margin,
        )

    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised embeddings (inference)."""
        return self.embedding_model(x)

    def forward(
        self, x: torch.Tensor, labels: torch.Tensor | None = None
    ) -> torch.Tensor:
        embeddings = self.embedding_model(x)
        return self.arcface_head(embeddings, labels)
