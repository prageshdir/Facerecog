import torch
import torch.nn as nn
import torch.nn.functional as F


class SilhouetteCNN(nn.Module):
    """CNN for extracting spatial features from a single silhouette frame."""

    def __init__(self, in_channels: int = 1, feature_dim: int = 256):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: H x W  ->  H/2 x W/2
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: H/2 x W/2  ->  H/4 x W/4
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: H/4 x W/4  ->  H/8 x W/8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 4: deeper features -> 4x4 spatial map
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Linear(256 * 4 * 4, feature_dim)
        self.bn = nn.BatchNorm1d(feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, in_channels, H, W) silhouette image tensor.
        Returns:
            (N, feature_dim) frame-level feature vector.
        """
        feat = self.features(x)
        feat = feat.view(feat.size(0), -1)
        return F.relu(self.bn(self.fc(feat)))


class GaitLSTM(nn.Module):
    """Bidirectional LSTM for temporal gait-pattern modelling."""

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        embedding_dim: int = 256,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, seq_len, input_dim) frame-level features.
        Returns:
            (N, embedding_dim) sequence embedding.
        """
        out, _ = self.lstm(x)           # (N, seq_len, hidden_dim * 2)
        pooled = out.mean(dim=1)        # temporal mean pooling
        return self.fc(pooled)


class GaitRecognitionModel(nn.Module):
    """End-to-end Gait Recognition: SilhouetteCNN + Bidirectional LSTM.

    Input: (N, seq_len, 1, H, W) silhouette sequences.
    Output: L2-normalised gait embeddings of shape (N, embedding_dim).
    """

    def __init__(
        self,
        in_channels: int = 1,
        cnn_feature_dim: int = 256,
        lstm_hidden_dim: int = 256,
        lstm_num_layers: int = 2,
        embedding_dim: int = 256,
    ):
        super().__init__()
        self.cnn = SilhouetteCNN(in_channels=in_channels, feature_dim=cnn_feature_dim)
        self.lstm = GaitLSTM(
            input_dim=cnn_feature_dim,
            hidden_dim=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            embedding_dim=embedding_dim,
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        """
        Args:
            sequence: (N, seq_len, C, H, W)
        Returns:
            (N, embedding_dim) L2-normalised gait embeddings.
        """
        batch_size, seq_len = sequence.shape[:2]
        # Merge batch and sequence dimensions for CNN
        frames = sequence.view(batch_size * seq_len, *sequence.shape[2:])
        frame_features = self.cnn(frames)                               # (N*seq_len, feature_dim)
        frame_features = frame_features.view(batch_size, seq_len, -1)  # (N, seq_len, feature_dim)
        gait_embedding = self.lstm(frame_features)                      # (N, embedding_dim)
        return F.normalize(gait_embedding, p=2, dim=1)


class GaitTripletLoss(nn.Module):
    """Triplet loss specifically tuned for gait embeddings."""

    def __init__(self, margin: float = 0.3):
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
            anchor, positive, negative: (N, D) L2-normalised embeddings.
        Returns:
            Scalar mean triplet loss.
        """
        d_ap = (anchor - positive).pow(2).sum(dim=1).sqrt()
        d_an = (anchor - negative).pow(2).sum(dim=1).sqrt()
        return F.relu(d_ap - d_an + self.margin).mean()


class GaitClassificationHead(nn.Module):
    """Auxiliary softmax classification head for identity supervision."""

    def __init__(self, embedding_dim: int = 256, num_classes: int = 124):
        super().__init__()
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.fc(embeddings)
