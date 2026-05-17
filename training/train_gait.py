"""train_gait.py — Training script for the GaitRecognition (CNN + LSTM) model."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.gait.gaitset_model import GaitRecognitionModel, GaitTripletLoss


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class SilhouetteDataset(Dataset):
    """Dataset for gait silhouette sequences in CASIA-B-like directory layout.

    Expected structure::

        data_dir/
            subject_001/
                nm-01/        # walking condition (normal, bag, coat, etc.)
                    090/      # view angle (e.g. 090 degrees)
                        001.png
                        002.png
                        ...
            subject_002/
                ...

    If the flat layout ``data_dir/subject_id/*.png`` is detected it is also
    supported for simpler datasets.
    """

    def __init__(
        self,
        data_dir: str,
        seq_len: int = 30,
        image_size: int = 128,
        augment: bool = True,
        split: str = "train",
    ):
        self.data_dir = Path(data_dir)
        self.seq_len = seq_len
        self.image_size = image_size
        self.augment = augment and (split == "train")

        self.sequences: List[Tuple[List[Path], int]] = []  # (frame_paths, label)
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}

        self._scan_directory()
        if not self.sequences:
            raise RuntimeError(f"No gait sequences found in {data_dir}")

        self.class_to_sequences: Dict[int, List[int]] = defaultdict(list)
        for seq_idx, (_, label) in enumerate(self.sequences):
            self.class_to_sequences[label].append(seq_idx)

    # ------------------------------------------------------------------
    # Directory scanning helpers
    # ------------------------------------------------------------------

    def _collect_frames(self, directory: Path) -> List[Path]:
        """Collect sorted image files in a directory."""
        frames: List[Path] = []
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp"):
            frames.extend(directory.glob(ext))
        return sorted(frames)

    def _scan_directory(self) -> None:
        """Populate self.sequences with (frame_paths, label) tuples."""
        subjects = sorted(p for p in self.data_dir.iterdir() if p.is_dir())
        label_counter = 0

        for subject_dir in subjects:
            subject_id = subject_dir.name

            # Detect layout: either flat (subject/*.png) or CASIA nested
            direct_frames = self._collect_frames(subject_dir)
            if direct_frames:
                # Flat layout
                if subject_id not in self.class_to_idx:
                    self.class_to_idx[subject_id] = label_counter
                    self.idx_to_class[label_counter] = subject_id
                    label_counter += 1
                label = self.class_to_idx[subject_id]
                seq = self._build_sequences(direct_frames)
                for s in seq:
                    self.sequences.append((s, label))
            else:
                # CASIA nested: subject/condition/angle/frames
                if subject_id not in self.class_to_idx:
                    self.class_to_idx[subject_id] = label_counter
                    self.idx_to_class[label_counter] = subject_id
                    label_counter += 1
                label = self.class_to_idx[subject_id]
                for condition_dir in sorted(subject_dir.iterdir()):
                    if not condition_dir.is_dir():
                        continue
                    for angle_dir in sorted(condition_dir.iterdir()):
                        if not angle_dir.is_dir():
                            continue
                        frames = self._collect_frames(angle_dir)
                        if len(frames) >= self.seq_len:
                            seq = self._build_sequences(frames)
                            for s in seq:
                                self.sequences.append((s, label))

        self.num_classes = label_counter

    def _build_sequences(self, frames: List[Path]) -> List[List[Path]]:
        """Split a list of frames into non-overlapping windows of seq_len."""
        sequences = []
        for start in range(0, len(frames) - self.seq_len + 1, self.seq_len):
            sequences.append(frames[start : start + self.seq_len])
        return sequences

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_frame(self, path: Path) -> np.ndarray:
        """Load a silhouette image as a normalised (H, W) float32 array."""
        try:
            from PIL import Image
            img = Image.open(path).convert("L")
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
            arr = np.array(img, dtype=np.float32) / 255.0
        except Exception:
            arr = np.zeros((self.image_size, self.image_size), dtype=np.float32)
        return arr

    def _augment_sequence(self, frames: np.ndarray) -> np.ndarray:
        """Apply consistent augmentation across the sequence.

        Args:
            frames: (seq_len, H, W) numpy array.
        Returns:
            Augmented frames array of same shape.
        """
        # Random horizontal flip (applied to all frames)
        if random.random() < 0.5:
            frames = frames[:, :, ::-1].copy()

        # Random crop: crop a 112x112 patch from 128x128
        crop_size = int(self.image_size * 0.875)
        max_offset = self.image_size - crop_size
        top  = random.randint(0, max_offset)
        left = random.randint(0, max_offset)
        frames = frames[:, top:top + crop_size, left:left + crop_size]

        # Resize back to image_size
        import cv2
        resized = np.stack(
            [cv2.resize(f, (self.image_size, self.image_size)) for f in frames],
            axis=0,
        )
        return resized

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        frame_paths, label = self.sequences[idx]

        # Load frames
        frames = np.stack([self._load_frame(p) for p in frame_paths], axis=0)  # (seq_len, H, W)

        if self.augment:
            frames = self._augment_sequence(frames)

        # (seq_len, 1, H, W)
        tensor = torch.from_numpy(frames[:, np.newaxis, :, :])
        return tensor, label


class GaitTripletDataset(Dataset):
    """Yields (anchor, positive, negative) sequence triplets from SilhouetteDataset."""

    def __init__(self, gait_dataset: SilhouetteDataset):
        self.ds = gait_dataset

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor_seq, anchor_label = self.ds[idx]

        # Positive
        pos_candidates = [
            i for i in self.ds.class_to_sequences[anchor_label] if i != idx
        ]
        pos_idx = random.choice(pos_candidates) if pos_candidates else idx
        positive_seq, _ = self.ds[pos_idx]

        # Negative
        neg_label = random.choice(
            [l for l in self.ds.class_to_sequences if l != anchor_label]
        )
        neg_idx = random.choice(self.ds.class_to_sequences[neg_label])
        negative_seq, _ = self.ds[neg_idx]

        return anchor_seq, positive_seq, negative_seq


# ---------------------------------------------------------------------------
# Training / validation helpers
# ---------------------------------------------------------------------------

def train_epoch(
    model: GaitRecognitionModel,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: GaitTripletLoss,
    device: torch.device,
    writer: Optional[SummaryWriter] = None,
    global_step: int = 0,
) -> Tuple[float, int]:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for anchor, positive, negative in tqdm(dataloader, desc="Train", leave=False):
        anchor   = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        optimizer.zero_grad()
        emb_a = model(anchor)
        emb_p = model(positive)
        emb_n = model(negative)
        loss = criterion(emb_a, emb_p, emb_n)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1
        global_step += 1

        if writer is not None and global_step % 50 == 0:
            writer.add_scalar("Gait/Train/loss_step", loss.item(), global_step)

    return total_loss / max(num_batches, 1), global_step


@torch.no_grad()
def validate_epoch(
    model: GaitRecognitionModel,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()

    all_embeddings: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    for seqs, labels in tqdm(dataloader, desc="Val  ", leave=False):
        seqs = seqs.to(device)
        embs = model(seqs)
        all_embeddings.append(embs.cpu())
        all_labels.append(labels)

    embeddings = torch.cat(all_embeddings, dim=0)
    labels = torch.cat(all_labels, dim=0)

    cos_sim = torch.mm(embeddings, embeddings.t())
    cos_sim.fill_diagonal_(-1e9)

    pred_labels = labels[cos_sim.argmax(dim=1)]
    rank1_acc = (pred_labels == labels).float().mean().item()

    return {"rank1_acc": rank1_acc}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the GaitRecognition (CNN+LSTM) model."
    )
    parser.add_argument("--data-dir", required=True, help="Root data directory.")
    parser.add_argument("--output-dir", default="./checkpoints/gait")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=128)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Datasets ----
    data_root = Path(args.data_dir)
    train_ds = SilhouetteDataset(
        str(data_root / "train"), seq_len=args.seq_len,
        image_size=args.image_size, augment=True, split="train",
    )
    val_ds = SilhouetteDataset(
        str(data_root / "val"), seq_len=args.seq_len,
        image_size=args.image_size, augment=False, split="val",
    )
    print(f"Train sequences: {len(train_ds)}  |  Val sequences: {len(val_ds)}")
    print(f"Num subjects: {train_ds.num_classes}")

    triplet_ds = GaitTripletDataset(train_ds)
    train_loader = DataLoader(
        triplet_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # ---- Model ----
    model = GaitRecognitionModel(embedding_dim=args.embedding_dim).to(device)
    criterion = GaitTripletLoss(margin=0.3)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # ---- Resume ----
    start_epoch = 0
    best_rank1 = 0.0
    global_step = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_rank1 = ckpt.get("best_rank1", 0.0)
        global_step = ckpt.get("global_step", 0)
        print(f"Resumed from epoch {start_epoch - 1}")

    writer = SummaryWriter(log_dir=str(output_dir / "tb_logs"))
    patience_counter = 0

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, criterion, device, writer, global_step
        )
        scheduler.step()
        val_metrics = validate_epoch(model, val_loader, device)
        rank1 = val_metrics["rank1_acc"]

        elapsed = time.time() - t0
        print(
            f"Epoch [{epoch+1:03d}/{args.epochs}]  Loss={train_loss:.4f}  "
            f"Rank-1={rank1:.4f}  LR={scheduler.get_last_lr()[0]:.2e}  "
            f"Time={elapsed:.1f}s"
        )

        writer.add_scalar("Gait/Train/triplet_loss", train_loss, epoch)
        writer.add_scalar("Gait/Val/rank1_accuracy", rank1, epoch)

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_rank1": best_rank1,
            "global_step": global_step,
            "args": vars(args),
        }
        torch.save(ckpt, output_dir / "last.pth")

        if rank1 > best_rank1:
            best_rank1 = rank1
            torch.save(ckpt, output_dir / "best.pth")
            print(f"  -> New best model saved (Rank-1={best_rank1:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping after {epoch+1} epochs.")
                break

    writer.close()

    # ---- Final metrics ----
    best_ckpt = torch.load(output_dir / "best.pth", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final = validate_epoch(model, val_loader, device)
    print(f"\nFinal Best Rank-1: {final['rank1_acc']:.4f}")

    results = {
        "best_rank1_accuracy": final["rank1_acc"],
        "epochs_trained": epoch + 1,
        "num_classes": train_ds.num_classes,
        "seq_len": args.seq_len,
        "embedding_dim": args.embedding_dim,
    }
    with open(output_dir / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {output_dir / 'training_results.json'}")


if __name__ == "__main__":
    main()
