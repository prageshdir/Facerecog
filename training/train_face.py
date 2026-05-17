"""train_face.py — Training script for the FaceNet/ArcFace face recognition model."""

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
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm import tqdm

# Local imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.face.facenet_model import FaceNetEmbedding, TripletLoss, ArcFaceHead


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class FaceDataset(Dataset):
    """Dataset that loads face images from a directory structure.

    Expected layout::

        data_dir/
            person_A/
                img_001.jpg
                img_002.jpg
            person_B/
                img_001.jpg
    """

    MEAN = [0.5, 0.5, 0.5]
    STD  = [0.5, 0.5, 0.5]

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        image_size: int = 112,
        augment: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.augment = augment and (split == "train")

        # Build label map
        persons = sorted(
            p for p in self.data_dir.iterdir() if p.is_dir()
        )
        self.class_to_idx: Dict[str, int] = {p.name: i for i, p in enumerate(persons)}
        self.idx_to_class: Dict[int, str] = {v: k for k, v in self.class_to_idx.items()}
        self.num_classes = len(self.class_to_idx)

        # Collect (path, label) pairs
        self.samples: List[Tuple[Path, int]] = []
        for person_dir in persons:
            label = self.class_to_idx[person_dir.name]
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                for img_path in person_dir.glob(ext):
                    self.samples.append((img_path, label))

        if not self.samples:
            raise RuntimeError(f"No images found in {data_dir}")

        # Build per-class index for triplet sampling
        self.class_to_samples: Dict[int, List[int]] = defaultdict(list)
        for idx, (_, label) in enumerate(self.samples):
            self.class_to_samples[label].append(idx)

        # Transforms
        if self.augment:
            self.transform = transforms.Compose([
                transforms.Resize((image_size + 16, image_size + 16)),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                transforms.RandomRotation(degrees=15),
                transforms.RandomGrayscale(p=0.05),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.MEAN, std=self.STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.MEAN, std=self.STD),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), label


class FaceTripletDataset(Dataset):
    """Wraps FaceDataset to yield (anchor, positive, negative) triplets."""

    def __init__(self, face_dataset: FaceDataset):
        self.ds = face_dataset

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor_img, anchor_label = self.ds[idx]

        # Positive: different sample of same class
        pos_candidates = [
            i for i in self.ds.class_to_samples[anchor_label] if i != idx
        ]
        if pos_candidates:
            pos_idx = random.choice(pos_candidates)
        else:
            pos_idx = idx  # fallback (only one sample for this class)
        positive_img, _ = self.ds[pos_idx]

        # Negative: random sample from a different class
        neg_label = random.choice(
            [l for l in self.ds.class_to_samples if l != anchor_label]
        )
        neg_idx = random.choice(self.ds.class_to_samples[neg_label])
        negative_img, _ = self.ds[neg_idx]

        return anchor_img, positive_img, negative_img


# ---------------------------------------------------------------------------
# Training / validation helpers
# ---------------------------------------------------------------------------

def train_epoch(
    model: nn.Module,
    arcface: Optional[nn.Module],
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion_triplet: TripletLoss,
    criterion_ce: Optional[nn.CrossEntropyLoss],
    device: torch.device,
    use_triplet: bool = True,
    use_arcface: bool = False,
    writer: Optional[SummaryWriter] = None,
    global_step: int = 0,
) -> Tuple[float, int]:
    """Run one training epoch.

    Returns:
        (mean_loss, updated_global_step)
    """
    model.train()
    if arcface is not None:
        arcface.train()

    total_loss = 0.0
    num_batches = 0

    for batch in tqdm(dataloader, desc="Train", leave=False):
        optimizer.zero_grad()

        if use_triplet:
            anchor, positive, negative = [t.to(device) for t in batch]
            emb_a = model(anchor)
            emb_p = model(positive)
            emb_n = model(negative)
            loss = criterion_triplet(emb_a, emb_p, emb_n)
        else:
            imgs, labels = batch[0].to(device), batch[1].to(device)
            if use_arcface and arcface is not None and criterion_ce is not None:
                embeddings = model(imgs)
                logits = arcface(embeddings, labels)
                loss = criterion_ce(logits, labels)
            else:
                embeddings = model(imgs)
                loss = torch.tensor(0.0, device=device)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1
        global_step += 1

        if writer is not None and global_step % 50 == 0:
            writer.add_scalar("Train/loss_step", loss.item(), global_step)

    mean_loss = total_loss / max(num_batches, 1)
    return mean_loss, global_step


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> Dict[str, float]:
    """Validate by computing rank-1 accuracy on the validation split."""
    model.eval()

    all_embeddings: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    for imgs, labels in tqdm(dataloader, desc="Val  ", leave=False):
        imgs = imgs.to(device)
        embs = model(imgs)
        all_embeddings.append(embs.cpu())
        all_labels.append(labels)

    embeddings = torch.cat(all_embeddings, dim=0)   # (N, D)
    labels = torch.cat(all_labels, dim=0)            # (N,)

    # Compute pairwise cosine distance matrix
    # cos_sim: (N, N)
    cos_sim = torch.mm(embeddings, embeddings.t())
    # Exclude self-matching by setting diagonal to -inf
    cos_sim.fill_diagonal_(-1e9)

    # Rank-1 retrieval accuracy
    pred_labels = labels[cos_sim.argmax(dim=1)]
    rank1_acc = (pred_labels == labels).float().mean().item()

    # FAR / FRR at a fixed threshold
    far, frr = calculate_far_frr(embeddings.numpy(), labels.numpy(), threshold=0.5)

    return {"rank1_acc": rank1_acc, "FAR": far, "FRR": frr}


def calculate_far_frr(
    embeddings: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[float, float]:
    """Compute False Accept Rate (FAR) and False Reject Rate (FRR).

    Args:
        embeddings: (N, D) numpy array of L2-normalised embeddings.
        labels:     (N,)  integer class labels.
        threshold:  cosine similarity threshold for a positive match.

    Returns:
        (FAR, FRR) as fractions in [0, 1].
    """
    n = len(labels)
    # Cosine similarity matrix
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    normed = embeddings / norms
    sim_matrix = normed @ normed.T  # (N, N)

    genuine_scores: List[float] = []
    impostor_scores: List[float] = []

    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if labels[i] == labels[j]:
                genuine_scores.append(score)
            else:
                impostor_scores.append(score)

    genuine_scores_np = np.array(genuine_scores)
    impostor_scores_np = np.array(impostor_scores)

    # FAR: fraction of impostor pairs accepted (score >= threshold)
    far = float(np.mean(impostor_scores_np >= threshold)) if len(impostor_scores_np) > 0 else 0.0
    # FRR: fraction of genuine pairs rejected (score < threshold)
    frr = float(np.mean(genuine_scores_np < threshold)) if len(genuine_scores_np) > 0 else 0.0

    return far, frr


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the FaceNet/ArcFace face recognition model."
    )
    parser.add_argument("--data-dir", required=True, help="Root data directory.")
    parser.add_argument("--output-dir", default="./checkpoints/face", help="Output dir for checkpoints.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--num-classes", type=int, default=None,
                        help="Override number of classes (inferred from data if not set).")
    parser.add_argument("--pretrained", action="store_true", default=True,
                        help="Use ImageNet-pretrained backbone.")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from.")
    parser.add_argument("--use-arcface", action="store_true", default=False,
                        help="Add ArcFace head alongside triplet loss.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=10,
                        help="Early-stopping patience (epochs).")
    parser.add_argument("--image-size", type=int, default=112)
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
    train_ds = FaceDataset(str(data_root / "train"), split="train", image_size=args.image_size, augment=True)
    val_ds   = FaceDataset(str(data_root / "val"),   split="val",   image_size=args.image_size, augment=False)

    num_classes = args.num_classes if args.num_classes else train_ds.num_classes
    print(f"Num classes: {num_classes}  |  Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    triplet_train_ds = FaceTripletDataset(train_ds)
    triplet_loader = DataLoader(
        triplet_train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    # Also a plain classification loader for ArcFace
    cls_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # ---- Model ----
    model = FaceNetEmbedding(
        embedding_dim=args.embedding_dim,
        pretrained=args.pretrained,
    ).to(device)

    arcface: Optional[ArcFaceHead] = None
    if args.use_arcface:
        arcface = ArcFaceHead(
            embedding_dim=args.embedding_dim,
            num_classes=num_classes,
        ).to(device)

    # ---- Loss & optimiser ----
    criterion_triplet = TripletLoss(margin=0.2)
    criterion_ce = nn.CrossEntropyLoss()

    params = list(model.parameters())
    if arcface is not None:
        params += list(arcface.parameters())
    optimizer = optim.Adam(params, lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ---- Resume ----
    start_epoch = 0
    best_rank1 = 0.0
    global_step = 0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_rank1 = checkpoint.get("best_rank1", 0.0)
        global_step = checkpoint.get("global_step", 0)
        print(f"Resumed from epoch {start_epoch - 1}")

    # ---- TensorBoard ----
    writer = SummaryWriter(log_dir=str(output_dir / "tb_logs"))

    # ---- Training loop ----
    patience_counter = 0

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        # Triplet loss phase
        train_loss, global_step = train_epoch(
            model=model,
            arcface=arcface,
            dataloader=triplet_loader,
            optimizer=optimizer,
            criterion_triplet=criterion_triplet,
            criterion_ce=criterion_ce,
            device=device,
            use_triplet=True,
            use_arcface=False,
            writer=writer,
            global_step=global_step,
        )

        # ArcFace classification phase (optional)
        if args.use_arcface and arcface is not None:
            arcface_loss, global_step = train_epoch(
                model=model,
                arcface=arcface,
                dataloader=cls_loader,
                optimizer=optimizer,
                criterion_triplet=criterion_triplet,
                criterion_ce=criterion_ce,
                device=device,
                use_triplet=False,
                use_arcface=True,
                writer=writer,
                global_step=global_step,
            )
        else:
            arcface_loss = 0.0

        scheduler.step()

        # Validation
        val_metrics = validate_epoch(model, val_loader, device, num_classes)
        rank1 = val_metrics["rank1_acc"]

        elapsed = time.time() - epoch_start
        print(
            f"Epoch [{epoch+1:03d}/{args.epochs}] "
            f"TripletLoss={train_loss:.4f}  ArcLoss={arcface_loss:.4f}  "
            f"Rank-1={rank1:.4f}  FAR={val_metrics['FAR']:.4f}  FRR={val_metrics['FRR']:.4f}  "
            f"LR={scheduler.get_last_lr()[0]:.2e}  Time={elapsed:.1f}s"
        )

        # TensorBoard
        writer.add_scalar("Train/triplet_loss", train_loss, epoch)
        writer.add_scalar("Val/rank1_accuracy", rank1, epoch)
        writer.add_scalar("Val/FAR", val_metrics["FAR"], epoch)
        writer.add_scalar("Val/FRR", val_metrics["FRR"], epoch)
        writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

        # Checkpoint
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_rank1": best_rank1,
            "global_step": global_step,
            "args": vars(args),
        }
        if arcface is not None:
            checkpoint["arcface_state_dict"] = arcface.state_dict()

        torch.save(checkpoint, output_dir / "last.pth")

        if rank1 > best_rank1:
            best_rank1 = rank1
            torch.save(checkpoint, output_dir / "best.pth")
            print(f"  -> New best model saved (Rank-1={best_rank1:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping triggered after {epoch+1} epochs.")
                break

    writer.close()

    # ---- Final evaluation on val set ----
    print("\n=== Final Evaluation ===")
    best_ckpt = torch.load(output_dir / "best.pth", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final_metrics = validate_epoch(model, val_loader, device, num_classes)
    print(f"Best Rank-1 Accuracy : {final_metrics['rank1_acc']:.4f}")
    print(f"FAR @ threshold=0.5  : {final_metrics['FAR']:.4f}")
    print(f"FRR @ threshold=0.5  : {final_metrics['FRR']:.4f}")

    results = {
        "best_rank1_accuracy": final_metrics["rank1_acc"],
        "FAR": final_metrics["FAR"],
        "FRR": final_metrics["FRR"],
        "epochs_trained": epoch + 1,
        "num_classes": num_classes,
        "embedding_dim": args.embedding_dim,
    }
    with open(output_dir / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_dir / 'training_results.json'}")


if __name__ == "__main__":
    main()
