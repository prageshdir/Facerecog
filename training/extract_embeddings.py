"""extract_embeddings.py — Extract and persist embeddings for an entire identity database."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.face.facenet_model import FaceNetEmbedding
from models.gait.gaitset_model import GaitRecognitionModel


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class FaceEmbeddingDataset(Dataset):
    """Loads face images for embedding extraction.

    Layout::

        data_dir/
            person_A/
                img001.jpg
    """

    MEAN = [0.5, 0.5, 0.5]
    STD  = [0.5, 0.5, 0.5]

    def __init__(self, data_dir: str, image_size: int = 112):
        self.data_dir = Path(data_dir)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.MEAN, std=self.STD),
        ])

        self.samples: List[Tuple[Path, str]] = []  # (path, person_id)
        for person_dir in sorted(p for p in self.data_dir.iterdir() if p.is_dir()):
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                for img_path in person_dir.glob(ext):
                    self.samples.append((img_path, person_dir.name))

        if not self.samples:
            raise RuntimeError(f"No images found in {data_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        img_path, person_id = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img), person_id


class GaitEmbeddingDataset(Dataset):
    """Loads gait silhouette sequences for embedding extraction."""

    def __init__(self, data_dir: str, seq_len: int = 30, image_size: int = 128):
        self.data_dir  = Path(data_dir)
        self.seq_len   = seq_len
        self.image_size = image_size

        self.sequences: List[Tuple[List[Path], str]] = []  # (frame_paths, person_id)
        for person_dir in sorted(p for p in self.data_dir.iterdir() if p.is_dir()):
            frames: List[Path] = []
            for ext in ("*.png", "*.jpg"):
                frames.extend(person_dir.rglob(ext))
            frames = sorted(frames)
            if len(frames) >= seq_len:
                for start in range(0, len(frames) - seq_len + 1, seq_len):
                    self.sequences.append(
                        (frames[start : start + seq_len], person_dir.name)
                    )

    def __len__(self) -> int:
        return len(self.sequences)

    def _load_frame(self, path: Path) -> np.ndarray:
        try:
            img = Image.open(path).convert("L")
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
            return np.array(img, dtype=np.float32) / 255.0
        except Exception:
            return np.zeros((self.image_size, self.image_size), dtype=np.float32)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        frame_paths, person_id = self.sequences[idx]
        frames = np.stack([self._load_frame(p) for p in frame_paths], axis=0)
        # (seq_len, 1, H, W)
        tensor = torch.from_numpy(frames[:, np.newaxis, :, :])
        return tensor, person_id


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_face_embeddings(
    model: FaceNetEmbedding,
    dataloader: DataLoader,
    device: torch.device,
    aggregate: str = "mean",
) -> Dict[str, np.ndarray]:
    """Extract and aggregate face embeddings per person.

    Args:
        model:      Loaded FaceNetEmbedding model in eval mode.
        dataloader: DataLoader yielding (tensor, person_id) pairs.
        device:     Torch device.
        aggregate:  How to combine multiple embeddings per person:
                    "mean" or "first".

    Returns:
        Dict mapping person_id → (D,) float32 numpy embedding.
    """
    model.eval()
    person_embeddings: Dict[str, List[np.ndarray]] = {}

    for imgs, person_ids in tqdm(dataloader, desc="Extracting face embeddings"):
        imgs = imgs.to(device)
        embs = model(imgs).cpu().numpy()  # (B, D)
        for emb, pid in zip(embs, person_ids):
            if pid not in person_embeddings:
                person_embeddings[pid] = []
            person_embeddings[pid].append(emb)

    # Aggregate
    aggregated: Dict[str, np.ndarray] = {}
    for pid, embs in person_embeddings.items():
        stack = np.stack(embs, axis=0)
        if aggregate == "mean":
            agg = stack.mean(axis=0)
            norm = np.linalg.norm(agg) + 1e-8
            aggregated[pid] = (agg / norm).astype(np.float32)
        else:
            aggregated[pid] = embs[0].astype(np.float32)

    return aggregated


@torch.no_grad()
def extract_gait_embeddings(
    model: GaitRecognitionModel,
    dataloader: DataLoader,
    device: torch.device,
    aggregate: str = "mean",
) -> Dict[str, np.ndarray]:
    """Extract and aggregate gait embeddings per person."""
    model.eval()
    person_embeddings: Dict[str, List[np.ndarray]] = {}

    for seqs, person_ids in tqdm(dataloader, desc="Extracting gait embeddings"):
        seqs = seqs.to(device)
        embs = model(seqs).cpu().numpy()
        for emb, pid in zip(embs, person_ids):
            if pid not in person_embeddings:
                person_embeddings[pid] = []
            person_embeddings[pid].append(emb)

    aggregated: Dict[str, np.ndarray] = {}
    for pid, embs in person_embeddings.items():
        stack = np.stack(embs, axis=0)
        if aggregate == "mean":
            agg = stack.mean(axis=0)
            norm = np.linalg.norm(agg) + 1e-8
            aggregated[pid] = (agg / norm).astype(np.float32)
        else:
            aggregated[pid] = embs[0].astype(np.float32)

    return aggregated


# ---------------------------------------------------------------------------
# Save / load embeddings
# ---------------------------------------------------------------------------

def save_embeddings(
    embeddings: Dict[str, np.ndarray],
    output_dir: str,
    embedding_type: str = "face",
) -> None:
    """Save embeddings to disk.

    Creates:
    - ``<output_dir>/<embedding_type>_embeddings.npy``   — (N, D) matrix.
    - ``<output_dir>/<embedding_type>_ids.json``          — list of person IDs.
    - ``<output_dir>/<embedding_type>/<person_id>.npy``  — per-person file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Individual per-person files
    per_person_dir = output_dir / embedding_type
    per_person_dir.mkdir(exist_ok=True)
    for person_id, emb in embeddings.items():
        np.save(per_person_dir / f"{person_id}.npy", emb)

    # Matrix + ID list
    person_ids = sorted(embeddings.keys())
    matrix = np.stack([embeddings[pid] for pid in person_ids], axis=0)
    np.save(output_dir / f"{embedding_type}_embeddings.npy", matrix)
    with open(output_dir / f"{embedding_type}_ids.json", "w") as f:
        json.dump(person_ids, f, indent=2)

    print(
        f"Saved {len(person_ids)} {embedding_type} embeddings "
        f"to {output_dir}  (shape: {matrix.shape})"
    )


def load_embeddings(output_dir: str, embedding_type: str = "face") -> Dict[str, np.ndarray]:
    """Load embeddings saved by :func:`save_embeddings`.

    Returns:
        Dict mapping person_id → (D,) numpy embedding.
    """
    output_dir = Path(output_dir)
    ids_path   = output_dir / f"{embedding_type}_ids.json"
    matrix_path = output_dir / f"{embedding_type}_embeddings.npy"

    if not ids_path.exists() or not matrix_path.exists():
        raise FileNotFoundError(
            f"Embedding files not found in {output_dir} for type '{embedding_type}'"
        )

    with open(ids_path) as f:
        person_ids: List[str] = json.load(f)
    matrix = np.load(matrix_path)

    return {pid: matrix[i] for i, pid in enumerate(person_ids)}


# ---------------------------------------------------------------------------
# API update
# ---------------------------------------------------------------------------

def update_database_via_api(
    embeddings: Dict[str, np.ndarray],
    api_base_url: str,
    embedding_type: str = "face",
    api_token: Optional[str] = None,
    batch_size: int = 50,
    timeout: int = 30,
) -> Dict:
    """Push updated embeddings to the backend REST API.

    Expects endpoint: ``POST /api/persons/{person_id}/embeddings`` with body::

        {
            "embedding_type": "face" | "gait",
            "embedding": [float, ...]
        }

    Args:
        embeddings:      Dict of person_id → embedding array.
        api_base_url:    Base URL of the backend API (e.g. "http://localhost:8000").
        embedding_type:  "face" or "gait".
        api_token:       Bearer token for authentication.
        batch_size:      Number of updates per batch (for progress tracking).
        timeout:         Request timeout in seconds.

    Returns:
        Dictionary with success_count, failure_count, failed_ids.
    """
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"

    success_count = 0
    failure_count = 0
    failed_ids: List[str] = []

    person_ids = list(embeddings.keys())
    total = len(person_ids)

    with tqdm(total=total, desc=f"Updating {embedding_type} embeddings via API") as pbar:
        for i in range(0, total, batch_size):
            batch = person_ids[i : i + batch_size]
            for person_id in batch:
                emb = embeddings[person_id]
                payload = {
                    "embedding_type": embedding_type,
                    "embedding": emb.tolist(),
                }
                url = f"{api_base_url.rstrip('/')}/api/persons/{person_id}/embeddings"
                try:
                    response = requests.post(url, json=payload, headers=headers, timeout=timeout)
                    if response.status_code in (200, 201):
                        success_count += 1
                    else:
                        failure_count += 1
                        failed_ids.append(person_id)
                except requests.RequestException as exc:
                    failure_count += 1
                    failed_ids.append(person_id)
                pbar.update(1)

    result = {
        "total": total,
        "success_count": success_count,
        "failure_count": failure_count,
        "failed_ids": failed_ids,
    }
    print(f"API update complete: {success_count}/{total} succeeded.")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract and save face/gait embeddings for the identity database."
    )
    parser.add_argument("--model-type",    choices=["face", "gait"], required=True)
    parser.add_argument("--checkpoint",    required=True, help="Path to model checkpoint.")
    parser.add_argument("--data-dir",      required=True, help="Dataset root directory.")
    parser.add_argument("--output-dir",    default="./embeddings", help="Where to save outputs.")
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--batch-size",    type=int, default=64)
    parser.add_argument("--seq-len",       type=int, default=30, help="Gait sequence length.")
    parser.add_argument("--num-workers",   type=int, default=4)
    parser.add_argument("--aggregate",     choices=["mean", "first"], default="mean",
                        help="How to aggregate multiple embeddings per person.")
    parser.add_argument("--api-url",       default=None,
                        help="If set, push embeddings to this backend API base URL.")
    parser.add_argument("--api-token",     default=None, help="Bearer token for API auth.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load model ----
    print(f"Loading {args.model_type} model from {args.checkpoint} ...")
    if args.model_type == "face":
        model = FaceNetEmbedding(embedding_dim=args.embedding_dim, pretrained=False)
        ckpt  = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        model.to(device).eval()

        dataset = FaceEmbeddingDataset(args.data_dir)
        loader  = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        embeddings = extract_face_embeddings(model, loader, device, args.aggregate)

    else:
        model = GaitRecognitionModel(embedding_dim=args.embedding_dim)
        ckpt  = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        model.to(device).eval()

        dataset = GaitEmbeddingDataset(args.data_dir, seq_len=args.seq_len)
        loader  = DataLoader(
            dataset, batch_size=args.batch_size // 4, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        embeddings = extract_gait_embeddings(model, loader, device, args.aggregate)

    print(f"Extracted embeddings for {len(embeddings)} persons.")

    # ---- Save ----
    save_embeddings(embeddings, str(output_dir), embedding_type=args.model_type)

    # ---- API update (optional) ----
    if args.api_url:
        api_result = update_database_via_api(
            embeddings,
            api_base_url=args.api_url,
            embedding_type=args.model_type,
            api_token=args.api_token,
        )
        api_result_path = output_dir / f"{args.model_type}_api_update_result.json"
        with open(api_result_path, "w") as f:
            json.dump(api_result, f, indent=2)
        print(f"API result saved to {api_result_path}")

    print("Done.")


if __name__ == "__main__":
    main()
