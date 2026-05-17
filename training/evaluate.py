"""evaluate.py — Comprehensive evaluation script for face/gait recognition models."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    auc,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.face.facenet_model import FaceNetEmbedding
from models.gait.gaitset_model import GaitRecognitionModel


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def load_face_model(checkpoint_path: str, embedding_dim: int, device: torch.device) -> FaceNetEmbedding:
    model = FaceNetEmbedding(embedding_dim=embedding_dim, pretrained=False)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def load_gait_model(checkpoint_path: str, embedding_dim: int, device: torch.device) -> GaitRecognitionModel:
    model = GaitRecognitionModel(embedding_dim=embedding_dim)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


# ---------------------------------------------------------------------------
# Embedding extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_embeddings(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract embeddings and labels from a dataloader.

    Returns:
        embeddings: (N, D) float32 numpy array.
        labels:     (N,)  int64 numpy array.
    """
    all_embs: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    for batch in tqdm(dataloader, desc="Extracting embeddings"):
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            inputs, labels = batch
        else:
            raise ValueError("Dataloader must yield (inputs, labels) tuples.")

        inputs = inputs.to(device)
        embs = model(inputs)
        all_embs.append(embs.cpu())
        all_labels.append(labels if isinstance(labels, torch.Tensor) else torch.tensor(labels))

    embeddings = torch.cat(all_embs, dim=0).numpy().astype(np.float32)
    labels = torch.cat(all_labels, dim=0).numpy().astype(np.int64)
    return embeddings, labels


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_pairwise_scores(
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute pairwise cosine similarities and binary match labels.

    Returns:
        scores:       (M,) array of cosine similarity scores.
        match_labels: (M,) array of 1 (genuine) / 0 (impostor).
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    normed = embeddings / norms
    sim_matrix = normed @ normed.T  # (N, N)

    n = len(labels)
    scores = []
    match_labels = []

    for i in range(n):
        for j in range(i + 1, n):
            scores.append(float(sim_matrix[i, j]))
            match_labels.append(1 if labels[i] == labels[j] else 0)

    return np.array(scores, dtype=np.float32), np.array(match_labels, dtype=np.int32)


def compute_metrics_at_threshold(
    scores: np.ndarray,
    match_labels: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """Compute FAR, FRR, accuracy, and F1 at a given threshold."""
    predictions = (scores >= threshold).astype(np.int32)

    genuine_mask  = match_labels == 1
    impostor_mask = match_labels == 0

    # FAR: impostor pairs accepted
    far = float(predictions[impostor_mask].mean()) if impostor_mask.any() else 0.0
    # FRR: genuine pairs rejected
    frr = float((1 - predictions[genuine_mask]).mean()) if genuine_mask.any() else 0.0

    acc = float((predictions == match_labels).mean())
    f1  = float(f1_score(match_labels, predictions, zero_division=0))

    return {"FAR": far, "FRR": frr, "accuracy": acc, "F1": f1}


def compute_eer(
    scores: np.ndarray,
    match_labels: np.ndarray,
) -> Tuple[float, float]:
    """Compute Equal Error Rate (EER) and the threshold at which it occurs."""
    fpr, tpr, thresholds = roc_curve(match_labels, scores)
    fnr = 1.0 - tpr
    # EER is where FAR ≈ FRR
    eer_idx = np.argmin(np.abs(fpr - fnr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_threshold = float(thresholds[eer_idx]) if len(thresholds) > eer_idx else 0.0
    return eer, eer_threshold


def compute_cmc(
    query_embeddings: np.ndarray,
    query_labels: np.ndarray,
    gallery_embeddings: np.ndarray,
    gallery_labels: np.ndarray,
    max_rank: int = 20,
) -> np.ndarray:
    """Compute Cumulative Match Characteristic (CMC) curve.

    Returns:
        cmc: (max_rank,) array where cmc[k] = probability of correct ID in top-(k+1).
    """
    norms_q = np.linalg.norm(query_embeddings, axis=1, keepdims=True) + 1e-8
    norms_g = np.linalg.norm(gallery_embeddings, axis=1, keepdims=True) + 1e-8
    q_normed = query_embeddings / norms_q
    g_normed = gallery_embeddings / norms_g

    sim = q_normed @ g_normed.T  # (n_query, n_gallery)

    num_queries = len(query_labels)
    matches = np.zeros(max_rank, dtype=np.float32)

    for i in range(num_queries):
        sorted_indices = np.argsort(-sim[i])  # descending similarity
        sorted_labels = gallery_labels[sorted_indices]
        for rank in range(min(max_rank, len(sorted_labels))):
            if sorted_labels[rank] == query_labels[i]:
                matches[rank:] += 1.0
                break

    cmc = matches / num_queries
    return cmc


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    output_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random")
    ax.set_xlabel("False Positive Rate (FAR)")
    ax.set_ylabel("True Positive Rate (1 - FRR)")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_cmc_curve(cmc: np.ndarray, output_path: str) -> None:
    ranks = np.arange(1, len(cmc) + 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(ranks, cmc, "o-", color="darkorange", lw=2)
    ax.set_xlabel("Rank")
    ax.set_ylabel("Identification Rate")
    ax.set_title("CMC Curve")
    ax.set_ylim([0, 1.05])
    ax.set_xticks(ranks)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_far_frr_curve(
    thresholds_arr: np.ndarray,
    far_arr: np.ndarray,
    frr_arr: np.ndarray,
    eer: float,
    eer_threshold: float,
    output_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(thresholds_arr, far_arr, label="FAR", color="red", lw=2)
    ax.plot(thresholds_arr, frr_arr, label="FRR", color="blue", lw=2)
    ax.axvline(eer_threshold, color="green", linestyle="--", label=f"EER={eer:.4f} @ t={eer_threshold:.3f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Rate")
    ax.set_title("FAR / FRR vs Threshold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------

def generate_html_report(
    results: Dict,
    output_dir: str,
    roc_img: str,
    cmc_img: str,
    far_frr_img: str,
) -> str:
    html_path = os.path.join(output_dir, "evaluation_report.html")
    roc_rel = os.path.basename(roc_img)
    cmc_rel = os.path.basename(cmc_img)
    ff_rel  = os.path.basename(far_frr_img)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Recognition Model Evaluation Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 1100px; margin: 30px auto; color: #333; }}
    h1   {{ color: #1a1a2e; }}
    h2   {{ color: #16213e; border-bottom: 2px solid #e94560; padding-bottom: 4px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
    th, td {{ padding: 10px 14px; border: 1px solid #ddd; text-align: left; }}
    th   {{ background: #16213e; color: #fff; }}
    tr:nth-child(even) {{ background: #f5f5f5; }}
    .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 20px 0; }}
    .metric-card {{ background: #16213e; color: #fff; padding: 14px 18px; border-radius: 8px; }}
    .metric-card .val {{ font-size: 1.8em; font-weight: bold; color: #e94560; }}
    .metric-card .lbl {{ font-size: 0.9em; margin-top: 4px; }}
    img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px; margin: 8px 0; }}
    .img-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
  </style>
</head>
<body>
  <h1>Recognition Model Evaluation Report</h1>
  <p><strong>Generated:</strong> {results.get('timestamp', 'N/A')}</p>
  <p><strong>Checkpoint:</strong> {results.get('checkpoint', 'N/A')}</p>

  <h2>Summary Metrics</h2>
  <div class="metric-grid">
    <div class="metric-card"><div class="val">{results.get('EER', 0):.4f}</div><div class="lbl">EER</div></div>
    <div class="metric-card"><div class="val">{results.get('AUC', 0):.4f}</div><div class="lbl">ROC AUC</div></div>
    <div class="metric-card"><div class="val">{results.get('accuracy', 0):.4f}</div><div class="lbl">Accuracy @ EER Threshold</div></div>
    <div class="metric-card"><div class="val">{results.get('F1', 0):.4f}</div><div class="lbl">F1 @ EER Threshold</div></div>
    <div class="metric-card"><div class="val">{results.get('Rank1', 0):.4f}</div><div class="lbl">Rank-1 CMC</div></div>
    <div class="metric-card"><div class="val">{results.get('Rank5', 0):.4f}</div><div class="lbl">Rank-5 CMC</div></div>
  </div>

  <h2>Threshold Analysis</h2>
  <table>
    <tr><th>Threshold</th><th>FAR</th><th>FRR</th><th>Accuracy</th><th>F1</th></tr>
"""
    for row in results.get("threshold_table", []):
        html += (
            f"    <tr><td>{row['threshold']:.3f}</td>"
            f"<td>{row['FAR']:.4f}</td>"
            f"<td>{row['FRR']:.4f}</td>"
            f"<td>{row['accuracy']:.4f}</td>"
            f"<td>{row['F1']:.4f}</td></tr>\n"
        )
    html += f"""  </table>

  <h2>Plots</h2>
  <div class="img-grid">
    <div><strong>ROC Curve</strong><br><img src="{roc_rel}" alt="ROC Curve"></div>
    <div><strong>CMC Curve</strong><br><img src="{cmc_rel}" alt="CMC Curve"></div>
    <div><strong>FAR / FRR Curve</strong><br><img src="{ff_rel}" alt="FAR FRR Curve"></div>
  </div>
</body>
</html>
"""
    with open(html_path, "w") as f:
        f.write(html)
    return html_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a face or gait recognition model.")
    parser.add_argument("--model-type", choices=["face", "gait"], required=True)
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint (.pth).")
    parser.add_argument("--data-dir", required=True, help="Path to test dataset root.")
    parser.add_argument("--output-dir", default="./eval_results")
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=30, help="Sequence length (gait only).")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-rank", type=int, default=20, help="Max rank for CMC curve.")
    return parser.parse_args()


def build_dataloader(args: argparse.Namespace) -> DataLoader:
    """Build a test dataloader appropriate for the model type."""
    if args.model_type == "face":
        from training.train_face import FaceDataset
        ds = FaceDataset(args.data_dir, split="test", augment=False)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True)
    else:
        from training.train_gait import SilhouetteDataset
        ds = SilhouetteDataset(args.data_dir, seq_len=args.seq_len, augment=False, split="test")
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True)


def main() -> None:
    import datetime

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load model ----
    print(f"Loading {args.model_type} model from {args.checkpoint} ...")
    if args.model_type == "face":
        model = load_face_model(args.checkpoint, args.embedding_dim, device)
    else:
        model = load_gait_model(args.checkpoint, args.embedding_dim, device)

    # ---- Dataloader ----
    loader = build_dataloader(args)

    # ---- Extract embeddings ----
    print("Extracting embeddings ...")
    embeddings, labels = extract_embeddings(model, loader, device)
    print(f"Embeddings shape: {embeddings.shape}  |  Unique labels: {len(np.unique(labels))}")

    # ---- Pairwise scores ----
    print("Computing pairwise scores ...")
    scores, match_labels = compute_pairwise_scores(embeddings, labels)

    # ---- ROC / AUC ----
    fpr, tpr, roc_thresholds = roc_curve(match_labels, scores)
    roc_auc = auc(fpr, tpr)
    print(f"ROC AUC: {roc_auc:.4f}")

    # ---- EER ----
    eer, eer_threshold = compute_eer(scores, match_labels)
    print(f"EER: {eer:.4f}  @  threshold={eer_threshold:.4f}")

    # ---- Metrics at multiple thresholds ----
    eval_thresholds = np.arange(0.0, 1.01, 0.05)
    threshold_table: List[Dict] = []
    far_arr: List[float] = []
    frr_arr: List[float] = []

    for t in eval_thresholds:
        m = compute_metrics_at_threshold(scores, match_labels, float(t))
        threshold_table.append({"threshold": float(t), **m})
        far_arr.append(m["FAR"])
        frr_arr.append(m["FRR"])

    # Metrics at EER threshold
    eer_metrics = compute_metrics_at_threshold(scores, match_labels, eer_threshold)

    # ---- CMC ----
    n = len(labels)
    half = n // 2
    query_emb, query_labels = embeddings[:half], labels[:half]
    gallery_emb, gallery_labels = embeddings[half:], labels[half:]
    cmc = compute_cmc(query_emb, query_labels, gallery_emb, gallery_labels, max_rank=args.max_rank)
    print(f"Rank-1: {cmc[0]:.4f}  |  Rank-5: {cmc[min(4, len(cmc)-1)]:.4f}")

    # ---- Plots ----
    roc_path = str(output_dir / "roc_curve.png")
    cmc_path = str(output_dir / "cmc_curve.png")
    ff_path  = str(output_dir / "far_frr_curve.png")

    plot_roc_curve(fpr, tpr, roc_auc, roc_path)
    plot_cmc_curve(cmc, cmc_path)
    plot_far_frr_curve(
        eval_thresholds, np.array(far_arr), np.array(frr_arr),
        eer, eer_threshold, ff_path,
    )
    print("Plots saved.")

    # ---- Results dict ----
    results: Dict = {
        "timestamp": datetime.datetime.now().isoformat(),
        "checkpoint": args.checkpoint,
        "model_type": args.model_type,
        "num_samples": int(len(labels)),
        "num_classes": int(len(np.unique(labels))),
        "EER": float(eer),
        "EER_threshold": float(eer_threshold),
        "AUC": float(roc_auc),
        "accuracy": float(eer_metrics["accuracy"]),
        "F1": float(eer_metrics["F1"]),
        "FAR_at_EER": float(eer_metrics["FAR"]),
        "FRR_at_EER": float(eer_metrics["FRR"]),
        "Rank1": float(cmc[0]),
        "Rank5": float(cmc[min(4, len(cmc) - 1)]),
        "CMC": cmc.tolist(),
        "threshold_table": threshold_table,
    }

    # ---- Save JSON ----
    json_path = output_dir / "evaluation_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"JSON results: {json_path}")

    # ---- Save CSV ----
    csv_path = output_dir / "threshold_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["threshold", "FAR", "FRR", "accuracy", "F1"])
        writer.writeheader()
        writer.writerows(threshold_table)
    print(f"CSV results: {csv_path}")

    # ---- HTML report ----
    html_path = generate_html_report(results, str(output_dir), roc_path, cmc_path, ff_path)
    print(f"HTML report: {html_path}")

    print("\n=== Evaluation Complete ===")
    print(f"  EER         : {eer:.4f}")
    print(f"  AUC         : {roc_auc:.4f}")
    print(f"  Accuracy    : {eer_metrics['accuracy']:.4f}")
    print(f"  F1          : {eer_metrics['F1']:.4f}")
    print(f"  Rank-1 (CMC): {cmc[0]:.4f}")


if __name__ == "__main__":
    main()
