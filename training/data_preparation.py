"""data_preparation.py — Dataset preparation utilities for face and gait recognition."""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm


# ---------------------------------------------------------------------------
# LFW dataset preparation
# ---------------------------------------------------------------------------

def prepare_lfw_dataset(data_dir: str, output_dir: str) -> Dict:
    """Prepare the LFW (Labeled Faces in the Wild) dataset for training.

    Expects the standard LFW layout::

        data_dir/
            lfw/
                Aaron_Eckhart/
                    Aaron_Eckhart_0001.jpg
                ...

    Or a flat directory of labelled images with names like ``name_NNNN.jpg``.

    Args:
        data_dir:   Root directory of the raw LFW data.
        output_dir: Destination directory.  Will be populated with
                    ``train/``, ``val/``, ``test/`` sub-directories.

    Returns:
        Statistics dictionary.
    """
    data_dir   = Path(data_dir)
    output_dir = Path(output_dir)

    # Detect layout
    lfw_root = data_dir / "lfw" if (data_dir / "lfw").is_dir() else data_dir

    person_dirs = sorted(p for p in lfw_root.iterdir() if p.is_dir())
    if not person_dirs:
        raise RuntimeError(f"No person directories found in {lfw_root}")

    # Filter: keep only persons with >= 2 images (needed for verification)
    filtered = []
    for pd in person_dirs:
        images = list(pd.glob("*.jpg")) + list(pd.glob("*.png"))
        if len(images) >= 2:
            filtered.append((pd, images))

    print(f"LFW: {len(filtered)} persons with ≥2 images")

    # Copy to output_dir/all/<person>/<img>
    all_dir = output_dir / "all"
    all_dir.mkdir(parents=True, exist_ok=True)

    total_images = 0
    for person_dir, images in tqdm(filtered, desc="Copying LFW"):
        dest = all_dir / person_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        for img_path in images:
            shutil.copy2(img_path, dest / img_path.name)
            total_images += 1

    stats = split_dataset(str(all_dir), train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
                          output_dir=str(output_dir))
    stats["source"] = "LFW"
    stats["total_persons"] = len(filtered)
    stats["total_images"] = total_images
    return stats


# ---------------------------------------------------------------------------
# CASIA-B dataset preparation
# ---------------------------------------------------------------------------

def prepare_casia_dataset(data_dir: str, output_dir: str) -> Dict:
    """Prepare the CASIA-B gait dataset for training.

    Expected CASIA-B structure::

        data_dir/
            001/
                nm-01/
                    090/
                        001-nm-01-090-001.png
                        ...

    Args:
        data_dir:   Path to raw CASIA-B data.
        output_dir: Destination directory.

    Returns:
        Statistics dictionary.
    """
    data_dir   = Path(data_dir)
    output_dir = Path(output_dir)

    all_dir = output_dir / "all"
    all_dir.mkdir(parents=True, exist_ok=True)

    subject_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if not subject_dirs:
        raise RuntimeError(f"No subject directories found in {data_dir}")

    total_sequences = 0
    for subject_dir in tqdm(subject_dirs, desc="Copying CASIA-B"):
        subject_id = subject_dir.name
        dest_subject = all_dir / subject_id
        dest_subject.mkdir(exist_ok=True)

        for condition_dir in sorted(subject_dir.iterdir()):
            if not condition_dir.is_dir():
                continue
            for angle_dir in sorted(condition_dir.iterdir()):
                if not angle_dir.is_dir():
                    continue
                frames = sorted(
                    list(angle_dir.glob("*.png")) + list(angle_dir.glob("*.jpg"))
                )
                if not frames:
                    continue
                # Destination: subject/condition_angle/
                seq_name = f"{condition_dir.name}_{angle_dir.name}"
                dest_seq = dest_subject / seq_name
                dest_seq.mkdir(exist_ok=True)
                for f in frames:
                    shutil.copy2(f, dest_seq / f.name)
                total_sequences += 1

    stats = split_dataset(str(all_dir), train_ratio=0.7, val_ratio=0.15, test_ratio=0.15,
                          output_dir=str(output_dir))
    stats["source"] = "CASIA-B"
    stats["total_subjects"] = len(subject_dirs)
    stats["total_sequences"] = total_sequences
    return stats


# ---------------------------------------------------------------------------
# Silhouette extraction from video
# ---------------------------------------------------------------------------

def extract_silhouettes_from_video(
    video_path: str,
    output_dir: str,
    min_contour_area: int = 500,
    output_size: Tuple[int, int] = (128, 128),
) -> Dict:
    """Extract binary person silhouettes from a video using MOG2 background subtraction.

    Args:
        video_path:       Input video file.
        output_dir:       Directory to save silhouette PNG images.
        min_contour_area: Minimum contour area to consider (filters noise).
        output_size:      (width, height) of output silhouette images.

    Returns:
        Statistics dictionary with total_frames, saved_frames, fps, duration.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / fps if fps > 0 else 0.0

    # MOG2 background subtractor
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=200, varThreshold=50, detectShadows=True
    )

    # Morphological kernels
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    saved = 0
    frame_idx = 0

    with tqdm(total=total_frames, desc="Extracting silhouettes") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            fg_mask = bg_subtractor.apply(frame)
            # Threshold to remove shadows (grey pixels → 0)
            _, fg_binary = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

            # Morphological cleanup
            opened  = cv2.morphologyEx(fg_binary, cv2.MORPH_OPEN,  kernel_open)
            closed  = cv2.morphologyEx(opened,    cv2.MORPH_CLOSE, kernel_close)
            dilated = cv2.dilate(closed, kernel_dilate, iterations=1)

            # Find contours → keep largest (assumed to be the person)
            contours, _ = cv2.findContours(
                dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            silhouette = np.zeros(dilated.shape, dtype=np.uint8)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest) >= min_contour_area:
                    cv2.drawContours(silhouette, [largest], -1, 255, thickness=cv2.FILLED)

            # Resize
            sil_resized = cv2.resize(
                silhouette, output_size, interpolation=cv2.INTER_NEAREST
            )

            out_path = output_dir / f"sil_{frame_idx:06d}.png"
            cv2.imwrite(str(out_path), sil_resized)
            saved += 1
            frame_idx += 1
            pbar.update(1)

    cap.release()

    return {
        "video_path":    str(video_path),
        "output_dir":    str(output_dir),
        "total_frames":  total_frames,
        "saved_frames":  saved,
        "fps":           fps,
        "duration_sec":  duration,
    }


# ---------------------------------------------------------------------------
# Dataset augmentation
# ---------------------------------------------------------------------------

def augment_dataset(
    data_dir: str,
    augment_count: int = 5,
    output_dir: Optional[str] = None,
) -> Dict:
    """Augment an image dataset by creating ``augment_count`` variants per image.

    Args:
        data_dir:      Source directory (class sub-directories expected).
        augment_count: Number of augmented copies to create per original image.
        output_dir:    Destination dir.  Defaults to ``data_dir`` (in-place).

    Returns:
        Statistics dictionary.
    """
    data_dir   = Path(data_dir)
    output_dir = Path(output_dir) if output_dir else data_dir

    augmentation_ops = [
        lambda img: img.transpose(Image.FLIP_LEFT_RIGHT),
        lambda img: img.rotate(random.uniform(-15, 15), resample=Image.BILINEAR, expand=False),
        lambda img: ImageEnhance.Brightness(img).enhance(random.uniform(0.7, 1.3)),
        lambda img: ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.3)),
        lambda img: img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5))),
        lambda img: _random_crop(img, crop_ratio=0.85),
    ]

    total_created = 0
    person_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())

    for person_dir in tqdm(person_dirs, desc="Augmenting"):
        dest_dir = output_dir / person_dir.name
        dest_dir.mkdir(parents=True, exist_ok=True)

        images = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            images.extend(person_dir.glob(ext))

        for img_path in images:
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception:
                continue

            # Copy original if output differs from source
            if output_dir != data_dir:
                shutil.copy2(img_path, dest_dir / img_path.name)

            for i in range(augment_count):
                ops = random.sample(augmentation_ops, k=random.randint(1, 3))
                aug_img = img.copy()
                for op in ops:
                    try:
                        aug_img = op(aug_img)
                    except Exception:
                        pass
                stem = img_path.stem
                out_name = f"{stem}_aug{i:02d}.jpg"
                aug_img.save(dest_dir / out_name, quality=90)
                total_created += 1

    return {
        "source_dir": str(data_dir),
        "output_dir": str(output_dir),
        "augment_count_per_image": augment_count,
        "total_augmented_images": total_created,
    }


def _random_crop(img: Image.Image, crop_ratio: float = 0.85) -> Image.Image:
    w, h   = img.size
    new_w  = int(w * crop_ratio)
    new_h  = int(h * crop_ratio)
    left   = random.randint(0, w - new_w)
    top    = random.randint(0, h - new_h)
    cropped = img.crop((left, top, left + new_w, top + new_h))
    return cropped.resize((w, h), Image.BILINEAR)


# ---------------------------------------------------------------------------
# Train / val / test split
# ---------------------------------------------------------------------------

def split_dataset(
    data_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    output_dir: Optional[str] = None,
    seed: int = 42,
) -> Dict:
    """Split a dataset of class sub-directories into train/val/test.

    Copies (does not move) files into ``output_dir/{train,val,test}/class/``.

    Args:
        data_dir:    Root directory with class sub-directories.
        train_ratio: Fraction of each class assigned to training.
        val_ratio:   Fraction assigned to validation.
        test_ratio:  Fraction assigned to test.
        output_dir:  Destination root (defaults to parent of data_dir).
        seed:        Random seed for reproducibility.

    Returns:
        Dictionary with split counts per split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    data_dir   = Path(data_dir)
    output_dir = Path(output_dir) if output_dir else data_dir.parent
    random.seed(seed)

    counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    person_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())

    for person_dir in tqdm(person_dirs, desc="Splitting dataset"):
        images: List[Path] = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            images.extend(person_dir.glob(ext))
        images = sorted(images)
        random.shuffle(images)

        n = len(images)
        n_train = max(1, int(n * train_ratio))
        n_val   = max(0, int(n * val_ratio))
        # Remaining go to test
        splits = {
            "train": images[:n_train],
            "val":   images[n_train : n_train + n_val],
            "test":  images[n_train + n_val :],
        }

        for split_name, split_images in splits.items():
            dest = output_dir / split_name / person_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for img_path in split_images:
                shutil.copy2(img_path, dest / img_path.name)
                counts[split_name] += 1

    return {
        "train_images": counts["train"],
        "val_images":   counts["val"],
        "test_images":  counts["test"],
        "total_classes": len(person_dirs),
    }


# ---------------------------------------------------------------------------
# Dataset statistics
# ---------------------------------------------------------------------------

def compute_dataset_statistics(data_dir: str) -> Dict:
    """Compute statistics for an image dataset.

    Scans ``data_dir`` (class sub-directories or a flat layout with
    split sub-dirs like train/val/test) and returns a statistics dictionary.

    Args:
        data_dir: Root of the dataset.

    Returns:
        Dictionary with keys:
        num_classes, total_images, images_per_class (mean/min/max/std),
        image_sizes (list of [w, h]), split_counts.
    """
    data_dir = Path(data_dir)

    # Detect if split directories exist
    split_names = ["train", "val", "test"]
    split_dirs  = [data_dir / s for s in split_names if (data_dir / s).is_dir()]

    def _count_in_dir(root: Path) -> Tuple[Dict[str, int], List[Tuple[int, int]]]:
        per_class: Dict[str, int] = defaultdict(int)
        sizes: List[Tuple[int, int]] = []
        for class_dir in root.iterdir():
            if not class_dir.is_dir():
                continue
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                for img_path in class_dir.glob(ext):
                    per_class[class_dir.name] += 1
                    try:
                        with Image.open(img_path) as im:
                            sizes.append(im.size)
                    except Exception:
                        pass
        return dict(per_class), sizes

    if split_dirs:
        split_counts: Dict[str, int] = {}
        all_per_class: Dict[str, int] = defaultdict(int)
        all_sizes: List[Tuple[int, int]] = []

        for sd in split_dirs:
            pc, sz = _count_in_dir(sd)
            split_counts[sd.name] = sum(pc.values())
            all_sizes.extend(sz)
            for cls, cnt in pc.items():
                all_per_class[cls] += cnt
    else:
        per_class, all_sizes = _count_in_dir(data_dir)
        all_per_class = defaultdict(int, per_class)
        split_counts = {}

    counts = list(all_per_class.values())
    num_classes   = len(all_per_class)
    total_images  = sum(counts)
    mean_per_class = float(np.mean(counts)) if counts else 0.0
    std_per_class  = float(np.std(counts))  if counts else 0.0
    min_per_class  = int(min(counts))       if counts else 0
    max_per_class  = int(max(counts))       if counts else 0

    # Image size stats
    if all_sizes:
        widths  = [s[0] for s in all_sizes]
        heights = [s[1] for s in all_sizes]
        size_stats = {
            "mean_width":  float(np.mean(widths)),
            "mean_height": float(np.mean(heights)),
            "min_width":   int(min(widths)),
            "min_height":  int(min(heights)),
            "max_width":   int(max(widths)),
            "max_height":  int(max(heights)),
        }
    else:
        size_stats = {}

    stats = {
        "data_dir":        str(data_dir),
        "num_classes":     num_classes,
        "total_images":    total_images,
        "images_per_class": {
            "mean": mean_per_class,
            "std":  std_per_class,
            "min":  min_per_class,
            "max":  max_per_class,
        },
        "image_size_stats": size_stats,
        "split_counts":    split_counts,
    }
    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dataset preparation utilities.")
    sub = parser.add_subparsers(dest="command")

    # prepare-lfw
    p_lfw = sub.add_parser("prepare-lfw")
    p_lfw.add_argument("--data-dir",   required=True)
    p_lfw.add_argument("--output-dir", required=True)

    # prepare-casia
    p_cas = sub.add_parser("prepare-casia")
    p_cas.add_argument("--data-dir",   required=True)
    p_cas.add_argument("--output-dir", required=True)

    # extract-silhouettes
    p_sil = sub.add_parser("extract-silhouettes")
    p_sil.add_argument("--video",      required=True)
    p_sil.add_argument("--output-dir", required=True)

    # augment
    p_aug = sub.add_parser("augment")
    p_aug.add_argument("--data-dir",      required=True)
    p_aug.add_argument("--augment-count", type=int, default=5)
    p_aug.add_argument("--output-dir",    default=None)

    # split
    p_spl = sub.add_parser("split")
    p_spl.add_argument("--data-dir",     required=True)
    p_spl.add_argument("--output-dir",   default=None)
    p_spl.add_argument("--train-ratio",  type=float, default=0.7)
    p_spl.add_argument("--val-ratio",    type=float, default=0.15)
    p_spl.add_argument("--test-ratio",   type=float, default=0.15)

    # stats
    p_stats = sub.add_parser("stats")
    p_stats.add_argument("--data-dir", required=True)

    args = parser.parse_args()

    if args.command == "prepare-lfw":
        result = prepare_lfw_dataset(args.data_dir, args.output_dir)
    elif args.command == "prepare-casia":
        result = prepare_casia_dataset(args.data_dir, args.output_dir)
    elif args.command == "extract-silhouettes":
        result = extract_silhouettes_from_video(args.video, args.output_dir)
    elif args.command == "augment":
        result = augment_dataset(args.data_dir, args.augment_count, args.output_dir)
    elif args.command == "split":
        result = split_dataset(args.data_dir, args.train_ratio, args.val_ratio,
                                args.test_ratio, args.output_dir)
    elif args.command == "stats":
        result = compute_dataset_statistics(args.data_dir)
    else:
        parser.print_help()
        sys.exit(1)

    print(json.dumps(result, indent=2))
