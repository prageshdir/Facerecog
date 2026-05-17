from typing import List, Dict, Any, Tuple
import numpy as np


def calculate_far(fp: int, tn: int) -> float:
    """
    False Acceptance Rate (FAR) = FP / (FP + TN)
    Proportion of impostor attempts incorrectly accepted.
    """
    denominator = fp + tn
    if denominator == 0:
        return 0.0
    return fp / denominator


def calculate_frr(fn: int, tp: int) -> float:
    """
    False Rejection Rate (FRR) = FN / (FN + TP)
    Proportion of genuine attempts incorrectly rejected.
    """
    denominator = fn + tp
    if denominator == 0:
        return 0.0
    return fn / denominator


def calculate_accuracy(tp: int, tn: int, fp: int, fn: int) -> float:
    """
    Accuracy = (TP + TN) / (TP + TN + FP + FN)
    """
    total = tp + tn + fp + fn
    if total == 0:
        return 0.0
    return (tp + tn) / total


def calculate_eer(far_list: List[float], frr_list: List[float]) -> float:
    """
    Equal Error Rate (EER): the point where FAR ≈ FRR.
    Accepts lists of FAR and FRR values at different thresholds.
    Returns the EER as a float between 0 and 1.
    """
    if len(far_list) != len(frr_list) or len(far_list) == 0:
        return 0.0

    far_arr = np.array(far_list, dtype=float)
    frr_arr = np.array(frr_list, dtype=float)
    diff = np.abs(far_arr - frr_arr)
    min_idx = int(np.argmin(diff))

    # Linear interpolation around the crossing point
    if min_idx + 1 < len(far_arr):
        far1, frr1 = far_arr[min_idx], frr_arr[min_idx]
        far2, frr2 = far_arr[min_idx + 1], frr_arr[min_idx + 1]
        # EER is the intersection of FAR and FRR lines
        denom = (far2 - far1) - (frr2 - frr1)
        if abs(denom) > 1e-10:
            t = (frr1 - far1) / denom
            eer = far1 + t * (far2 - far1)
        else:
            eer = (far1 + frr1) / 2.0
    else:
        eer = (far_arr[min_idx] + frr_arr[min_idx]) / 2.0

    return float(np.clip(eer, 0.0, 1.0))


def calculate_precision(tp: int, fp: int) -> float:
    """Precision = TP / (TP + FP)"""
    denominator = tp + fp
    if denominator == 0:
        return 0.0
    return tp / denominator


def calculate_recall(tp: int, fn: int) -> float:
    """Recall = TP / (TP + FN)"""
    denominator = tp + fn
    if denominator == 0:
        return 0.0
    return tp / denominator


def calculate_f1_score(precision: float, recall: float) -> float:
    """
    F1 Score = 2 * (precision * recall) / (precision + recall)
    """
    denominator = precision + recall
    if denominator == 0.0:
        return 0.0
    return 2 * (precision * recall) / denominator


def get_confusion_matrix_stats(
    y_true: List[int], y_pred: List[int]
) -> Dict[str, Any]:
    """
    Compute confusion matrix statistics from ground truth and predicted labels.

    Parameters
    ----------
    y_true : List[int]  ground truth binary labels (1 = genuine, 0 = impostor)
    y_pred : List[int]  predicted binary labels

    Returns
    -------
    dict with tp, tn, fp, fn, accuracy, precision, recall, f1_score, far, frr
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    precision = calculate_precision(tp, fp)
    recall = calculate_recall(tp, fn)
    f1 = calculate_f1_score(precision, recall)
    accuracy = calculate_accuracy(tp, tn, fp, fn)
    far = calculate_far(fp, tn)
    frr = calculate_frr(fn, tp)

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "far": round(far, 4),
        "frr": round(frr, 4),
    }
