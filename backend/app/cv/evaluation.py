"""Segmentation evaluation metrics handling empty masks and class imbalance."""

from typing import Any

import numpy as np


def compute_segmentation_metrics(
    y_true_mask: np.ndarray,
    y_pred_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Dice, IoU, Precision, Recall, F1, and confusion matrix on binary masks."""
    y_true = np.asarray(y_true_mask, dtype=bool).ravel()
    y_pred = (np.asarray(y_pred_prob, dtype=np.float32) >= float(threshold)).ravel()

    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum((~y_true) & y_pred))
    fn = int(np.sum(y_true & (~y_pred)))
    tn = int(np.sum((~y_true) & (~y_pred)))

    if tp == 0 and fp == 0 and fn == 0:
        # Both true and predicted masks are empty -> perfect agreement on clear sky
        dice = iou = precision = recall = f1 = 1.0
        empty_note = "Both ground-truth proxy mask and prediction are empty."
    else:
        dice = round((2.0 * tp) / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) > 0 else 0.0
        iou = round(tp / (tp + fp + fn), 4) if (tp + fp + fn) > 0 else 0.0
        precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
        recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
        f1 = round((2 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
        empty_note = None

    return {
        "threshold": round(float(threshold), 4),
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "positive_pixel_rate_true": round(float(np.mean(y_true)), 4),
        "positive_pixel_rate_pred": round(float(np.mean(y_pred)), 4),
        "note": empty_note,
    }
