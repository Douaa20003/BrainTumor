"""Numpy metrics for overlapping tumor regions."""

from __future__ import annotations

import numpy as np


def dice_score(prediction: np.ndarray, target: np.ndarray, empty_score: float = 1.0) -> float:
    prediction = np.asarray(prediction).astype(bool)
    target = np.asarray(target).astype(bool)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes differ")
    denominator = prediction.sum() + target.sum()
    if denominator == 0:
        return empty_score
    return float(2 * np.logical_and(prediction, target).sum() / denominator)


def iou_score(prediction: np.ndarray, target: np.ndarray, empty_score: float = 1.0) -> float:
    prediction = np.asarray(prediction).astype(bool)
    target = np.asarray(target).astype(bool)
    union = np.logical_or(prediction, target).sum()
    if union == 0:
        return empty_score
    return float(np.logical_and(prediction, target).sum() / union)


def binary_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(prediction).astype(bool)
    target = np.asarray(target).astype(bool)
    tp = np.logical_and(prediction, target).sum()
    fp = np.logical_and(prediction, ~target).sum()
    fn = np.logical_and(~prediction, target).sum()
    tn = np.logical_and(~prediction, ~target).sum()
    return {
        "dice": dice_score(prediction, target),
        "iou": iou_score(prediction, target),
        "precision": float(tp / (tp + fp)) if tp + fp else 1.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 1.0,
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 1.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 1.0,
    }
