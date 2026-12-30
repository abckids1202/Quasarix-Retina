from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def select_youden_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y_true)) != 2:
        raise ValueError("Threshold selection requires both binary classes")
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    valid = np.isfinite(thresholds)
    j = tpr[valid] - fpr[valid]
    best = np.flatnonzero(np.isclose(j, np.max(j)))
    best_tpr = np.max(tpr[valid][best])
    candidates = thresholds[valid][best[tpr[valid][best] == best_tpr]]
    return float(np.max(candidates))


def _rate_interval(successes: int, total: int, confidence: float = 0.95) -> list[float] | None:
    if total == 0:
        return None
    # Wilson score interval; no extra dependency and stable for small counts.
    from scipy.stats import norm

    z = float(norm.ppf(0.5 + confidence / 2))
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [float(max(0, center - margin)), float(min(1, center + margin))]


def _cluster_intervals(y_true: np.ndarray, predictions: np.ndarray, groups: np.ndarray, repetitions: int, confidence: float, seed: int) -> tuple[dict, str]:
    unique = np.unique(groups.astype(str))
    if len(unique) < 2 or np.any(groups.astype(str) == ""):
        return {}, "image"
    index_by_group = {group: np.flatnonzero(groups.astype(str) == group) for group in unique}
    rng = np.random.default_rng(seed)
    rates: dict[str, list[float]] = {"sensitivity": [], "specificity": []}
    for _ in range(repetitions):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([index_by_group[group] for group in sampled])
        truth, predicted = y_true[indices], predictions[indices]
        positives, negatives = truth == 1, truth == 0
        if positives.any():
            rates["sensitivity"].append(float(np.mean(predicted[positives] == 1)))
        if negatives.any():
            rates["specificity"].append(float(np.mean(predicted[negatives] == 0)))
    alpha = (1 - confidence) / 2
    intervals = {
        name: [float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))]
        for name, values in rates.items() if values
    }
    return intervals, "patient"


def compute_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    groups: np.ndarray | None = None,
    bootstrap_repetitions: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if y_true.shape != scores.shape or y_true.ndim != 1 or not len(y_true):
        raise ValueError("y_true and scores must be nonempty one-dimensional arrays of equal length")
    predictions = (scores >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (predictions == 1)))
    tn = int(np.sum((y_true == 0) & (predictions == 0)))
    fp = int(np.sum((y_true == 0) & (predictions == 1)))
    fn = int(np.sum((y_true == 1) & (predictions == 0)))
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    precision = tp / (tp + fp) if tp + fp else None
    negative_predictive_value = tn / (tn + fn) if tn + fn else None
    auroc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None
    auprc = float(average_precision_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None

    intervals = {}
    uncertainty_unit = "image"
    if groups is not None:
        groups = np.asarray(groups)
        if groups.shape != y_true.shape:
            raise ValueError("groups must have the same length as y_true")
        intervals, uncertainty_unit = _cluster_intervals(
            y_true, predictions, groups, bootstrap_repetitions, confidence, seed
        )
    if uncertainty_unit == "image":
        intervals = {
            "sensitivity": _rate_interval(tp, tp + fn, confidence),
            "specificity": _rate_interval(tn, tn + fp, confidence),
        }
    return {
        "n_images": int(len(y_true)),
        "n_positive": int(np.sum(y_true == 1)),
        "n_negative": int(np.sum(y_true == 0)),
        "threshold": float(threshold),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "negative_predictive_value": negative_predictive_value,
        "accuracy": float(np.mean(predictions == y_true)),
        "auroc": auroc,
        "auprc": auprc,
        "confusion": {"true_positive": tp, "true_negative": tn, "false_positive": fp, "false_negative": fn},
        "confidence_level": float(confidence),
        "confidence_interval_unit": uncertainty_unit,
        "sensitivity_interval": intervals.get("sensitivity"),
        "specificity_interval": intervals.get("specificity"),
        "scored": int(len(y_true)),
        "rejected": 0,
    }
