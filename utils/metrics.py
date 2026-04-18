from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve


def _normalize_thresholds(
    threshold: float | list[float] | np.ndarray | None,
    num_labels: int,
) -> np.ndarray:
    if threshold is None:
        return np.full(num_labels, 0.5, dtype=np.float32)

    thresholds = np.asarray(threshold, dtype=np.float32)
    if thresholds.ndim == 0:
        return np.full(num_labels, float(thresholds), dtype=np.float32)
    if thresholds.shape[0] != num_labels:
        raise ValueError(
            f"Expected {num_labels} thresholds, but received shape {thresholds.shape}."
        )
    return thresholds


def _threshold_predictions(
    probabilities: np.ndarray,
    threshold: float | list[float] | np.ndarray | None,
) -> np.ndarray:
    thresholds = _normalize_thresholds(threshold, probabilities.shape[1])
    return (probabilities >= thresholds.reshape(1, -1)).astype(np.int32)


def _top_k_predictions(probabilities: np.ndarray, k: int) -> np.ndarray:
    k = min(k, probabilities.shape[1])
    top_indices = np.argpartition(-probabilities, kth=k - 1, axis=1)[:, :k]
    predictions = np.zeros_like(probabilities, dtype=np.int32)
    row_indices = np.arange(probabilities.shape[0])[:, None]
    predictions[row_indices, top_indices] = 1
    return predictions


def _top_k_hit_rate(probabilities: np.ndarray, labels: np.ndarray, k: int) -> float:
    top_k_preds = _top_k_predictions(probabilities, k)
    hits = (top_k_preds * labels).sum(axis=1) > 0
    return float(hits.mean())


def _paper_top_k_metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    top_1_preds = _top_k_predictions(probabilities, 1)
    top_3_preds = _top_k_predictions(probabilities, 3)

    label_cardinality = labels.sum(axis=1).astype(int)
    single_mask = label_cardinality == 1
    multi_mask = label_cardinality > 1

    single_correct = np.zeros(labels.shape[0], dtype=bool)
    if single_mask.any():
        single_correct[single_mask] = (
            (top_1_preds[single_mask] * labels[single_mask]).sum(axis=1) == 1
        )

    multi_correct = np.zeros(labels.shape[0], dtype=bool)
    if multi_mask.any():
        multi_correct[multi_mask] = (top_3_preds[multi_mask] >= labels[multi_mask]).all(axis=1)

    overall_mask = single_mask | multi_mask
    paper_correct = np.zeros(labels.shape[0], dtype=bool)
    paper_correct[single_mask] = single_correct[single_mask]
    paper_correct[multi_mask] = multi_correct[multi_mask]

    return {
        "top_1_accuracy_single_label": float(single_correct[single_mask].mean())
        if single_mask.any()
        else 0.0,
        "top_3_accuracy_multi_label": float(multi_correct[multi_mask].mean())
        if multi_mask.any()
        else 0.0,
        "paper_top_k_accuracy": float(paper_correct[overall_mask].mean())
        if overall_mask.any()
        else 0.0,
        "paper_top_k_support": {
            "single_label_examples": int(single_mask.sum()),
            "multi_label_examples": int(multi_mask.sum()),
        },
    }


def tune_thresholds_for_macro_f1(
    probabilities: np.ndarray,
    labels: np.ndarray,
    label_names: list[str],
    default_threshold: float = 0.5,
) -> np.ndarray:
    tuned_thresholds = np.full(labels.shape[1], default_threshold, dtype=np.float32)

    for label_index, _label_name in enumerate(label_names):
        y_true = labels[:, label_index].astype(np.int32)
        y_score = probabilities[:, label_index]

        if y_true.sum() == 0:
            continue

        precision, recall, thresholds = precision_recall_curve(y_true, y_score)
        if thresholds.size == 0:
            continue

        f1_scores = np.divide(
            2.0 * precision[:-1] * recall[:-1],
            precision[:-1] + recall[:-1],
            out=np.zeros_like(thresholds, dtype=np.float64),
            where=(precision[:-1] + recall[:-1]) > 0,
        )
        best_index = int(np.nanargmax(f1_scores))
        tuned_thresholds[label_index] = float(thresholds[best_index])

    return tuned_thresholds


def rank_labels_by_f1(
    per_label_f1: dict[str, float],
    k: int = 10,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    ranked = sorted(per_label_f1.items(), key=lambda item: item[1], reverse=True)
    best = [{"label": label, "f1": float(score)} for label, score in ranked[:k]]
    worst = [{"label": label, "f1": float(score)} for label, score in ranked[-k:]]
    worst.reverse()
    return best, worst


def compute_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    label_names: list[str],
    threshold: float | list[float] | np.ndarray | None = 0.5,
    top_ks: tuple[int, ...] | list[int] = (1, 3),
    label_report_k: int = 10,
) -> dict[str, Any]:
    predictions = _threshold_predictions(probabilities, threshold)
    per_label_scores = f1_score(labels, predictions, average=None, zero_division=0)
    threshold_values = _normalize_thresholds(threshold, probabilities.shape[1])

    metrics: dict[str, Any] = {
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, predictions, average="micro", zero_division=0)),
        "per_label_f1": {
            label_name: float(score)
            for label_name, score in zip(label_names, per_label_scores)
        },
        "thresholds": {
            label_name: float(value)
            for label_name, value in zip(label_names, threshold_values)
        },
        "thresholds_list": threshold_values.tolist(),
    }

    best_labels, worst_labels = rank_labels_by_f1(metrics["per_label_f1"], k=label_report_k)
    metrics["best_labels"] = best_labels
    metrics["worst_labels"] = worst_labels
    metrics.update(_paper_top_k_metrics(probabilities, labels))

    for k in top_ks:
        metrics[f"aux_top_{k}_hit_rate"] = _top_k_hit_rate(probabilities, labels, k)

    return metrics


def summarize_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    summary = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float, np.floating, np.integer)) and not isinstance(value, bool)
    }
    return {key: float(value) for key, value in summary.items()}
