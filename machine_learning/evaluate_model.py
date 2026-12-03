"""Evaluation metrics and reporting utilities for ActSense AI classifiers."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> Dict[str, Any]:
    """Compute genuine accuracy, precision, recall, F1, per-class metrics, and confusion matrix."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    label_list: List[str] = list(labels)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=label_list, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=label_list, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_list)
    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=label_list,
        output_dict=True,
        zero_division=0,
    )

    per_class: Dict[str, Dict[str, float]] = {}
    for lbl in label_list:
        cls_metrics = report.get(lbl, {})
        per_class[lbl] = {
            "precision": float(cls_metrics.get("precision", 0.0)),
            "recall": float(cls_metrics.get("recall", 0.0)),
            "f1_score": float(cls_metrics.get("f1-score", 0.0)),
            "support": int(cls_metrics.get("support", 0)),
        }

    return {
        "accuracy": acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "labels": label_list,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "test_samples": int(len(y_true_arr)),
    }
