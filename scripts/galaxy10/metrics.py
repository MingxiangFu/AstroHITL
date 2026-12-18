"""Threshold-free rankings and validation-selected binary decisions."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from hitl_features.metrics import binary_metrics


def _metrics_from_proba(proba: np.ndarray, y_eval: np.ndarray, multiclass: bool) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    predicted = proba.argmax(axis=1)
    y = np.asarray(y_eval, dtype=np.int64).reshape(-1)
    accuracy = float(np.mean(predicted == y))
    balanced = float(balanced_accuracy_score(y, predicted))
    if not multiclass:
        metrics = binary_metrics(y, proba[:, 1])
        metrics["accuracy"] = accuracy
        metrics["balanced_accuracy"] = balanced
        return metrics
    aucs = []
    aps = []
    for class_id in range(proba.shape[1]):
        positive = y == class_id
        if positive.any() and (~positive).any():
            aucs.append(float(roc_auc_score(positive, proba[:, class_id])))
            aps.append(float(average_precision_score(positive, proba[:, class_id])))
    macro = float(np.mean(aucs)) if aucs else None
    return {
        "roc_auc": macro,
        "macro_roc_auc": macro,
        "average_precision": float(np.mean(aps)) if aps else None,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
    }


def _best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    grid = np.unique(np.concatenate([np.asarray(scores, dtype=np.float64), np.array([0.0, 0.5, 1.0])]))
    best_key = None
    best_threshold = 0.5
    best_f1 = 0.0
    labels = np.asarray(y_true, dtype=np.int64).reshape(-1)
    values = np.asarray(scores, dtype=np.float64)
    for threshold in grid:
        predicted = (values >= float(threshold)).astype(np.int64)
        score = float(f1_score(labels, predicted, pos_label=1, zero_division=0))
        key = (score, -abs(float(threshold) - 0.5), -float(threshold))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_f1 = score
    return best_threshold, best_f1


def _apply_binary_threshold(payload, y_val, val_proba, y_test, test_proba, val_info) -> None:
    default_pred = test_proba.argmax(axis=1)
    y_test = np.asarray(y_test, dtype=np.int64).reshape(-1)
    payload["accuracy_default"] = float(np.mean(default_pred == y_test))
    payload["balanced_accuracy_default"] = float(balanced_accuracy_score(y_test, default_pred))
    payload["f1_default"] = float(f1_score(y_test, default_pred, pos_label=1, zero_division=0))
    y_val = np.asarray(y_val, dtype=np.int64).reshape(-1)
    payload.update(val_info)
    if len(np.unique(y_val)) < 2:
        payload["threshold"] = 0.5
        payload["threshold_rule"] = "default_argmax"
        payload["note"] = "validation split has one class"
        payload["accuracy"] = payload["accuracy_default"]
        payload["balanced_accuracy"] = payload["balanced_accuracy_default"]
        payload["f1"] = payload["f1_default"]
        return
    threshold, val_f1 = _best_f1_threshold(y_val, val_proba[:, 1])
    predicted = (test_proba[:, 1] >= threshold).astype(np.int64)
    payload["threshold"] = float(threshold)
    payload["threshold_rule"] = "validation_f1"
    payload["validation_f1"] = float(val_f1)
    payload["accuracy"] = float(np.mean(predicted == y_test))
    payload["balanced_accuracy"] = float(balanced_accuracy_score(y_test, predicted))
    payload["f1"] = float(f1_score(y_test, predicted, pos_label=1, zero_division=0))


def metrics(task: str, test_proba, y_eval, val_proba, y_val, val_info) -> dict:
    multiclass = task == "galaxy10"
    scores = _metrics_from_proba(np.asarray(test_proba), np.asarray(y_eval), multiclass)
    payload = {
        "roc_auc": None if scores["roc_auc"] is None else float(scores["roc_auc"]),
        "average_precision": None if scores["average_precision"] is None else float(scores["average_precision"]),
        "roc_ap_threshold_free": True,
    }
    if multiclass:
        predicted = np.asarray(test_proba).argmax(axis=1)
        payload["accuracy"] = float(scores["accuracy"])
        payload["balanced_accuracy"] = float(scores["balanced_accuracy"])
        payload["f1"] = float(f1_score(np.asarray(y_eval), predicted, average="macro", zero_division=0))
        payload["threshold_rule"] = "multiclass_argmax"
    else:
        _apply_binary_threshold(payload, y_val, np.asarray(val_proba), y_eval, np.asarray(test_proba), val_info)
    return payload
