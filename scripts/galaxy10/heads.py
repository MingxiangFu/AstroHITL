"""Full-batch MLP trajectories and raw-feature baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from hitl_features.classify import MlpClassifier, predict_proba

from .metrics import metrics
from .protocol import (
    EPOCH_CAP, HOLDOUT, MAPPER_EPOCHS, PATIENCE, PROTOCOL, VALIDATION,
    classes as task_classes, write_json,
)
from .records import accept
from .validation import split_labeled


def mlp_parameter_count(in_dim: int, hidden: tuple[int, int], n_classes: int) -> int:
    h0, h1 = hidden
    return int(in_dim * h0 + h0 + h0 * h1 + h1 + h1 * n_classes + n_classes)


def _rows(by_id, sample_ids):
    return np.stack([by_id[int(sample_id)] for sample_id in sample_ids], axis=0)


def _fit_mlp(features, y_fit, val_x, y_val, eval_x, y_eval, *, seed, device, in_dim, n_classes, hidden, task, val_info) -> dict:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = MlpClassifier(int(in_dim), int(n_classes), hidden=tuple(hidden)).to(device)
    count = int(sum(parameter.numel() for parameter in model.parameters()))
    expected = mlp_parameter_count(int(in_dim), tuple(hidden), int(n_classes))
    if count != expected:
        raise SystemExit(f"head has {count} parameters, expected {expected}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    inputs = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device)
    targets = torch.from_numpy(np.asarray(y_fit, dtype=np.int64).reshape(-1)).to(device)
    val_inputs = torch.from_numpy(np.asarray(val_x, dtype=np.float32)).to(device)
    val_targets = torch.from_numpy(np.asarray(y_val, dtype=np.int64).reshape(-1)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    val_loss = []
    best = None
    best_epoch = None
    best_state = None
    wait = 0
    reason = "cap"
    for _epoch in range(EPOCH_CAP):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), targets)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            value = float(loss_fn(model(val_inputs), val_targets).detach().cpu())
        val_loss.append(value)
        if best is None or value < best:
            best = value
            best_epoch = len(val_loss)
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= PATIENCE:
            reason = "patience"
            break
    if best_state is None or best_epoch is None:
        raise SystemExit("empty head")
    model.load_state_dict(best_state)
    model.eval()
    val_proba = np.asarray(predict_proba(model, np.asarray(val_x, dtype=np.float32), device=device))
    test_proba = np.asarray(predict_proba(model, np.asarray(eval_x, dtype=np.float32), device=device))
    payload = metrics(task, test_proba, y_eval, val_proba, y_val, val_info)
    payload.update({
        "parameter_count": expected,
        "epochs_ran": len(val_loss),
        "best_epoch": int(best_epoch),
        "stopped_reason": reason,
        "val_loss": val_loss,
        "hidden": [int(hidden[0]), int(hidden[1])],
        "in_dim": int(in_dim),
    })
    del model
    return payload


def score_head(path: Path, *, seed, device, task, train_ids, by_id, test_ids, label_of, hidden, in_dim, extra) -> None:
    classes = task_classes(task)
    fit_ids, val_ids, val_info = split_labeled(train_ids, label_of, seed, test_ids)
    mapping = {label: index for index, label in enumerate(classes)}

    y_fit = np.array([mapping[label_of(sample_id)] for sample_id in fit_ids], dtype=np.int64)
    y_val = np.array([mapping[label_of(sample_id)] for sample_id in val_ids], dtype=np.int64)
    eval_ids = [int(sample_id) for sample_id in test_ids]
    y_eval = np.array([mapping[label_of(sample_id)] for sample_id in eval_ids], dtype=np.int64)
    trained = _fit_mlp(
        _rows(by_id, fit_ids), y_fit, _rows(by_id, val_ids), y_val, _rows(by_id, eval_ids), y_eval,
        seed=seed, device=device, in_dim=in_dim, n_classes=len(classes), hidden=hidden, task=task, val_info=val_info,
    )
    payload = {
        "protocol": PROTOCOL,
        "task": task,
        "seed": int(seed),
        "n_labeled": int(len(train_ids)),
        "n_fit": int(len(fit_ids)),
        "n_val": int(len(val_ids)),
        "n_eval": HOLDOUT,
        "fit_ids": fit_ids,
        "val_ids": val_ids,
        "validation_source": VALIDATION,
        "test_used_for_stopping": False,
        "patience": PATIENCE,
        "epoch_cap": EPOCH_CAP,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "batch": "full",
        "list_builder_epochs": MAPPER_EPOCHS,
        "multiclass": task == "galaxy10",
        "class_names": classes,
        "missing_fit_classes": val_info["missing_fit_classes"],
        "missing_val_classes": val_info["missing_val_classes"],
    }
    payload.update(trained)
    payload.update(extra)
    if not accept(payload):
        raise SystemExit(f"refusing to keep an incomplete score: {path}")
    write_json(path, payload)
    print(
        f"head {extra.get('head')} {task} seed {seed} epoch {trained['best_epoch']} {trained['stopped_reason']} "
        f"roc {trained['roc_auc']:.4f}",
        flush=True,
    )


def _l2(by_id, sample_ids):
    matrix = _rows(by_id, sample_ids).astype(np.float64)
    denom = np.linalg.norm(matrix, axis=1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return matrix / denom


def _align(proba, model_classes, n_classes: int) -> np.ndarray:
    aligned = np.zeros((len(proba), n_classes), dtype=np.float64)
    for column, class_id in enumerate(np.asarray(model_classes).reshape(-1)):
        aligned[:, int(class_id)] = proba[:, column]
    return aligned


def _nearest_scores(train_x, y_train, eval_x, n_classes: int) -> np.ndarray:
    means = []
    for class_id in range(n_classes):
        rows = train_x[np.asarray(y_train) == class_id]
        if len(rows) == 0:
            raise SystemExit("nearest class mean saw an empty class")
        means.append(rows.mean(axis=0))
    centers = np.stack(means, axis=0)
    distances = ((eval_x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return -distances


def _binary_pair(scores: np.ndarray) -> np.ndarray:
    diff = scores[:, 1] - scores[:, 0]
    return np.stack([np.zeros_like(diff), diff], axis=1)


def _logistic(task, classes, fit_x, y_fit, val_x, y_val, eval_x, y_eval, val_info):
    from sklearn.linear_model import LogisticRegression

    if len(np.unique(y_fit)) < 2:
        raise SystemExit("training subset has one class")
    model = LogisticRegression()
    model.fit(fit_x, y_fit)
    test_proba = _align(model.predict_proba(eval_x), model.classes_, len(classes))
    val_proba = _align(model.predict_proba(val_x), model.classes_, len(classes))
    payload = metrics(task, test_proba, y_eval, val_proba, y_val, val_info)
    payload["estimator"] = "LogisticRegression"
    payload["n_iter"] = [int(value) for value in np.asarray(model.n_iter_).reshape(-1)]
    return payload


def _nearest(task, classes, fit_x, y_fit, val_x, y_val, eval_x, y_eval, val_info):
    if len(np.unique(y_fit)) < len(classes):
        raise SystemExit("training subset misses a class")
    test_scores = _nearest_scores(fit_x, y_fit, eval_x, len(classes))
    val_scores = _nearest_scores(fit_x, y_fit, val_x, len(classes))
    if task != "galaxy10":
        test_scores = _binary_pair(test_scores)
        val_scores = _binary_pair(val_scores)
    payload = metrics(task, test_scores, y_eval, val_scores, y_val, val_info)
    payload["estimator"] = "nearest_class_mean"
    return payload


def score_baseline(path, head, seed, task, train_ids, raw, test_ids, label_of):
    classes = task_classes(task)
    mapping = {label: index for index, label in enumerate(classes)}
    fit_ids, val_ids, val_info = split_labeled(train_ids, label_of, seed, test_ids)
    y_fit = np.array([mapping[label_of(sample_id)] for sample_id in fit_ids], dtype=np.int64)
    y_val = np.array([mapping[label_of(sample_id)] for sample_id in val_ids], dtype=np.int64)
    y_eval = np.array([mapping[label_of(sample_id)] for sample_id in test_ids], dtype=np.int64)
    fit_x = _l2(raw, fit_ids)
    val_x = _l2(raw, val_ids)
    eval_x = _l2(raw, test_ids)
    estimator = {"logistic": _logistic, "nearest_class_mean": _nearest}[head]
    payload = estimator(task, classes, fit_x, y_fit, val_x, y_val, eval_x, y_eval, val_info)
    payload.update({
        "protocol": PROTOCOL, "family": "baselines", "head": head, "task": task,
        "seed": int(seed), "arm": "recommended", "budget": len(train_ids),
        "feature_kind": "raw", "feature_norm": "l2", "multiclass": task == "galaxy10",
        "mapper_epochs": 0, "list_builder_epochs": MAPPER_EPOCHS, "map_fit_on": "none",
        "n_labeled": len(train_ids), "n_fit": len(fit_ids), "n_val": len(val_ids),
        "fit_ids": fit_ids, "val_ids": val_ids, "n_eval": len(test_ids),
        "validation_source": VALIDATION, "test_used_for_stopping": False,
        "missing_fit_classes": val_info["missing_fit_classes"],
        "missing_val_classes": val_info["missing_val_classes"],
    })
    if not accept(payload):
        raise SystemExit(f"Incomplete baseline: {path}")
    write_json(path, payload)
    print(f"{head} {task} seed {seed} roc {payload['roc_auc']:.4f}", flush=True)
