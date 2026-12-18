"""Small MLP classifier shared by the raw and mapped arms."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import roc_auc_score

from hitl_features.metrics import binary_metrics
from hitl_features.modelsizes import normalize_hidden

CLASSIFIER_PATIENCE = 50
CLASSIFIER_EPOCH_CAP = 1000


class MlpClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: tuple[int, int] = (64, 32)) -> None:
        super().__init__()
        self.hidden = normalize_hidden(hidden)
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), self.hidden[0]),
            nn.ReLU(),
            nn.Linear(self.hidden[0], self.hidden[1]),
            nn.ReLU(),
            nn.Linear(self.hidden[1], int(n_classes)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def fit_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    epochs: int = 40,
    lr: float = 1e-3,
    device: str = "cpu",
    hidden: tuple[int, int] | None = None,
    on_progress=None,
) -> MlpClassifier:
    matrix = np.asarray(features, dtype=np.float32)
    targets = np.asarray(labels, dtype=np.int64).reshape(-1)
    classes = np.unique(targets)
    if len(classes) < 2:
        raise ValueError("classifier training needs at least two classes")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    model = MlpClassifier(matrix.shape[1], int(targets.max()) + 1, hidden=normalize_hidden(hidden)).to(
        device
    )
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    inputs = torch.from_numpy(matrix).to(device)
    y = torch.from_numpy(targets).to(device)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    total = int(epochs)
    if on_progress is not None and total > 0:
        on_progress(0, total)
    for step in range(1, total + 1):
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), y)
        loss.backward()
        optimizer.step()
        if on_progress is not None:
            on_progress(step, total)
    model.eval()
    return model


def classifier_schedule(epoch_cap: int | None) -> tuple[int, int]:
    """Patience and epoch cap for the labeling board's classifier.

    An omitted cap uses ``CLASSIFIER_EPOCH_CAP``. A caller may pass a smaller
    cap. The patience stays ``CLASSIFIER_PATIENCE``.
    """
    cap = CLASSIFIER_EPOCH_CAP if epoch_cap is None else int(epoch_cap)
    patience = int(CLASSIFIER_PATIENCE)
    if cap < 1:
        raise ValueError("epoch cap must be positive")
    if patience < 1:
        raise ValueError("patience must be positive")
    return cap, patience


def observe_val_loss(
    best: float | None, wait: int, loss: float, patience: int
) -> tuple[float, int, bool, bool]:
    """Advance one epoch of validation-loss patience.

    A strictly smaller loss replaces the best value and resets the wait.
    An equal or larger loss advances the wait. The last flag is true when
    the wait reaches ``patience``.
    """
    if int(patience) < 1:
        raise ValueError("patience must be positive")
    value = float(loss)
    if best is None or value < best:
        return value, 0, True, False
    waited = int(wait) + 1
    return float(best), waited, False, waited >= int(patience)


def fit_classifier_on_validation(
    features: np.ndarray,
    labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    *,
    seed: int,
    patience: int | None = None,
    epoch_cap: int | None = None,
    lr: float = 1e-3,
    device: str = "cpu",
    hidden: tuple[int, int] | None = None,
    on_progress=None,
) -> tuple[MlpClassifier, dict]:
    """Train on labeled rows and stop from the validation cross-entropy.

    Training stops when the validation loss does not strictly decrease for
    ``patience`` epochs, or at ``epoch_cap``. The returned weights are the
    epoch with the lowest validation loss. This function does not read a
    test set.
    """
    matrix = np.asarray(features, dtype=np.float32)
    targets = np.asarray(labels, dtype=np.int64).reshape(-1)
    val_matrix = np.asarray(val_features, dtype=np.float32)
    val_targets = np.asarray(val_labels, dtype=np.int64).reshape(-1)
    if len(np.unique(targets)) < 2:
        raise ValueError("classifier training needs at least two classes")
    if int(len(val_targets)) < 1 or int(val_matrix.shape[0]) < 1:
        raise ValueError("classification validation split is empty")
    if int(val_matrix.shape[0]) != int(len(val_targets)):
        raise ValueError("validation features and labels must have the same length")
    if int(val_matrix.shape[1]) != int(matrix.shape[1]):
        raise ValueError("validation features must match the training width")
    cap, default_patience = classifier_schedule(epoch_cap)
    wait_limit = default_patience if patience is None else int(patience)
    if wait_limit < 1:
        raise ValueError("patience must be positive")
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    n_classes = int(max(int(targets.max()), int(val_targets.max()))) + 1
    model = MlpClassifier(matrix.shape[1], n_classes, hidden=normalize_hidden(hidden)).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    inputs = torch.from_numpy(matrix).to(device)
    y = torch.from_numpy(targets).to(device)
    val_inputs = torch.from_numpy(val_matrix).to(device)
    val_y = torch.from_numpy(val_targets).to(device)
    loss_fn = nn.CrossEntropyLoss()
    best_loss: float | None = None
    best_state = None
    kept_epoch = 0
    wait = 0
    reason = "cap"
    epochs_ran = 0
    if on_progress is not None:
        on_progress(0, cap)
    for step in range(1, cap + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(inputs), y)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_inputs), val_y).detach().cpu())
        best_loss, wait, improved, stop = observe_val_loss(best_loss, wait, val_loss, wait_limit)
        if improved:
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            kept_epoch = step
        epochs_ran = step
        if on_progress is not None:
            on_progress(step, cap)
        if stop:
            reason = "patience"
            break
    if best_state is None:
        raise RuntimeError("classifier training did not record a validation loss")
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    info = {
        "epochs_ran": int(epochs_ran),
        "kept_epoch": int(kept_epoch),
        "stopped_reason": reason,
        "patience": int(wait_limit),
        "epoch_cap": int(cap),
        "best_val_loss": float(best_loss),
        "test_used_for_stopping": False,
    }
    return model, info


def predict_proba(model: MlpClassifier, features: np.ndarray, device: str = "cpu") -> np.ndarray:
    matrix = np.asarray(features, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(matrix).to(device))
        proba = torch.softmax(logits, dim=-1)
    return proba.cpu().numpy()


def evaluate_binary(
    model: MlpClassifier, features: np.ndarray, labels: np.ndarray, device: str = "cpu"
) -> dict:
    proba = predict_proba(model, features, device=device)
    scores = proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
    metrics = binary_metrics(labels, scores)
    predicted = proba.argmax(axis=1)
    metrics["accuracy"] = float(np.mean(predicted == np.asarray(labels).astype(int)))
    return metrics


def evaluate_multiclass(
    model: MlpClassifier, features: np.ndarray, labels: np.ndarray, device: str = "cpu"
) -> dict:
    """Accuracy plus macro one-vs-rest ROC AUC for classes present in the eval labels."""
    proba = predict_proba(model, features, device=device)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    predicted = proba.argmax(axis=1)
    aucs: list[float] = []
    for class_id in range(proba.shape[1]):
        positive = y == class_id
        if positive.any() and (~positive).any():
            aucs.append(float(roc_auc_score(positive, proba[:, class_id])))
    return {
        "accuracy": float(np.mean(predicted == y)),
        "macro_roc_auc": float(np.mean(aucs)) if aucs else None,
        "n": int(len(y)),
        "n_classes_scored": len(aucs),
    }
