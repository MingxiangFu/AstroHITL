"""Check archived score records before aggregation."""

from .protocol import EPOCH_CAP, HOLDOUT, PATIENCE, PROTOCOL, VALIDATION


def accept(payload: dict) -> bool:
    if payload.get("protocol") != PROTOCOL or payload.get("validation_source") != VALIDATION:
        return False
    if payload.get("test_used_for_stopping") is not False or int(payload.get("n_eval") or 0) != HOLDOUT:
        return False
    if payload.get("roc_auc") is None or payload.get("average_precision") is None:
        return False
    labeled = int(payload.get("n_labeled") or 0)
    fit = int(payload.get("n_fit") or -1)
    val = int(payload.get("n_val") or -1)
    if labeled < 2 or fit + val != labeled or val != int(round(0.2 * labeled)):
        return False
    if set(payload.get("fit_ids") or []) & set(payload.get("val_ids") or []):
        return False
    if payload.get("head") in {"logistic", "nearest_class_mean"}:
        return True
    if int(payload.get("patience") or 0) != PATIENCE or int(payload.get("epoch_cap") or 0) != EPOCH_CAP:
        return False
    losses = payload.get("val_loss")
    if not isinstance(losses, list) or len(losses) != int(payload.get("epochs_ran") or -1) or not losses:
        return False
    return int(payload.get("best_epoch") or 0) == losses.index(min(losses)) + 1
