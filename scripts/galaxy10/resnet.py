"""Image-only ResNet-18 trained from scratch with mixed precision."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18

from .metrics import metrics
from .protocol import (
    EPOCH_CAP, HOLDOUT, MAPPER_EPOCHS, PATIENCE, PROTOCOL, VALIDATION,
    classes as task_classes, write_json,
)
from .records import accept
from .validation import split_labeled

BATCH = 128
EVAL_BATCH = 256


def _cpu_state(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def image_bank(images: np.ndarray, sample_ids: list[int], device: str) -> torch.Tensor:
    arrays = np.ascontiguousarray(images[np.asarray(sample_ids, dtype=np.int64)])
    batch = torch.from_numpy(arrays).permute(0, 3, 1, 2)
    return batch.to(device, non_blocking=True).float().div_(255.0).sub_(0.5).div_(0.5)


def _mean_loss(model, features: torch.Tensor, labels: torch.Tensor, loss_fn) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.inference_mode():
        for start in range(0, int(features.shape[0]), EVAL_BATCH):
            batch_x = features[start:start + EVAL_BATCH]
            batch_y = labels[start:start + EVAL_BATCH]
            with torch.cuda.amp.autocast():
                loss = loss_fn(model(batch_x), batch_y)
            total += float(loss) * int(batch_x.shape[0])
            count += int(batch_x.shape[0])
    return total / count


def _resnet_proba(model, features: torch.Tensor) -> np.ndarray:
    model.eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, int(features.shape[0]), EVAL_BATCH):
            batch_x = features[start:start + EVAL_BATCH]
            with torch.cuda.amp.autocast():
                logits = model(batch_x)
            rows.append(torch.softmax(logits.float(), dim=-1))
    return torch.cat(rows, dim=0).cpu().numpy()


def fit_resnet(path, seed, device, task, train_ids, test_ids, label_of, bank, index_of) -> None:

    classes = task_classes(task)
    fit_ids, val_ids, val_info = split_labeled(train_ids, label_of, seed, test_ids)
    mapping = {label: index for index, label in enumerate(classes)}
    y_fit = torch.tensor([mapping[label_of(sample_id)] for sample_id in fit_ids], dtype=torch.long, device=device)
    y_val = torch.tensor([mapping[label_of(sample_id)] for sample_id in val_ids], dtype=torch.long, device=device)
    y_eval = torch.tensor([mapping[label_of(sample_id)] for sample_id in test_ids], dtype=torch.long, device=device)
    fit_x = bank[[index_of[int(sample_id)] for sample_id in fit_ids]]
    val_x = bank[[index_of[int(sample_id)] for sample_id in val_ids]]
    eval_x = bank[[index_of[int(sample_id)] for sample_id in test_ids]]
    torch.manual_seed(int(seed))
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()
    val_loss = []
    best = None
    best_epoch = None
    best_state = None
    wait = 0
    reason = "cap"
    for epoch in range(1, EPOCH_CAP + 1):
        model.train()
        order = torch.randperm(fit_x.shape[0], device=device)
        for start in range(0, int(order.shape[0]), BATCH):
            chosen = order[start:start + BATCH]
            batch_x = fit_x[chosen]
            flip = torch.rand(batch_x.shape[0], device=device) < 0.5
            if bool(flip.any()):
                batch_x = batch_x.clone()
                batch_x[flip] = batch_x[flip].flip(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                loss = loss_fn(model(batch_x), y_fit[chosen])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        value = _mean_loss(model, val_x, y_val, loss_fn)
        val_loss.append(value)
        if best is None or value < best:
            best = value
            best_epoch = epoch
            best_state = _cpu_state(model)
            wait = 0
        else:
            wait += 1
        if wait >= PATIENCE:
            reason = "patience"
            break
    model.load_state_dict(best_state)
    model.to(device)
    proba = _resnet_proba(model, eval_x)
    val_proba = _resnet_proba(model, val_x)
    payload = metrics(task, proba, y_eval.detach().cpu().numpy(), val_proba, y_val.detach().cpu().numpy(), val_info)
    payload.update({
        "protocol": PROTOCOL,
        "family": "capacity",
        "task": task,
        "seed": int(seed),
        "head": "resnet18",
        "arm": "recommended",
        "budget": 512,
        "architecture": "resnet18",
        "imagenet_weights": False,
        "augmentation": "horizontal_flip",
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "batch": BATCH,
        "mapper_epochs": 0,
        "list_builder_epochs": MAPPER_EPOCHS,
        "map_fit_on": "none",
        "epochs_ran": len(val_loss),
        "epoch_cap": EPOCH_CAP,
        "patience": PATIENCE,
        "best_epoch": int(best_epoch),
        "stopped_reason": reason,
        "val_loss": val_loss,
        "n_labeled": len(train_ids),
        "n_fit": len(fit_ids),
        "n_val": len(val_ids),
        "fit_ids": fit_ids,
        "val_ids": val_ids,
        "n_eval": HOLDOUT,
        "validation_source": VALIDATION,
        "test_used_for_stopping": False,
        "multiclass": task == "galaxy10",
        "class_names": classes,
        "missing_fit_classes": val_info["missing_fit_classes"],
        "missing_val_classes": val_info["missing_val_classes"],
    })
    del model
    if not accept(payload):
        raise SystemExit(f"refusing to keep an incomplete resnet score: {path}")
    write_json(path, payload)
    print(f"resnet {task} seed {seed} epoch {best_epoch} {reason} roc {payload['roc_auc']:.4f}", flush=True)
