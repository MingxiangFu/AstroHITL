"""Defaults the labeling board uses for the map and the classifier."""

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from hitl_features.classify import (
    CLASSIFIER_EPOCH_CAP,
    CLASSIFIER_PATIENCE,
    fit_classifier,
    fit_classifier_on_validation,
    observe_val_loss,
)
from hitl_features.session import MAPPER_EPOCHS
from hitl_features.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]


def test_patience_requires_a_strict_decrease():
    assert observe_val_loss(None, 0, 1.0, 10) == (1.0, 0, True, False)
    assert observe_val_loss(1.0, 0, 0.9, 10) == (0.9, 0, True, False)
    assert observe_val_loss(1.0, 0, 1.0, 2) == (1.0, 1, False, False)
    assert observe_val_loss(1.0, 1, 1.1, 2) == (1.0, 2, False, True)


def test_form_and_schedule_defaults():
    assert MAPPER_EPOCHS == 15
    assert CLASSIFIER_PATIENCE == 50
    assert CLASSIFIER_EPOCH_CAP == 1000
    html = (ROOT / "hitl_features/web/templates/index.html").read_text()
    assert 'id="epochs" type="number" value="15"' in html
    assert 'id="out-dim" type="number" value="32"' in html
    assert 'id="round-size" type="number" value="12"' in html
    assert 'id="pool-size" type="number" value="5000"' in html
    assert 'id="frac-val" type="number" min="0" max="1" step="0.01" value="0.20"' in html
    script = (ROOT / "hitl_features/web/static/app.js").read_text()
    start = script.index('"/tasks/classification"')
    block = script[start:script.index("busy-task", start)]
    assert "epochs" not in block
    assert "epochs: 40" in script


def test_validation_stop_keeps_the_lowest_loss_and_ignores_a_test_set():
    rng = np.random.default_rng(0)
    train_x = np.vstack(
        [
            rng.normal(0.0, 0.05, size=(24, 4)),
            rng.normal(1.0, 0.05, size=(24, 4)),
        ]
    ).astype(np.float32)
    train_y = np.array([0] * 24 + [1] * 24, dtype=np.int64)
    val_x = np.vstack(
        [
            rng.normal(1.0, 0.05, size=(12, 4)),
            rng.normal(0.0, 0.05, size=(12, 4)),
        ]
    ).astype(np.float32)
    val_y = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    model, info = fit_classifier_on_validation(
        train_x,
        train_y,
        val_x,
        val_y,
        seed=0,
        patience=1,
        epoch_cap=20,
        lr=0.5,
        hidden=(8, 4),
    )
    assert info["test_used_for_stopping"] is False
    assert info["stopped_reason"] == "patience"
    assert info["epochs_ran"] == info["kept_epoch"] + info["patience"]
    assert info["kept_epoch"] < info["epoch_cap"]
    loss = _val_loss(model, val_x, val_y)
    assert loss == pytest.approx(info["best_val_loss"])
    if info["kept_epoch"] == 1:
        fixed = fit_classifier(
            train_x, train_y, seed=0, epochs=1, lr=0.5, hidden=(8, 4)
        )
        for key, value in fixed.state_dict().items():
            assert torch.allclose(value, model.state_dict()[key])


def test_board_uses_the_default_schedule(tmp_path, monkeypatch):
    monkeypatch.setattr("hitl_features.classify.CLASSIFIER_EPOCH_CAP", 3)
    feature_path = tmp_path / "feat.h5"
    matrix = np.zeros((12, 4), dtype=np.float32)
    matrix[:6, 0] = 1
    matrix[6:, 0] = -1
    with h5py.File(feature_path, "w") as handle:
        handle.create_dataset("features", data=matrix)
    app = create_app(tmp_path / "sessions")
    client = app.test_client()
    created = client.post(
        "/api/sessions",
        json={
            "feature_path": str(feature_path),
            "pool_indices": list(range(12)),
            "pool_size": 12,
            "seed": 0,
            "out_dim": 4,
            "round_size": 2,
            "name": "schedule",
            "device": "cpu",
        },
    )
    assert created.status_code == 200, created.get_json()
    session_id = created.get_json()["snapshot"]["id"]
    session = app.config["STORE"].get(session_id)
    assert session.epochs == 15
    assert session.round_size == 2
    assert session.out_dim == 4
    left = session.graph.create_category("left")
    right = session.graph.create_category("right")
    for index in range(6):
        session.graph.assign(index, left)
    for index in range(6, 12):
        session.graph.assign(index, right)
    classes = [
        {"name": "left", "category_ids": [left]},
        {"name": "right", "category_ids": [right]},
    ]
    empty = client.post(
        f"/api/sessions/{session_id}/tasks/classification",
        json={"classes": classes, "fractions": {"train": 1, "val": 0, "test": 0}},
    )
    assert empty.status_code == 400
    trained = client.post(
        f"/api/sessions/{session_id}/tasks/classification",
        json={"classes": classes, "features": "raw"},
    )
    assert trained.status_code == 200, trained.get_json()
    summary = trained.get_json()["snapshot"]["task_summary"]
    fractions = summary["fractions"]
    assert fractions["train"] == pytest.approx(0.6)
    assert fractions["val"] == pytest.approx(0.2)
    assert fractions["test"] == pytest.approx(0.2)
    assert summary["stop"]["patience"] == 50
    assert summary["stop"]["epoch_cap"] == 3
    assert summary["stop"]["epochs_ran"] == 3
    assert summary["stop"]["test_used_for_stopping"] is False
    assert 1 <= summary["stop"]["kept_epoch"] <= 3


def _val_loss(model, features, labels) -> float:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.asarray(features, dtype=np.float32)))
        loss = torch.nn.functional.cross_entropy(
            logits, torch.from_numpy(np.asarray(labels, dtype=np.int64))
        )
    return float(loss)
