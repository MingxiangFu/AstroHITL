"""Stratified validation inside each labeled list."""

from __future__ import annotations

import numpy as np

from .protocol import VALIDATION


def _validation_ids(train_ids: list[int], label_of, seed: int):
    from hitl_features.extended_eval import _allocate

    labeled = [int(value) for value in train_ids]
    n_val = int(round(0.2 * len(labeled)))
    grouped: dict[str, list[int]] = {}
    for sample_id in labeled:
        grouped.setdefault(label_of(sample_id), []).append(sample_id)
    for name in grouped:
        grouped[name].sort()
    targets = _allocate({name: len(group) for name, group in grouped.items()}, n_val)
    rng = np.random.default_rng(int(seed))
    chosen: list[int] = []
    for name in sorted(targets):
        want = int(targets[name])
        group = grouped.get(name, [])
        if want <= 0:
            continue
        if want > len(group):
            raise SystemExit(f"validation asked for {want} {name} samples, {len(group)} remain")
        pick = rng.choice(len(group), size=want, replace=False)
        chosen.extend(group[int(index)] for index in np.asarray(pick).reshape(-1))
    chosen_set = {int(value) for value in chosen}
    fit_ids = [sample_id for sample_id in labeled if sample_id not in chosen_set]
    present = {label_of(sample_id) for sample_id in chosen_set}
    info = {
        "n_val": int(len(chosen_set)),
        "n_fit": int(len(fit_ids)),
        "missing_val_classes": sorted(set(grouped) - present),
    }
    return fit_ids, sorted(chosen_set), info


def split_labeled(train_ids: list[int], label_of, seed: int, test_ids: list[int]) -> tuple[list[int], list[int], dict]:
    labeled = [int(value) for value in train_ids]
    test = {int(value) for value in test_ids}
    if len(labeled) != len(set(labeled)):
        raise SystemExit("labeled list contains a repeated image")
    if set(labeled) & test:
        raise SystemExit("labeled list overlaps the isolated test set")
    fit_ids, val_ids, info = _validation_ids(labeled, label_of, seed)
    fit_ids = [int(value) for value in fit_ids]
    val_ids = [int(value) for value in val_ids]
    if set(fit_ids) & set(val_ids) or set(val_ids) & test or set(fit_ids) & test:
        raise SystemExit("validation split overlaps training or test")
    if set(fit_ids) | set(val_ids) != set(labeled):
        raise SystemExit("validation split does not cover the labeled images")
    if len(val_ids) != int(round(0.2 * len(labeled))):
        raise SystemExit("validation split is not 20 percent of the labeled images")
    present = {label_of(sample_id) for sample_id in labeled}
    fit_names = {label_of(sample_id) for sample_id in fit_ids}
    info = dict(info)
    info["missing_fit_classes"] = sorted(present - fit_names)
    info["validation_source"] = VALIDATION
    return fit_ids, val_ids, info
