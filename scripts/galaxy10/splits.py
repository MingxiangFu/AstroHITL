"""Catalogue checks, holdout isolation and candidate-pool draws."""

import numpy as np

from .protocol import EVAL_FRACTION, HOLDOUT, POOL_SIZE, TEST_SEED


def load_catalogue(features, images):
    import h5py
    from hitl_features.extended_eval import VectorTable

    with h5py.File(features, "r") as data, h5py.File(images, "r") as pixels:
        for name in ("index", "features", "label"):
            if data[name].compression is not None:
                raise ValueError(f"Expected uncompressed {name}")
        if data["features"].shape != (17675, 768) or pixels["images"].shape != (17675, 256, 256, 3):
            raise ValueError("Unexpected dimensions for the deduplicated catalogue")
        index = np.asarray(data["index"])
        labels = np.asarray(data["label"], dtype=np.int64)
        if not np.array_equal(index, np.arange(17675)):
            raise ValueError("Feature index is not the image row order")
        if labels.shape != (17675,) or set(labels) != set(range(10)):
            raise ValueError("Expected ten Galaxy10 classes")
        if not np.array_equal(np.asarray(pixels["ans"], dtype=np.int64), labels):
            raise ValueError("Image labels do not match the feature table")
        return VectorTable(index.tolist(), np.asarray(data["features"], dtype=np.float32)), labels


def shared_test(labels):
    from hitl_features.extended_eval import split_rows

    rows = [(i, f"class_{int(label)}") for i, label in enumerate(labels)]
    selected, _, dropped, _ = split_rows(rows, TEST_SEED, EVAL_FRACTION, None, lambda row: row[1])
    test = [int(row[0]) for row in selected]
    if dropped or len(test) != HOLDOUT or len(set(test)) != HOLDOUT:
        raise ValueError("Unexpected shared test split")
    return test


def candidate_pool(seed, count, test):
    blocked = set(test)
    remaining = [i for i in range(count) if i not in blocked]
    picked = np.random.default_rng(seed).choice(len(remaining), size=POOL_SIZE, replace=False)
    return [remaining[i] for i in picked]


def alternate_pools(seed, count, test, pool):
    blocked = set(test) | set(pool)
    remaining = np.array([i for i in range(count) if i not in blocked], dtype=np.int64)
    order = np.random.default_rng(seed + 91029).permutation(remaining).tolist()
    small = np.random.default_rng(seed + 100029).choice(pool, size=1000, replace=False)
    return (small.tolist(), pool + order[:2500], pool + order[:7500])


def random_arm(seed, pool, recommended):
    budget = len(recommended)
    remaining = sorted(set(pool) - set(recommended))
    rng = np.random.default_rng(seed + 10007 + budget)
    return rng.choice(remaining, size=budget, replace=False).tolist()


def labeler(labels, task):
    if task == "galaxy10":
        return lambda i: f"class_{int(labels[i])}"
    if task == "barred_vs_others":
        return lambda i: "class_5" if labels[i] == 5 else "other"
    raise ValueError(f"Unknown task: {task}")
