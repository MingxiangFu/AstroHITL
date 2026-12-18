"""Experiment design and seed manifest, independent of model dependencies."""

import json
from pathlib import Path

PROTOCOL = "v8_20261217_galaxy10_shared_test"
VALIDATION = "labeled_stratified_20"
TEST_SEED = 42
SEED_START = 42
REPEATS = 10
HOLDOUT = 5303
POOL_SIZE = 2500
EVAL_FRACTION = 0.3
TASKS = ("galaxy10", "barred_vs_others")
FAMILIES = ("shared", "round", "pool", "coarse", "coarse-barred")
SCALES = (64, 128, 256, 512)
ROUND_SIZES = (8, 32, 64)
WIDTHS = tuple((h, d) for h in (64, 256, 1024) for d in (8, 32, 128) if (h, d) != (256, 32))
SMALL = (64, 32)
MID = (453, 453)
LARGE_RAW = (6976, 832)
LARGE_MAPPED = (6336, 1728)
MAPPER_EPOCHS = 15
PATIENCE = 50
EPOCH_CAP = 1000
CELL_COUNTS = {"shared": 78, "round": 24, "pool": 24, "coarse": 20, "coarse-barred": 20}


def classes(task):
    if task == "galaxy10":
        return [f"class_{i}" for i in range(10)]
    if task == "barred_vs_others":
        return ["other", "class_5"]
    raise ValueError(f"Unknown task: {task}")


def read_manifest(path: Path):
    data = json.loads(path.read_text())
    if (data["protocol"], data["test_seed"], data["test_size"]) != (PROTOCOL, TEST_SEED, HOLDOUT):
        raise ValueError(f"Not a shared-test Galaxy10 manifest: {path}")
    for family in FAMILIES:
        group = data["families"][family]
        kept = group["kept"]
        rows = group["records"]
        decisions = {r["seed"]: r["kept"] for r in rows}
        # Parallel screening can finish additional seeds beyond the tenth success.
        if (len(kept) != REPEATS or len(decisions) != len(rows) or group["examined"] != len(rows)
                or any(type(s) is not int or s < SEED_START or type(v) is not bool for s, v in decisions.items())
                or group["dropped"] != sum(not v for v in decisions.values())
                or kept != sorted(s for s, ok in decisions.items() if ok)[:REPEATS]
                or not set(range(SEED_START, kept[-1] + 1)) <= decisions.keys()):
            raise ValueError(f"Inconsistent screening records: {family}")
    return data


def new_manifest():
    return {
        "protocol": PROTOCOL, "test_seed": TEST_SEED, "test_size": HOLDOUT,
        "test_rule": "one stratified holdout from split_rows with fraction 0.3, shared by every seed and every cell",
        "pool_rule": "2500 images drawn from the complement with the experiment seed",
        "families": {},
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload) + "\n")
    temporary.replace(path)
