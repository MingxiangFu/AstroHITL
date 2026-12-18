"""Interactive, import, and merger-policy evaluations for the slide report.

Interactive runs keep the algorithmic recommender and score raw, mapped, and
joint features for a recommended batch and a same-size random batch. Import
runs place a fixed labeled set, train the map once, and score the same three
feature inputs. Recycle-bin samples are never assigned.
"""

from __future__ import annotations

import csv
import os
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from hitl_features.auto_test import refuse_locked_holdout
from hitl_features.classify import evaluate_binary, evaluate_multiclass, fit_classifier
from hitl_features.distances import mean_cross_distance, mean_within_distance
from hitl_features.features import load_feature_rows
from hitl_features.graph import CategoryGraph
from hitl_features.labels import graph_from_hierarchy, graph_from_labels
from hitl_features.mapper import FeatureMapper
from hitl_features.recommend import recommend
from hitl_features.train import train_mapper

ROOT = Path(__file__).resolve().parents[1]
EXPERT_CSV = Path(os.environ.get("HITL_EXPERT_CSV", "expert_testset.csv"))
CATALOG_CSV = Path(os.environ.get("HITL_CATALOG_CSV", "labeled_catalog.csv"))
SUBSET_FEATURES = ROOT / "subset" / "features.h5"
FULL_FEATURES = Path(os.environ.get("HITL_FULL_FEATURES", "features.h5"))
BLANK = {"", "NA", "NA_Value", "nan", "None", "null"}
MIN_CLASS_ROWS = 20
POOL_CAP = 2500
ROUND_SIZE = 16
MAPPER_EPOCHS = 30
CLASSIFIER_EPOCHS = 40
HIDDEN_DIM = 256
OUT_DIM = 32
EVAL_FRACTION = 0.3
REPEAT_SEEDS = [20261019, 20261020, 20261021, 20261022, 20261023]
SECONDARY_NEGATIVES = [
    "unbarred_spirals",
    "barred_spirals",
    "smooth",
    "irregular",
    "edge_on_no_bulge",
    "edge_on_with_bulge",
    "poor_quality",
    "pair_group",
]
FEATURE_KINDS = ("raw", "mapped", "joint")
# Fixed before any run. Distance bins are missing / low / mid / high.
DISTANCE_EDGES = (0.35, 0.7)
SHARE_EDGES = (0.02, 0.08, 0.2)


class VectorTable:
    def __init__(self, ids: list[int], matrix: np.ndarray) -> None:
        self.matrix = np.asarray(matrix, dtype=np.float32)
        self.row = {int(sample_id): index for index, sample_id in enumerate(ids)}
        self.in_dim = int(self.matrix.shape[1]) if self.matrix.ndim == 2 else 0

    def take(self, ids: list[int]) -> np.ndarray:
        if len(ids) == 0:
            return np.zeros((0, self.in_dim), dtype=np.float32)
        rows = [self.row[int(sample_id)] for sample_id in ids]
        return np.asarray(self.matrix[rows], dtype=np.float32)


def load_table(path: Path, indices: list[int]) -> VectorTable:
    wanted = np.array(sorted({int(value) for value in indices}), dtype=np.int64)
    with h5py_open(path) as handle:
        dataset = handle["mae_features"] if "mae_features" in handle else handle["features"]
        n_rows = int(dataset.shape[0])
        if "index" in handle:
            catalog = np.asarray(handle["index"], dtype=np.int64).reshape(-1)
        else:
            catalog = np.arange(n_rows, dtype=np.int64)
        identity = bool(np.array_equal(catalog, np.arange(n_rows, dtype=np.int64)))
        if wanted.size > max(10000, int(n_rows * 0.25)):
            full = np.asarray(dataset[:], dtype=np.float32)
            if identity:
                chosen = full[wanted]
            else:
                row_of = {int(value): index for index, value in enumerate(catalog.tolist())}
                rows = np.array([row_of[int(value)] for value in wanted.tolist()], dtype=np.int64)
                chosen = full[rows]
            del full
        else:
            chosen = load_feature_rows(str(path), wanted.tolist())
    return VectorTable(wanted.tolist(), chosen)


def h5py_open(path: Path):
    import h5py

    return h5py.File(path, "r")


def embed(mapper: FeatureMapper, features: np.ndarray, device: str) -> np.ndarray:
    if len(features) == 0:
        return np.zeros((0, mapper.out_dim), dtype=np.float32)
    mapper.eval()
    with torch.no_grad():
        inputs = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device)
        return mapper(inputs).cpu().numpy()


def read_expert_rows() -> list[tuple[int, str, str]]:
    refuse_locked_holdout(str(EXPERT_CSV))
    rows: list[tuple[int, str, str]] = []
    with EXPERT_CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            main = (row.get("main_label_expert") or "").strip()
            secondary = (row.get("secondary_label_expert") or "").strip()
            if main in BLANK or secondary in BLANK:
                continue
            rows.append((int(row["index"]), main, secondary))
    return rows


def read_binary_rows(positive: str, negatives: list[str]) -> list[tuple[int, str]]:
    refuse_locked_holdout(str(EXPERT_CSV))
    allowed = {positive, *negatives}
    rows: list[tuple[int, str]] = []
    with EXPERT_CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            label = (row.get("secondary_label_expert") or "").strip()
            if label in allowed:
                rows.append((int(row["index"]), label))
    return rows


def read_catalog_rows() -> tuple[list[tuple[int, str]], int]:
    merged: dict[int, str] = {}
    duplicates = 0
    with CATALOG_CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            label = (row.get("main_label") or "").strip()
            if label in BLANK:
                continue
            sample_id = int(float(row["index"]))
            if sample_id in merged:
                duplicates += 1
            merged[sample_id] = label
    return [(sample_id, label) for sample_id, label in merged.items()], duplicates


def split_rows(rows, seed: int, eval_fraction: float, pool_cap: int | None, label_at):
    rng = np.random.default_rng(seed)
    grouped: dict[str, list] = defaultdict(list)
    for row in rows:
        grouped[str(label_at(row))].append(row)
    dropped = sorted(label for label, group in grouped.items() if len(group) < MIN_CLASS_ROWS)
    blocked = set(dropped)
    eval_rows: list = []
    pool_rows: list = []
    support: dict[str, int] = {}
    for label, group in grouped.items():
        support[label] = len(group)
        if label in blocked:
            continue
        order = np.array(group, dtype=object)
        rng.shuffle(order)
        n_eval = int(round(len(order) * float(eval_fraction)))
        if len(order) > 1:
            n_eval = min(max(n_eval, 1), len(order) - 1)
        else:
            n_eval = 0
        eval_rows.extend(order[:n_eval].tolist())
        pool_rows.extend(order[n_eval:].tolist())
    if pool_cap is not None and len(pool_rows) > int(pool_cap):
        picked = rng.choice(len(pool_rows), size=int(pool_cap), replace=False)
        pool_rows = [pool_rows[int(index)] for index in np.asarray(picked).reshape(-1)]
    return eval_rows, pool_rows, dropped, support


def stratified_prefixes(pool_rows, sizes: list[int], seed: int, label_at) -> dict[int, list]:
    """Nested stratified subsets. A smaller size is a prefix of a larger one."""
    rng = np.random.default_rng(seed + 91)
    grouped: dict[str, list] = defaultdict(list)
    for row in pool_rows:
        grouped[str(label_at(row))].append(row)
    ordered = {label: rng.permutation(np.array(group, dtype=object)).tolist() for label, group in grouped.items()}
    available = {label: len(group) for label, group in ordered.items()}
    result = {}
    finite = [size for size in sizes if size < len(pool_rows)]
    targets = sorted(set(finite))
    for size in targets:
        counts = _allocate(available, size)
        chosen = []
        for label, count in counts.items():
            chosen.extend(ordered[label][:count])
        result[size] = chosen
    result[len(pool_rows)] = list(pool_rows)
    return result


def _allocate(available: dict[str, int], size: int) -> dict[str, int]:
    total = sum(available.values())
    if size >= total:
        return dict(available)
    raw = {label: size * count / total for label, count in available.items()}
    counts = {label: int(np.floor(value)) for label, value in raw.items()}
    left = size - sum(counts.values())
    order = sorted(raw, key=lambda label: (raw[label] - counts[label], available[label]), reverse=True)
    for label in order:
        if left <= 0:
            break
        if counts[label] < available[label]:
            counts[label] += 1
            left -= 1
    return counts


def fit_map(mapper, features, sample_ids, graph, epochs: int, device: str) -> dict:
    if len(sample_ids) > 4096:
        return train_mapper_chunked(
            mapper, features, sample_ids, graph, epochs=epochs, device=device, chunk_size=2048
        )
    return train_mapper(mapper, features, sample_ids, graph, epochs=epochs, device=device)


def _arm_metrics(
    train_x,
    train_names,
    eval_x,
    eval_names,
    seed,
    epochs,
    device,
    multiclass,
    positive_name=None,
    return_model: bool = False,
) -> dict:
    classes = sorted(set(train_names))
    if not multiclass and positive_name in classes:
        classes = [name for name in classes if name != positive_name] + [positive_name]
    empty = {
        "roc_auc": None,
        "average_precision": None,
        "macro_roc_auc": None,
        "accuracy": None,
        "balanced_accuracy": None,
        "note": None,
        "n_train": int(len(train_names)),
        "n_eval": int(len(eval_names)),
        "n_classes": len(classes),
        "class_names": list(classes),
    }
    if return_model:
        empty["_model"] = None
    if len(classes) < 2:
        empty["note"] = "training split has one class"
        return empty
    mapping = {name: index for index, name in enumerate(classes)}
    y_train = np.array([mapping[name] for name in train_names], dtype=np.int64)
    kept = [(index, name) for index, name in enumerate(eval_names) if name in mapping]
    if len(kept) < 2 or len({name for _, name in kept}) < 2:
        empty["note"] = "eval split does not contain two training classes"
        return empty
    rows = [index for index, _ in kept]
    y_eval = np.array([mapping[name] for _, name in kept], dtype=np.int64)
    model = fit_classifier(train_x, y_train, seed=seed, epochs=epochs, device=device)
    eval_device = device if str(device).startswith("cuda") else "cpu"
    if eval_device == "cpu":
        model = model.cpu()
    eval_matrix = eval_x[rows]
    if multiclass:
        metrics = evaluate_multiclass(model, eval_matrix, y_eval, device=eval_device)
        empty["macro_roc_auc"] = metrics.get("macro_roc_auc")
        empty["roc_auc"] = metrics.get("roc_auc")
        empty["average_precision"] = metrics.get("average_precision")
        empty["accuracy"] = metrics.get("accuracy")
        empty["balanced_accuracy"] = metrics.get("balanced_accuracy")
        empty["n_eval"] = int(len(y_eval))
    else:
        metrics = evaluate_binary(model, eval_matrix, y_eval, device=eval_device)
        empty["roc_auc"] = metrics.get("roc_auc")
        empty["average_precision"] = metrics.get("average_precision")
        empty["accuracy"] = metrics.get("accuracy")
        empty["balanced_accuracy"] = metrics.get("balanced_accuracy")
        empty["note"] = metrics.get("note")
        empty["n_eval"] = int(len(y_eval))
    if return_model:
        empty["_model"] = model
    return empty


def score_sets(
    sets: dict[str, list[int]],
    eval_ids: list[int],
    target_of,
    table: VectorTable,
    mapper: FeatureMapper,
    device: str,
    seed: int,
    epochs: int,
    multiclass: bool,
    positive_name: str | None = None,
    kinds: tuple[str, ...] | None = None,
    return_models: bool = False,
) -> dict:
    """Score the requested feature inputs for each named training set."""
    selected = tuple(FEATURE_KINDS if kinds is None else kinds)
    report = {}
    models = {}
    eval_names = [target_of(sample_id) for sample_id in eval_ids]
    eval_raw = table.take(eval_ids)
    eval_mapped = embed(mapper, eval_raw, device) if "mapped" in selected or "joint" in selected else None
    eval_joint = None
    if "joint" in selected:
        eval_joint = (
            np.concatenate([eval_raw, eval_mapped], axis=1)
            if len(eval_ids)
            else np.zeros((0, table.in_dim + mapper.out_dim), dtype=np.float32)
        )
    for name, train_ids in sets.items():
        train_names = [target_of(sample_id) for sample_id in train_ids]
        train_raw = table.take(train_ids)
        train_mapped = (
            embed(mapper, train_raw, device) if "mapped" in selected or "joint" in selected else None
        )
        packs = {}
        if "raw" in selected:
            packs["raw"] = (train_raw, eval_raw)
        if "mapped" in selected:
            packs["mapped"] = (train_mapped, eval_mapped)
        if "joint" in selected:
            packs["joint"] = (
                np.concatenate([train_raw, train_mapped], axis=1) if len(train_ids) else train_raw,
                eval_joint,
            )
        for kind in selected:
            train_x, eval_x = packs[kind]
            metrics = _arm_metrics(
                train_x,
                train_names,
                eval_x,
                eval_names,
                seed,
                epochs,
                device,
                multiclass,
                positive_name=positive_name,
                return_model=return_models,
            )
            if return_models:
                models[f"{name}_{kind}"] = metrics.pop("_model", None)
            report[f"{name}_{kind}"] = metrics
    if return_models:
        return report, models
    return report


def _round_inputs(table, mapper, candidate_ids, assigned, trained, device):
    candidate_raw = table.take(candidate_ids)
    if not trained:
        graph_vectors = table.take(assigned) if assigned else np.zeros((0, table.in_dim), np.float32)
        return candidate_raw, graph_vectors
    use_vectors = embed(mapper, candidate_raw, device)
    graph_vectors = (
        embed(mapper, table.take(assigned), device)
        if assigned
        else np.zeros((0, mapper.out_dim), dtype=np.float32)
    )
    return use_vectors, graph_vectors


def observe_mergers(graph: CategoryGraph, assigned: list[int], embeddings: np.ndarray, positive: str) -> dict:
    """Within-node distance, the sibling-edge distance, and class share."""
    names = []
    if assigned:
        names = [graph.categories[graph.category_of(sample_id)].name for sample_id in assigned]
    counts = Counter(names)
    total = max(len(assigned), 1)
    shares = {name: counts.get(name, 0) / total for name in (positive, "other")}
    if len(assigned) == 0:
        shares = {positive: 0.0, "other": 0.0}
    within = {}
    groups: dict[str, list[int]] = defaultdict(list)
    for index, name in enumerate(names):
        groups[name].append(index)
    for name in (positive, "other"):
        rows = groups.get(name, [])
        within[name] = None if len(rows) < 2 else mean_within_distance(embeddings[rows])
    between = None
    if groups.get(positive) and groups.get("other"):
        between = mean_cross_distance(embeddings[groups[positive]], embeddings[groups["other"]])
    key = "|".join(
        [
            _bin_distance(within[positive]),
            _bin_distance(within["other"]),
            _bin_distance(between),
            _bin_share(shares[positive]),
        ]
    )
    return {
        "key": key,
        "within": within,
        "between": {"mergers__other": between},
        "share": shares,
    }


def _bin_distance(value) -> str:
    if value is None or not np.isfinite(float(value)):
        return "m"
    number = float(value)
    if number < DISTANCE_EDGES[0]:
        return "0"
    if number < DISTANCE_EDGES[1]:
        return "1"
    return "2"


def _bin_share(value: float) -> str:
    number = float(value)
    if number < SHARE_EDGES[0]:
        return "0"
    if number < SHARE_EDGES[1]:
        return "1"
    if number < SHARE_EDGES[2]:
        return "2"
    return "3"


def run_interactive(
    *,
    task: str,
    seed: int,
    max_placed: int,
    checkpoints: list[int],
    device: str,
    output_dir: Path,
    action_fn=None,
    policy_name: str = "algorithmic",
    epochs: int = MAPPER_EPOCHS,
    classifier_epochs: int = CLASSIFIER_EPOCHS,
    pool_cap: int = POOL_CAP,
    round_size: int = ROUND_SIZE,
    reward_fn=None,
) -> dict:
    prep = prepare_task(task, seed, pool_cap=pool_cap)
    if len(prep["pool_ids"]) < max_placed * 2:
        raise ValueError(
            f"{task} pool has {len(prep['pool_ids'])} images, "
            f"which cannot place {max_placed} and a same-size random draw"
        )
    graph = CategoryGraph()
    positive_id = None
    other_id = None
    main_nodes: dict[str, str] = {}
    leaf_nodes: dict[tuple[str, str], str] = {}
    if task != "multiclass":
        positive_id = graph.create_category(prep["positive"])
        other_id = graph.create_category("other")
    mapper = FeatureMapper(prep["table"].in_dim, OUT_DIM, hidden_dim=HIDDEN_DIM)
    rng = np.random.default_rng(seed + 1)
    unlabeled = set(prep["pool_ids"])
    assigned: list[int] = []
    trained = False
    reports: list[dict] = []
    rewards: list[float] = []
    wanted = set(int(value) for value in checkpoints)
    round_number = 0
    actions: list[str] = []
    while unlabeled and len(assigned) < max_placed:
        round_number += 1
        embeddings = _assigned_embeddings(prep["table"], mapper, assigned, trained, device)
        observation = (
            observe_mergers(graph, assigned, embeddings, prep["positive"])
            if task == "mergers"
            else {"key": "na"}
        )
        mechanism = "algorithmic" if action_fn is None else action_fn(observation)
        actions.append(mechanism)
        take = min(round_size, max_placed - len(assigned), len(unlabeled))
        candidate_ids = np.array(sorted(unlabeled), dtype=np.int64)
        use_vectors, graph_vectors = _round_inputs(
            prep["table"], mapper, candidate_ids.tolist(), assigned, trained, device
        )
        chosen = recommend(
            candidate_ids,
            use_vectors,
            np.array(assigned, dtype=np.int64),
            graph_vectors,
            [graph.category_of(sample_id) for sample_id in assigned],
            mechanism,
            n=take,
            rng=rng,
            n_categories=graph.class_count(),
            round_index=round_number,
        )
        for sample_id in chosen:
            if task == "multiclass":
                _place_hierarchy(
                    graph, main_nodes, leaf_nodes, sample_id, prep["detail"][sample_id], round_number
                )
            else:
                category_id = positive_id if prep["label_of"][sample_id] == prep["positive"] else other_id
                graph.assign(sample_id, category_id, round_index=round_number)
            assigned.append(int(sample_id))
            unlabeled.discard(int(sample_id))
        trained_info = fit_map(
            mapper,
            prep["table"].take(assigned),
            assigned,
            graph,
            epochs,
            device,
        )
        if trained_info["steps"] > 0:
            trained = True
        if reward_fn is not None:
            rewards.append(float(reward_fn(list(assigned), mapper)))
        print(
            f"{task} seed {seed} round {round_number}: placed {len(assigned)} "
            f"action {mechanism} loss {trained_info['loss']}",
            flush=True,
        )
        if len(assigned) in wanted:
            arms = score_sets(
                {"recommended": list(assigned), "random": _random_ids(unlabeled, len(assigned), seed)},
                prep["eval_ids"],
                prep["target_of"],
                prep["table"],
                mapper,
                device,
                seed,
                classifier_epochs,
                task == "multiclass",
                positive_name=prep.get("positive"),
            )
            positives = None
            if prep.get("positive"):
                positives = int(
                    sum(prep["label_of"][sample_id] == prep["positive"] for sample_id in assigned)
                )
            cell = _cell_payload(
                protocol="interactive" if policy_name == "algorithmic" else "rl",
                task=task,
                seed=seed,
                placed=len(assigned),
                prep=prep,
                arms=arms,
                policy=policy_name,
                extra={
                    "actions": list(actions),
                    "rewards": list(rewards),
                    "round": round_number,
                    "mapper_epochs": epochs,
                    "classifier_epochs": classifier_epochs,
                    "device": device,
                    "recommended_positives": positives,
                },
            )
            write_json(Path(output_dir) / f"n{len(assigned)}" / "cell_metrics.json", cell)
            reports.append(cell)
    return {"reports": reports, "rewards": rewards, "actions": actions}


def _assigned_embeddings(table, mapper, assigned, trained, device) -> np.ndarray:
    if not assigned:
        return np.zeros((0, table.in_dim), dtype=np.float32)
    raw = table.take(assigned)
    if not trained:
        return raw
    return embed(mapper, raw, device)


def _random_ids(unlabeled: set[int], size: int, seed: int) -> list[int]:
    fork = np.random.default_rng(seed + 10007 + size)
    picked = fork.choice(sorted(unlabeled), size=size, replace=False)
    return [int(value) for value in np.asarray(picked).reshape(-1)]


def _place_hierarchy(graph, main_nodes, leaf_nodes, sample_id, detail, round_number) -> None:
    main, secondary = detail
    if main not in main_nodes:
        main_nodes[main] = graph.create_category(main)
    key = (main, secondary)
    if key not in leaf_nodes:
        leaf_nodes[key] = graph.create_category(secondary, parent_id=main_nodes[main])
    graph.assign(sample_id, leaf_nodes[key], round_index=round_number)


def prepare_task(task: str, seed: int, pool_cap: int = POOL_CAP, feature_path: Path | None = None) -> dict:
    feature_path = SUBSET_FEATURES if feature_path is None else Path(feature_path)
    if task == "multiclass":
        rows = read_expert_rows()
        present = _present(feature_path, [row[0] for row in rows])
        rows = [row for row in rows if row[0] in present]
        eval_rows, pool_rows, dropped, support = split_rows(
            rows, seed, EVAL_FRACTION, pool_cap, lambda row: row[1]
        )
        detail = {row[0]: (row[1], row[2]) for row in rows}
        target_of = {row[0]: row[1] for row in rows}
        label_of = target_of
        positive = None
    else:
        if task == "mergers":
            positive = "mergers"
            negatives = list(SECONDARY_NEGATIVES)
        elif task == "barred":
            positive = "barred_spirals"
            negatives = ["unbarred_spirals"]
        else:
            raise ValueError(f"unknown task {task}")
        rows = read_binary_rows(positive, negatives)
        present = _present(feature_path, [row[0] for row in rows])
        rows = [row for row in rows if row[0] in present]
        eval_rows, pool_rows, dropped, support = split_rows(
            rows, seed, EVAL_FRACTION, pool_cap, lambda row: row[1]
        )
        label_of = {row[0]: row[1] for row in rows}
        target_of = {
            sample_id: (positive if label == positive else "other")
            for sample_id, label in label_of.items()
        }
        detail = {}
    eval_ids = [int(row[0]) for row in eval_rows]
    pool_ids = [int(row[0]) for row in pool_rows]
    table = load_table(feature_path, eval_ids + pool_ids)
    return {
        "task": task,
        "positive": positive,
        "label_of": label_of,
        "target_of": lambda sample_id, mapping=target_of: mapping[int(sample_id)],
        "detail": detail,
        "eval_ids": eval_ids,
        "pool_ids": pool_ids,
        "table": table,
        "dropped": dropped,
        "support": support,
        "feature_path": str(feature_path),
        "labels_csv": str(EXPERT_CSV),
    }


def _present(path: Path, indices: list[int]) -> set[int]:
    from hitl_features.features import filter_catalog_indices

    return set(filter_catalog_indices(str(path), indices))


def run_import(
    *,
    source: str,
    seed: int,
    scales: list[int | str],
    device: str,
    output_dir: Path,
    epochs: int = MAPPER_EPOCHS,
    classifier_epochs: int = CLASSIFIER_EPOCHS,
) -> list[dict]:
    if source == "expert":
        rows = read_expert_rows()
        present = _present(SUBSET_FEATURES, [row[0] for row in rows])
        rows = [row for row in rows if row[0] in present]
        feature_path = SUBSET_FEATURES
        label_at = lambda row: row[1]
        duplicates = 0
        labels_csv = str(EXPERT_CSV)
        hierarchy = True
    elif source == "catalog":
        rows, duplicates = read_catalog_rows()
        present = _present(FULL_FEATURES, [row[0] for row in rows])
        rows = [row for row in rows if row[0] in present]
        feature_path = FULL_FEATURES
        label_at = lambda row: row[1]
        labels_csv = str(CATALOG_CSV)
        hierarchy = False
    else:
        raise ValueError(f"unknown source {source}")
    eval_rows, pool_rows, dropped, support = split_rows(
        rows, seed, EVAL_FRACTION, None, label_at
    )
    named_scales: list[tuple[str, int]] = []
    for scale in scales:
        if scale == "all":
            named_scales.append(("all", len(pool_rows)))
        else:
            named_scales.append((str(int(scale)), int(scale)))
    subsets = stratified_prefixes(pool_rows, [size for _, size in named_scales], seed, label_at)
    needed = [int(row[0]) for row in eval_rows + pool_rows]
    print(f"import {source} seed {seed}: loading {len(needed)} feature rows", flush=True)
    table = load_table(feature_path, needed)
    eval_ids = [int(row[0]) for row in eval_rows]
    target = {int(row[0]): row[1] for row in rows}
    detail = {int(row[0]): (row[1], row[2]) for row in rows} if hierarchy else {}
    reports = []
    for tier, scale in named_scales:
        train_rows = subsets[scale]
        train_ids = [int(row[0]) for row in train_rows]
        if hierarchy:
            graph = graph_from_hierarchy([(sample_id, [detail[sample_id][0], detail[sample_id][1]]) for sample_id in train_ids])
        else:
            graph = graph_from_labels([(sample_id, target[sample_id]) for sample_id in train_ids])
        mapper = FeatureMapper(table.in_dim, OUT_DIM, hidden_dim=HIDDEN_DIM)
        print(f"import {source} seed {seed}: training {len(train_ids)} rows", flush=True)
        trained = fit_map(mapper, table.take(train_ids), train_ids, graph, epochs, device)
        arms = score_sets(
            {"imported": train_ids},
            eval_ids,
            lambda sample_id, mapping=target: mapping[int(sample_id)],
            table,
            mapper,
            device,
            seed,
            classifier_epochs,
            True,
            positive_name=None,
        )
        renamed = {kind: arms[f"imported_{kind}"] for kind in FEATURE_KINDS}
        cell = {
            "protocol": "import",
            "source": source,
            "task": "multiclass",
            "seed": int(seed),
            "placed": int(len(train_ids)),
            "tier": tier,
            "scale_requested": int(scale),
            "n_train": int(len(train_ids)),
            "n_pool": int(len(pool_rows)),
            "n_eval": int(len(eval_ids)),
            "n_joined": int(len(rows)),
            "duplicate_indexes": int(duplicates),
            "dropped_classes": dropped,
            "class_support": support,
            "hierarchy": hierarchy,
            "mapper_steps": trained["steps"],
            "mapper_loss": trained["loss"],
            "mapper_epochs": epochs,
            "classifier_epochs": classifier_epochs,
            "device": device,
            "feature_path": str(feature_path),
            "labels_csv": labels_csv,
            "locked_holdout": "not read",
            "recycle_bin_trained": 0,
            "arms": renamed,
        }
        write_json(Path(output_dir) / f"n{len(train_ids)}" / "cell_metrics.json", cell)
        print(
            f"import {source} seed {seed} n {len(train_ids)} "
            f"mapped macro {renamed['mapped'].get('macro_roc_auc')}",
            flush=True,
        )
        reports.append(cell)
    return reports


def _cell_payload(protocol, task, seed, placed, prep, arms, policy, extra) -> dict:
    payload = {
        "protocol": protocol,
        "task": task,
        "policy": policy,
        "seed": int(seed),
        "placed": int(placed),
        "n_pool": int(len(prep["pool_ids"])),
        "n_eval": int(len(prep["eval_ids"])),
        "dropped_classes": prep["dropped"],
        "class_support": prep["support"],
        "positive": prep.get("positive"),
        "device": extra.get("device"),
        "feature_path": prep["feature_path"],
        "labels_csv": prep["labels_csv"],
        "locked_holdout": "not read",
        "recycle_bin_trained": 0,
        "arms": arms,
    }
    payload.update(extra)
    return clean(payload)


def mapped_reward(prep, assigned, mapper, device, seed, epochs) -> float:
    arms = score_sets(
        {"recommended": list(assigned)},
        prep["eval_ids"],
        prep["target_of"],
        prep["table"],
        mapper,
        device,
        seed,
        epochs,
        False,
        positive_name=prep.get("positive"),
    )
    value = arms["recommended_mapped"].get("roc_auc")
    if value is None:
        return 0.5
    return float(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2))


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value
