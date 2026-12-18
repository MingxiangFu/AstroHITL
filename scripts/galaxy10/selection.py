"""Cumulative CPU mapper fits and class-complete selection for one family/seed."""

from dataclasses import dataclass

import numpy as np
import torch

from hitl_features.extended_eval import _round_inputs, fit_map
from hitl_features.graph import CategoryGraph
from hitl_features.mapper import FeatureMapper
from hitl_features.recommend import recommend

from .protocol import MAPPER_EPOCHS, ROUND_SIZES, SCALES, TASKS, classes
from .splits import alternate_pools, candidate_pool, labeler, random_arm

COARSE = ("disturbed_merging",) * 2 + ("smooth",) * 3 + ("spiral",) * 3 + ("edge_on",) * 2


@dataclass
class Point:
    ids: list
    state: dict
    rng: dict


@dataclass
class Series:
    task: str
    pool: list
    points: dict
    round_size: int = 16
    coarse_budget: int = 0


class Trajectory:
    """Continue mapper weights across rounds; each fine stage starts a new graph."""

    def __init__(self, table, label_of, seed, pool, *, previous=None, hidden=256, out_dim=32):
        self.table = table
        self.label_of = label_of
        self.pool = set(pool)
        self.assigned = []
        self.nodes = {}
        self.graph = CategoryGraph()
        self.trained = previous is not None
        if previous is None:
            torch.manual_seed(seed + 32)
        self.mapper = FeatureMapper(table.in_dim, out_dim, hidden_dim=hidden)
        self.rng = np.random.default_rng(seed + 1)
        if previous is not None:
            self.mapper.load_state_dict(previous.state)
            self.rng.bit_generator.state = previous.rng
            self.pool.difference_update(previous.ids)

    def choose(self, size, number):
        candidates = np.array(sorted(self.pool), dtype=np.int64)
        vectors, references = _round_inputs(
            self.table, self.mapper, candidates.tolist(), self.assigned, self.trained, "cpu"
        )
        names = [self.graph.categories[self.graph.category_of(i)].name for i in self.assigned]
        selected = recommend(
            candidates, vectors, np.array(self.assigned, dtype=np.int64), references, names,
            "algorithmic", n=size, rng=self.rng, n_categories=self.graph.class_count(), round_index=number,
        )
        if len(selected) != size:
            raise ValueError("Recommender returned the wrong number of images")
        return selected

    def update(self, chosen, number):
        for value in chosen:
            i = int(value)
            self.pool.remove(i)
            name = self.label_of(i)
            if name not in self.nodes:
                self.nodes[name] = self.graph.create_category(name)
            self.graph.assign(i, self.nodes[name], round_index=number)
            self.assigned.append(i)
        info = fit_map(self.mapper, self.table.take(self.assigned), self.assigned,
                       self.graph, MAPPER_EPOCHS, "cpu")
        steps = int(info["steps"])
        if steps not in (0, MAPPER_EPOCHS):
            raise ValueError(f"Unexpected map training length: {steps}")
        self.trained |= steps > 0

    def advance(self, budget, size):
        while len(self.assigned) < budget:
            number = len(self.assigned) // size + 1
            self.update(self.choose(size, number), number)
        state = {k: v.detach().cpu().clone() for k, v in self.mapper.state_dict().items()}
        return Point(self.assigned.copy(), state, self.rng.bit_generator.state)


def fit_fixed(table, ids, label_of, seed, hidden=256, out_dim=32):
    """Replay a fixed labeling order for the random arm and mapper-width sweep."""
    run = Trajectory(table, label_of, seed, ids, hidden=hidden, out_dim=out_dim)
    for start in range(0, len(ids), 16):
        run.update(ids[start:start + 16], start // 16 + 1)
    if not run.trained:
        raise ValueError("No map update on a class-complete list")
    return run.mapper.state_dict()


def _shared(table, labels, seed, pool):
    runs = {}
    result = []
    for task in TASKS:
        run = Trajectory(table, labeler(labels, task), seed, pool)
        first = run.advance(64, 16)
        if set(run.nodes) != set(classes(task)):
            return []
        runs[task] = run
        result.append(Series(task, pool, {64: first}))
    for series in result:
        run = runs[series.task]
        for budget in SCALES[1:]:
            series.points[budget] = run.advance(budget, 16)
        for point in series.points.values():
            ids = random_arm(seed, pool, point.ids)
            if {run.label_of(i) for i in ids} != set(classes(series.task)):
                return []
    return result


def _coarse(table, labels, seed, pool, task):
    run = Trajectory(table, lambda i: COARSE[labels[i]], seed, pool)
    coarse = {n: run.advance(n, 16) for n in SCALES}
    if any({run.label_of(i) for i in point.ids} != set(COARSE) for point in coarse.values()):
        return []
    result = []
    # Continue both the mapper and the generator, excluding every coarse ID.
    # The reference uses the original full pool, with neither state restored.
    for n in (*SCALES, 0):
        fine = Trajectory(table, labeler(labels, task), seed, pool, previous=coarse.get(n))
        points = {}
        for budget in SCALES:
            points[budget] = fine.advance(budget, 16)
            if set(fine.nodes) != set(classes(task)):
                return []
        result.append(Series(task, pool, points, coarse_budget=n))
    return result


def screen(family, seed, table, labels, test):
    """Return all series for a retained seed, or an empty list on missing classes."""
    pool = candidate_pool(seed, len(labels), test)
    if family == "shared":
        return _shared(table, labels, seed, pool)
    if family in ("coarse", "coarse-barred"):
        task = "galaxy10" if family == "coarse" else "barred_vs_others"
        return _coarse(table, labels, seed, pool, task)
    if family == "round":
        variants = [(pool, size) for size in ROUND_SIZES]
        budgets = (256, 512)
    elif family == "pool":
        variants = [(ids, 16) for ids in alternate_pools(seed, len(labels), test, pool)]
        budgets = SCALES
    else:
        raise ValueError(f"Unknown family: {family}")
    result = []
    for candidates, size in variants:
        for task in TASKS:
            run = Trajectory(table, labeler(labels, task), seed, candidates)
            points = {}
            for budget in budgets:
                points[budget] = run.advance(budget, size)
                if set(run.nodes) != set(classes(task)):
                    return []
            result.append(Series(task, candidates, points, round_size=size))
    return result
