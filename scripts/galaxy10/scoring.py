"""Apply the benchmark classifiers to a screened set of acquisition trajectories."""
import h5py
import numpy as np

from hitl_features.extended_eval import embed
from hitl_features.mapper import FeatureMapper
from .grid import configurations
from .heads import score_baseline, score_head
from .protocol import LARGE_MAPPED, LARGE_RAW, MAPPER_EPOCHS, MID, POOL_SIZE, SMALL
from .resnet import fit_resnet, image_bank
from .selection import fit_fixed
from .splits import labeler, random_arm

HIDDEN = {
    "small_mapped": SMALL, "small_raw": SMALL,
    "mid_mapped": MID, "mid_raw": MID,
    "large_mapped": LARGE_MAPPED, "large_raw": LARGE_RAW,
}


def mapped_vectors(table, state, covered, device, hidden, dim):
    mapper = FeatureMapper(table.in_dim, dim, hidden_dim=hidden)
    mapper.load_state_dict(state)
    vectors = embed(mapper.to(device), table.take(covered), device)
    return dict(zip(covered, vectors))


def score_seed(out, device, images, table, labels, test, family, seed, series):
    runs = {(s.task, s.round_size, len(s.pool), s.coarse_budget): s for s in series}
    # The two ResNet tasks share one image bank. Other families never read pixels.
    if family == "shared":
        image_ids = series[0].pool + test
        with h5py.File(images, "r") as data:
            bank = image_bank(np.asarray(data["images"]), image_ids, device)
        index_of = {i: pos for pos, i in enumerate(image_ids)}

    for cell in configurations(family):
        task, kind = cell["task"], cell["family"]
        head = cell.get("head", "small_mapped")
        budget = cell.get("budget", cell.get("fine_budget", 512))
        size, pool = cell.get("round_size", 16), cell.get("pool", POOL_SIZE)
        prior = cell.get("coarse_budget", 0)
        run = runs[task, size, pool, prior]
        point = run.points[budget]
        ids = point.ids
        covered = run.pool + test
        label_of = labeler(labels, task)
        directory = out / kind / f"seed{seed}" / task
        if kind == "baselines":
            raw = dict(zip(covered, table.take(covered)))
            score_baseline(directory / head / "baseline.json", head, seed, task, ids, raw, test, label_of)
            continue
        if head == "resnet18":
            fit_resnet(directory / head / "trajectory.json", seed, device, task,
                       ids, test, label_of, bank, index_of)
            continue

        width, dim = cell.get("map_hidden", 256), cell.get("map_out", 32)
        if kind == "width":
            directory /= f"map{width}x{dim}"
        elif kind == "round":
            directory /= f"round{size}"
        elif kind == "pool":
            directory /= f"pool{pool}"
        elif kind in ("coarse", "coarse-barred"):
            directory /= f"coarse{prior}"
        if kind == "random":
            ids = random_arm(seed, run.pool, point.ids)
        mapped = head.endswith("_mapped")
        if mapped:
            state = point.state
            if kind in ("random", "width"):
                init = seed if kind == "random" else seed + width + dim
                state = fit_fixed(table, ids, label_of, init, width, dim)
            vectors = mapped_vectors(table, state, covered, device, width, dim)
        else:
            vectors = dict(zip(covered, table.take(covered)))
        metadata = dict(cell, head=head, budget=budget, mapper_epochs=MAPPER_EPOCHS if mapped else 0,
                        map_fit_on="all_labeled" if mapped else "none")
        score_head(directory / f"n{budget}" / head / "trajectory.json",
                   seed=seed, device=device, task=task, train_ids=ids, by_id=vectors,
                   test_ids=test, label_of=label_of, hidden=HIDDEN[head],
                   in_dim=dim if mapped else table.in_dim, extra=metadata)
