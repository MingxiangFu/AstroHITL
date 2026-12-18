"""Build the labeled lists, score the experimental grid and verify the resulting archive."""
from itertools import count
from statistics import mean, stdev

from galaxy10_contrasts import METRICS, REFERENCE, compare, key, load_scores, trajectories
from .grid import configurations
from .protocol import FAMILIES, PROTOCOL, REPEATS, SEED_START, new_manifest, write_json


def retained(family, manifest, build):
    """Yield each successful acquisition once, either replaying or repeating the screen."""
    if manifest is None:
        seeds = count(SEED_START)
    else:
        seeds = manifest["families"][family]["kept"]
    successes = 0
    for seed in seeds:
        series = build(family, seed)
        if not series:
            if manifest is not None:
                raise ValueError(f"Coverage mismatch for {family}, seed {seed}; check the input and environment.")
            continue
        successes += 1
        yield seed, series
        if successes == REPEATS:
            break


def summarize(directory, groups):
    """Aggregate this run's trajectories, without copying any reference scores."""
    cells = {}
    for family in FAMILIES:
        for cell in configurations(family):
            k = key(cell["family"], cell)
            cells[k] = dict(cell, seeds=groups[family]["kept"], n=REPEATS, scores={})
    for k, row in trajectories(directory):
        cell = cells[k]
        seed = row["seed"]
        if seed not in cell["seeds"] or str(seed) in cell["scores"]:
            raise ValueError(f"Unexpected or duplicate record: {k}, seed {seed}")
        cell["scores"][str(seed)] = {m: row[m] for m in METRICS}
    for k, cell in cells.items():
        if len(cell["scores"]) != REPEATS:
            raise ValueError(f"Incomplete results for {k}")
        for metric in METRICS:
            values = [cell["scores"][str(s)][metric] for s in cell["seeds"]]
            cell[metric + "_mean"] = mean(values)
            cell[metric + "_std"] = stdev(values)
    return {"protocol": PROTOCOL, "cells": list(cells.values())}


def run(out, device, images, table, labels, test, manifest):
    from .selection import screen
    from .scoring import score_seed

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "shared-test-ids.json", test)
    selection = manifest if manifest is not None else new_manifest()
    selection["mode"] = "retained" if manifest is not None else "rescreen"

    def build(family, seed):
        print(f"Screening {family}, seed {seed}", flush=True)
        return screen(family, seed, table, labels, test)

    for family in FAMILIES:
        seeds = []
        for seed, series in retained(family, manifest, build):
            seeds.append(seed)
            print(f"Scoring {family}, seed {seed} ({len(seeds)}/{REPEATS})", flush=True)
            score_seed(out, device, images, table, labels, test, family, seed, series)
        if manifest is None:
            records = [{"seed": s, "kept": s in seeds} for s in range(SEED_START, seeds[-1] + 1)]
            selection["families"][family] = {
                "kept": seeds, "records": records,
                "examined": len(records), "dropped": len(records) - len(seeds),
            }
        write_json(out / "class-complete-filter.json", selection)

    summary = summarize(out, selection["families"])
    write_json(out / "summary.json", summary)
    print(f"Wrote {len(summary['cells'])} configurations to {out / 'summary.json'}")
    changes = compare(load_scores(out), load_scores(REFERENCE))
    if changes:
        raise SystemExit("Differences at published precision:\n" + "\n".join(changes))
    print("All means and sample standard deviations match the reference at three decimals.")
