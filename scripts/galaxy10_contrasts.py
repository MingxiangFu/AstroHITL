"""Reconstruct the paired AUC contrasts and descriptive workflow counts."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

from galaxy10.protocol import (EPOCH_CAP, HOLDOUT, PATIENCE, PROTOCOL, REPEATS,
                               SCALES as BUDGETS, TASKS, VALIDATION)

METRICS = ("roc_auc", "average_precision")
N_CONTRASTS = 16
REFERENCE = Path(__file__).resolve().parents[1] / "docs/galaxy10/summary.json"
KEYS = dict(default="budget head", random="budget head", baselines="head",
            capacity="head", width="map_hidden map_out budget", pool="pool budget",
            round="round_size head budget", coarse="coarse_budget fine_budget",
            **{"coarse-barred": "coarse_budget fine_budget"})


def key(family, row):
    return (family, row["task"], *(row[k] for k in KEYS[family].split()))


def trajectories(path):
    # The original record bundle omits the holdout file. Fresh runs can
    # additionally be checked against the exact test IDs when provided.
    test_file = path / "shared-test-ids.json"
    test_ids = json.loads(test_file.read_text()) if test_file.exists() else []
    test = set(test_ids)
    if test_file.exists() and (len(test) != HOLDOUT or len(test_ids) != HOLDOUT):
        raise ValueError("Expected 5303 distinct test IDs")
    partitions = {}
    for name in ("trajectory.json", "baseline.json"):
        for file in path.rglob(name):
            family = file.relative_to(path).parts[0]
            if family not in KEYS:
                continue
            row = json.loads(file.read_text())
            n = row.get("budget", row.get("fine_budget", 512))
            fit, val = set(row["fit_ids"]), set(row["val_ids"])
            if (row["protocol"] != PROTOCOL or row["n_eval"] != HOLDOUT
                    or row["n_labeled"] != n or n not in BUDGETS
                    or row["n_val"] != round(0.2 * n) or row["n_fit"] + row["n_val"] != n
                    or len(fit) != len(row["fit_ids"]) or len(val) != len(row["val_ids"])
                    or len(fit) != row["n_fit"] or len(val) != row["n_val"]
                    or fit & val or (fit | val) & test
                    or row["validation_source"] != VALIDATION
                    or row["test_used_for_stopping"] is not False):
                raise ValueError(f"Unexpected protocol or partition: {file}")
            if family in ("default", "random", "baselines", "capacity", "width"):
                group = ("random" if family == "random" else "recommended",
                         row["task"], row["seed"], n)
                if partitions.setdefault(group, (fit, val)) != (fit, val):
                    raise ValueError(f"Non-matching classifier split: {file}")
            if name == "trajectory.json":
                loss = row["val_loss"]
                if (len(loss) != row["epochs_ran"] or row["patience"] != PATIENCE
                        or row["epoch_cap"] != EPOCH_CAP or row["best_epoch"] != loss.index(min(loss)) + 1):
                    raise ValueError(f"Unexpected checkpoint: {file}")
            yield key(family, row), row


def load_scores(path):
    """Accept an embedded score archive or a shared-test output directory."""
    summary = path / "summary.json" if path.is_dir() else path
    data = json.loads(summary.read_text())
    if data["protocol"] != PROTOCOL:
        raise ValueError("Expected the Galaxy10 shared-test protocol")
    records = {}
    if path.is_dir():
        for k, row in trajectories(path):
            scores = records.setdefault(k, {})
            if row["seed"] in scores:
                raise ValueError(f"Duplicate seed: {k}")
            scores[row["seed"]] = tuple(row[m] for m in METRICS)
    checked = set()
    for cell in data["cells"]:
        k = key(cell["family"], cell)
        if not path.is_dir():
            records[k] = {int(s): tuple(row[m] for m in METRICS)
                          for s, row in cell["scores"].items()}
        scores = records[k]
        if (k in checked or cell["n"] != REPEATS or len(scores) != REPEATS
                or sorted(scores) != sorted(cell["seeds"])):
            raise ValueError(f"Duplicate or incomplete cell: {k}")
        checked.add(k)
        for i, metric in enumerate(METRICS):
            values = [v[i] for v in scores.values()]
            if not all(0 <= x <= 1 for x in values):
                raise ValueError(f"Invalid {metric}: {k}")
            for stat, ending in ((mean, "_mean"), (stdev, "_std")):
                if not math.isclose(stat(values), cell[metric + ending], abs_tol=1e-12):
                    raise ValueError(f"Summary mismatch: {k} {metric}{ending}")
    if len(records) != 166 or checked != records.keys():
        raise ValueError("Expected 166 complete configurations")
    return records


def compare(scores, reference):
    """Check the condition and seed identities before comparing published precision."""
    if scores.keys() != reference.keys():
        raise ValueError("Configuration mismatch")
    changes = []
    for k, cell in scores.items():
        if cell.keys() != reference[k].keys():
            raise ValueError(f"Seed mismatch: {k}")
        for i, metric in enumerate(METRICS):
            for stat in (mean, stdev):
                a, b = [f"{stat(v[i] for v in source.values()):.3f}"
                        for source in (cell, reference[k])]
                if a != b:
                    changes.append(f"{k} {metric} {stat.__name__}: {a} (reference {b})")
    return changes


def paired(left, right, metric=0):
    if left.keys() != right.keys() or len(left) != REPEATS:
        raise ValueError("Expected ten matching seed IDs")
    return [left[s][metric] - right[s][metric] for s in sorted(left)]


def contrast(task, label, n, left, right):
    ds = paired(left, right)
    delta, sd = mean(ds), stdev(ds)
    radius = t.ppf(1 - .05 / (2 * N_CONTRASTS), df=len(ds)-1) * sd / math.sqrt(len(ds))
    return dict(task=task, contrast=label, budget=n, delta=delta, sd=sd,
                lower=delta-radius, upper=delta+radius, wins=sum(x > 0 for x in ds),
                ap_delta=mean(paired(left, right, 1)))


def contrasts(records):
    rows = []
    for task in TASKS:
        a, b, c, d = (records[arm, task, 512, head] for arm in ("default", "random")
                      for head in ("small_mapped", "small_raw"))
        for label, left, right in (
                ("Mapped - raw, recommended", a, b), ("Mapped - raw, random", c, d),
                ("Recommended - random, mapped", a, c), ("Recommended - random, raw", b, d)):
            rows.append(contrast(task, label, 512, left, right))
        for n in BUDGETS:
            rows.append(contrast(task, "Workflow", n, records["default", task, n, "small_mapped"],
                                 records["random", task, n, "small_raw"]))
    if len(rows) != N_CONTRASTS:
        raise ValueError("The multiplicity correction must cover every contrast")
    return rows


def transfer_counts(records):
    """Count cells using unrounded means, not the rounded manuscript entries."""
    for family, task in zip(("coarse", "coarse-barred"), TASKS):
        for i, metric in enumerate(METRICS):
            diffs = [mean(paired(records[family, task, c, n], records[family, task, 0, n], i))
                     for c in BUDGETS for n in BUDGETS]
            yield task, metric, sum(x > 0 for x in diffs), len(diffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=REFERENCE,
                        help="Score archive JSON or directory with summary and trajectories")
    args = parser.parse_args()
    scores = load_scores(args.source)
    print("Verified 166 configurations with ten seeds each.")
    changes = compare(scores, load_scores(REFERENCE)) if args.source != REFERENCE else []
    rows = contrasts(scores)
    for row in rows:
        print(json.dumps(row))
    workflows = [r for r in rows if r["contrast"] == "Workflow"]
    print("Workflow: higher mean AUC in {}/{} and higher mean AP in {}/{} settings; "
          "higher AUC in {}/{} seed pairs.".format(
              sum(r["delta"] > 0 for r in workflows), len(workflows),
              sum(r["ap_delta"] > 0 for r in workflows), len(workflows),
              sum(r["wins"] for r in workflows), len(workflows) * REPEATS))
    print("Adjusted AUC intervals containing zero:",
          sum(r["lower"] <= 0 <= r["upper"] for r in rows), "of", len(rows))
    for task, metric, higher, total in transfer_counts(scores):
        print(f"{task} {metric}: higher with reuse in {higher}/{total} settings")
    if changes:
        raise SystemExit("\n".join(changes))
    if args.source != REFERENCE:
        print("All means and sample standard deviations match the reference at three decimals.")
