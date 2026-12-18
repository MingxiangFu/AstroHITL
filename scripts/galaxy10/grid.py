"""Define the benchmark independently of the published scores."""
from itertools import product

from .protocol import ROUND_SIZES, SCALES, TASKS, WIDTHS

SMALL_HEADS = ("small_mapped", "small_raw")
BASELINES = ("logistic", "nearest_class_mean")
CAPACITY = ("mid_mapped", "large_mapped", "mid_raw", "large_raw", "resnet18")
POOLS = (1000, 5000, 10000)


def configurations(family):
    """Yield one descriptor per result cell, not one per seed."""
    if family in ("coarse", "coarse-barred"):
        task = TASKS[0] if family == "coarse" else TASKS[1]
        for prior, budget in product((0, *SCALES), SCALES):
            yield dict(family=family, task=task, coarse_budget=prior, fine_budget=budget,
                       initialization="continued" if prior else "from_scratch")
        return
    for task in TASKS:
        if family == "shared":
            for arm, budget, head in product(("default", "random"), SCALES, SMALL_HEADS):
                yield dict(family=arm, task=task, budget=budget, head=head,
                           arm="recommended" if arm == "default" else "random")
            for head in BASELINES:
                yield dict(family="baselines", task=task, head=head)
            for head in CAPACITY:
                yield dict(family="capacity", task=task, head=head)
            for (hidden, dim), budget in product(WIDTHS, (256, 512)):
                yield dict(family="width", task=task, budget=budget, map_hidden=hidden, map_out=dim)
        elif family == "round":
            for size, budget, head in product(ROUND_SIZES, (256, 512), SMALL_HEADS):
                yield dict(family=family, task=task, round_size=size, budget=budget, head=head)
        elif family == "pool":
            for size, budget in product(POOLS, SCALES):
                yield dict(family=family, task=task, pool=size, budget=budget)
        else:
            raise ValueError(f"Unknown screen: {family}")
