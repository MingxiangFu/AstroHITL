#!/usr/bin/env python
"""Draw the AstroHITL workflow and three Galaxy10 shared-test figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from galaxy10.protocol import PROTOCOL, REPEATS, SCALES

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "docs" / "galaxy10" / "summary.json"
OUT = ROOT / "runs" / "figures"
BUDGETS = LENGTHS = SCALES
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"
TASKS = (("galaxy10", "Ten classes"), ("barred_vs_others", "Barred vs. rest"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 200,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.edgecolor": "black",
    "hatch.linewidth": 0.7,
    "legend.frameon": True,
    "legend.edgecolor": "0.35",
    "legend.fancybox": False,
})


def load_summary(path=None) -> list[dict]:
    payload = json.loads((path or SUMMARY).read_text())
    if payload.get("protocol") != PROTOCOL:
        raise SystemExit(f"unexpected protocol: {payload.get('protocol')}")
    cells = payload["cells"]
    if len(cells) != 166 or any(c["n"] != REPEATS for c in cells):
        raise SystemExit("Expected all 166 configurations including the capacity run.")
    return cells


def one(cells: list[dict], **fields) -> tuple[float, float, int]:
    hits = [cell for cell in cells if all(cell.get(key) == value for key, value in fields.items())]
    if len(hits) != 1:
        raise SystemExit(f"expected one cell for {fields}, found {len(hits)}")
    cell = hits[0]
    return float(cell["roc_auc_mean"]), float(cell["roc_auc_std"]), int(cell["n"])


def load_settings(cells: list[dict]) -> dict:
    data = {"pool": {}, "width": {}, "head": {}, "round": {}}
    for task in ("galaxy10", "barred_vs_others"):
        for budget in BUDGETS:
            data["pool"][(2500, task, budget)] = one(
                cells, family="default", head="small_mapped", arm="recommended", task=task, budget=budget,
            )
            for size in (1000, 5000, 10000):
                data["pool"][(size, task, budget)] = one(
                    cells, family="pool", pool=size, task=task, budget=budget,
                )
            if budget in (256, 512):
                data["round"][(16, task, budget)] = one(
                    cells, family="default", head="small_mapped", arm="recommended", task=task, budget=budget,
                )
                for size in (8, 32, 64):
                    data["round"][(size, task, budget)] = one(
                        cells, family="round", round_size=size, head="small_mapped", task=task, budget=budget,
                    )
        data["width"][(256, 32, task)] = one(
            cells, family="default", head="small_mapped", arm="recommended", task=task, budget=512,
        )
        for hidden in (64, 256, 1024):
            for out_dim in (8, 32, 128):
                if (hidden, out_dim) == (256, 32):
                    continue
                data["width"][(hidden, out_dim, task)] = one(
                    cells, family="width", map_hidden=hidden, map_out=out_dim, task=task, budget=512,
                )
        data["head"][("small_mapped", task)] = data["width"][(256, 32, task)]
        data["head"][("small_raw", task)] = one(
            cells, family="default", head="small_raw", arm="recommended", task=task, budget=512,
        )
        for head in ("mid_mapped", "large_mapped", "mid_raw", "large_raw", "resnet18"):
            data["head"][(head, task)] = one(cells, family="capacity", head=head, task=task)
    return data


def load_coarse(cells: list[dict]) -> tuple[dict, dict]:
    built = {}
    for family in ("coarse", "coarse-barred"):
        slot = {"continued": {}, "scratch": {}}
        rows = [cell for cell in cells if cell.get("family") == family]
        if not rows:
            raise SystemExit(f"no cells for {family}")
        for cell in rows:
            coarse_n = 0 if cell.get("coarse_budget") is None else int(cell["coarse_budget"])
            fine_n = int(cell["fine_budget"])
            record = {
                "roc": (float(cell["roc_auc_mean"]), float(cell["roc_auc_std"]), int(cell["n"])),
                "ap": (
                    float(cell["average_precision_mean"]),
                    float(cell["average_precision_std"]),
                    int(cell["n"]),
                ),
            }
            if cell.get("initialization") == "from_scratch":
                slot["scratch"][fine_n] = record
            else:
                slot["continued"][(coarse_n, fine_n)] = record
        if set(slot["scratch"]) != set(LENGTHS):
            raise SystemExit(f"{family} from-scratch lengths are {sorted(slot['scratch'])}")
        expected = {(coarse_n, fine_n) for coarse_n in LENGTHS for fine_n in LENGTHS}
        if set(slot["continued"]) != expected:
            raise SystemExit(f"{family} continued grid is incomplete")
        built[family] = slot
    return built["coarse"], built["coarse-barred"]


def polish(ax, grid="y"):
    ax.tick_params(axis="both", labelsize=15, width=0.8, length=3.5, pad=3)
    ax.minorticks_off()
    ax.set_axisbelow(True)
    if grid == "y":
        ax.yaxis.grid(True, linestyle="-", linewidth=0.5, color="0.85", zorder=0)
    elif grid == "x":
        ax.xaxis.grid(True, linestyle="-", linewidth=0.5, color="0.85", zorder=0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("black")
    ax.xaxis.label.set_size(16)
    ax.yaxis.label.set_size(16)


def nice_limits(pairs, step=0.05):
    lows, highs = [], []
    for mean, std, _count in pairs:
        err = 0.0 if std is None else std
        lows.append(mean - err)
        highs.append(mean + err)
    pad = max(0.02, 0.12 * (max(highs) - min(lows)))
    lo = max(0.0, float(np.floor((min(lows) - pad) / step) * step))
    hi = float(np.ceil((max(highs) + pad) / step) * step)
    if hi <= lo:
        hi = lo + step
    return lo, hi


def draw_dataflow():
    fig, ax = plt.subplots(figsize=(8, 4.55))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 8), ylim=(0, 4.55))
    ax.axis("off")
    ink, warm = "#25384A", "#9B4819"

    def node(x, y, w, text, edge=ink, fill="white"):
        ax.add_patch(FancyBboxPatch((x-w/2, y-.32), w, .64,
                     boxstyle="round,pad=0,rounding_size=0.055", linewidth=1.3,
                     facecolor=fill, edgecolor=edge))
        ax.text(x, y, text, fontsize=11.5, color=ink, ha="center", va="center")

    def arrow(x1, y1, x2, y2, color=ink):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(
            arrowstyle="-|>", mutation_scale=13, linewidth=1.4, color=color,
            shrinkA=1, shrinkB=1))

    for x, title in ((.10, "Image encoding"), (4.05, "Features"), (6.12, "Classification")):
        ax.text(x, 4.27, title, color=ink, fontsize=12, weight="bold")
    node(.78, 3.66, 1.36, "Galaxy\nimages")
    node(2.72, 3.66, 1.67, "Frozen encoder\nFAMA-B")
    node(4.87, 3.66, 1.65, "Raw embedding\n768 values", ink, "#E9EEF3")
    node(7, 3.66, 1.76, "Raw head\nClass scores")
    arrow(1.46, 3.66, 1.885, 3.66)
    arrow(3.555, 3.66, 4.045, 3.66)
    arrow(5.695, 3.66, 6.12, 3.66)
    node(4.87, 2.50, 1.65, "Trainable\ncontrastive map", BLUE, "#E1F3FB")
    node(4.87, 1.34, 1.65, "Mapped vector\n32 values", BLUE, "#E1F3FB")
    node(7, 1.34, 1.76, "Mapped head\nClass scores")
    arrow(4.87, 3.34, 4.87, 2.82)
    arrow(4.87, 2.18, 4.87, 1.66, BLUE)
    arrow(5.695, 1.34, 6.12, 1.34, BLUE)
    ax.text(7, 2.50, "Same labeled images,\ndifferent inputs", ha="center",
            va="center", color=ink, fontsize=10.5, style="italic")
    node(1.05, 1.34, 1.90, "Expert labels\nor catalog labels", warm, "#FFF0DF")
    node(1.05, 2.50, 1.90, "Labeled examples\nCategory graph", warm, "#FFF0DF")
    node(2.99, 1.34, 1.50, "Rank next\ncandidates", BLUE)
    arrow(1.05, 1.66, 1.05, 2.18, warm)
    arrow(2, 2.50, 4.045, 2.50, warm)
    ax.text(3.02, 2.61, "Update weights", color=warm, ha="center", fontsize=11)
    arrow(4.045, 1.34, 3.74, 1.34, BLUE)
    arrow(2.24, 1.34, 2, 1.34, BLUE)
    ax.text(.12, .58, "Labeling loop", color=ink, fontsize=12, weight="bold")
    ax.text(.12, .23, "Start with a random batch. After each update, rank the pool using mapped distances.",
            color=ink, fontsize=10.9)
    return fig


def draw_budget(cells):
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.4), sharex=True, sharey="col")
    fig.subplots_adjust(left=.105, right=.98, top=.92, bottom=.22, hspace=.39, wspace=.31)
    x = np.arange(len(BUDGETS))
    for row, (task, title) in enumerate(TASKS):
        for col, (metric, name) in enumerate((("roc_auc", "ROC AUC"), ("average_precision", "Average precision"))):
            ax = axes[row, col]
            for i, (head, color, marker) in enumerate((("raw", VERMILLION, "s"), ("mapped", BLUE, "o"))):
                for j, (arm, style) in enumerate((("recommended", "-"), ("random", "--"))):
                    values = []
                    for n in BUDGETS:
                        cell, = [c for c in cells if c.get("arm") == arm and c.get("budget") == n
                                 and c["task"] == task and c.get("head") == "small_" + head
                                 and c["family"] in ("default", "random")]
                        values.append(cell)
                    ax.errorbar(x + .093 * (2*i+j-1.5), [v[metric+"_mean"] for v in values],
                                yerr=[v[metric+"_std"] for v in values], color=color, marker=marker,
                                mfc="white" if j else color, ls=style, capsize=2, lw=1.4,
                                label=f"{head.capitalize()}, {arm}")
            ax.set_xticks(x, BUDGETS)
            ax.set_title(title, fontsize=12, weight="bold")
            ax.set_ylabel(name, fontsize=12)
            ax.tick_params(labelsize=11)
            ax.grid(axis="y", color=".88")
            ax.set_axisbelow(True)
            if row:
                ax.set_xlabel("Labeled images", fontsize=12)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2,
               fontsize=11, frameon=False, bbox_to_anchor=(.5, .012))
    return fig


def draw_settings(data):
    # Each panel owns its heading and legend; neither occupies an axis margin.
    fig = plt.figure(figsize=(8.4, 9.25))
    grid = fig.add_gridspec(2, 2, left=.105, right=.975, top=.985, bottom=.068,
                            hspace=.29, wspace=.53)
    for index, title in enumerate(("(a) Candidate pool", "(b) Map: hidden × output",
                                   "(c) Classifier", "(d) Images per round")):
        split = index in (0, 3)
        sub = grid[index // 2, index % 2].subgridspec(
            3, 1, height_ratios=[.62, 1, 1], hspace=.45)
        header = fig.add_subplot(sub[0])
        header.axis("off")
        header.text(.5, .98, title, va="top", ha="center", fontsize=13, weight="bold")
        if split:
            for j, (task, name) in enumerate(TASKS):
                ax = fig.add_subplot(sub[j+1])
                ax.set_title(name, fontsize=11, pad=4)
                if index == 0:
                    ticks = BUDGETS
                    series = [(str(p), [data["pool"][p, task, n] for n in ticks])
                              for p in (1000, 2500, 5000, 10000)]
                else:
                    ticks = (8, 16, 32, 64)
                    series = [(f"{n} labels", [data["round"][r, task, n] for r in ticks])
                              for n in (256, 512)]
                for i, (label, entries) in enumerate(series):
                    y, err, _ = zip(*entries)
                    ax.errorbar(np.arange(4) + (i-(len(series)-1)/2)*.105, y, yerr=err,
                                marker="os^D"[i], color=(BLUE, VERMILLION, GREEN, "#805399")[i],
                                ms=5, lw=1.3, elinewidth=1, capsize=1.8, label=label,
                                ls=("-", "--", ":", "-.")[i])
                ax.set_xticks(range(4), ticks)
                ax.set_xlim(-.42, 3.42)
                lo, hi = nice_limits([point for _, entries in series for point in entries])
                bounds = (.45, .90) if index == 0 else (.60, .86)
                ax.set_ylim(min(lo, bounds[0]), max(hi, bounds[1]))
                ax.set_ylabel("ROC AUC", fontsize=11)
                ax.tick_params(labelsize=10.5, labelbottom=bool(j))
                ax.grid(axis="y", color=".88")
                ax.set_axisbelow(True)
            ax.set_xlabel("Labeled images" if index == 0 else "Images per round", fontsize=11)
        else:
            ax = fig.add_subplot(sub[1:])
            if index == 1:
                keys = [(h, o) for h in (64, 256, 1024) for o in (8, 32, 128)]
                labels = [f"{h}×{o}" for h, o in keys]
                ax.axhspan(3.5, 4.5, facecolor="#E1E8EE")
            else:
                keys = [(h,) for h in ("small_mapped", "mid_mapped", "large_mapped",
                                       "small_raw", "mid_raw", "large_raw", "resnet18")]
                labels = ["Small mapped", "Mid mapped", "Large mapped", "Small raw",
                          "Mid raw", "Large raw", "ResNet-18"]
                # Accommodate the long labels at the outer edge of the page.
                pos = ax.get_position()
                ax.set_position([pos.x0+.071, pos.y0, pos.width-.071, pos.height])
            for j, (task, name) in enumerate(TASKS):
                source = data["width" if index == 1 else "head"]
                x, err, _ = zip(*(source[k+(task,)] for k in keys))
                ax.errorbar(x, np.arange(len(keys)) + (j-.5)*.32, xerr=err,
                            fmt=("o", "s")[j], color=(BLUE, VERMILLION)[j], ms=5,
                            capsize=2.2, elinewidth=1.25, label=name)
            ax.set_yticks(range(len(keys)), labels)
            ax.set_ylim(len(keys)-.5, -.5)
            ax.set_xlim(nice_limits(list(source.values())))
            ax.tick_params(labelsize=10.5)
            ax.set_xlabel("ROC AUC", fontsize=11)
            ax.grid(axis="x", color=".88")
            ax.set_axisbelow(True)
        header.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2,
                      fontsize=10, handlelength=1.6, columnspacing=.85, handletextpad=.4,
                      borderaxespad=0, borderpad=0, frameon=False)
    return fig


def inheritance_series(ax, stats, metric, label_lines):
    styles = ((64, BLUE, "o"), (128, ORANGE, "s"), (256, GREEN, "^"), (512, VERMILLION, "D"))
    x = np.arange(len(LENGTHS), dtype=float)
    dodges = np.linspace(-0.18, 0.18, len(styles) + 1)
    pairs = []
    for dodge, (coarse_n, color, marker) in zip(dodges, styles):
        xs, ys, ye = [], [], []
        for index, fine_n in enumerate(LENGTHS):
            mean, std, count = stats["continued"][(coarse_n, fine_n)][metric]
            pairs.append((mean, std, count))
            xs.append(x[index] + dodge)
            ys.append(mean)
            ye.append(std)
        ax.errorbar(
            xs, ys, yerr=ye, color=color, linestyle="-", marker=marker,
            markersize=6.0, markerfacecolor=color, markeredgecolor="black",
            markeredgewidth=0.5, linewidth=1.6, elinewidth=0.95, capsize=2.2, capthick=0.9,
            label=f"Continued, {coarse_n} coarse labels" if label_lines else None, zorder=3,
        )
    xs, ys, ye = [], [], []
    for index, fine_n in enumerate(LENGTHS):
        mean, std, count = stats["scratch"][fine_n][metric]
        pairs.append((mean, std, count))
        xs.append(x[index] + dodges[-1])
        ys.append(mean)
        ye.append(std)
    ax.errorbar(
        xs, ys, yerr=ye, color="black", linestyle="--", marker="o",
        markersize=5.8, markerfacecolor="white", markeredgecolor="black",
        markeredgewidth=1.1, linewidth=1.6, elinewidth=0.95, capsize=2.2, capthick=0.9,
        label="From scratch, 0 coarse labels" if label_lines else None, zorder=4,
    )
    ax.set_xlim(-0.62, 3.62)
    ax.set_xticks(x)
    ax.set_xticklabels([str(fine_n) for fine_n in LENGTHS])
    return pairs


def draw_coarse_combined(ten_class, barred):
    fw, fh = 7.55, 8.35
    fig = plt.figure(figsize=(fw, fh))
    panels = (
        (ten_class, "roc", 0.98, 5.05, "ROC AUC", False),
        (ten_class, "ap", 4.55, 5.05, "Average precision", False),
        (barred, "roc", 0.98, 1.72, "ROC AUC", True),
        (barred, "ap", 4.55, 1.72, "Average precision", True),
    )
    limits = {"roc": [], "ap": []}
    axes = []
    for index, (stats, metric, x0, y0, ylabel, show_xlabel) in enumerate(panels):
        ax = fig.add_axes([x0 / fw, y0 / fh, 2.62 / fw, 2.42 / fh])
        pairs = inheritance_series(ax, stats, metric, label_lines=(index == 0))
        limits[metric].extend(pairs)
        ax.set_ylabel(ylabel)
        if show_xlabel:
            ax.set_xlabel("Number of fine labels")
        axes.append(ax)
    for ax, (_stats, metric, *_rest) in zip(axes, panels):
        lo, hi = nice_limits(limits[metric], step=0.05)
        ax.set_ylim(lo, hi)
        ax.set_yticks([tick for tick in ax.get_yticks() if lo - 1e-9 <= tick <= hi + 1e-9])
        polish(ax)
        ax.tick_params(axis="both", labelsize=13)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
    fig.text(3.78 / fw, 7.78 / fh, "Ten-class morphology", fontsize=15, ha="center", va="center")
    fig.text(3.78 / fw, 4.42 / fh, "Barred spirals versus the other types", fontsize=15, ha="center", va="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=2, fontsize=11, frameon=True,
        bbox_to_anchor=(0.50, 0.008), handlelength=2.6, borderpad=0.35,
        columnspacing=1.0, labelspacing=0.30,
    )
    return fig


def save_fig(fig, stem: str, out=OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", dpi=200, facecolor="white")
    fig.savefig(out / f"{stem}.png", dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    cells = load_summary(args.summary)
    save_fig(draw_dataflow(), "fig_loop"+args.suffix, args.out)
    save_fig(draw_budget(cells), "fig_roc"+args.suffix, args.out)
    save_fig(draw_settings(load_settings(cells)), "fig_settings"+args.suffix, args.out)
    ten_class, barred = load_coarse(cells)
    save_fig(draw_coarse_combined(ten_class, barred), "fig_coarse"+args.suffix, args.out)


if __name__ == "__main__":
    main()
