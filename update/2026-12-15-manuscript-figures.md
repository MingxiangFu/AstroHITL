# Galaxy10 manuscript figures

中文：从 v7 汇总文件生成流程图、预算曲线、参数比较和任务迁移图。

`scripts/draw_2026_12_15_galaxy10_figures.py` reads an existing score summary. Its default locations remain `runs/checkpoints/v7/20261215-galaxy10-pool-val/summary.json` and `runs/figures/`. An external summary and an output suffix can also be specified.

```bash
python scripts/draw_2026_12_15_galaxy10_figures.py \
  --summary runs/checkpoints/v7/20261215-galaxy10-pool-val/summary.json \
  --out runs/figures --suffix _v7
```

## Output and interpretation

中文：图例与坐标轴分区布置；误差条表示十个种子的样本标准差。

- `fig_loop`: the frozen image representation, contrastive map, feedback loop and alternative inputs to the classifier.
- `fig_roc`: training-budget curves for both selection methods and both small heads. Rows distinguish tasks and columns distinguish ROC AUC from average precision.
- `fig_settings`: the pool, map, classifier and round-size panels use their own legend areas. The classifier panel includes three raw and three mapped heads plus ResNet-18. The 2500-image pool and the other pool sizes do not share all seeds.
- `fig_coarse`: both transfer grids, including training from scratch.

Each stem receives the optional suffix and is saved as PDF and PNG. Error bars are sample standard deviations, not paired confidence intervals.
