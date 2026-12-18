# Shared-test Galaxy10 benchmark

中文：实验脚本按职责拆分。应用、已有的标注功能及默认参数不变。

The [reproduction guide](../docs/galaxy10-experiment-tutorial.md) covers checking archived scores and rebuilding the experiments. `scripts/reproduce_galaxy10.py` is the training entry point. The modules in `scripts/galaxy10/` separate protocol settings, sampling, selection, validation, model fitting and scoring. The benchmark uses the application's existing graph, mapper and recommendation functions.

## Training entry point

中文：支持从种子 42 重新筛选，也可直接重训入选种子。两种方式均从原始输入重新构建标注和映射。

`--plan` lists the retained seeds and configuration count with only the Python standard library. `--check-inputs` checks the HDF5 pair and holds out the shared test sample without fitting models. `--rescreen` scans each family from seed 42 until ten candidates pass. The default training path rebuilds only the retained trajectories. The grid is defined in `scripts/galaxy10/grid.py`, independent of archived scores. The training process writes fresh results before comparing with the supplied reference. `requirements-galaxy10.txt` does not require the web UI or UMAP.

## Data and sampling

中文：去重版 Galaxy10 特征与两组专家样本的图像、特征均有独立路径。

The [dataset guide](../datasets/README.md) identifies the 17,675-row Galaxy10 feature table, its matching external image download and the two 10,000-image expert samples. Seed 42 fixes a stratified holdout of 5,303 images before any acquisition. Every seed screen starts at 42. Each classifier reserves 20% of the acquired labels for validation; no external validation labels are used. The mapper sees the full labeled list.

## Outputs

中文：存档包括逐种子分数和筛选决定。统计和绘图无需模型训练。

`docs/galaxy10/` contains the seed decisions and individual AUC and AP values for 166 configurations. `scripts/galaxy10_contrasts.py` checks means, sample standard deviations and seed pairing; `scripts/plot_galaxy10.py` regenerates the data flow and three numerical figures. The protocol identifier preserves the provenance of the source records. `python tests/test_galaxy10_release.py` checks the command line, grid, screens, output protection and archive aggregation without model training.
