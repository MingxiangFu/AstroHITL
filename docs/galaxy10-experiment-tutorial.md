# Reproducing the Galaxy10 experiments

中文：可直接复算已存分数、重训已入选种子，或从种子 42 重新筛选并训练。所有命令在仓库根目录执行。

Run the commands from the repository root. Choose the shortest route that answers your question:

- **Statistics and plots:** use the archived scores in the next section. No training or catalog download is needed.
- **Full experiment:** start at [Inputs for a full replay](#inputs-for-a-full-replay). Training starts with the supplied FAMA-B embeddings and the downloaded Galaxy10 images, not pretrained classifier or mapper checkpoints. It does not retrain the FAMA encoder.
- **Retained seeds only:** use the same training instructions but omit `--rescreen`. This skips rejected seeds while rebuilding every published labeling trajectory and classifier.

None of these routes uses generative AI. The [two expert samples](../datasets/README.md) are separate from Galaxy10.

## Check the scores and redraw Figures 2–5

中文：无需 GPU、图像或特征表即可复算统计与绘图。此步骤不重新训练。

Use a fresh Python 3.10 environment. For example, on Linux or macOS:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=1.21" "scipy>=1.9" "matplotlib>=3.6"
python scripts/reproduce_galaxy10.py --plan
python scripts/galaxy10_contrasts.py
python scripts/plot_galaxy10.py --out runs/figures
```

[summary.json](galaxy10/summary.json) contains 166 cells. Each `scores` object maps ten seed IDs to AUC and average precision (AP). The analysis checks the means and sample SDs, pairs scores by seed, and prints 16 post hoc AUC contrasts. Eight compare features or selection methods at 512 labels; eight compare the complete workflows across both tasks and all budgets. The two-sided intervals use one Bonferroni family of 16 and nine degrees of freedom. `wins` counts positive AUC differences; `ap_delta` is descriptive. Transfer counts use unrounded means. Shared seeds and nested budgets are not independent replications.

Expected results: all 16 adjusted intervals include zero. The recommended, mapped workflow has higher mean AUC than the random, raw workflow in six of eight settings and higher mean AP in seven. The transfer comparisons favor reuse in 28 of 32 settings for AUC and 30 for AP. These counts do not establish non-inferiority.

The plot files are `fig_loop` (data flow), `fig_roc` (label budgets), `fig_settings` (parameter comparisons) and `fig_coarse` (transfer), each in PDF and PNG. The interface screenshot and expert montages are not derived from numerical scores.

Optional: `python tests/test_galaxy10_release.py` checks the CLI, experiment grid, seed rules and score aggregation without running models.

## Inputs for a full replay

中文：仓库内已有去重版 FAMA-B 特征。完整训练另需从 Zenodo 下载匹配的图像文件。

The repository includes `datasets/galaxy10_dedup/features.h5`. Download [Galaxy10_DECals_NoDuplicated.h5](https://zenodo.org/records/10845026/files/Galaxy10_DECals_NoDuplicated.h5) to the same directory. The two files should be:

```text
datasets/galaxy10_dedup/
    features.h5
    Galaxy10_DECals_NoDuplicated.h5
```

The feature table contains `features` of shape `(17675, 768)`, `index` equal to the zero-based row number, and `label` holding the ten Galaxy10 class IDs. The image file must have `images` of shape `(17675, 256, 256, 3)` and an `ans` array that matches `label` in order. A mismatch indicates a different catalog or row ordering. Do not substitute either interactive feature table.

## Rebuild from an empty directory

中文：使用单块 CUDA 显卡重建入选种子的列表、映射和分类器。每次运行指定新的空目录。

Use an isolated Python 3.10 environment. Install a matching CUDA build of [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for the host, then install the benchmark dependencies. The image baseline loads the full RGB array into host memory and creates a float32 GPU image bank for 7,803 images (about 5.7 GiB), plus training batches, test tensors and model memory. The mapper runs on the CPU; the neural classifiers require CUDA.

```bash
python -m pip install -r requirements-galaxy10.txt
python scripts/reproduce_galaxy10.py --check-inputs
```

The check should report 17,675 aligned rows and 5,303 test images. Use `--images PATH` or `--features PATH` on both the check and training commands if the files are stored elsewhere. Each run needs a new or empty output directory.

```bash
python scripts/reproduce_galaxy10.py --rescreen --device cuda:0 --out runs/galaxy10
python scripts/galaxy10_contrasts.py runs/galaxy10
python scripts/plot_galaxy10.py \
  --summary runs/galaxy10/summary.json --out runs/replay-figures
```

`--rescreen` derives the first ten qualifying seeds in each family from the data. It uses the archived scores only for comparison after generating the new results. For a shorter training run, `python scripts/reproduce_galaxy10.py --device cuda:0 --out runs/retained` reads the [coverage record](galaxy10/class-complete-filter.json) and rebuilds the selected runs. Substitute `runs/retained` in the analysis and plotting commands for that route.

Fixed seeds control the random draws, but hardware or library differences can change scores and subsequent selections. Record the software versions and hardware. If class coverage differs, check the inputs and environment before interpreting the comparison.

## Sampling and class coverage

中文：先固定测试集，再从种子 42 开始按实验组筛选。并行完成的后续任务不计入十个入选种子。

Before any labeling, seed 42 selects approximately 30% of each original class for a single test set of 5,303 images. All tasks, seeds and classifiers use these same images. Each experiment seed draws an unstratified candidate pool of 2,500 without replacement from the remaining 12,372 images. The pool-size sweep varies this count.

Each comparison family starts at seed 42 and retains the first ten seeds in numerical order with all target classes represented in every required labeled list. The shared, round-size, pool-size, ten-class transfer and binary transfer screens reached the tenth qualifying seed after 51, 13, 72, 134 and 10 candidates, respectively. The archive also lists parallel jobs that finished after those cutoffs. Use `kept`, not all positive records. Coverage screening favors runs that encountered rare classes early.

## Training

中文：预算包含分类器验证集。映射学习使用所有已标注样本，测试图像不参与选样或训练。

The map is updated for 15 full-batch epochs after each round with same-class pairs. It uses all labels accumulated so far. The classifier then reserves a stratified 20% **within** each labeled list. At budgets of 64, 128, 256 and 512, the fitting/validation counts are 51/13, 102/26, 205/51 and 410/102. Classifiers compared on the same list use identical partitions. Some validation subsets lack rare classes. No additional labels are drawn.

Each neural classifier stops after 50 epochs without a strict improvement in validation cross-entropy or at epoch 1000. It restores the best checkpoint. Validation is separate from classifier fitting but not from map learning. The test images enter neither acquisition nor checkpoint selection.

For barred versus others, accuracy, balanced accuracy, and F1 use a threshold chosen by the F1 score on the validation images. For the ten-class task, accuracy, balanced accuracy, and macro F1 use the argmax class. ROC AUC and average precision do not use a decision threshold.

A multilayer perceptron uses AdamW with learning rate `1e-3`, weight decay `1e-5`, and a full batch. Hidden widths are `(64, 32)` for the small head, `(453, 453)` for the mid head, `(6976, 832)` for the large raw head, and `(6336, 1728)` for the large mapped head. Mapped heads read a map whose default width is hidden 256 and output 32.

ResNet-18 is created with `weights=None`. Training uses a horizontal flip with probability 0.5, AdamW with learning rate `1e-3` and weight decay `1e-4`, batch size 128, and evaluation batch size 256.

## Comparisons

中文：同一列表比较特征，固定特征类型比较选样，完整流程比较同时改变二者。迁移对照匹配新标签数，不固定图像身份。

Label budgets, logistic regression, nearest class mean, map width and head capacity use the shared seeds. The other families each have their own seed screen. Use `--plan` to print the exact lists.

`default` scores the recommended arm at budgets 64, 128, 256, and 512 with the small mapped head and the small raw head. The recommended lists are prefixes of one trajectory with round size 16 on the 2500-image pool.

`random` draws a fresh set at each budget from the pool excluding the recommended images at that budget. It fits its own map in batches of 16 with 15 epochs per round and scores the same two heads.

`baselines` fits logistic regression and nearest class mean at 512 recommended labels on unit-normalized raw features. The raw neural heads use the stored embeddings directly.

`width` fits maps with hidden width 64, 256, or 1024 and output dimension 8, 32, or 128, except the default width 256 by 32, at budgets 256 and 512. Each map is trained for 15 epochs per round on the recommended labels and scored with the small mapped head.

`capacity` scores the mid and large mapped heads, the mid and large raw heads, and ResNet-18 at 512 recommended labels. Mapped heads read the default 32-dimensional map.

`round` collects 256 and 512 labels in rounds of 8, 32, or 64 and scores the small mapped head and the small raw head. Round size 16 is the recommended arm in `default`.

`pool` scores the small mapped head on recommended labels from pools of 1000, 5000 and 10000 images. Within each seed, the 1000-image pool is an unstratified subset of the 2500-image pool and the larger pools are nested supersets. The 2500-image and 16-image-per-round reference scores come from `default`, so neither sweep is fully paired with its reference.

`coarse` and `coarse-barred` score the transfer grid with the small mapped head. The continued arm clears coarse labels, retains the map and generator state, and excludes coarse images from fine selection, fitting and validation. The reference starts from scratch with the original pool. Coarse and fine budgets are 64, 128, 256 and 512. This matches the number of new labels, not the identity of the images or the total amount of supervision.

## Scores

中文：新运行目录下保存逐种子结果和汇总；比较值保留三位小数，差异会使程序以非零状态退出。

The output directory contains `shared-test-ids.json`, `class-complete-filter.json`, 1,620 neural `trajectory.json` files, 40 classical `baseline.json` files and `summary.json`. Pass the **directory** to `galaxy10_contrasts.py` to validate the recorded splits, checkpoints and scores. A standalone summary JSON embeds the per-seed scores for checking statistics and plotting, but does not contain training histories.

After saving the new summary, the runner compares configuration and seed identities and checks all four summary statistics per cell at three decimal places. A mismatch returns a nonzero exit status and leaves the computed files available for inspection. Agreement at this precision does not imply identical weights or prove the training code correct.
