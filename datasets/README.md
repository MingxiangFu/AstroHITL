# Data for the benchmark and the two expert sessions

中文：三组样本使用不同的索引空间。下列路径和命令均从仓库根目录开始。

Use paths relative to the repository root. Image IDs are local to each catalog. Do not join samples by row number across catalogs.

## Galaxy10 DECaLS — automatic benchmark

中文：去重版特征已包含在仓库中，完整训练另需下载对应图像。

`datasets/galaxy10_dedup/features.h5` contains 17,675 FAMA-B embeddings (`features`, 768 columns), Galaxy10 class IDs (`label`) and zero-based image rows (`index`). Download [Galaxy10_DECals_NoDuplicated.h5](https://zenodo.org/records/10845026/files/Galaxy10_DECals_NoDuplicated.h5) into the same directory for the image baseline. The [reproduction guide](../docs/galaxy10-experiment-tutorial.md) also describes an archive-only route that needs neither file.

## DESI-LS — targeted selection

中文：厚度分类使用 DESI-LS 图像与 FAMA-B 特征。样本保留 3,960 个既有对象，另随机抽取 6,040 个。

The targeted session used `datasets/fama_base/features.h5` and images from a morphology catalog of 451,400 objects. The 10,000 IDs include 3,960 distinct entries from `subset/expert_testset.csv` plus 6,040 drawn without replacement from the remaining catalog (seed 0). Start with an empty category graph; the CSV is not a set of thickness labels. The optional `datasets/ae/features.h5` is an alternative embedding of the same objects in the same order, not the input used for the paper.

```bash
unzip subset/images.zip -d subset/images
```

Use `subset/images` as the image directory. Each `index` in the feature file maps to `{index}.jpg`.

## JWST-SPRING — open-ended exploration

中文：探索实验从 JWST-SPRING 随机抽取一万张图像，其图像压缩包以不超过 90 MB 的有序分卷存放，按文件名顺序拼接后解压即可得到 `jwst_10k` 目录。

`datasets/jwst_spring/features.h5` contains embeddings of 10,000 randomly selected [JWST-SPRING](https://sail-c.github.io/jwst-spring) objects. The encoder is under development; it is not needed to use these embeddings. The image archive is stored as ordered parts of at most 90 MB. Concatenate those parts in name order into `jwst_10k.zip`, then unzip the archive. The archive contains the `jwst_10k` directory.

```bash
cat datasets/jwst_spring/jwst_10k.zip.00 \
    datasets/jwst_spring/jwst_10k.zip.01 \
    datasets/jwst_spring/jwst_10k.zip.02 \
    > datasets/jwst_spring/jwst_10k.zip
unzip datasets/jwst_spring/jwst_10k.zip -d datasets/jwst_spring
```

Use `datasets/jwst_spring/jwst_10k` as the image directory. Each `index` maps to `{index}.png`. Both expert samples store `mae_features` with shape `(10000, 768)` and `index`. The files support new interactive sessions, not deterministic replay of a human's decisions.
