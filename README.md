# AstroHITL

> **中文说明**：本工具在本地浏览器中依据人工标注的类别图训练特征映射，并在原始特征与映射特征上训练分类器或排序器。

AstroHITL is a local web application for labeling images on a category graph and training one feature map from those labels. The same board trains a classifier or a ranker on the original features and on the mapped features. A related paper is submitted to *Universe*.

For reproducing the paper, see the [Galaxy10 reproduction guide](docs/galaxy10-experiment-tutorial.md) or [open the DESI-LS and JWST-SPRING samples](datasets/README.md). The two interactive samples are separate from the benchmark.

## Reproduce the paper

> **中文说明**：仅复算统计和绘制图 2–5 无需显卡或图像下载。完整训练需去重版 Galaxy10 图像与 CUDA。

To check the [archived scores](docs/galaxy10/summary.json) and regenerate Figures 2–5, run the following from the repository root in a fresh Python 3.10 environment:

```bash
python -m pip install "numpy>=1.21" "scipy>=1.9" "matplotlib>=3.6"
python scripts/galaxy10_contrasts.py
python scripts/plot_galaxy10.py --out runs/figures
```

For training, follow the [input and environment instructions](docs/galaxy10-experiment-tutorial.md#inputs-for-a-full-replay). `python scripts/reproduce_galaxy10.py --plan` lists the five seed groups. Run `python scripts/reproduce_galaxy10.py --rescreen --device cuda:0 --out runs/galaxy10` to repeat the search from seed 42 and train all classifiers. Omit `--rescreen` to train only the published seeds. Neither mode needs previous checkpoints or the web application.

## Run the interactive application

> **中文说明**：使用新建的 conda 环境安装依赖，将图像包解压到 subset/images，再以 FAMA-base 特征表和该图像目录启动本机标注服务。

Create a new conda environment. Do not install these packages into `base`.

```bash
conda create -n hitl-feature-lab python=3.10 -y
conda run -n hitl-feature-lab python -m pip install -r requirements.txt
```

Unpacking an image archive is part of the demo. From the repository root:

```bash
mkdir -p subset/images
unzip subset/images.zip -d subset/images
```

`subset/images/{index}.jpg` pairs with both feature tables. `datasets/fama_base/features.h5` is the FAMA-base 10k subset: 10,000 uncompressed `mae_features` rows taken from `BGS_ALL_FAMA_Astro_base.h5`, with the same catalog ids. `datasets/ae/features.h5` uses those same ids. Neither file is the full 451,400-row catalog.

A user may substitute their own files in the same format: an uncompressed HDF5 feature table (`mae_features`, `features`, or `embeddings`, plus `index`) and an image directory of `{index}.jpg` or `{index}.png`.

Start the board from the repository root:

```bash
conda run -n hitl-feature-lab python scripts/run_web.py
```

Open `http://127.0.0.1:5002`. The server listens on that address only. The form defaults are `datasets/fama_base/features.h5` and `subset/images`. Both paths are resolved from the directory where the server was started.

Each session, its graph, and its feature map are stored under `web_sessions/`.

## Training

> **中文说明**：对比映射每轮默认训练 15 轮；分类器在验证交叉熵连续 50 轮未严格下降时停止，上限为 1000 轮。

A new project trains the contrastive map for 15 epochs in each round. The classifier holds out a stratified 20 percent of the labeled images for that head as validation. Training stops when that validation cross-entropy does not strictly decrease for 50 epochs, or at 1000 epochs, and the kept weights are those with the lowest validation loss. The stopping rule reads the validation loss. The test split is scored after the weights are chosen.

## Tutorial

> **中文说明**：标注板的分步说明在 docs/tutorial.md，配图在 docs/tutorial_imgs。页眉的演示模式放大字号和间距。

`docs/tutorial.md` is the board tutorial, with figures in `docs/tutorial_imgs/`. It covers setup, named projects, the category graph, recommenders, the feature map, classification and ranking, and UMAP. The header demo control, also `?demo=1`, enlarges type and spacing for an article figure or a slide. The three columns, the recommenders, and stored names stay as they are.

## Data

> **中文说明**：自动化实验使用去重版 Galaxy10，专家实验分别使用 DESI-LS 与 JWST-SPRING 的一万张图像，其中 JWST-SPRING 图像须将有序分卷按文件名拼接为压缩包后再解压。

| Catalog | Features | Images |
| --- | --- | --- |
| Galaxy10 DECaLS (17,675) | `datasets/galaxy10_dedup/features.h5` | [Download the deduplicated images](https://zenodo.org/records/10845026/files/Galaxy10_DECals_NoDuplicated.h5) |
| DESI-LS 10k (FAMA-B) | `datasets/fama_base/features.h5` | `subset/images/{index}.jpg`, unpacked from `subset/images.zip` |
| JWST-SPRING 10k | `datasets/jwst_spring/features.h5` | `datasets/jwst_spring/jwst_10k/{index}.png`, restored from the ordered parts `datasets/jwst_spring/jwst_10k.zip.00`, `.01`, and `.02` |
| AE 10k | `datasets/ae/features.h5` | `subset/images/{index}.jpg`, unpacked from `subset/images.zip` |

The JWST-SPRING image archive is stored as ordered parts of at most 90 MB. From the repository root, concatenate those parts in name order to restore `datasets/jwst_spring/jwst_10k.zip`, then unzip that archive:

```bash
cat datasets/jwst_spring/jwst_10k.zip.00 \
    datasets/jwst_spring/jwst_10k.zip.01 \
    datasets/jwst_spring/jwst_10k.zip.02 \
    > datasets/jwst_spring/jwst_10k.zip
unzip datasets/jwst_spring/jwst_10k.zip -d datasets/jwst_spring
```

The archive contains the directory `jwst_10k`. Each `index` maps to `{index}.png`.

`datasets/fama_base/features.h5` and `datasets/ae/features.h5` each store `mae_features` (10,000 × 768, float32) and `index` with no HDF5 compression filter. Their `index` values are the same catalog ids in the same order, so both tables use the images in `subset/images.zip` (ZIP_STORED). The FAMA-base rows match the same ids in the FAMA-base catalog. These files are not the full 451,400-row catalogs. CSV import asks for the index column and the label columns, then adds those labels to the graph that is already open. A label name that already exists at that level receives the sample. A new name becomes a new category.

## Contact

> **中文说明**：如有研究或复现问题，可联系作者。

For questions about the paper or reproduction, contact fumx@bao.ac.cn.

## License

> **中文说明**：本仓库以 MIT 许可证发布，2026 年的版权持有人为 MingxiangFu。

This repository is released under the MIT License. The copyright holder is MingxiangFu, 2026. See `LICENSE`.
