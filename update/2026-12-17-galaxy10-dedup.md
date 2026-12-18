# Galaxy10 deduplicated replay

中文：v8 使用 17,675 行去重特征和对应图像，包含 5,303 个测试样本。旧版结果仅用于对照。

The [experiment guide](../docs/galaxy10-experiment-tutorial.md) describes the two original December 16 launchers and the single-device retained-seed replay. The launchers configure the existing scoring routines for the new sample and use a separate capacity worker that checks the image shape and label alignment. Start from fresh splits and maps. The default round and pool settings use the shared screen, not the other settings' seed lists.

## Verification

中文：两种分数输入的汇总与配对结果一致。没有重新执行 GPU 训练。

`docs/galaxy10/` contains the v8 seed screen and scores. The contrast script accepts the embedded score archive or a directory of individual v8 records. Both inputs yield the same 166 summary cells and 16 paired AUC contrasts. The plotter scales the settings panels to include all standard deviations. The retained-seed plan was checked against the experiment manifests. This is an archive and code check, not a new training run.
