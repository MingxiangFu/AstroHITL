# Training defaults

> **中文说明**：标注板的默认训练日程改为对比映射每轮 15 轮，分类器按验证损失早停。

## Contrastive map

> **中文说明**：新建项目时，对比映射每轮训练 15 轮。

The project form and the session default both use 15 epochs for each round of the contrastive map.

## Classifier

> **中文说明**：分类器在验证交叉熵连续 50 轮未严格下降时停止，上限为 1000 轮，并保留验证损失最低的权重。

Validation is a stratified 20 percent of the labeled images for that head. The form opens at train 0.60, validation 0.20, and test 0.20. Training stops when the validation cross-entropy does not strictly decrease for 50 epochs, or at 1000 epochs, and the kept weights are those with the lowest validation loss. Stopping reads the validation split. The test split is scored after the weights are chosen.
