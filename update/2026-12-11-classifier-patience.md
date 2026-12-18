# Classifier patience

> **中文说明**：分类器的默认验证损失耐心改为 50 轮。

## Stopping rule

> **中文说明**：验证交叉熵连续 50 轮未严格下降时停止，上限仍为 1000 轮，并保留验证损失最低的权重。

The contrastive map still trains for 15 epochs in each round. Validation remains a stratified 20 percent of the labeled images for that head. The classifier stops when that validation cross-entropy does not strictly decrease for 50 epochs, or at 1000 epochs, and it keeps the weights with the lowest validation loss. Stopping reads the validation split. The test split is scored after the weights are chosen.
