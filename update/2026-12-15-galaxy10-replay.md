# Galaxy10 v7 reproducibility

中文：分数归档和训练流程分开，前者不需要 CUDA 或原始数据。

The [experiment guide](../docs/galaxy10-experiment-tutorial.md) describes the two entry points. The archive in `docs/galaxy10/` contains the coverage screen and 1660 seed-level AUC/AP pairs in 166 configurations. `scripts/galaxy10_contrasts.py` verifies the summary, calculates 16 paired AUC contrasts and counts coarse-to-fine improvements. It also accepts a directory of full v7 results. The plotting script consumes either summary.

## Replay and verification

中文：新入口在独立空目录重建入选种子的训练输入。已核对归档和种子计划，新入口的完整训练仍待验证。

`scripts/reproduce_galaxy10.py` prepares lists and mapper states for the retained seeds before calling the v7 scoring functions on one CUDA device. The legacy scheduler remains available for existing checkpoints. `requirements-galaxy10.txt` adds the experiment dependencies. The new entry point does not repeat the search over rejected candidates.

The exported scores and original records give identical contrast outputs. The seed plan and Python syntax were checked without training. The earlier repeat run in the inventory predates this wrapper; verification of the new clean-directory training route is separate.
