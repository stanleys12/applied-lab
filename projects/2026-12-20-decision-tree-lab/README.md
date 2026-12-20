# decision-tree-lab

A CART decision-tree classifier built from scratch, to see exactly how splits
are chosen and where trees overfit.

## Vision
Gini splits and tree growth -> depth/leaf-size limits and pruning -> held-out
evaluation (accuracy, confusion matrix) -> random forest by bagging ->
feature importance.

## Run (from this folder)
    python3 tree.py
    python3 -m unittest

## Increments
1. CART core (`tree.py`): Gini, exhaustive best-split search, recursive growth, predict, text rendering (done)
2. Regularisation (`tree.py`): max_depth, min_samples_split, min_samples_leaf pre-pruning, depth(), parameter validation (done)
