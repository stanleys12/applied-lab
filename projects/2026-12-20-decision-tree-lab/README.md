# decision-tree-lab

A CART decision-tree classifier built from scratch, to see exactly how splits
are chosen and where trees overfit.

## Vision
Gini splits and tree growth -> depth/leaf-size limits and pruning -> held-out
evaluation (accuracy, confusion matrix) -> random forest by bagging ->
feature importance.

## Run (from this folder)
    python3 tree.py
    python3 evaluate.py             # depth sweep + confusion matrix
    python3 forest.py               # single tree vs random forest
    python3 importance.py           # which features matter (with noise columns)
    python3 -m unittest

## Increments
1. CART core (`tree.py`): Gini, exhaustive best-split search, recursive growth, predict, text rendering (done)
2. Regularisation (`tree.py`): max_depth, min_samples_split, min_samples_leaf pre-pruning, depth(), parameter validation (done)
3. Evaluation (`evaluate.py`): seeded train/test split, accuracy, confusion matrix, depth sweep on noisy blobs showing train 1.0 vs test ~0.69 overfitting (done)
4. Random forest (`forest.py`): bootstrap bagging, per-split feature subsampling, majority vote, out-of-bag score; 100 trees score 0.78 on test vs 0.69 for one deep tree (done)
5. Feature importance (`importance.py`): mean decrease in impurity and held-out permutation importance; on added noise columns the forest's impurity score still credits them (0.07, 0.09) while permutation stays near zero (done)
