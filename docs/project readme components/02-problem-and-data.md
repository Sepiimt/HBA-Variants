# 2. Problem formulation and data

## 2.1 Binary feature selection as a continuous search

All metaheuristics here are continuous optimisers. A candidate is a real vector **x ∈ [0, 1]^D** (D = number of features) and is *decoded* into a feature mask by a fixed threshold:

```text
mask_j = 1  if x_j >= 0.5,  else 0
```

Random search and SFS work directly on masks. The decoding is identical for all variants. It is not neutral, however: several HBA moves scale with the coordinates themselves (e.g. the β·I·x_prey term) and are therefore not translation invariant, and some operators (ODEHBA's opposition, EHBA's opposite learning) behave very differently on [0, 1] than on a range centred on zero (see [chapter 7](07-paper-flaws.md) and [chapter 8](08-limitations.md)).

## 2.2 Objective function

For a mask with k selected features (k ≥ 1) the objective to **minimise** is

```text
fitness(mask) = α · (1 − BA_cv(mask)) + (1 − α) · k / D          α = 0.99
```

where `BA_cv` is the mean **balanced accuracy** over a 5-fold stratified, shuffled cross-validation (fixed seed 42) **on the training set only**. The empty mask is penalised with fitness 1.000001. The test set is never used during the search. With α = 0.99 the feature-count term is a tie-breaker that prefers smaller subsets rather than a strong sparsity pressure.

Because the folds are fixed, the objective is **deterministic**, so results can be memoised by mask. The implementation caches every evaluated mask; a *call* is any request to the objective (cache hits included) and *unique* is the number of cache misses. Budgets are counted in calls.

## 2.3 Classifier

`StandardScaler → KNeighborsClassifier` (k = 5, uniform weights, Euclidean distance) as a scikit-learn pipeline. The scaler is fitted inside every cross-validation fold, so no information leaks from the validation fold. After the search, the final model is refitted on the full training set using only the selected features and evaluated once on the held-out test set. Reported test metrics are balanced accuracy, accuracy, F1, ROC-AUC, average precision, Brier score and Matthews correlation; ROC-AUC, average precision and Brier score use the predicted class probabilities (neighbour vote fractions).

## 2.4 Datasets

| Dataset | Key | Samples | Features (D) | Positive class | Train / test | Positive rate train / test |
|---|---|---:|---:|---|---|---|
| UCI Breast Cancer Wisconsin (Diagnostic) | `cancer` | 569 | 30 | malignant (M) | 426 / 143 | 0.371 / 0.378 |
| UCI Ionosphere | `ionosphere` | 351 | 34 | good return (g) | 263 / 88 | 0.643 / 0.636 |
| UCI MAGIC Gamma Telescope | `telescope` | 19020 | 10 | gamma (g) | 14265 / 4755 | 0.648 / 0.650 |

* **Splits.** One fixed 75 % / 25 % random split per dataset (`train_test_split`, shuffle, seed 42). The split is **not stratified**; class proportions nevertheless agree closely (last column). All results refer to this single split.
* **Cancer.** The identifier and the empty trailing column of the raw file are dropped; the diagnosis is encoded as malignant = 1. The 30 features are ten measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) as mean, standard error and "worst" value.
* **Ionosphere.** 34 numeric radar features; the second feature is constant (zero) for all samples and carries no information, but remains in the search space. The raw file has no header row and is read accordingly (351 samples).
* **Telescope (MAGIC).** Ten shower-image parameters (`fLength`, `fWidth`, `fSize`, `fConc`, `fConc1`, `fAsym`, `fM3Long`, `fM3Trans`, `fAlpha`, `fDist`), gamma vs hadron.
* **Search-space size.** 2³⁰ ≈ 1.1·10⁹, 2³⁴ ≈ 1.7·10¹⁰ and 2¹⁰ = 1 024 subsets (1 023 non-empty). Only the telescope space is small enough to enumerate.

## 2.5 Data corrections made before the final runs

Two data-handling defects were found during a pre-publication audit and corrected **before** the results reported here were produced: (i) the cancer file's patient `id` column had been left in the feature matrix (D = 31 instead of 30), and (ii) the headerless ionosphere file had lost its first sample to header parsing (350 instead of 351 samples). All reported results use the corrected data. Earlier numbers, if encountered in any notebook or archive, are obsolete.

## 2.6 Exhaustive search as ground truth (example)

For the telescope dataset the objective was evaluated for **all 1 023 non-empty masks** (the same objective, folds and classifier as in the search). This yields the global optimum, the distribution of fitness over the whole space and, because each mask can also be scored on the test set, an estimate of how well cross-validation predicts test performance. It is used in [chapter 5](05-results/telescope.md) to measure *success rates* of the metaheuristics exactly. For the two larger datasets such a ground truth does not exist; there the reference value is simply the best fitness found by any run.
