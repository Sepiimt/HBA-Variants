# Honey Badger Algorithm Variants Comparison On KNN Feature Selection

**A ground-up implementation of six Honey Badger Algorithm (HBA) variants — HBA, α4CycρHBA, EHBA, IHBA, ODEHBA and DM-HBA — plus random-search and sequential-forward-selection baselines, unified behind a single optimizer interface and compared on wrapper feature selection for a k-nearest-neighbour classifier under two budget protocols (own settings vs. equal objective-call budget).**

| **Author**            | Sepanta Metanat                                                                      |
| --------------------- | ------------------------------------------------------------------------------------ |
| **Version**           | 1.0.0 *(documentation review revision, 2026-12-16)*                                  |
| **License**           | MIT *(see the repository's `LICENSE`; third-party materials retain their own terms)* |
| **Core dependencies** | NumPy, SciPy, pandas, scikit-learn, typeguard (Matplotlib for plots only)            |
| **Environment**       | Python 3.14.10 · NumPy 2.5.4 · scikit-learn 1.9.1 · Windows 11 · 16 logical CPUs     |
| **First / last edit** | Not recorded in the supplied repository snapshot / 2026-12-16 *(review date)*        |

---

## Table of Contents

1. [Overview](#1-overview)
2. [Mathematical Formulation](#2-mathematical-formulation)
3. [Package Architecture](#3-package-architecture)
4. [Repository Layout](#4-repository-layout)
5. [Installation](#5-installation)
6. [Quickstart](#6-quickstart)
7. [The Six Variants and the Baselines](#7-the-six-variants-and-the-baselines)
8. [Datasets and Data Pipeline](#8-datasets-and-data-pipeline)
9. [Experimental Protocol](#9-experimental-protocol)
10. [Empirical Results](#10-empirical-results)
11. [Discussion](#11-discussion)
12. [Flaws and Ambiguities in the Source Papers](#12-flaws-and-ambiguities-in-the-source-papers)
13. [Known Limitations](#13-known-limitations)
14. [Known Issues](#14-known-issues)
15. [Reproducibility and Notebooks](#15-reproducibility-and-notebooks)
16. [References](#16-references)
17. [License](#17-license)

---

## 1. Overview

The Honey Badger Algorithm (HBA) is a recent swarm metaheuristic that has attracted many published improvements. Those improvements are almost always validated on **continuous benchmark functions** with **iteration-matched** budgets: every algorithm runs for the same number of iterations, even when the proposed variant evaluates the objective two or ten times per iteration. Whether such variants help on a real, expensive, *discrete* problem — and at what price in objective evaluations — is rarely examined.

This repository implements **six HBA variants from first principles** and compares them on **wrapper feature selection for a KNN classifier**, a problem whose objective (a full cross-validation per candidate subset) makes the cost of every evaluation visible. The variants were chosen to represent different *lines of improvement*, not six versions of one idea:

| Variant       | Source                                   | Line of improvement                          | Main ingredients                                                                                                 |
| ------------- | ---------------------------------------- | -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| **HBA**       | Hashim et al., 2022                      | baseline                                     | digging + honey phases                                                                                           |
| **α4CycρHBA** | Zhang et al., *Artif. Intell. Rev.* 2024 | *search-trajectory modification*             | logarithmic density factor α4; cycloid spiral replaces the random cardioid term                                  |
| **EHBA**      | Huang & Hu, *Biomimetics* 2024           | *multi-strategy hybridization*               | dynamic opposite-learning initialization, differential mutation, quantum local search, dynamic Laplace crossover |
| **IHBA**      | He, Chang & Chen, *Processes* 2025       | *conditional hybrid search*                  | cubic chaotic initialization, perturbation, elite tangent search + differential mutation on stagnation           |
| **ODEHBA**    | Huang et al., *Alexandria Eng. J.* 2024  | *opposition / orthogonal learning + DE*      | orthogonal-experiment and Lévy-opposition learning, differential evolution, equilibrium pool of guides           |
| **DM-HBA**    | Yasear, *J. Comput. Des. Eng.* 2026      | *dynamic parameters and population guidance* | population-mean guidance in the digging phase, time-varying β                                                    |

Two baselines complete the study: **stratified random search** and **sequential forward selection (SFS)**. On the 10-feature dataset an **exhaustive search over all 1,023 subsets** provides the true global optimum as ground truth.

The project combines four components that are each implemented independently and then composed:

- A **binary feature-selection problem** (`src/hba/problems/binary/knn_fs.py`) with a deterministic, cached, budget-capped objective: balanced error of a `StandardScaler → KNN` pipeline under fixed 5-fold CV plus a small feature-count term.
- **Eight optimizers** (`src/hba/optimizers/`) sharing one `BaseOptimizer` interface and a config-driven registry — adding a variant is one registry line and one config table.
- An **experiment runner** (`src/hba/experiments/_runner.py`, `scripts/knn/`) that executes 30 seeds per stochastic method under **Protocol B** (each variant's own settings) and **Protocol A** (equal budget of 3,030 objective calls), resumably and in parallel.
- An **aggregation and statistics layer** (`scripts/knn/aggregate.py`): medians/IQRs, stability, cost-to-quality, convergence curves, Kruskal–Wallis and Holm-corrected Mann–Whitney tests with A12 effect sizes.

Beyond the implementation, this document reports **what the experiments show** (§10–§11) and, because re-implementing six algorithms exposed typos, undefined quantities and inconsistent pseudocode, **catalogues every flaw and ambiguity found in the source papers and how each was resolved** (§12).

**Headline findings** (details in §10–§11):

- **EHBA and ODEHBA find the best subsets** (lowest cross-validated error) on the two non-trivial datasets, are significantly better than HBA, α4CycρHBA and random search, keep their lead under an **equal budget**, and reach the exhaustive optimum on the 10-feature dataset in every run.
- **IHBA's gain over HBA vanishes at equal budget**; **DM-HBA** ties the best on one dataset and is among the worst on another; **α4CycρHBA** is never better than random search.
- **Cost depends on what is counted:** ODEHBA needs 3.3–4.1× HBA's objective calls but only 1.8–3.9× its *distinct* evaluations.
- **Better search does not guarantee better test accuracy:** on cancer the test-Balanced-Accuracy omnibus test is not significant; on ionosphere the omnibus test is significant but no pairwise comparison survives Holm correction. A cheap SFS run is competitive on the test set.
- Several published equations are **defective or ambiguous** — e.g. EHBA's dynamic-opposite-learning formula is a no-op on [0, 1] bounds (§12).

---

## 2. Mathematical Formulation

### 2.1 Binary feature selection as a continuous search

All metaheuristics are continuous optimizers. A candidate is a vector $x \in [0,1]^D$ ($D$ = number of features), decoded into a feature mask by a fixed threshold:

$$m_j = \mathbb{1}\left[x_j \ge 0.5\right], \qquad j = 1,\dots,D$$

Random search and SFS operate directly on masks. The decoding is identical for all variants, but it is **not neutral**: several HBA moves scale with the coordinates themselves (e.g. the $\beta I x_{\text{prey}}$ term), and some operators behave very differently on $[0,1]$ than on ranges centred on zero (§12, §13).

### 2.2 Objective function

For a mask with $k \ge 1$ selected features the objective to **minimize** is

$$f(\mathbf{m}) \;=\; w\,\bigl(1-\mathrm{BA}_{\mathrm{cv}}(\mathbf{m})\bigr) \;+\; (1-w)\,\frac{k}{D}, \qquad w = 0.99$$

where $\mathrm{BA}_{\mathrm{cv}}$ is the mean **balanced accuracy** over a 5-fold stratified, shuffled CV (fixed seed 42) **on the training set only**; $w$ is the `alpha` argument of the problem class. The empty mask is penalized with $f = 1.000001$. With $w = 0.99$ the feature-count term is a tie-breaker preferring smaller subsets, not a strong sparsity pressure. The test set is never used during the search.

Because the folds are fixed, the objective is **deterministic**; every evaluated mask is memoized. A *call* is any request to the objective (cache hits included) and *unique* counts cache misses. **Budgets are counted in calls.**

### 2.3 Classifier

`StandardScaler → KNeighborsClassifier` ($k=5$, uniform weights, Euclidean distance) as one scikit-learn pipeline; the scaler is fitted inside every CV fold, so nothing leaks from the validation fold. After the search, the model is refitted on the full training set with the selected features and evaluated **once** on the held-out test set (balanced accuracy, accuracy, F1, ROC-AUC, average precision, Brier score, MCC; probability-based metrics use neighbour vote fractions).

### 2.4 The honey badger algorithm

HBA keeps $N$ positions and the best position found so far (the *prey*). Each badger digs or follows the honey guide with probability ½:

$$\alpha = C\,e^{-t/T}, \qquad I_i = r_2\,\frac{S}{4\pi\,\lVert \mathbf d_i\rVert^2}, \qquad S = \lVert x_i - x_{i+1}\rVert^2, \qquad \mathbf d_i = x_{\text{prey}} - x_i$$

$$\text{digging:}\;\; x_{\text{new}} = x_{\text{prey}} + F\,\beta\, I_i\, x_{\text{prey}} + F\, r_3\, \alpha\, \mathbf d_i\,\bigl|\cos(2\pi r_4)\,\bigl(1-\cos(2\pi r_5)\bigr)\bigr|$$

$$\text{honey:}\;\; x_{\text{new}} = x_{\text{prey}} + F\, r_7\, \alpha\, \mathbf d_i$$

with $F=\pm1$ (equal probability), $\beta = 6$, $C = 2$, $r_\bullet \sim U(0,1)$. The variants (§7) modify initialization, the guide, the schedule, or add operators around these two moves.

### 2.5 Cost model and the two budget protocols

Variants evaluate the objective a different number of times per iteration. The study therefore uses two protocols:

- **Protocol B — own settings:** every variant runs its configured 100 iterations, no cap (the iteration-matched setting of the source papers).
- **Protocol A — equal budget:** every variant gets the same hard budget of **3,030 objective calls** $= N(T+1)$, the exact cost of plain HBA. Iterations per variant are derived from the cost per iteration measured in Protocol B: $\text{iterations} = \lfloor 3030 / \text{(measured calls per iteration)} \rfloor$.

---

## 3. Package Architecture

```txt
        scripts/knn/*.py  (run_multiseed · aggregate · run_exhaustive · run_optimization)
                              │ config (TOML) · resumable JSON results
                  ┌───────────▼───────────────┐
                  │  hba.experiments._runner  │  <- protocols A/B, seeds, process pool
                  └───────┬─────────────────┬─┘
                          │                 │
        ┌─────────────────▼─────┐       ┌───▼──────────────────────────────┐
        │ KnnFeatureSelection   │◄──────│ optimizers (registry, 8 classes) │
        │ Problem               │ f(x)  │ BaseOptimizer                    │
        │ decode · cache ·      │       │  HBA · Alpha4CycRhoHBA · EHBA ·  │
        │ call counter · budget │       │  IHBA · ODEHBA · DMHBA ·         │
        └─────────┬─────────────┘       │  SequentialForwardSelection .    │
                  │                     │  RandomSearch                    │
        ┌─────────▼────────────────┐    └──────────────────────────────────┘
        │ hba.models.knn_pipeline  │
        │ StandardScaler → KNN     │      ┌─────────────┐   ┌──────────────────┐
        └──────────────────────────┘      │ hba.data    │   │ hba.evaluation   │
                                          │ cleaning /  │   │ test-set metrics │
                                          │    splits   │   └──────────────────┘
                                          └─────────────┘
```

**Design notes on cross-cutting mechanisms:**

- **Registry-driven variants.** `optimizers/_registry.py` maps config keys (`hba`, `alpha4`, `ehba`, `ihba`, `odehba`, `dmhba`, `random`, `sfs`) to classes; the builder checks the config against the class signature, so a typo in a parameter fails loudly instead of being ignored.
- **One charging rule.** The problem object owns the cache, the call counter and the hard budget cap (`BudgetExhausted` unwinds out of `optimize()`; the runner reads the best-so-far), so every method — metaheuristic or baseline — is charged identically.
- **Resumable runs.** Results are stored per run; the runner resumes from the existing file. A configuration fingerprint is stored but does **not** cover data or source code (§14).
- **Parallelism.** A `spawn` process pool (worker count from the CLI, then `[multiseed] workers`, otherwise CPU count − 2) runs seeds in parallel. In multi-seed tasks the runner sets both `knn.n_jobs` and `cv.n_jobs` to 1; the worker initializer also limits native BLAS/OpenMP pools to one thread. The configured KNN thread count is therefore overridden in this execution path. Wall-clock times remain indicative (§13).

---

## 4. Repository Layout

```
Final_Fixed_HBA/
├── src/hba/
│   ├── optimizers/        # BaseOptimizer, registry + 6 HBA variants + random search + SFS
│   ├── problems/binary/   # KnnFeatureSelectionProblem (decode, cache, budget)
│   ├── models/            # StandardScaler → KNN pipeline
│   ├── data/              # cleaning and train/test splitting
│   ├── experiments/       # multi-seed runner, protocols A/B
│   ├── evaluation/        # held-out test metrics
│   └── utils/             # config loading, builders, CLI, I/O
├── configs/               # cancer.toml · ionosphere.toml · telescope.toml
├── data/
│   ├── raw/               # original CSV datasets (3, UCI)
│   └── splits/<dataset>/  # x_train / x_test / y_train / y_test (.npy), 75/25, seed 42
├── scripts/knn/           # run_multiseed · aggregate · run_exhaustive · run_optimization · bench_parallel · run_evaluation
├── notebooks/             # 1. data_processing · 2. training_&_evaluating
├── artifacts/knn/<dataset>/        # multiseed.json · exhaustive.json (telescope) · optimizations/<variant>/
└── results/benchmarks/knn/<dataset>/   # summary.json · convergence.png
```

---

## 5. Installation

The repository includes an unpinned `requirements.txt`, but no `pyproject.toml` or `setup.py`; the project is not installed as a package. The scripts and notebooks add `src/` to `sys.path` at runtime. From the repository root, install the listed dependencies with:

```bash
python -m pip install -r requirements.txt
```

For convergence plots, install Matplotlib separately (it is not listed in the current requirements file):

```bash
python -m pip install matplotlib
```

The experiment environment recorded in the `meta` block of each `multiseed.json` used Python 3.14.10, NumPy 2.5.4 and scikit-learn 1.9.1. The other dependency versions were not recorded. The current `requirements.txt` lists NumPy, pandas, scikit-learn and typeguard. The aggregation and exhaustive scripts import `scipy` directly; scikit-learn currently brings SciPy in as a dependency, but listing `scipy` explicitly in `requirements.txt` would make the direct dependency clear and robust.

`typeguard` is imported by each concrete optimizer (not by `BaseOptimizer`) for runtime argument checking. Scikit-learn provides the KNN pipeline, CV folds and test metrics; SciPy supplies the statistical tests; Matplotlib is used only for plots.

---

## 6. Quickstart

### 6.1 Run one optimizer on one dataset

```python
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str((Path.cwd() / "src").resolve()))

from hba.problems import KnnFeatureSelectionProblem
from hba.optimizers import EHBA

# --- Load the training split (the test split is never used during the search) ---
X = np.load("data/splits/cancer/x_train.npy", allow_pickle=True)
Y = np.load("data/splits/cancer/y_train.npy", allow_pickle=True)

# --- Build the problem: w = 0.99, KNN k = 5, 5-fold CV ---
problem = KnnFeatureSelectionProblem(X, Y)

# --- Build and run an optimizer (any class from hba.optimizers) ---
optimizer = EHBA(problem.evaluate, problem.dim, problem.lb, problem.ub,
                 pop_size=30, max_iter=100, seed=0)
best_position, best_fitness, curve = optimizer.optimize()

mask = problem.decode(best_position)           # boolean feature mask
print(best_fitness, int(mask.sum()), "of", problem.dim, "features")
print(problem.n_calls, "calls,", problem.n_unique, "distinct masks")
```

For an equal-budget (Protocol A style) run, pass `max_evals=3030` to the problem. When the budget is spent, `BudgetExhausted` unwinds out of `optimize()`; catch it and read the best-so-far from the problem object (this is what the runner does):

```python
from hba.problems.binary.knn_fs import BudgetExhausted

problem = KnnFeatureSelectionProblem(X, Y, max_evals=3030)
optimizer = EHBA(problem.evaluate, problem.dim, problem.lb, problem.ub, pop_size=30, max_iter=50, seed=0)
try:
    optimizer.optimize()
except BudgetExhausted:
    pass
mask, fitness = problem.best_mask, problem.best_fitness
```

### 6.2 Run the full study

Commands are issued from the `notebooks/` directory, as in `2. training_&_evaluating.ipynb`:

```bash
python ../scripts/knn/run_exhaustive.py   ../configs/telescope.toml          # ground truth (D = 10 only)
python ../scripts/knn/run_multiseed.py    ../configs/cancer.toml             # Protocols B then A, 30 seeds
python ../scripts/knn/aggregate.py        ../configs/cancer.toml --plot      # summary.json + convergence.png
python ../scripts/knn/run_optimization.py ../configs/cancer.toml --variant all   # single-seed artifacts
```

Replace `cancer` by `ionosphere` or `telescope` for the other datasets. A quick smoke test: `run_multiseed.py … --seeds 2 --out …/multiseed_smoke.json`.

---

## 7. The Six Variants and the Baselines

All variants share `N = 30`, `T = 100`, `β = 6`, `C = 2` and the common conventions of §2.4. The table summarizes how they differ in implementation; equations and parameters follow per variant. Deviations from each paper are collected in §12.

|                               | HBA         | α4CycρHBA   | EHBA                                             | IHBA                          | ODEHBA                                           | DM-HBA                                              |
| ----------------------------- | ----------- | ----------- | ------------------------------------------------ | ----------------------------- | ------------------------------------------------ | --------------------------------------------------- |
| Initialization                | uniform     | uniform     | dynamic opposite learning, best $N$ of $2N$      | cubic chaos, best $N$ of $2N$ | uniform                                          | uniform                                             |
| Update style                  | synchronous | synchronous | DE pass synchronous, moves sequential, live prey | sequential, live prey         | HBA candidates + DE synchronous, OOBL sequential | sequential, prey and intensity frozen per iteration |
| Replacement                   | `<`         | `<`         | DE `<`, moves `<=`                               | `<=`                          | `<`                                              | `<`                                                 |
| Objective calls per iteration | $N$         | $N$         | $2N$                                             | $N$ + $N$ per hybrid pass     | up to $N(M+3)$, $M$ = 16 / 32 / 64               | $N$                                                 |
| Calls in Protocol B (cancer)  | 3,030       | 3,030       | 6,060                                            | ≈ 5,565                       | ≈ 10,900                                         | 3,030                                               |

### 7.1 HBA — baseline

> Hashim, Houssein, Hussain, Mabrouk & Al-Atabany, *Math. Comput. Simul.* 192 (2022) 84–110. `optimizers/hba.py`

The equations are those of §2.4. All candidates are generated **synchronously** from the population and prey at the start of an iteration, evaluated, then accepted with strict improvement (`<`); the prey is updated after the sweep. `F` and the phase selector are drawn per badger, $r_3, r_4, r_5, r_7$ per dimension. The intensity uses squared Euclidean norms (one scalar per badger), matching the DM-HBA authors' reference code. Cost: $N(T+1) = 3{,}030$ calls — also the Protocol-A budget. The baseline was cross-checked against the equations as reproduced in the four variant papers; the original paper itself was not re-audited here.

### 7.2 α4CycρHBA — elementary-function density factor and cycloid spiral

> Zhang et al., *Artif. Intell. Rev.* 57 (2024) 55. `optimizers/alpha4.py` (key `alpha4`)

$$\alpha_4 = \frac{2}{9}\,\frac{\ln(t/T)}{\ln(1/C)}, \qquad l = 0.05\,\pi\, t, \qquad s = \frac{5}{2.65}\sqrt{x_4^2 + y_4^2}, \quad x_4 = \frac{10\,(l-\sin l)}{160},\; y_4 = \frac{10\,(1-\cos l)}{10}$$

$$\text{digging:}\;\; x_{\text{new}} = x_{\text{prey}} + F\beta I_i x_{\text{prey}} + F\,\alpha_4\, \mathbf d_i\, s \qquad\qquad \text{honey:}\;\; x_{\text{new}} = x_{\text{prey}} + F\, r_7\, \alpha_4\, \mathbf d_i$$

The spiral term has no $r_3, r_4, r_5$: the multiplier $s$ is shared by all badgers in an iteration, so the only randomness left in it is $F$ and $I$. `alpha_mode = "paper"` (Eq. 11 as published) was used throughout; a `"normalized"` mode exists but was **not** used. Synchronous update, strict `<`, cost 3,030 calls.

| $t$ (at $T=100$)                 | 1    | 10   | 50   | 100  |
| -------------------------------- | ----:| ----:| ----:| ----:|
| HBA $\alpha = 2e^{-t/T}$         | 1.98 | 1.81 | 1.21 | 0.74 |
| $\alpha_4 = \tfrac29\log_2(T/t)$ | 1.48 | 0.74 | 0.22 | 0    |

$\alpha_4$ falls below HBA's *final* value after only 10 % of the run. The constant 2/9 equals $2/\log_2 512$, so the schedule starts at ≈ 2 only for $T \approx 500$ (the paper's setting), and the spiral multiplier peaks near 10 at $T = 500$ but near 4 at $T = 100$; both are implemented literally.

### 7.3 EHBA — differential mutation, dynamic opposite learning, quantum search, Laplace crossover

> Huang & Hu, *Biomimetics* 9(1) (2024) 21. `optimizers/ehba.py`

```text
init       P_init ~ U(lb, ub);   P_dobl = P_init + r8·(r9·(lb + ub − P_init) − P_init)   [corrected, see §12.2]
           keep the best N of the 2N points
each iteration, with w = 1 − t/T:
  DE pass  v = x_r1 + F_s·(x_r2 − x_r3);  u_j = v_j if (rand < CR or j = j_rand) else x_ij;  x_i ← u if f(u) < f(x_i)
  per badger i (sequential, live prey):
     r < 0.5   : digging (HBA, with intensity I)
     r1 > w    : quantum local search
                 β_q = (β_max − β_min)·(T − t)/T + β_min  (1.0 → 0.5);  Q = φ·P̄ + (1 − φ)·x_prey
                 x_new = Q ± β_q·|P̄ − x_i|·ln(1/u)
     otherwise : Laplace crossover, b = 1 if r2 ≤ w else 0.5;  λ = −b·ln ε (ε ≤ ½), +b·ln ε (ε > ½)
                 x_new = o1 + λ·|o1 − o2|,  o1 = random badger, o2 = prey
  accept if f ≤ f(x_i); update prey if f ≤ f(prey)
```

$\bar P$ is the population mean (with greedy replacement it equals the mean of personal bests, as in QPSO). Cost: $2N$ initial + $2N$ per iteration = **6,060** calls (2× HBA). Parameters: $F_s = 0.5$ and $CR = 0.9$ are **placeholders** (the paper leaves them undefined); $\beta_{\max}, \beta_{\min} = 1.0, 0.5$; Laplace offspring 1.

### 7.4 IHBA — cubic chaos, perturbation, elite tangent search + differential mutation

> He, Chang & Chen, *Processes* 13(1) (2025) 256. `optimizers/ihba.py` — *unrelated to other algorithms abbreviated IHBA.*

```text
init   z ← cubic map z_{k+1} = ρ·z_k·(1 − z_k²), ρ = 3;  z ← clip(|z|, 0, 1);  2N points, keep best N
each iteration  (m = 2 − 2t/T)
  per badger i (sequential, live prey):
     A = 2m·r − m;  base = random individual if |A| ≥ 1 else x_prey;  d = base − x_i
     digging / honey with `base` in place of x_prey;   accept if f ≤ f(x_i)
  stagnation counter (reset when the best improves); if counter ≥ 3: hybrid pass
     best N/2: freeze optS = x_best at start of pass; for each elite x_i,
       if x_i = optS: x_new = x_i + step·tan θ·(u·x_i − optS), u ~ U(0,1)
       else:          x_new = x_i + step·tan θ·(x_i − optS)
       step = ±10·‖optS‖·ln(1 + 10·D/t),  θ ~ U(0, π/2.1)
     worst N/2: x_new = x_a + F0·(x_b − x_c)   (DE/rand/1, F0 = 0.4)
```

The publisher-hosted article and Algorithm 2 have now been re-audited against the implementation. Because the stagnation counter is not reset after a hybrid pass unless the best improves, a stalled search triggers a pass in every following iteration — in these experiments, in most iterations — so IHBA costs ≈ 1.8–1.9× HBA (≈ 5,500–5,900 calls). The article leaves some details of Eq. 13 and the hybrid block's pseudocode nesting open to interpretation; see §12.6.

### 7.5 ODEHBA — orthogonal opposition-based learning, DE, equilibrium pool

> Huang, Zhou, Deng, Zhao, Luo & Wei, *Alexandria Eng. J.* 91 (2024) 348–367. `optimizers/odehba.py`

```text
1  sort population;  pool = {best, 2nd, 3rd, 4th, mean of the four};  α = C·exp(−t/T)
2  HBA candidates (all badgers, synchronous) with guide C_eq drawn uniformly from the pool (Eqs. 19–20)
3  DE on the candidates: v = x_r1 + F0·(x_r2 − x_r3), binomial crossover with CR, x_i ← u if f(u) < f(x_i)
4  OOBL per badger (skipped for a badger identical to the current best):
     opposition  x_obl = lb + ub − x_i·Levy,   Levy = 0.05·x/|y|^(1/β),  β_L = 1.5   (Mantegna)
     orthogonal  orthogonal-array rows with M = 2^⌈log2(D+1)⌉ (level 0 → x_best, level 1 → x_i);
                 evaluate all M rows + one factor-analysis prediction
     keep the better of x_obl and the best orthogonal point;  x_i ← it if f < f(x_i)
```

Cost: $N$ (DE) $+ N\,(M+2)$ (OOBL) $= N(M+3)$ at most, with $M = 16 / 32 / 64$ for $D = 10 / 30 / 34$. Badgers equal to the best skip the orthogonal part, so the real cost falls as the population converges: **3.3–4.1× HBA's calls** in Protocol B. Parameters: $F_0 = CR = 0.3$ (paper §4.2), strict replacement, factor analysis on.

### 7.6 DM-HBA — dynamic mean-based honey badger algorithm

> Yasear, *J. Comput. Des. Eng.* 13(1) (2026) 395–461. `optimizers/dmhba.py` (key `dmhba`)

$$\beta(t) = 6\,\bigl(1 - e^{-\lambda t / T}\bigr), \quad \lambda = 0.2, \qquad x_m = \frac{1}{N}\sum_{j=1}^{N} x_j, \qquad \text{digging:}\;\; x_{\text{new}} = x_m + F\,\beta(t)\, I_i\, x_m + F\, r_3\, \alpha\, \mathbf d_i\, |\cos(2\pi r_4)(1-\cos(2\pi r_5))|$$

The honey phase is unchanged. Following the **authors' reference MATLAB code** (not the paper's pseudocode), the intensity is computed once per iteration from the iteration-start population, the prey is frozen during the sweep and the best is updated after it; badgers are updated in place, so $x_m$ uses already-updated neighbours; replacement is strict `<`. Cost: 3,030 calls. With $\lambda = 0.2$, $\beta(t)$ rises only from 0.01 at $t=1$ to 0.57 at $T/2$ and 1.09 at $T$ — never near 6 — so the default is HBA with a much weaker, growing attraction term plus mean guidance.

### 7.7 Baselines

- **Stratified random search.** Subset size $k \sim U\{1,\dots,D\}$, then a uniformly random subset of that size; makes sparse and dense subsets equally likely, so it is a **fairly strong baseline** here, not a naive one. Budget 3,030 calls, 30 seeds.
- **Sequential forward selection (SFS).** Start empty; add the feature that improves the objective most; stop when no addition improves it. Deterministic (one run). Its theoretical maximum is $D(D+1)/2$ evaluations (465 / 595 / 55 for cancer / ionosphere / telescope); the observed early-stopping costs were 165 / 189 / 40 calls. It cannot undo a choice, so it can miss features that pay off only together.

---

## 8. Datasets and Data Pipeline

The pipeline is `1. data_processing.ipynb` (cleaning, label encoding, 75/25 split) → `2. training_&_evaluating.ipynb` (smoke test, multi-seed runs, aggregation, exhaustive search, single-seed artifacts).

| Dataset                                  | Key          | Samples  | Features (D) | Positive class  | Train / test       | Positive rate train / test |
| ---------------------------------------- | ------------ | --------:| ------------:| --------------- | ------------------ | -------------------------- |
| UCI Breast Cancer Wisconsin (Diagnostic) | `cancer`     | `569`    | `30`         | malignant (M)   | `426` / `143`      | `0.371` / `0.378`          |
| UCI Ionosphere                           | `ionosphere` | `351`    | `34`         | good return (g) | `263` / `88`       | `0.643` / `0.636`          |
| UCI MAGIC Gamma Telescope                | `telescope`  | `19,020` | `10`         | gamma (g)       | `14,265` / `4,755` | `0.648` / `0.650`          |

- **Splits.** One fixed random 75 % / 25 % split per dataset (`train_test_split`, shuffle, seed 42). The split is **not stratified**; class proportions nevertheless agree closely. All results refer to this single split.
- **Cancer.** The patient identifier and the empty trailing column are dropped; malignant = 1. The 30 features are ten measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) as mean, standard error and "worst" value.
- **Ionosphere.** 34 numeric radar features; the second feature is constant (zero) and carries no information but stays in the search space. The raw file has no header row (351 samples).
- **Telescope (MAGIC).** `fLength`, `fWidth`, `fSize`, `fConc`, `fConc1`, `fAsym`, `fM3Long`, `fM3Trans`, `fAlpha`, `fDist`; gamma vs hadron.
- **Search-space size.** $2^{30} \approx 1.1\cdot10^{9}$, $2^{34} \approx 1.7\cdot10^{10}$ and $2^{10} = 1{,}024$ subsets (1,023 non-empty). Only the telescope space is small enough to enumerate.

**Data corrections made before the final runs.** A pre-publication audit found two defects that were corrected **before** the reported results were produced: the cancer `id` column had been left in the feature matrix (D = 31 instead of 30), and the headerless ionosphere file had lost its first sample to header parsing (350 instead of 351 samples). All reported results use the corrected data.

**Exhaustive search as ground truth (example).** For the telescope dataset the same objective, folds and classifier were evaluated for **all 1,023 non-empty masks**. This yields the global optimum, the fitness distribution over the whole space and, since each mask can also be scored on the test set, an estimate of how well CV predicts test performance. For the two larger datasets no ground truth exists; the reference value is the best fitness found by any run.

---

## 9. Experimental Protocol

**Runs and seeds.** Stochastic methods (HBA, α4CycρHBA, EHBA, IHBA, ODEHBA, DM-HBA, Random): **30 independent runs**, seeds 0–29, the same seeds for every method. SFS is deterministic and run once per dataset. Common settings: $N = 30$, $T = 100$, $w = 0.99$, KNN $k = 5$, 5-fold CV (seed 42). Nothing was tuned: parameters are the papers' values or documented placeholders.

| Variant   | Parameters                                                                                                                |
| --------- | ------------------------------------------------------------------------------------------------------------------------- |
| HBA       | β = 6, C = 2                                                                                                              |
| α4CycρHBA | β = 6, C = 2, `alpha_mode = "paper"`                                                                                      |
| EHBA      | β = 6, C = 2, $F_s$ = 0.5, $CR$ = 0.9 *(not given in the paper)*, quantum β ∈ [0.5, 1], Laplace offspring 1, accept equal |
| IHBA      | β = 6, C = 2, ρ = 3 (clipped), $F_0$ = 0.4, stagnation limit 3, accept equal                                              |
| ODEHBA    | β = 6, C = 2, $F_0$ = $CR$ = 0.3, Lévy β = 1.5, factor analysis on, strict acceptance                                     |
| DM-HBA    | C = 2, λ = 0.2, β_max = 6                                                                                                 |
| Random    | stratified sampler                                                                                                        |
| SFS       | add the best feature while the objective improves                                                                         |

The papers use $T = 1000$ (EHBA, ODEHBA, DM-HBA) or 500 (α4CycρHBA); $T = 100$ is used here because each objective call is a full cross-validation — a much shorter regime than the original evaluations (§13).

**Protocol A iteration counts and truncation.** The derived iteration count assumes a constant cost per iteration:

| Variant   | Measured calls / iteration (cancer) | Iterations in A (cancer / ionosphere / telescope) | Runs cut by the cap in A (cancer / ionosphere / telescope) |
| --------- | -----------------------------------:| ------------------------------------------------- | ---------------------------------------------------------- |
| HBA       | `30.3`                              | `100 / 100 / 100`                                 | `0% / 0% / 0%`                                             |
| α4CycρHBA | `30.3`                              | `100 / 100 / 100`                                 | `0% / 0% / 0%`                                             |
| EHBA      | `60.6`                              | `50 / 50 / 50`                                    | `100% / 100% / 100%`                                       |
| IHBA      | `55.8`                              | `54 / 54 / 51`                                    | `20% / 10% / 0%`                                           |
| ODEHBA    | `126.7`                             | `23 / 20 / 26`                                    | `90% / 100% / 47%`                                         |
| DM-HBA    | `30.3`                              | `100 / 100 / 100`                                 | `0% / 0% / 0%`                                             |
| Random    | `30.3`                              | `100 / 100 / 100`                                 | `0% / 0% / 0%`                                             |

ODEHBA violates that assumption: a badger already equal to the best skips the orthogonal experiments, so iterations become cheap as the population collapses while early ones are expensive (up to $N(M+3)$ calls, e.g. 1,050 for $D = 30$). The average over 100 iterations (126.7 calls on cancer) underestimates early cost, so ODEHBA's compressed schedule of 20–26 iterations is **cut by the cap in 90 %, 100 % and 47 %** of the runs. Protocol A's ODEHBA therefore ends before its density-factor schedule completes and is not ODEHBA as published; EHBA is "cut" only in that its last iteration is partly consumed (cost per iteration is exactly $2N$). In practice ODEHBA's A and B medians differ little (§10).

**Recorded per run:** best mask and CV fitness, the improvement trace (call index of each new best), calls, unique masks, wall-clock time, iterations, truncation flag and the held-out test metrics.

**Metrics.** *Quality:* CV fitness of the best mask (median, quartiles, mean ± SD), test balanced accuracy and other test metrics, number of features. *Cost:* calls, unique masks, share unique, seconds, iterations. *Cost to quality:* share of runs whose best-so-far ever reached HBA's median final fitness, and the median calls needed. *Stability:* mean pairwise Jaccard similarity of best masks, per-feature frequency. *Versus SFS:* share of runs better / equal / worse than SFS's CV fitness. *Convergence:* median and IQR of best-so-far fitness on a logarithmic call grid.

**Statistics.** Per dataset and protocol: Kruskal–Wallis across the seven stochastic methods, then all pairwise two-sided Mann–Whitney U tests with **Holm** correction (family-wise α = 0.05) and the Vargha–Delaney **A12** effect size, applied separately to CV fitness and test balanced accuracy ($n = 30$ per method). SFS ($n = 1$) cannot be tested. No test pools datasets; cross-dataset statements are descriptive (mean ranks).

**Environment.** Windows 11, Python 3.14.10, NumPy 2.5.4, scikit-learn 1.9.1, 16 logical CPUs; the recorded multi-seed run used 14 worker processes. Each worker sets KNN and CV `n_jobs` to 1, and its initializer limits native BLAS/OpenMP pools to one thread. The TOML value `knn.n_jobs = 10` is overridden in this execution path. **Wall-clock times are machine- and cache-dependent and should be treated as indicative.**

---

## 10. Empirical Results

### 10.1 Cross-Dataset Overview

Three datasets, eight methods, 30 seeds per stochastic method, two budget protocols. Ranks are by median CV fitness among the seven stochastic methods (1 = best; ties share the average rank); SFS is a single deterministic run and is compared directly.

**Protocol B (each variant with its own settings):**

| Variant   | Cancer | Ionosphere | Telescope | Mean rank |
| --------- | ------:| ----------:| ---------:| ---------:|
| EHBA      | 1      | 1          | 3.5       | 1.83      |
| ODEHBA    | 2      | 2          | 3.5       | 2.50      |
| IHBA      | 4      | 3          | 3.5       | 3.50      |
| HBA       | 5      | 4          | 3.5       | 4.17      |
| DM-HBA    | 3      | 6          | 3.5       | 4.17      |
| Random    | 7      | 5          | 3.5       | 5.17      |
| α4CycρHBA | 6      | 7          | 7         | 6.67      |

**Protocol A (equal budget of 3,030 calls):**

| Variant   | Cancer | Ionosphere | Telescope | Mean rank |
| --------- | ------:| ----------:| ---------:| ---------:|
| EHBA      | 2      | 1          | 3.5       | 2.17      |
| ODEHBA    | 3      | 2          | 3.5       | 2.83      |
| DM-HBA    | 1      | 6          | 3.5       | 3.50      |
| HBA       | 5      | 3          | 3.5       | 3.83      |
| IHBA      | 4      | 4          | 3.5       | 3.83      |
| Random    | 7      | 5          | 3.5       | 5.17      |
| α4CycρHBA | 6      | 7          | 7         | 6.67      |

On telescope, six of the seven stochastic methods have the exhaustive optimum as their median CV fitness; α4CycρHBA is the exception. SFS also reaches the optimum in its single deterministic run but is excluded from stochastic ranks. This compresses rank differences there.

**Cost relative to HBA** (range over the three datasets, Protocol B). *Calls* count every request including cache hits; *unique masks* count distinct subsets actually evaluated; *time* is wall-clock per run (indicative only, §13).

| Variant   | Calls (× HBA) | Unique masks (× HBA) | Time (× HBA) |
| --------- | -------------:| --------------------:| ------------:|
| HBA       | 1.0–1.0       | 1.0–1.0              | 1.0–1.0      |
| α4CycρHBA | 1.0–1.0       | 0.4–0.7              | 0.4–0.7      |
| EHBA      | 2.0–2.0       | 1.7–2.8              | 2.0–2.8      |
| IHBA      | 1.8–1.9       | 3.0–3.4              | 3.0–3.5      |
| ODEHBA    | 3.3–4.1       | 1.8–3.9              | 2.1–3.8      |
| DM-HBA    | 1.0–1.0       | 0.9–1.0              | 1.0–1.2      |
| Random    | 1.0–1.0       | 5.3–7.1              | 4.9–8.0      |

### 10.2 Breast Cancer Wisconsin (Diagnostic) — D = 30

426 training / 143 test samples; positive class = malignant. A moderately sized wrapper problem ($2^{30} \approx 10^9$ subsets, not enumerable).

*Reference value (best fitness found by any run, not a proven optimum): `0.021069`.*

**Protocol B — own settings (100 iterations, N = 30).** Lower CV fitness is better; "reached HBA-median quality" = share of runs whose best-so-far ever dropped to HBA's median final value (`0.02993`) and the median call count at which that happened.

| Variant   | CV fitness, median [Q1–Q3]  | Test balanced acc., median | Features | Calls   | Unique | Time (s) | Reached HBA-median quality (runs; median calls) |
| --------- | --------------------------- | --------------------------:| --------:| -------:| ------:| --------:| ----------------------------------------------- |
| HBA       | `0.02993 [0.02766–0.03131]` | `0.9610`                   | `14`     | `3030`  | `510`  | `16.1`   | 50%; 488                                        |
| α4CycρHBA | `0.03361 [0.03103–0.03480]` | `0.9646`                   | `16`     | `3030`  | `224`  | `6.9`    | 17%; 243                                        |
| EHBA      | `0.02715 [0.02440–0.02889]` | `0.9610`                   | `15`     | `6060`  | `1446` | `41.5`   | 93%; 850                                        |
| IHBA      | `0.02930 [0.02805–0.03036]` | `0.9646`                   | `14`     | `5565`  | `1740` | `53.5`   | 63%; 1191                                       |
| ODEHBA    | `0.02741 [0.02413–0.02883]` | `0.9646`                   | `15`     | `10898` | `1246` | `36.6`   | 83%; 445                                        |
| DM-HBA    | `0.02741 [0.02495–0.03123]` | `0.9646`                   | `14`     | `3030`  | `506`  | `15.7`   | 63%; 295                                        |
| Random    | `0.03380 [0.03162–0.03498]` | `0.9646`                   | `13`     | `3030`  | `2752` | `83.1`   | 17%; 1164                                       |
| SFS       | `0.03589 [0.03589–0.03589]` | `0.9573`                   | `5`      | `165`   | `165`  | `5.0`    | never                                           |

**Reading the table.** EHBA has the lowest median CV fitness (0.02715); ODEHBA and DM-HBA follow (both 0.02741), then IHBA (0.02930), HBA (0.02993), α4CycρHBA (0.03361), Random (0.03380) and SFS (0.03589; one run, 5 features, 165 calls). EHBA, ODEHBA and DM-HBA form the top group; ODEHBA and EHBA are significantly better than IHBA, HBA, α4CycρHBA and Random; α4CycρHBA is **not** distinguishable from Random. DM-HBA reaches ODEHBA's median at 3,030 calls, about a third of ODEHBA's 10,898. Every run of ODEHBA, EHBA, IHBA and DM-HBA beats SFS's CV fitness; HBA does in 93 % of runs, α4CycρHBA and Random in 83 %. In real compute (distinct masks) ODEHBA needs 1,246 evaluations against HBA's 510 (2.4×), because 89 % of its calls are cache hits.

**Significance, CV fitness, Protocol B** (Kruskal–Wallis p = `4.51e-16`):

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
| ------------- | --- | --------- | ---- | ---- | ------ | ------ | ------ |
| **HBA**       |     | +         | −    | ·    | −      | ·      | +      |
| **α4CycρHBA** | −   |           | −    | −    | −      | −      | ·      |
| **EHBA**      | +   | +         |      | +    | ·      | ·      | +      |
| **IHBA**      | ·   | +         | −    |      | −      | ·      | +      |
| **ODEHBA**    | +   | +         | ·    | +    |        | ·      | +      |
| **DM-HBA**    | ·   | +         | ·    | ·    | ·      |        | +      |
| **Random**    | −   | ·         | −    | −    | −      | −      |        |

`+` row variant significantly better than column variant, `−` significantly worse, `·` no significant difference (two-sided Mann–Whitney U, Holm-corrected, α = 0.05; 30 seeds per variant; SFS excluded).

**Protocol A — equal budget of 3,030 calls.** Methods with fixed per-iteration cost behave as in Protocol B.

| Variant   | Iterations | CV fitness, median [Q1–Q3]  | Test balanced acc., median | Runs cut by the cap |
| --------- | ----------:| --------------------------- | --------------------------:| -------------------:|
| HBA       | `100`      | `0.02993 [0.02766–0.03131]` | `0.9610`                   | `0%`                |
| α4CycρHBA | `100`      | `0.03361 [0.03103–0.03480]` | `0.9646`                   | `0%`                |
| EHBA      | `50`       | `0.02762 [0.02633–0.03051]` | `0.9610`                   | `100%`              |
| IHBA      | `54`       | `0.02986 [0.02836–0.03287]` | `0.9610`                   | `20%`               |
| ODEHBA    | `23`       | `0.02765 [0.02413–0.02981]` | `0.9646`                   | `90%`               |
| DM-HBA    | `100`      | `0.02741 [0.02495–0.03123]` | `0.9646`                   | `0%`                |
| Random    | `100`      | `0.03380 [0.03162–0.03498]` | `0.9646`                   | `0%`                |
| SFS       | `—`        | `0.03589 [0.03589–0.03589]` | `0.9573`                   | `0%`                |

**Equal budget.** EHBA (0.02762) and ODEHBA (0.02765) still beat HBA (0.02993), so their advantage is **not** only extra budget. ODEHBA completes ~23 planned iterations and is cut by the cap in 90 % of runs, yet its A and B medians are close (0.02765 vs 0.02741). IHBA's advantage essentially disappears (0.02986 vs HBA 0.02993): its Protocol-B gain was bought with budget. DM-HBA has the best median at equal budget.

**Held-out test performance** (never used in the search). Median test metrics, Protocol B — balanced accuracy / ROC-AUC / MCC: HBA `0.9610` / `0.9857` / `0.9259`; α4CycρHBA `0.9646` / `0.9866` / `0.9260`; EHBA `0.9610` / `0.9856` / `0.9254`; IHBA `0.9646` / `0.9860` / `0.9260`; ODEHBA `0.9646` / `0.9869` / `0.9260`; DM-HBA `0.9646` / `0.9869` / `0.9260`; Random `0.9646` / `0.9865` / `0.9260`; SFS `0.9573` / `0.9643` / `0.9257`. Kruskal–Wallis on test balanced accuracy: p = `0.426`.

**No test-set winner.** Test balanced accuracy is statistically indistinguishable across variants (Kruskal–Wallis p = 0.43 in B, 0.18 in A) and lies in a narrow band, 0.961–0.965; SFS's 5-feature subset reaches 0.957. CV-fitness differences of 0.003–0.006 are invisible on 143 test samples (one misclassified sample moves balanced accuracy by about 0.6–0.9 points).
**Which features were chosen.** Pooled over the six metaheuristics (Protocol B), `texture_worst` (index 21) was selected in 99 % of runs, followed by `smoothness_se` (14, 79 %), `radius_worst` (20, 76 %), `concavity_worst` (26, 76 %), `radius_mean` (0, 66 %) and `concave points_se` (17, 62 %). Runs agree only moderately (mean pairwise Jaccard 0.35–0.43). SFS picked `radius_mean` (0), `concave points_mean` (7), `radius_worst` (20), `texture_worst` (21) and `symmetry_worst` (28).

![Convergence on cancer](figures/convergence-cancer.png)

*Median best-so-far CV fitness against objective calls (IQR bands); curves of shorter runs end where their budget ends; dashed lines are the baselines.*

### 10.3 Ionosphere — D = 34

263 training / 88 test samples; positive class = good radar return; one feature is constant. Small sample, many features — the regime where wrapper selection over-fits the cross-validation most easily.

*Reference value (best fitness found by any run, not a proven optimum): `0.082988`.*

**Protocol B — own settings (100 iterations, N = 30).** Lower CV fitness is better; "reached HBA-median quality" = share of runs whose best-so-far ever dropped to HBA's median final value (`0.10339`) and the median call count at which that happened.

| Variant   | CV fitness, median [Q1–Q3]  | Test balanced acc., median | Features | Calls   | Unique | Time (s) | Reached HBA-median quality (runs; median calls) |
| --------- | --------------------------- | --------------------------:| --------:| -------:| ------:| --------:| ----------------------------------------------- |
| HBA       | `0.10339 [0.09388–0.10936]` | `0.8661`                   | `5`      | `3030`  | `533`  | `16.4`   | 50%; 349                                        |
| α4CycρHBA | `0.12334 [0.11138–0.13589]` | `0.8594`                   | `5`      | `3030`  | `250`  | `7.3`    | 3%; 605                                         |
| EHBA      | `0.09179 [0.08781–0.10232]` | `0.8627`                   | `5`      | `6060`  | `1451` | `45.2`   | 77%; 598                                        |
| IHBA      | `0.09747 [0.09371–0.10787]` | `0.8627`                   | `5`      | `5535`  | `1589` | `49.7`   | 63%; 746                                        |
| ODEHBA    | `0.09356 [0.09086–0.09622]` | `0.8516`                   | `8`      | `12562` | `2053` | `61.9`   | 100%; 1149                                      |
| DM-HBA    | `0.12020 [0.10797–0.13570]` | `0.8438`                   | `11`     | `3030`  | `502`  | `15.9`   | 17%; 1555                                       |
| Random    | `0.11230 [0.10636–0.11587]` | `0.8571`                   | `3`      | `3030`  | `2812` | `81.0`   | 20%; 1242                                       |
| SFS       | `0.11295 [0.11295–0.11295]` | `0.8906`                   | `5`      | `189`   | `189`  | `5.3`    | never                                           |

**Reading the table.** EHBA (0.09179) and ODEHBA (0.09356) are clearly best, followed by IHBA (0.09747), HBA (0.10339), Random (0.11230), SFS (0.11295), DM-HBA (0.12020) and α4CycρHBA (0.12334). EHBA and ODEHBA are significantly better than HBA, α4CycρHBA, DM-HBA and Random; ODEHBA also beats IHBA. α4CycρHBA is significantly **worse than Random**; DM-HBA is not distinguishable from it. Against SFS's CV fitness ODEHBA wins in 100 % of runs, EHBA 97 %, IHBA 90 %, HBA 87 %, but Random only 50 %, DM-HBA 40 % and α4CycρHBA 30 %. ODEHBA costs 12,562 calls (4.1× HBA; 15.8 % unique) but reaches HBA's median quality in every run (median 1,149 calls); EHBA in 77 % of runs (598 calls).

**Significance, CV fitness, Protocol B** (Kruskal–Wallis p = `8.36e-22`):

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
| ------------- | --- | --------- | ---- | ---- | ------ | ------ | ------ |
| **HBA**       |     | +         | −    | ·    | −      | +      | +      |
| **α4CycρHBA** | −   |           | −    | −    | −      | ·      | −      |
| **EHBA**      | +   | +         |      | ·    | ·      | +      | +      |
| **IHBA**      | ·   | +         | ·    |      | −      | +      | +      |
| **ODEHBA**    | +   | +         | ·    | +    |        | +      | +      |
| **DM-HBA**    | −   | ·         | −    | −    | −      |        | ·      |
| **Random**    | −   | +         | −    | −    | −      | ·      |        |

`+` row variant significantly better than column variant, `−` significantly worse, `·` no significant difference (two-sided Mann–Whitney U, Holm-corrected, α = 0.05; 30 seeds per variant; SFS excluded).

**Protocol A — equal budget of 3,030 calls.** Methods with fixed per-iteration cost behave as in Protocol B.

| Variant   | Iterations | CV fitness, median [Q1–Q3]  | Test balanced acc., median | Runs cut by the cap |
| --------- | ----------:| --------------------------- | --------------------------:| -------------------:|
| HBA       | `100`      | `0.10339 [0.09388–0.10936]` | `0.8661`                   | `0%`                |
| α4CycρHBA | `100`      | `0.12334 [0.11138–0.13589]` | `0.8594`                   | `0%`                |
| EHBA      | `50`       | `0.09357 [0.09099–0.10154]` | `0.8661`                   | `100%`              |
| IHBA      | `54`       | `0.10632 [0.09365–0.11132]` | `0.8627`                   | `10%`               |
| ODEHBA    | `20`       | `0.09473 [0.09018–0.10028]` | `0.8594`                   | `100%`              |
| DM-HBA    | `100`      | `0.12020 [0.10797–0.13570]` | `0.8438`                   | `0%`                |
| Random    | `100`      | `0.11230 [0.10636–0.11587]` | `0.8571`                   | `0%`                |
| SFS       | `—`        | `0.11295 [0.11295–0.11295]` | `0.8906`                   | `0%`                |

**Equal budget.** EHBA (0.09357) and ODEHBA (0.09473) keep their lead (ODEHBA completes ~20 iterations and is cut in every run). IHBA falls to 0.10632 — **worse than HBA** (0.10339) — so its Protocol-B result was a budget effect. Ranking at equal cost: EHBA ≈ ODEHBA > HBA ≈ IHBA > Random ≈ SFS > DM-HBA > α4CycρHBA.

**Held-out test performance** (never used in the search). Median test metrics, Protocol B — balanced accuracy / ROC-AUC / MCC: HBA `0.8661` / `0.9102` / `0.7810`; α4CycρHBA `0.8594` / `0.9127` / `0.7707`; EHBA `0.8627` / `0.9132` / `0.7793`; IHBA `0.8627` / `0.9088` / `0.7777`; ODEHBA `0.8516` / `0.9079` / `0.7707`; DM-HBA `0.8438` / `0.9336` / `0.7638`; Random `0.8571` / `0.9067` / `0.7531`; SFS `0.8906` / `0.9506` / `0.8333`. Kruskal–Wallis on test balanced accuracy: p = `0.0209`.

**CV fitness and test accuracy disagree.** Test balanced accuracy has Kruskal–Wallis p = 0.021 (B) and 0.033 (A) but no pairwise difference survives Holm correction. SFS has the best test balanced accuracy (0.8906, 5 features) although its CV fitness is mid-table; every metaheuristic median is ≤ 0.866. With 88 test samples (56 positive, 32 negative) one error changes balanced accuracy by about 0.9–1.6 points and SFS is a single deterministic run, so this is suggestive, not conclusive — but it is consistent with the metaheuristics over-fitting the 5-fold CV score.
**Which features were chosen.** Zero-based indices; index 1 is the constant column. Pooled over the metaheuristics, feature 4 was chosen in 79 % of runs, feature 7 in 61 % and feature 0 in 59 %. ODEHBA is the most repeatable (mean pairwise Jaccard 0.49); the others sit at 0.15–0.33. SFS selected features 0, 4, 5, 7 and 28.

![Convergence on ionosphere](figures/convergence-ionosphere.png)

*Median best-so-far CV fitness against objective calls (IQR bands); curves of shorter runs end where their budget ends; dashed lines are the baselines.*

### 10.4 MAGIC Gamma Telescope — D = 10 (exhaustive ground truth)

14,265 training / 4,755 test samples; positive class = gamma. With D = 10 the whole space (1,023 non-empty subsets) was evaluated exhaustively. This dataset is a **validation example**, not a discriminating benchmark.

*Reference value (best fitness found by any run — here also the exhaustive optimum): `0.185203`.*

**Protocol B — own settings (100 iterations, N = 30).** Lower CV fitness is better; "reached HBA-median quality" = share of runs whose best-so-far ever dropped to HBA's median final value (`0.18520`) and the median call count at which that happened.

| Variant   | CV fitness, median [Q1–Q3]  | Test balanced acc., median | Features | Calls  | Unique | Time (s) | Reached HBA-median quality (runs; median calls) |
| --------- | --------------------------- | --------------------------:| --------:| ------:| ------:| --------:| ----------------------------------------------- |
| HBA       | `0.18520 [0.18520–0.18664]` | `0.8205`                   | `4`      | `3030` | `118`  | `27.9`   | 70%; 227                                        |
| α4CycρHBA | `0.18946 [0.18556–0.19271]` | `0.8155`                   | `5`      | `3030` | `77`   | `20.6`   | 27%; 223                                        |
| EHBA      | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `4`      | `6060` | `197`  | `54.8`   | 100%; 234                                       |
| IHBA      | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `4`      | `5880` | `393`  | `98.6`   | 100%; 258                                       |
| ODEHBA    | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `4`      | `9940` | `210`  | `58.7`   | 100%; 152                                       |
| DM-HBA    | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `4`      | `3030` | `115`  | `32.7`   | 77%; 188                                        |
| Random    | `0.18520 [0.18520–0.18664]` | `0.8205`                   | `4`      | `3030` | `833`  | `222.0`  | 63%; 1286                                       |
| SFS       | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `4`      | `40`   | `40`   | `5.4`    | 100%; 28                                        |

**Ground truth.** The exhaustive search shows a single global optimum, features {0, 1, 2, 8} = `fLength`, `fWidth`, `fSize`, `fAlpha`, with CV fitness 0.185203 (test balanced accuracy 0.8205). Only 0.098 % of subsets are within 0.001 of it. CV and test balanced accuracy over all subsets correlate at Spearman 0.9935, and the CV optimum's test accuracy (0.8205) is within 0.003 of the best achievable on the test set (0.8231).

**Reading the table.** EHBA, ODEHBA and IHBA find the global optimum in 100 % of runs; DM-HBA in 77 %, HBA 70 %, Random 63 % and α4CycρHBA only 27 %. SFS finds it deterministically within 40 calls (by call 28). The three top variants are significantly better than HBA, α4CycρHBA and Random; α4CycρHBA is significantly worse than DM-HBA and Random. ODEHBA is the **fastest** metaheuristic to the optimum (median 152 calls) despite its large total cost: 98 % of its calls are cache hits because only 1,023 subsets exist (210 distinct evaluations per run).

**Significance, CV fitness, Protocol B** (Kruskal–Wallis p = `2.32e-14`):

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
| ------------- | --- | --------- | ---- | ---- | ------ | ------ | ------ |
| **HBA**       |     | +         | −    | −    | −      | ·      | ·      |
| **α4CycρHBA** | −   |           | −    | −    | −      | −      | −      |
| **EHBA**      | +   | +         |      | ·    | ·      | ·      | +      |
| **IHBA**      | +   | +         | ·    |      | ·      | ·      | +      |
| **ODEHBA**    | +   | +         | ·    | ·    |        | ·      | +      |
| **DM-HBA**    | ·   | +         | ·    | ·    | ·      |        | ·      |
| **Random**    | ·   | +         | −    | −    | −      | ·      |        |

`+` row variant significantly better than column variant, `−` significantly worse, `·` no significant difference (two-sided Mann–Whitney U, Holm-corrected, α = 0.05; 30 seeds per variant; SFS excluded).

**Protocol A — equal budget of 3,030 calls.** Methods with fixed per-iteration cost behave as in Protocol B.

| Variant   | Iterations | CV fitness, median [Q1–Q3]  | Test balanced acc., median | Runs cut by the cap |
| --------- | ----------:| --------------------------- | --------------------------:| -------------------:|
| HBA       | `100`      | `0.18520 [0.18520–0.18664]` | `0.8205`                   | `0%`                |
| α4CycρHBA | `100`      | `0.18946 [0.18556–0.19271]` | `0.8155`                   | `0%`                |
| EHBA      | `50`       | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `100%`              |
| IHBA      | `51`       | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `0%`                |
| ODEHBA    | `26`       | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `47%`               |
| DM-HBA    | `100`      | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `0%`                |
| Random    | `100`      | `0.18520 [0.18520–0.18664]` | `0.8205`                   | `0%`                |
| SFS       | `—`        | `0.18520 [0.18520–0.18520]` | `0.8205`                   | `0%`                |

**Equal budget.** Same top group: EHBA, IHBA and ODEHBA reach the optimum in every run even at 3,030 calls (ODEHBA completes ~26 iterations and is cut in 47 % of runs).

**Held-out test performance** (never used in the search). Median test metrics, Protocol B — balanced accuracy / ROC-AUC / MCC: HBA `0.8205` / `0.8773` / `0.6681`; α4CycρHBA `0.8155` / `0.8808` / `0.6659`; EHBA `0.8205` / `0.8773` / `0.6681`; IHBA `0.8205` / `0.8773` / `0.6681`; ODEHBA `0.8205` / `0.8773` / `0.6681`; DM-HBA `0.8205` / `0.8773` / `0.6681`; Random `0.8205` / `0.8773` / `0.6681`; SFS `0.8205` / `0.8773` / `0.6681`. Kruskal–Wallis on test balanced accuracy: p = `0.000249`.

**Test accuracy** is a proxy for "found the optimum": once it is found the test result is fixed at 0.8205, so differences come only from runs that stop at a sub-optimal subset; α4CycρHBA is significantly worse than ODEHBA, EHBA, IHBA and Random.
**Why this dataset does not separate the strong variants.** With ~1,000 reachable masks, a population of 30 over 100 iterations visits the whole space several times; ties at the optimum are expected. The informative outcome is the *failure rate* of weaker variants and the *cost to success*. Features 0, 1, 2 and 8 are chosen in ≥ 97 % of runs by every method.

![Convergence on telescope](figures/convergence-telescope.png)

*Median best-so-far CV fitness against objective calls (IQR bands); curves of shorter runs end where their budget ends; dashed lines are the baselines.*

### 10.5 Key Findings

- **EHBA and ODEHBA are the strongest variants in search quality** on both non-trivial datasets (cancer ranks 1 and 2; ionosphere ranks 1 and 2) and match the exhaustive optimum on telescope; their lead persists under an equal budget of 3,030 calls, so it is not only a consequence of doing more evaluations per iteration.
- **IHBA's advantage over HBA is a budget effect:** it wins at its natural cost (≈ 1.8× calls) but ties or loses at equal cost (cancer 0.02986 vs 0.02993; ionosphere 0.10632 vs 0.10339).
- **DM-HBA is dataset-dependent:** it ties ODEHBA on cancer at one third of the calls, but is among the two worst on ionosphere. **α4CycρHBA is the weakest variant everywhere** — indistinguishable from random search on cancer, significantly worse on ionosphere, 27 % optimum-finding on telescope. Its schedule decays fast (≈ 0.22 at mid-run against 1.2 for HBA), the most plausible cause, but this was not isolated experimentally.
- **Calls and real compute differ.** ODEHBA costs 3.3–4.1× HBA's calls but 1.8–3.9× its unique evaluations (cancer 2.4×, ionosphere 3.9×, telescope 1.8×), because 84–98 % of its calls are cache hits.
- **A cheap classical baseline is competitive.** SFS needs 40–189 calls (1–6 % of 3,030), finds the telescope optimum, and has the best test balanced accuracy on ionosphere (0.8906); on cancer it has the worst CV fitness and a test balanced accuracy (0.957) just below the metaheuristic range (0.961–0.965).
- **Search quality does not consistently transfer to the test set:** the cancer omnibus test is not significant (Kruskal–Wallis $p=0.426$). On ionosphere the omnibus test is significant ($p=0.0209$), but no pairwise comparison survives Holm correction, so no particular method can be identified as a reliable pairwise winner. Telescope separates variants because weaker methods sometimes miss the known optimum.
- **What the evidence does not support:** a universal winner (three small datasets, one classifier, one fitness); any claim about *why* a variant wins (no component ablations were run — e.g. the EHBA fix coincided with the data fixes); test-set differences on cancer and ionosphere, which are within the noise of 143- and 88-sample test sets.

**Practical recommendations** (hedged; conditional on the limitations in §13):

| Objective                            | Recommended                                           | Rationale                                                                                                            |
| ------------------------------------ | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Lowest cross-validated error         | EHBA, then ODEHBA                                     | Best medians on both non-trivial datasets; lead survives the equal-budget protocol                                   |
| Most repeatable subsets              | ODEHBA                                                | Highest mean pairwise Jaccard on ionosphere (0.49), at the highest call cost                                         |
| Best quality per call among variants | EHBA (2× HBA's calls); DM-HBA where it works (cancer) | EHBA reaches HBA's median quality in 93 % / 77 % of runs (cancer / ionosphere); DM-HBA is free but dataset-dependent |
| Tight budget or small $D$            | Random search or SFS                                  | Competitive; SFS found the telescope optimum in 40 calls                                                             |
| Variants to treat with caution here  | α4CycρHBA (untuned), IHBA at equal budget             | No benefit over random search / over HBA respectively                                                                |
| Choosing between near-equal subsets  | Confirm on held-out data                              | CV optimization over-fits on small samples (ionosphere)                                                              |

---

## 11. Discussion

### 11.1 Answers to the research questions

1. **Search quality.** EHBA and ODEHBA reach the lowest cross-validated error on the two non-trivial datasets and are significantly better than HBA, α4CycρHBA and random search; IHBA follows; DM-HBA is first-tier on one dataset and last-tier on the other; α4CycρHBA is never better than random search.
2. **Cost.** At natural settings the strong variants pay 2× (EHBA) to 3.3–4.1× (ODEHBA) HBA's calls. At equal budget EHBA and ODEHBA keep their lead; IHBA does not.
3. **Stability.** Subsets from different runs overlap only moderately (mean Jaccard 0.15–0.49): ODEHBA is the most repeatable on ionosphere (0.49), EHBA on cancer (0.43). Many near-equivalent subsets exist, so stability of the *subset* is a weak criterion; stability of the *quality* is better.
4. **Generalization.** Test accuracy hardly follows CV fitness. On cancer all variants lie within 0.961–0.965; on ionosphere the best test result belongs to SFS. Only on telescope does search quality map directly to test performance, because the CV-optimal subset is also near-optimal on the test set (Spearman 0.99 across all 1,023 subsets).
5. **Reproducibility of the sources.** Every paper needed interpretation; two equations were defective or unusable (EHBA Eq. 10; ODEHBA Eq. 13 on [0, 1]) and DM-HBA's published pseudocode differs from its own code (§12).

### 11.2 Variant by variant

| Variant       | Quality, own settings          | Quality, equal budget                              | Calls vs HBA | Telescope optimum found | Assessment                                                                                                                                                                                                        |
| ------------- | ------------------------------ | -------------------------------------------------- | ------------ | ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **EHBA**      | best on cancer and ionosphere  | best (ionosphere), 2nd (cancer)                    | 2.0×         | 100 %                   | Best quality per call among the enhanced variants; its gain is **not** only extra budget. Depends on placeholder $F_s$/$CR$ and a replaced equation.                                                              |
| **ODEHBA**    | 2nd on both                    | 3rd (cancer), 2nd (ionosphere), truncated schedule | 3.3–4.1×     | 100 %                   | Equal-best quality at the highest cost; calls overstate real compute where masks repeat. Most repeatable subsets. The orthogonal experiments carry the benefit; the opposition term is nearly constant on [0, 1]. |
| **DM-HBA**    | 3rd (cancer), 6th (ionosphere) | 1st (cancer), 6th (ionosphere)                     | 1.0×         | 77 %                    | A "free" improvement on cancer; no gain on ionosphere (not distinguishable from random). Strongly dataset-dependent.                                                                                              |
| **IHBA**      | 3rd–4th                        | on par with or below HBA                           | 1.8–1.9×     | 100 %                   | The gain comes from extra evaluations (the hybrid pass fires in most iterations).                                                                                                                                 |
| **HBA**       | middle                         | middle                                             | 1.0×         | 70 %                    | Solid reference; beaten by EHBA/ODEHBA on both datasets.                                                                                                                                                          |
| **α4CycρHBA** | last or near last              | same                                               | 1.0×         | 27 %                    | No benefit over random search. Its schedule is below HBA's final α after 10 % of the run; no ablation tests whether this is the cause.                                                                            |
| Random        | 5th–7th                        | same                                               | 1.0×         | 63 %                    | Surprisingly competitive; beats DM-HBA and α4CycρHBA on ionosphere.                                                                                                                                               |
| SFS           | worst CV on cancer             | —                                                  | 0.01–0.06×   | 100 % (deterministic)   | Cheap; best on the test set on ionosphere.                                                                                                                                                                        |

### 11.3 Cost versus benefit

- **Quality per call.** The share of runs reaching HBA's median final quality, and how fast, differs more than final medians do. On cancer EHBA reaches it in 93 % of runs (median 850 calls), ODEHBA in 83 % (445), DM-HBA in 63 % (295), IHBA in 63 % (1,191), α4CycρHBA and Random in only 17 %. On ionosphere ODEHBA reaches it in every run (1,149 calls) and EHBA in 77 % (598). SFS never reaches it on these datasets because its own final fitness is worse.
- **Real compute.** In distinct evaluations ODEHBA costs 1.8–3.9× HBA, IHBA 3.0–3.4× and EHBA 1.7–2.8×. Random search is the most expensive in distinct evaluations (5–7×) because nearly every sample is new, whereas α4CycρHBA's search collapses early and evaluates the fewest distinct subsets.
- **What the extra cost buys.** EHBA and ODEHBA buy a statistically significant but modest improvement in the *cross-validated* objective (cancer 0.0272–0.0274 vs HBA 0.0299; ionosphere 0.092–0.094 vs 0.103). Whether that is worth 2–4× the evaluations depends on the price of one evaluation.

### 11.4 Why equal-budget comparison matters

In Protocol B, IHBA looks clearly better than HBA on both datasets; at the same 3,030 calls the advantage vanishes (cancer) or reverses (ionosphere). The iteration-matched comparisons in the source papers cannot separate algorithmic merit from extra evaluations: for EHBA and ODEHBA the equal-budget test confirms the gain is real, for IHBA it does not.

### 11.5 Search quality, over-fitting and the test set

A wrapper search optimizes a noisy estimate of generalization error. On ionosphere (263 training samples, 34 features) the variants that optimize hardest (EHBA, ODEHBA) obtain the best CV fitness, yet their test balanced-accuracy medians are below SFS's. This is consistent with selection over-fitting the CV score; with 88 test samples it is suggestive only. Nested CV or repeated outer splits would be needed for a stronger generalization claim.

### 11.6 Lessons from the baselines

- **Random search is hard to beat on ionosphere** by DM-HBA and α4CycρHBA and reaches the telescope optimum in 63 % of runs: a metaheuristic must beat uniform sampling to justify itself, and two of six variants do not.
- **SFS** uses about 16–76 times fewer objective calls than HBA across these datasets, finds the exhaustive optimum on telescope and is competitive on the test sets, but is clearly worse in CV fitness on cancer — it cannot find features that are only useful together.
- **Exhaustive search** on $D = 10$ is the only place where success rates are *exact*: the three strongest variants are reliable global optimizers there, α4CycρHBA often is not.

### 11.7 Relation to the source papers' claims

The source papers claim superiority over HBA on continuous benchmarks. In this feature-selection setting EHBA's and ODEHBA's claims are supported (also at equal budget), IHBA's only at the cost of extra evaluations, DM-HBA's on one of two non-trivial datasets, and α4CycρHBA's not at all. These findings concern one problem class, short runs and untuned parameters and should not be read as a refutation of the papers.

### 11.8 Future work

- Ablations not run: EHBA printed vs corrected Eq. 10; DM-HBA with a fixed small β; α4CycρHBA with a rescaled schedule and spiral; ODEHBA with a centred ([−1, 1]) decoding; ODEHBA with a calibrated iteration count under equal budget.
- More datasets, larger $D$ (> 100), other classifiers, nested cross-validation or repeated splits.
- Longer runs ($T$ = 500–1,000) to compare with the papers' regime; tuning of $F_s$/$CR$, λ and ρ.
- A distinct-evaluation budget as an alternative cost model.

---

## 12. Flaws and Ambiguities in the Source Papers

Re-implementing six algorithms exposed typos, undefined quantities, inconsistent pseudocode and mismatches between a paper and its own code. **Status legend:** *Confirmed* — checked in the paper (or code) in this project; *Resolved* — a decision was taken and implemented; *Open* — the choice remains a limitation; *Unverified* — carried over from implementation time without re-checking.

### 12.1 Problems common to several papers

| Problem                                                                                                                                                                | Where                                                                      | Consequence for this study                                                                    |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| **Iteration-matched comparisons.** Competitors run the same number of iterations although the proposed variant evaluates the objective 2–30× more often per iteration. | EHBA ($2N$), ODEHBA ($N(M+3)$), IHBA (hybrid passes)                       | Reported advantages mix algorithmic merit with extra budget; Protocol A removes the confound. |
| **Complexity analyses that hide constants.** Asymptotic orders match HBA while evaluations per iteration are 2× to ≈ $D$×.                                             | EHBA (paper §3.6), ODEHBA (paper §3.5)                                     | Cost must be measured, not read off the paper.                                                |
| **Constants tuned to an iteration budget or function suite** without saying so.                                                                                        | α4CycρHBA ($T$ ≈ 500), DM-HBA (λ per dimension), EHBA/ODEHBA ($T$ = 1,000) | Behaviour at $T$ = 100 on a discrete problem differs from the paper's.                        |
| **Equations designed for symmetric continuous bounds** (CEC: [−100, 100]) applied unchanged to other ranges.                                                           | EHBA Eq. 10, ODEHBA Eq. 13, IHBA's chaotic map                             | Operators can degenerate on [0, 1].                                                           |
| **Only continuous benchmark suites** — no discrete or noisy objective.                                                                                                 | all                                                                        | Transfer to feature selection is an empirical question (this study).                          |
| **Name clashes.** "IHBA", "EHBA" denote different algorithms in different papers.                                                                                      | IHBA                                                                       | Full citations are given for every variant.                                                   |

### 12.2 EHBA (Huang & Hu, 2024)

| #   | Item                                                | Paper                                                                                | Implementation                                   | Status                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| --- | --------------------------------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Eq. 8                                               | omits the intensity $I$                                                              | `F·β·I·x_prey` as in the original HBA            | Typo, **confirmed**; restored                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| 2   | Eq. 10 (dynamic opposite learning)                  | `P·r8·(r9·(Ub + Lb − P)) − P`                                                        | `P + r8·(r9·(Lb + Ub − P) − P)`                  | **Replaced.** As printed, the expression equals $P\,(r_8 r_9 (1-P) - 1) \le 0$ on [0, 1] and clips to zeros (30/30 opposite points decode to the empty mask); on symmetric bounds it yields $-P - r_8 r_9 P^2$. The replacement is the dynamic-opposite-learning form attributed by the EHBA paper to Xu et al. (2020) and stays inside the bounds. Its effect alone was **not isolated**. Because the printed expression generates only empty-mask opposition points after clipping, a controlled paper-literal-versus-corrected ablation is especially informative; see the companion ablation plan. |
| 3   | Eq. 11                                              | `p_r2 − p_r2`                                                                        | `p_r2 − p_r3`                                    | Typo, confirmed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 4   | Eqs. 19–20                                          | `o − o`                                                                              | `\|o1 − o2\|` with o1 = random badger, o2 = prey | Typo, confirmed; offspring choice is ours                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| 5   | $F_s$, $CR$                                         | undefined / absent (Table 2 lists only β and C)                                      | 0.5, 0.9                                         | **Confirmed gap; Open** (ODEHBA, by contrast, uses its paper's DE values)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| 6   | Algorithm 1                                         | two consecutive `Else`; reuses r1 so Eq. 22 is unreachable                           | follows the Step-Six text and Fig. 2             | **Confirmed**; Resolved                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 7   | Eq. 13 vs text                                      | equation `<`, text "not inferior"                                                    | `<`                                              | Confirmed; minor                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 8   | Eqs. 15–16                                          | $P$, $\bar P$ undefined                                                              | $\bar P$ = population mean                       | Interpretation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 9   | Eq. 18                                              | one random ε for branch and magnitude, so λ has a gap and is not Laplace-distributed | literal                                          | **Open**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| 10  | Paper §3.2 "substituted for the optimal individual" | ambiguous                                                                            | DE pass with greedy selection (Algorithm 1)      | Interpretation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 11  | Complexity O($cTND$ + $2N$)                         |                                                                                      | $2N$ evaluations per iteration                   | Constant factor 2 not visible in the paper                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |

### 12.3 ODEHBA (Huang et al., 2024)

| Item                                              | Paper                                              | Implementation                                                                  | Status                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| OED operator ⊕                                    | only Eq. 15 and the L8(2⁷) table                   | standard orthogonal crossover (OLPSO, ref. [61]) with factor analysis           | **Underspecified**; factor analysis is our addition (+1 evaluation per badger)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Eq. 14                                            | `M = 2^log2(D+1)` (= $D$+1, not an array size)     | next power of two, matching the L8(2⁷) example                                  | **Confirmed**; necessary deviation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| Eq. 13                                            | `a + b − x·Levy`, designed for ranges centred on 0 | literal                                                                         | **Open.** On [0, 1], the clipped opposition point often lies near 1. A two-million-draw Monte Carlo probe using the implementation's Mantegna generator, independent $U(0,1)$ position coordinates and seed 20261216 produced the all-features mask in 97.51 %, 92.70 % and 91.76 % of draws for $D=10,30,34$, respectively. These are probe rates, not measured frequencies from the evolving optimizer population. The opposition half of OOBL is therefore often a "select everything" probe, while the orthogonal part supplies more varied candidates. A [−1, 1] decoding would change all variants and was not tested. |
| Eq. 9                                             | exponent printed `1/a`                             | Mantegna's `1/β`, β = 1.5                                                       | Typo, confirmed                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| *d_i* for the pool                                | not redefined; Eq. 3 gives `x_prey − x_i`          | kept literally                                                                  | Interpretation (`d_from_guide` option exists)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Eq. 17                                            | no forced crossover index                          | per dimension, none forced                                                      | Faithful                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Stage order and selection                         | terse pseudocode                                   | HBA candidates feed DE; trials compared with the previous individual; then OOBL | Matches paper §3.1.3 and §3.2                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Skipping the best badger's orthogonal experiments | not in the paper                                   | skipped (all rows would equal x_best)                                           | **Efficiency shortcut**; lowers the call count vs a literal reading                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Complexity analysis                               | O($TND$) + O($TN^2$)                               | $N(M+3)$ evaluations per iteration                                              | The $M$-fold evaluation cost is not visible in the paper                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Comparison methodology                            | all 14 algorithms run 1,000 iterations             | —                                                                               | Iteration-matched; ODEHBA uses several times more evaluations than its competitors                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

### 12.4 α4CycρHBA (Zhang et al., 2024)

| Item                                  | Paper                               | Implementation                         | Status                                                                                            |
| ------------------------------------- | ----------------------------------- | -------------------------------------- | ------------------------------------------------------------------------------------------------- |
| First coefficient of the digging term | printed garbled in some text layers | `F·β·I·x_prey`, as in the original HBA | **Confirmed** in Table 2 of the PDF                                                               |
| Honey phase                           | not spelled out in the text         | uses α4                                | **Confirmed** by Fig. 10 (α updated by Eq. 11 before both branches)                               |
| Individual replacement                | not in the step list                | greedy `<`, synchronous                | **Consistent** with Fig. 10 ("retain optimal individuals"); synchronous vs sequential unspecified |
| Constants tuned for ≈ 500 iterations  | 2/9, 2.65, 5, 0.05π                 | literal                                | **Open**: at $T$ = 100 behaviour differs from the paper's; no spiral rescaling applied            |
| No randomness in the spiral term      | Table 2                             | literal                                | Property of the method                                                                            |

### 12.5 DM-HBA (Yasear, 2026)

| Item               | Paper (Algorithm 1)                                                                                                                                        | Authors' code (= this implementation)                   | Status                                                                              |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Intensity $I_i$    | per badger, inside the loop                                                                                                                                | once per iteration, from the iteration-start population | **Verified** by reading the repository's `DM_HBA.m`                                 |
| Prey / best update | inside the loop                                                                                                                                            | prey frozen; best updated after the sweep               | **Verified**                                                                        |
| Mean $x_m$         | live, per badger                                                                                                                                           | live, per badger                                        | Agree                                                                               |
| β schedule         | prose describes β growing towards 6 (true only for large λ)                                                                                                | at λ = 0.2, β ≤ 1.09                                    | **Confirmed**; Open                                                                 |
| Ablation           | D-HBA (dynamic β only) and M-HBA (mean guidance only): dynamic β alone gives only occasional improvement, mean guidance helps more on multimodal functions | —                                                       | No fixed small-β control separates "small" from "dynamic" β; not tested here either |
| Origin dependence  | —                                                                                                                                                          | the $\beta I x_m$ term scales with coordinates          | Property shared by all HBA variants                                                 |

### 12.6 IHBA (He, Chang & Chen, 2025) — *re-audited against the publisher article*

The repository does not bundle the IHBA PDF. The implementation was checked against the publisher-hosted article text and Algorithm 2. The article's Eq. 13 notation and the scope of its stagnation-triggered hybrid block are not fully unambiguous in the rendered pseudocode; the implementation choices below are therefore documented interpretations, not claims that the paper specifies every detail.

| Item                      | Article / implementation detail                                                                                                                                                                                                                                                                                                                                                                                                                                  | Status                             |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| Eq. 13 notation           | The article writes $x_{\mathrm{best}}$ in the position updated and in the comparison with $optS$, although the elite loop requires a per-individual position. The implementation interprets the updated position as the elite member $x_i$ and freezes $optS$ as the global best at the start of the hybrid pass. If $x_i=optS$, it uses $x_{new}=x_i+step\tan(\theta)(u x_i-optS)$, $u\sim U(0,1)$; otherwise it uses $x_{new}=x_i+step\tan(\theta)(x_i-optS)$. | **Interpretation, now documented** |
| Cubic map                 | The article sets $\rho=3$. This map can leave $[0,1]$; the implementation applies $                                                                                                                                                                                                                                                                                                                                                                              | z                                  |
| Hybrid-pass placement     | The article triggers the hybrid strategy after three consecutive unchanged-best iterations, but the nesting of that block in the rendered Algorithm 2 is not fully clear. The implementation runs one hybrid pass after the full individual-update sweep once the counter reaches 3; if no improvement follows, it can run again on each subsequent stagnant iteration.                                                                                          | **Implementation interpretation**  |
| Step size                 | $step=10\,sign(rand-0.5)\,\|optS\|\log(1+10D/t)$ and $\theta\sim U(0,\pi/2.1)$. Candidates are clipped to the bounds before evaluation; clipping can collapse large tangent steps onto a boundary.                                                                                                                                                                                                                                                               | **Confirmed in article and code**  |
| Sequential updates / `<=` | The main per-individual update is sequential; equal-fitness candidates are accepted, matching the article's Algorithm 2 comparison.                                                                                                                                                                                                                                                                                                                              | **Confirmed**                      |
| Perturbation window       | With $A=2mr-m$ and $m=2-2t/T$, random-individual guidance ($                                                                                                                                                                                                                                                                                                                                                                                                     | A                                  |

### 12.7 Which choices could change the conclusions?

- **Likely to matter:** EHBA's opposite-learning replacement and its $F_s$/$CR$ placeholders (EHBA is the top-ranked variant); ODEHBA's frequently near-all-ones opposition probes on [0, 1]; α4CycρHBA's $T$-dependent constants (the weakest variant).
- **Probably minor:** typo corrections that restore original HBA terms (EHBA Eq. 8), the array-size ceiling, the Mantegna exponent.
- **Not examined:** the Laplace gap in EHBA, the effect of IHBA's absolute-value/clipping adaptation, and DM-HBA's λ.

No component-level ablation was run, so none of these statements is a measured effect size. The highest-priority next experiment is the EHBA Eq. 10 ablation described in the companion `EHBA_Eq10_Ablation_Plan.md`; its outcome is not available in this documentation revision.

---

## 13. Known Limitations

- **Dataset and model scope.** Three datasets, small dimensions (10–34), one classifier (KNN, $k$ = 5) and one fitness ($w$ = 0.99). Conclusions about the *ranking* of variants may not carry over to other classifiers, larger $D$ or different objectives.
- **One split per dataset**, non-stratified, seed 42. Test sets are small (143 and 88 samples): one misclassified sample moves balanced accuracy by about 0.6–0.9 points (cancer) and 0.9–1.6 points (ionosphere), so test-level differences are mostly within noise. The 30 seeds vary the *search*, not the data split.
- **Selection bias.** CV fitness is the quantity being optimized, so the best observed CV score is optimistically selected (on ionosphere, the best CV scores do not give the best test scores). The held-out test scores are calculated outside the search and provide an independent check for each fixed mask, but each dataset has only one small split and many methods are compared on the same test set.
- **Short runs.** $T$ = 100 and $N$ = 30 (3,030 calls) against 500–1,000 iterations in the papers; rankings in the papers' regime may differ.
- **No hyper-parameter tuning.** Paper defaults or documented placeholders ($F_s$, $CR$; λ; α4CycρHBA constants tuned for $T$ ≈ 500); variants differ in how well their defaults suit this problem.
- **[0, 1] decoding with a 0.5 threshold** is shared by all variants but not neutral: HBA-type moves scale with the coordinates; ODEHBA's opposition operator frequently produces all-ones masks in the independent-coordinate probe described in §12.3; EHBA's opposite-learning formula is strongly biased towards small subsets; and IHBA's chaotic map is transformed and clipped. A different decoding (e.g. [−1, 1] with threshold 0) could change the ranking and has not been tested.
- **$w$ = 0.99** makes the feature-count term a tie-breaker; a stronger sparsity weight would reward different variants. **Stratified random search is a strong baseline** for sparse optima; a coin-flip sampler would be weaker.
- **Interpretations of underspecified papers** (§12) are the author's, not the papers'. The **EHBA fix coincided with the data corrections**, so its effect is not isolated. **IHBA has now been re-audited against the publisher-hosted article text**; its Eq. 13 notation and the nesting of the hybrid pass remain ambiguous, and the repository still does not bundle the paper PDF. The HBA baseline was cross-checked only through the other papers' reproductions of its equations.
- **Update-order differences** (synchronous vs sequential, `<` vs `<=`) follow each source and are not harmonized.
- **Protocol A is derived, not designed.** ODEHBA's front-loaded cost leaves its schedule truncated (90 %, 100 %, 47 % of runs); EHBA's last iteration is partly consumed. **Budget unit:** calls include cache hits, so on small search spaces they overstate ODEHBA's real compute; counting unique masks would favour it.
- **Timing.** The recorded multi-seed configuration used 14 worker processes on a 16-logical-CPU machine. Inside each worker, the runner overrides both KNN and CV `n_jobs` to 1, and its initializer limits native BLAS/OpenMP thread pools to one thread. The TOML configuration's nominal `knn.n_jobs = 10` is therefore not used by the multi-seed runner. Wall-clock times remain machine- and cache-dependent.
- **"Reach the reference"** on cancer and ionosphere is measured against the best value found by any run, not a proven optimum; only telescope has an exhaustive ground truth.
- **Statistics.** $n$ = 30 per method on one split; Holm-corrected tests are per dataset and protocol (21 pairs per metric); no cross-dataset inference; SFS cannot be tested; a non-significant result is not evidence of equivalence.

---

## 14. Known Issues

- **No installable-package metadata.** There is no `pyproject.toml` or `setup.py`; the repository does include an unpinned `requirements.txt`. The project is consumed by adding `src/` to `sys.path` (§5). `scipy` is imported directly by the analysis scripts but is not explicitly listed in `requirements.txt` (it is currently installed transitively through scikit-learn).
- **The configuration fingerprint covers hyper-parameters, not data or source code.** After any change to data or code, delete the stored result files before re-running, otherwise the runner silently resumes stale records. Protocol A needs the Protocol-B results of the same file.
- `multiseed_smoke.json` in the cancer artifact folder is a by-product of the notebook's smoke-test cell, not a result.
- The ODEHBA docstring gives `C` as 6 (the default used is 2.0); `ehba.py` retains a commented-out copy of the replaced formula.
- `src/hba/plot/` and `src/hba/problems/continuous/` are empty placeholder directories.

---

## 15. Reproducibility and Notebooks

| Notebook / script                 | Role                                                                                                   |
| --------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `1. data_processing.ipynb`        | Cleans the three raw datasets, encodes labels, creates the 75/25 split (seed 42) under `data/splits/`  |
| `2. training_&_evaluating.ipynb`  | Smoke test, multi-seed runs (protocols B and A), aggregation, exhaustive search, single-seed artifacts |
| `scripts/knn/run_multiseed.py`    | 30 seeds × variants × protocols, parallel and resumable                                                |
| `scripts/knn/run_exhaustive.py`   | Exhaustive evaluation of all masks (refuses $D$ > 16 by default)                                       |
| `scripts/knn/aggregate.py`        | `summary.json` (tables, statistics, stability, cost-to-quality) and `convergence.png`                  |
| `scripts/knn/run_optimization.py` | Single-seed run per variant (`--variant all`)                                                          |
| `scripts/knn/bench_parallel.py`   | Helps choose the worker count                                                                          |

- Results are deterministic given the seeds, the data split and the library versions; wall-clock times are not. The environment is recorded in the `meta` block of every `multiseed.json`.
- All numeric tables in §10 were generated programmatically from `summary.json` and `multiseed.json`; none were typed manually. The generator script is not part of the repository.
- Data provenance: Breast Cancer Wisconsin (Diagnostic), Ionosphere and MAGIC Gamma Telescope from the UCI Machine Learning Repository [11–13] (patient id and empty trailing column removed from the first; headerless ionosphere file; positive classes malignant / good / gamma).

---

## 16. References

**Algorithms**

1. Hashim, F. A., Houssein, E. H., Hussain, K., Mabrouk, M. S., & Al-Atabany, W. (2022). Honey badger algorithm: New metaheuristic algorithm for solving optimization problems. *Mathematics and Computers in Simulation*, 192, 84–110. https://doi.org/10.1016/j.matcom.2021.08.013.
2. Zhang, S.-W., Wang, J.-S., Li, Y.-X., Zhang, S.-H., Wang, Y.-C., & Wang, X.-T. (2024). Improved honey badger algorithm based on elementary function density factors and mathematical spirals in polar coordinate system. *Artificial Intelligence Review*, 57, Article 55. https://doi.org/10.1007/s10462-023-10658-2.
3. Huang, J., & Hu, H. (2024). Differential mutation incorporated quantum honey badger algorithm with dynamic opposite learning and Laplace crossover for fuzzy front-end product design. *Biomimetics*, 9(1), 21. https://doi.org/10.3390/biomimetics9010021.
4. He, T., Chang, Y., & Chen, P. (2025). Improved honey badger algorithm based on elite tangent search and differential mutation with applications in fault diagnosis. *Processes*, 13(1), 256. https://doi.org/10.3390/pr13010256.
5. Huang, P., Zhou, Y., Deng, W., Zhao, H., Luo, Q., & Wei, Y. (2024). Orthogonal opposition-based learning honey badger algorithm with differential evolution for global optimization and engineering design problems. *Alexandria Engineering Journal*, 91, 348–367. https://doi.org/10.1016/j.aej.2024.02.024.
6. Yasear, S. A. (2026). DM-HBA: Dynamic mean-based honey badger algorithm for engineering design optimization problems. *Journal of Computational Design and Engineering*, 13(1), 395–461. https://doi.org/10.1093/jcde/qwaf135. The article first appeared online on 15 December 2025 and was corrected/typeset on 27 January 2026; the issue citation is 2026.
7. Xu, Y., Yang, Z., Li, X., Kang, H., & Yang, X. (2020). Dynamic opposite learning enhanced teaching–learning-based optimization. *Knowledge-Based Systems*, 188, Article 104966. https://doi.org/10.1016/j.knosys.2019.104966.

**Datasets**

8. Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *Proceedings of SPIE*, 1905, 861–870. https://doi.org/10.1117/12.148698.
9. Sigillito, V. G., Wing, S. P., Hutton, L. V., & Baker, K. B. (1989). Classification of radar returns from the ionosphere using neural networks. *Johns Hopkins APL Technical Digest*, 10, 262–266.
10. Bock, R. K., Chilingarian, A., Gaug, M., Hakl, F., Hengstebeck, T., Jiřina, M., Klaschka, J., Kotrč, E., Savický, P., Towers, S., Vaiciulis, A., & Wittek, W. (2004). Methods for multidimensional event classification: A case study using images from a Cherenkov gamma-ray telescope. *Nuclear Instruments and Methods in Physics Research Section A*, 516(2–3), 511–528. https://doi.org/10.1016/j.nima.2003.08.157.
11. Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B.
12. Sigillito, V., Wing, S., Hutton, L., & Baker, K. (1989). Ionosphere [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W01B.
13. Bock, R. (2004). MAGIC Gamma Telescope [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52C8B.

**Methods**

14. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12(85), 2825–2830.
15. Kruskal, W. H., & Wallis, W. A. (1952). Use of ranks in one-criterion variance analysis. *Journal of the American Statistical Association*, 47, 583–621.
16. Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics*, 18, 50–60.
17. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6, 65–70.
18. Vargha, A., & Delaney, H. D. (2000). A critique and improvement of the CL common language effect size statistics of McGraw and Wong. *Journal of Educational and Behavioral Statistics*, 25, 101–132.
19. Wolpert, D. H., & Macready, W. G. (1997). No free lunch theorems for optimization. *IEEE Transactions on Evolutionary Computation*, 1(1), 67–82.

---

## 17. License

The repository includes an MIT License (see `LICENSE`):

```text
MIT License
Copyright (c) 2026 Sepanta Metanat

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```

The MIT notice applies to original project material under the repository author's control. It does not automatically relicense third-party source-paper PDFs, datasets, or dependencies bundled with or used by the project. Preserve the relevant upstream notices and comply with each source's terms. The three UCI dataset records currently identify their datasets as CC BY 4.0 [11–13].

---
