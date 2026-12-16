# 4. Experimental protocol

## 4.1 Runs, seeds and common settings

* **Stochastic methods** (HBA, α4CycρHBA, EHBA, IHBA, ODEHBA, DM-HBA, Random): **30 independent runs**, seeds 0–29, identical seeds for every method.
* **SFS** is deterministic and run once per dataset.
* **Common settings:** population N = 30, maximum iterations T = 100, fitness α = 0.99, KNN k = 5, 5-fold CV (seed 42).
* Variant-specific parameters (all at the values from the source papers, or documented choices where the papers are silent; nothing was tuned):

| Variant | Parameters |
|---|---|
| HBA | β = 6, C = 2 |
| α4CycρHBA | β = 6, C = 2, `alpha_mode = "paper"` (Eq. 11 as published) |
| EHBA | β = 6, C = 2, F_s = 0.5, CR = 0.9 *(not given in the paper)*, quantum β ∈ [0.5, 1], Laplace offspring 1, accept equal |
| IHBA | β = 6, C = 2, ρ = 3 (clipped), F0 = 0.4, stagnation limit 3, accept equal |
| ODEHBA | β = 6, C = 2, F0 = CR = 0.3, Lévy β = 1.5, orthogonal-array factor analysis on, strict acceptance |
| DM-HBA | C = 2, λ = 0.2, β_max = 6 |
| Random | stratified sampler (subset size drawn uniformly from 1…D, then a random subset of that size) |
| SFS | add the best feature while the objective improves |

The papers use T = 1 000 (EHBA, ODEHBA, DM-HBA) or 500 (α4CycρHBA) iterations; T = 100 is used here because each objective call is a full cross-validation. This is a much shorter regime than the original evaluations ([chapter 8](08-limitations.md)).

## 4.2 Two budget protocols

* **Protocol B — "own settings".** Every variant runs its configured 100 iterations with no cap. Variants that evaluate more per iteration consume more calls. This is the iteration-matched setting used by the source papers.
* **Protocol A — "equal budget".** Every variant gets the same hard budget of **3 030 objective calls** (= N·(T + 1), the exact cost of plain HBA). The number of iterations for each variant is derived from the cost per iteration measured in Protocol B, `iterations = floor(budget / measured calls per iteration)`, and a hard cap stops any run that reaches the budget. Methods with a fixed per-iteration cost (HBA, α4CycρHBA, DM-HBA, Random) therefore behave identically in A and B.

| Variant | Measured calls/iteration (cancer) | Iterations in A: cancer / ionosphere / telescope | Runs truncated by the cap in A: cancer / ionosphere / telescope |
|---|---:|---|---|
| HBA | 30.3 | 100 / 100 / 100 | 0% / 0% / 0% |
| α4CycρHBA | 30.3 | 100 / 100 / 100 | 0% / 0% / 0% |
| EHBA | 60.6 | 50 / 50 / 50 | 100% / 100% / 100% |
| IHBA | 55.8 | 54 / 54 / 51 | 20% / 10% / 0% |
| ODEHBA | 126.7 | 23 / 20 / 26 | 90% / 100% / 47% |
| DM-HBA | 30.3 | 100 / 100 / 100 | 0% / 0% / 0% |
| Random | 30.3 | 100 / 100 / 100 | 0% / 0% / 0% |

*The budget counts objective calls including cache hits. Counting only distinct evaluations ("unique") is supported by the code but was not used for the main comparison.*

## 4.3 Truncation and front-loaded cost (ODEHBA)

The derived iteration count assumes a constant cost per iteration. ODEHBA violates that: in an iteration, a badger whose position already equals the current best skips the orthogonal experiments, so as the population collapses onto the best solution the iterations become cheap, while the early ones are expensive (up to N·(M + 3) calls, e.g. 1 050 for D = 30, M = 32). The average measured over 100 iterations (126.7 calls on cancer) therefore underestimates early cost, and a compressed schedule of 20–26 iterations is cut by the cap in **90 %, 100 % and 47 %** of the runs (cancer, ionosphere, telescope). Protocol A's ODEHBA thus ends before its density-factor schedule completes; EHBA is "cut" only in the sense that its last iteration is partly consumed (its cost per iteration is exactly 2N). In practice the A and B medians for ODEHBA differ little (see [chapter 5](05-results/README.md)), but Protocol A's ODEHBA is not ODEHBA as published, and this is stated wherever Protocol A is discussed.

## 4.4 What is recorded

For every run: the best mask and its CV fitness, the full improvement trace (call index at which each new best was found), the numbers of calls and unique evaluations, wall-clock time, iterations completed, whether the cap truncated the run, and the held-out test metrics of the best mask.

## 4.5 Metrics

* **Quality:** CV fitness of the best mask (median, quartiles, mean ± SD, best); test balanced accuracy and the other test metrics; number of selected features.
* **Cost:** calls, unique masks, share of unique calls, wall-clock seconds, iterations, truncation.
* **Cost to quality:** the share of runs whose best-so-far ever reached HBA's median final fitness, and the median number of calls needed to do so.
* **Stability:** mean pairwise Jaccard similarity between the best masks of different runs, and per-feature selection frequency.
* **Reference attainment:** share of runs reaching the reference value (best fitness found by any run; the exhaustive optimum on telescope).
* **Versus SFS:** share of runs whose CV fitness is better than / equal to / worse than SFS's.
* **Convergence:** median and interquartile band of best-so-far CV fitness over a logarithmic grid of calls.

## 4.6 Statistical analysis

Per dataset and protocol: a Kruskal–Wallis test across the seven stochastic methods, then all pairwise two-sided Mann–Whitney U tests with **Holm** correction (family-wise α = 0.05), with the Vargha–Delaney **A12** effect size. n = 30 per method. Tests are applied separately to CV fitness and test balanced accuracy. SFS (n = 1) cannot be tested and is compared by direct inspection. No test pools datasets: three datasets are too few for a meaningful cross-dataset test, so cross-dataset statements are descriptive (mean ranks).

## 4.7 Execution environment

Windows 11, Python 3.14.10, NumPy 2.5.4, scikit-learn 1.9.1, on a machine with 16 logical CPUs. The recorded multi-seed run used 14 worker processes. In each worker, the runner overrides both KNN and cross-validation `n_jobs` to 1, and the worker initializer limits native BLAS/OpenMP thread pools to one thread. The TOML value `knn.n_jobs = 10` is therefore not used by the multi-seed execution path. **Wall-clock times remain indicative** and depend on the machine, process scheduling and cache behaviour.

## 4.8 Resumability and the configuration fingerprint

Results are stored per run in one file per dataset and the runner resumes from it. A short fingerprint of the configuration (hyper-parameters, protocol settings) is stored; it does **not** cover the data or the source code, so any change to data or code requires deleting the stored results before re-running ([chapter 9](09-reproducibility.md)).
