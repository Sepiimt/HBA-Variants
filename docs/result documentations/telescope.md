# Results: MAGIC Gamma Telescope — D = 10

14 265 training and 4 755 test samples, 10 features, positive class = gamma. With D = 10 the whole search space (1 023 non-empty subsets) can be evaluated exhaustively, which gives a ground truth for the metaheuristics. This dataset is used here as a **validation example**, not as a discriminating benchmark.

*Reference value (best fitness found by any run, **not** a proven optimum unless stated): 0.185203.*
All numbers below are generated from `results/benchmarks/knn/telescope/summary.json`; lower CV fitness is better, higher test accuracy is better.

## 1. Protocol B: every variant with its own settings (100 iterations, N = 30)

### Solution quality

| Variant | Runs | CV fitness, median [Q1–Q3] | CV fitness, mean ± SD | Best run | Test balanced accuracy, median [Q1–Q3] | Features, median | Mean pairwise Jaccard |
|---|---:|---|---|---:|---|---:|---:|
| HBA | 30 | 0.18520 [0.18520–0.18664] | 0.18688 ± 0.00355 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 0.86 |
| α4CycρHBA | 30 | 0.18946 [0.18556–0.19271] | 0.18975 ± 0.00436 | 0.18520 | 0.8155 [0.8143–0.8205] | 5 | 0.72 |
| EHBA | 30 | 0.18520 [0.18520–0.18520] | 0.18520 ± 0.00000 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 1.00 |
| IHBA | 30 | 0.18520 [0.18520–0.18520] | 0.18520 ± 0.00000 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 1.00 |
| ODEHBA | 30 | 0.18520 [0.18520–0.18520] | 0.18520 ± 0.00000 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 1.00 |
| DM-HBA | 30 | 0.18520 [0.18520–0.18520] | 0.18623 ± 0.00275 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 0.90 |
| Random | 30 | 0.18520 [0.18520–0.18664] | 0.18602 ± 0.00135 | 0.18520 | 0.8205 [0.8205–0.8224] | 4 | 0.88 |
| SFS | 1 | 0.18520 [0.18520–0.18520] | 0.18520 ± 0.00000 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | — |

### Cost

| Variant | Iterations | Calls, median | Unique masks, median | Share unique | Time (s), median | Reached HBA-median quality (share of runs; median calls) |
|---|---:|---:|---:|---:|---:|---|
| HBA | 100 | 3030 | 118 | 4% | 27.9 | 70%; 227 |
| α4CycρHBA | 100 | 3030 | 77 | 3% | 20.6 | 27%; 223 |
| EHBA | 100 | 6060 | 197 | 3% | 54.8 | 100%; 234 |
| IHBA | 100 | 5880 | 393 | 7% | 98.6 | 100%; 258 |
| ODEHBA | 100 | 9940 | 210 | 2% | 58.7 | 100%; 152 |
| DM-HBA | 100 | 3030 | 115 | 4% | 32.7 | 77%; 188 |
| Random | 100 | 3030 | 833 | 27% | 222.0 | 63%; 1286 |
| SFS | — | 40 | 40 | 100% | 5.4 | 100%; 28 |

> "Reached HBA-median quality" = share of the 30 runs whose best-so-far fitness ever dropped to HBA's median final value (0.18520), and the median number of objective calls at which that happened. "Share unique" is the fraction of calls that were genuinely new feature subsets (the rest were cache hits).

**Ground truth (exhaustive search, example).** Evaluating all 1 023 non-empty subsets shows a single global optimum, features {0, 1, 2, 8} = `fLength`, `fWidth`, `fSize`, `fAlpha`, with CV fitness 0.185203 (test balanced accuracy 0.8205). Only 0.098 % of subsets are within 0.001 of it. CV and test balanced accuracy over all subsets correlate at Spearman 0.9935, and the CV optimum's test accuracy (0.8205) is within 0.003 of the best achievable on the test set (0.8231).

**Reading the table.** EHBA, ODEHBA and IHBA find the global optimum in 100 % of runs; DM-HBA in 77 %, HBA in 70 %, Random in 63 % and α4CycρHBA in only 27 %. SFS finds it deterministically within 40 calls (it reaches it by call 28). The three top variants are significantly better than HBA, α4CycρHBA and Random; α4CycρHBA is significantly worse than DM-HBA and Random. ODEHBA is the *fastest* to reach the optimum among the metaheuristics (median 152 calls), despite its large total cost: 98 % of its calls are cache hits because only 1 023 subsets exist (210 distinct evaluations per run).

### Statistical comparison (CV fitness, Protocol B)

**CV fitness** (Kruskal–Wallis p = 2.32e-14)

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
|---|---|---|---|---|---|---|---|
| **HBA** |  | + | − | − | − | · | · |
| **α4CycρHBA** | − |  | − | − | − | − | − |
| **EHBA** | + | + |  | · | · | · | + |
| **IHBA** | + | + | · |  | · | · | + |
| **ODEHBA** | + | + | · | · |  | · | + |
| **DM-HBA** | · | + | · | · | · |  | · |
| **Random** | · | + | − | − | − | · |  |

`+` row variant significantly better than column variant, `−` significantly worse, `·` no significant difference (two-sided Mann–Whitney U, Holm-corrected, α = 0.05; 30 seeds per variant; SFS is deterministic and excluded).

## 2. Protocol A: equal budget of 3030 objective calls

Per-variant iteration counts are derived from Protocol B's measured cost (HBA 100, α4CycρHBA 100, EHBA 50, IHBA 51, ODEHBA 26, DM-HBA 100, Random 100, SFS None); variants with a fixed per-iteration cost (HBA, α4CycρHBA, DM-HBA, Random) run exactly as in Protocol B, so their rows are identical by construction.

| Variant | Runs | CV fitness, median [Q1–Q3] | CV fitness, mean ± SD | Best run | Test balanced accuracy, median [Q1–Q3] | Features, median | Mean pairwise Jaccard |
|---|---:|---|---|---:|---|---:|---:|
| HBA | 30 | 0.18520 [0.18520–0.18664] | 0.18688 ± 0.00355 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 0.86 |
| α4CycρHBA | 30 | 0.18946 [0.18556–0.19271] | 0.18975 ± 0.00436 | 0.18520 | 0.8155 [0.8143–0.8205] | 5 | 0.72 |
| EHBA | 30 | 0.18520 [0.18520–0.18520] | 0.18520 ± 0.00000 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 1.00 |
| IHBA | 30 | 0.18520 [0.18520–0.18520] | 0.18520 ± 0.00000 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 1.00 |
| ODEHBA | 30 | 0.18520 [0.18520–0.18520] | 0.18520 ± 0.00000 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 1.00 |
| DM-HBA | 30 | 0.18520 [0.18520–0.18520] | 0.18623 ± 0.00275 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | 0.90 |
| Random | 30 | 0.18520 [0.18520–0.18664] | 0.18602 ± 0.00135 | 0.18520 | 0.8205 [0.8205–0.8224] | 4 | 0.88 |
| SFS | 1 | 0.18520 [0.18520–0.18520] | 0.18520 ± 0.00000 | 0.18520 | 0.8205 [0.8205–0.8205] | 4 | — |

| Variant | Iterations | Calls, median | Unique masks, median | Share unique | Time (s), median | Reached HBA-median quality (share of runs; median calls)  Truncated runs | Budget used |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| HBA | 100 | 3030 | 118 | 4% | 27.7 | 70%; 227 | 0% | 100% |
| α4CycρHBA | 100 | 3030 | 77 | 3% | 20.4 | 27%; 223 | 0% | 100% |
| EHBA | 50 | 3030 | 180 | 6% | 48.0 | 100%; 239 | 100% | 100% |
| IHBA | 51 | 2940 | 304 | 10% | 78.2 | 100%; 248 | 0% | 97% |
| ODEHBA | 26 | 2992 | 202 | 7% | 52.0 | 100%; 145 | 47% | 91% |
| DM-HBA | 100 | 3030 | 115 | 4% | 32.8 | 77%; 188 | 0% | 100% |
| Random | 100 | 3030 | 833 | 27% | 222.1 | 63%; 1286 | 0% | 100% |
| SFS | — | 40 | 40 | 100% | 5.3 | 100%; 28 | 0% | 1% |

**Equal budget.** Identical top group: EHBA, IHBA and ODEHBA reach the optimum in every run even at 3 030 calls (ODEHBA completes ~26 iterations and is cut in 47 % of runs).

**CV fitness** (Kruskal–Wallis p = 2.32e-14)

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
|---|---|---|---|---|---|---|---|
| **HBA** |  | + | − | − | − | · | · |
| **α4CycρHBA** | − |  | − | − | − | − | − |
| **EHBA** | + | + |  | · | · | · | + |
| **IHBA** | + | + | · |  | · | · | + |
| **ODEHBA** | + | + | · | · |  | · | + |
| **DM-HBA** | · | + | · | · | · |  | · |
| **Random** | · | + | − | − | − | · |  |


## 3. Held-out test performance

Test data were never used during the search. Median over runs, Protocol B:

| Variant | Balanced acc. | Accuracy | F1 | ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|
| HBA | 0.8205 | 0.8522 | 0.8907 | 0.8773 | 0.6681 |
| α4CycρHBA | 0.8155 | 0.8513 | 0.8907 | 0.8808 | 0.6659 |
| EHBA | 0.8205 | 0.8522 | 0.8907 | 0.8773 | 0.6681 |
| IHBA | 0.8205 | 0.8522 | 0.8907 | 0.8773 | 0.6681 |
| ODEHBA | 0.8205 | 0.8522 | 0.8907 | 0.8773 | 0.6681 |
| DM-HBA | 0.8205 | 0.8522 | 0.8907 | 0.8773 | 0.6681 |
| Random | 0.8205 | 0.8522 | 0.8907 | 0.8773 | 0.6681 |
| SFS | 0.8205 | 0.8522 | 0.8907 | 0.8773 | 0.6681 |

**Test balanced accuracy, Protocol B** (Kruskal–Wallis p = 0.000249)

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
|---|---|---|---|---|---|---|---|
| **HBA** |  | · | · | · | · | · | · |
| **α4CycρHBA** | · |  | − | − | − | · | − |
| **EHBA** | · | + |  | · | · | · | · |
| **IHBA** | · | + | · |  | · | · | · |
| **ODEHBA** | · | + | · | · |  | · | · |
| **DM-HBA** | · | · | · | · | · |  | · |
| **Random** | · | + | · | · | · | · |  |


**Test accuracy.** Once the optimal subset is found the test result is fixed at 0.8205, so differences are only caused by runs that stop at a sub-optimal subset: α4CycρHBA is significantly worse than ODEHBA, EHBA, IHBA and Random (Kruskal–Wallis p = 0.00025). Test balanced accuracy is therefore a proxy for "found the optimum".
### Why this dataset does not separate the strong variants

With 10 features and ~1 000 reachable masks, a population of 30 evaluated 100 times (3 030 calls) visits the whole space several times over; ties at the optimum are expected. The informative outcome is the *failure rate* of weaker variants and the cost to success, not the final value. The pooled feature frequencies confirm the structure (features 0, 1, 2, 8 chosen in ≥ 99 % of runs).

## 4. Convergence

![Convergence on telescope](../figures/convergence-telescope.png)

*Median best-so-far CV fitness against objective calls (IQR bands). Curves of shorter runs end where their budget ends. Dashed lines are the baselines.*
