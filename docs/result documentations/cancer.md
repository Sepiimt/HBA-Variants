# Results: Breast Cancer Wisconsin (Diagnostic) — D = 30

426 training and 143 test samples, 30 features, positive class = malignant. A moderately sized wrapper problem (2³⁰ ≈ 10⁹ subsets, too many to enumerate).

*Reference value (best fitness found by any run, **not** a proven optimum unless stated): 0.021069.*
All numbers below are generated from `results/benchmarks/knn/cancer/summary.json`; lower CV fitness is better, higher test accuracy is better.

## 1. Protocol B: every variant with its own settings (100 iterations, N = 30)

### Solution quality

| Variant | Runs | CV fitness, median [Q1–Q3] | CV fitness, mean ± SD | Best run | Test balanced accuracy, median [Q1–Q3] | Features, median | Mean pairwise Jaccard |
|---|---:|---|---|---:|---|---:|---:|
| HBA | 30 | 0.02993 [0.02766–0.03131] | 0.03011 ± 0.00330 | 0.02450 | 0.9610 [0.9554–0.9702] | 14 | 0.38 |
| α4CycρHBA | 30 | 0.03361 [0.03103–0.03480] | 0.03324 ± 0.00369 | 0.02584 | 0.9646 [0.9573–0.9702] | 16 | 0.40 |
| EHBA | 30 | 0.02715 [0.02440–0.02889] | 0.02669 ± 0.00275 | 0.02107 | 0.9610 [0.9554–0.9646] | 15 | 0.43 |
| IHBA | 30 | 0.02930 [0.02805–0.03036] | 0.02889 ± 0.00263 | 0.02310 | 0.9646 [0.9610–0.9702] | 14 | 0.38 |
| ODEHBA | 30 | 0.02741 [0.02413–0.02883] | 0.02672 ± 0.00329 | 0.02107 | 0.9646 [0.9610–0.9702] | 15 | 0.40 |
| DM-HBA | 30 | 0.02741 [0.02495–0.03123] | 0.02821 ± 0.00344 | 0.02266 | 0.9646 [0.9583–0.9661] | 14 | 0.37 |
| Random | 30 | 0.03380 [0.03162–0.03498] | 0.03322 ± 0.00273 | 0.02682 | 0.9646 [0.9610–0.9702] | 13 | 0.35 |
| SFS | 1 | 0.03589 [0.03589–0.03589] | 0.03589 ± 0.00000 | 0.03589 | 0.9573 [0.9573–0.9573] | 5 | — |

### Cost

| Variant | Iterations | Calls, median | Unique masks, median | Share unique | Time (s), median | Reached HBA-median quality (share of runs; median calls) |
|---|---:|---:|---:|---:|---:|---|
| HBA | 100 | 3030 | 510 | 18% | 16.1 | 50%; 488 |
| α4CycρHBA | 100 | 3030 | 224 | 8% | 6.9 | 17%; 243 |
| EHBA | 100 | 6060 | 1446 | 22% | 41.5 | 93%; 850 |
| IHBA | 100 | 5565 | 1740 | 32% | 53.5 | 63%; 1191 |
| ODEHBA | 100 | 10898 | 1246 | 12% | 36.6 | 83%; 445 |
| DM-HBA | 100 | 3030 | 506 | 17% | 15.7 | 63%; 295 |
| Random | 100 | 3030 | 2752 | 91% | 83.1 | 17%; 1164 |
| SFS | — | 165 | 165 | 100% | 5.0 | never |

> "Reached HBA-median quality" = share of the 30 runs whose best-so-far fitness ever dropped to HBA's median final value (0.02993), and the median number of objective calls at which that happened. "Share unique" is the fraction of calls that were genuinely new feature subsets (the rest were cache hits).

**Reading the table.** EHBA has the lowest median CV fitness (0.02715), with ODEHBA and DM-HBA next (both 0.02741), then IHBA (0.02930), HBA (0.02993), α4CycρHBA (0.03361), Random (0.03380) and SFS (0.03589, one deterministic run, 5 features, 165 calls). Statistically, EHBA, ODEHBA and DM-HBA form the top group; ODEHBA and EHBA are significantly better than IHBA, HBA, α4CycρHBA and Random; α4CycρHBA is **not** distinguishable from Random search. DM-HBA reaches ODEHBA's median at 3 030 calls, about a third of ODEHBA's 10 898. Every run of ODEHBA, EHBA, IHBA and DM-HBA beats SFS's CV fitness; HBA does in 93 % of runs, α4CycρHBA and Random in 83 %. Cost ranking in calls: ODEHBA ≈ 3.6× HBA, EHBA 2.0×, IHBA 1.8×; in real compute (unique masks) ODEHBA needs 1 246 distinct evaluations against HBA's 510 (2.4×) because 89 % of its calls are cache hits.

### Statistical comparison (CV fitness, Protocol B)

**CV fitness** (Kruskal–Wallis p = 4.51e-16)

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
|---|---|---|---|---|---|---|---|
| **HBA** |  | + | − | · | − | · | + |
| **α4CycρHBA** | − |  | − | − | − | − | · |
| **EHBA** | + | + |  | + | · | · | + |
| **IHBA** | · | + | − |  | − | · | + |
| **ODEHBA** | + | + | · | + |  | · | + |
| **DM-HBA** | · | + | · | · | · |  | + |
| **Random** | − | · | − | − | − | − |  |

`+` row variant significantly better than column variant, `−` significantly worse, `·` no significant difference (two-sided Mann–Whitney U, Holm-corrected, α = 0.05; 30 seeds per variant; SFS is deterministic and excluded).

## 2. Protocol A: equal budget of 3030 objective calls

Per-variant iteration counts are derived from Protocol B's measured cost (HBA 100, α4CycρHBA 100, EHBA 50, IHBA 54, ODEHBA 23, DM-HBA 100, Random 100, SFS None); variants with a fixed per-iteration cost (HBA, α4CycρHBA, DM-HBA, Random) run exactly as in Protocol B, so their rows are identical by construction.

| Variant | Runs | CV fitness, median [Q1–Q3] | CV fitness, mean ± SD | Best run | Test balanced accuracy, median [Q1–Q3] | Features, median | Mean pairwise Jaccard |
|---|---:|---|---|---:|---|---:|---:|
| HBA | 30 | 0.02993 [0.02766–0.03131] | 0.03011 ± 0.00330 | 0.02450 | 0.9610 [0.9554–0.9702] | 14 | 0.38 |
| α4CycρHBA | 30 | 0.03361 [0.03103–0.03480] | 0.03324 ± 0.00369 | 0.02584 | 0.9646 [0.9573–0.9702] | 16 | 0.40 |
| EHBA | 30 | 0.02762 [0.02633–0.03051] | 0.02813 ± 0.00268 | 0.02268 | 0.9610 [0.9554–0.9661] | 15 | 0.41 |
| IHBA | 30 | 0.02986 [0.02836–0.03287] | 0.03059 ± 0.00331 | 0.02520 | 0.9610 [0.9554–0.9646] | 15 | 0.38 |
| ODEHBA | 30 | 0.02765 [0.02413–0.02981] | 0.02739 ± 0.00350 | 0.02144 | 0.9646 [0.9610–0.9702] | 14 | 0.38 |
| DM-HBA | 30 | 0.02741 [0.02495–0.03123] | 0.02821 ± 0.00344 | 0.02266 | 0.9646 [0.9583–0.9661] | 14 | 0.37 |
| Random | 30 | 0.03380 [0.03162–0.03498] | 0.03322 ± 0.00273 | 0.02682 | 0.9646 [0.9610–0.9702] | 13 | 0.35 |
| SFS | 1 | 0.03589 [0.03589–0.03589] | 0.03589 ± 0.00000 | 0.03589 | 0.9573 [0.9573–0.9573] | 5 | — |

| Variant | Iterations | Calls, median | Unique masks, median | Share unique | Time (s), median | Reached HBA-median quality (share of runs; median calls)  Truncated runs | Budget used |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| HBA | 100 | 3030 | 510 | 18% | 16.4 | 50%; 488 | 0% | 100% |
| α4CycρHBA | 100 | 3030 | 224 | 8% | 7.0 | 17%; 243 | 0% | 100% |
| EHBA | 50 | 3030 | 887 | 31% | 26.5 | 70%; 595 | 100% | 100% |
| IHBA | 54 | 2940 | 898 | 31% | 28.0 | 50%; 883 | 20% | 96% |
| ODEHBA | 23 | 3030 | 1121 | 37% | 34.0 | 77%; 445 | 90% | 98% |
| DM-HBA | 100 | 3030 | 506 | 17% | 16.3 | 63%; 295 | 0% | 100% |
| Random | 100 | 3030 | 2752 | 91% | 83.9 | 17%; 1164 | 0% | 100% |
| SFS | — | 165 | 165 | 100% | 5.2 | never | 0% | 5% |

**Equal budget.** With 3 030 calls EHBA (0.02762) and ODEHBA (0.02765) still beat HBA (0.02993) and remain in the top group, so their advantage is **not** just extra budget. ODEHBA completes only ~23 planned iterations and is cut by the cap in 90 % of runs (its cost is front-loaded, see §4.3 of the protocol chapter); its A and B medians are nevertheless close (0.02765 vs 0.02741). IHBA's advantage essentially disappears (0.02986 vs HBA 0.02993): its Protocol-B gain was bought with budget.

**CV fitness** (Kruskal–Wallis p = 1.28e-12)

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
|---|---|---|---|---|---|---|---|
| **HBA** |  | + | · | · | · | · | + |
| **α4CycρHBA** | − |  | − | · | − | − | · |
| **EHBA** | · | + |  | + | · | · | + |
| **IHBA** | · | · | − |  | − | · | + |
| **ODEHBA** | · | + | · | + |  | · | + |
| **DM-HBA** | · | + | · | · | · |  | + |
| **Random** | − | · | − | − | − | − |  |


## 3. Held-out test performance

Test data were never used during the search. Median over runs, Protocol B:

| Variant | Balanced acc. | Accuracy | F1 | ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|
| HBA | 0.9610 | 0.9650 | 0.9533 | 0.9857 | 0.9259 |
| α4CycρHBA | 0.9646 | 0.9650 | 0.9541 | 0.9866 | 0.9260 |
| EHBA | 0.9610 | 0.9650 | 0.9533 | 0.9856 | 0.9254 |
| IHBA | 0.9646 | 0.9650 | 0.9541 | 0.9860 | 0.9260 |
| ODEHBA | 0.9646 | 0.9650 | 0.9541 | 0.9869 | 0.9260 |
| DM-HBA | 0.9646 | 0.9650 | 0.9541 | 0.9869 | 0.9260 |
| Random | 0.9646 | 0.9650 | 0.9541 | 0.9865 | 0.9260 |
| SFS | 0.9573 | 0.9650 | 0.9524 | 0.9643 | 0.9257 |

**Test balanced accuracy, Protocol B** (Kruskal–Wallis p = 0.426)

| row vs column | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA | Random |
|---|---|---|---|---|---|---|---|
| **HBA** |  | · | · | · | · | · | · |
| **α4CycρHBA** | · |  | · | · | · | · | · |
| **EHBA** | · | · |  | · | · | · | · |
| **IHBA** | · | · | · |  | · | · | · |
| **ODEHBA** | · | · | · | · |  | · | · |
| **DM-HBA** | · | · | · | · | · |  | · |
| **Random** | · | · | · | · | · | · |  |


**No test-set winner.** Test balanced accuracy is statistically indistinguishable across variants (Kruskal–Wallis p = 0.43 in B, 0.18 in A) and sits in a narrow band, 0.961–0.965. SFS's 5-feature subset reaches 0.957. Differences in CV fitness of ~0.003–0.006 are therefore invisible on 143 test samples (one misclassified sample moves balanced accuracy by about 0.6–0.9 points).
### Which features were chosen

Pooled over the six metaheuristics (Protocol B), `texture_worst` (index 21) was selected in 99 % of runs, followed by `smoothness_se` (14, 79 %), `radius_worst` (20, 76 %), `concavity_worst` (26, 76 %), `radius_mean` (0, 66 %) and `concave points_se` (17, 62 %). Runs agree only moderately (mean pairwise Jaccard 0.35–0.43): many near-equivalent subsets exist. SFS picked 5 features: `radius_mean` (0), `concave points_mean` (7), `radius_worst` (20), `texture_worst` (21) and `symmetry_worst` (28).

## 4. Convergence

![Convergence on cancer](../figures/convergence-cancer.png)

*Median best-so-far CV fitness against objective calls (IQR bands). Curves of shorter runs end where their budget ends. Dashed lines are the baselines.*
