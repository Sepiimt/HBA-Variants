# 6. Discussion

## 6.1 Answers to the research questions

1. **Search quality.** EHBA and ODEHBA reach the lowest cross-validated error on the two non-trivial datasets and are significantly better than HBA, α4CycρHBA and random search; IHBA follows; DM-HBA is first-tier on one dataset and last-tier on the other; α4CycρHBA is never better than random search.
2. **Cost.** At natural settings the strong variants pay 2× (EHBA) to 3.3–4.1× (ODEHBA) HBA's calls. At equal budget EHBA and ODEHBA keep their lead; IHBA does not.
3. **Stability.** Subsets from different runs overlap only moderately (mean Jaccard 0.15–0.49). ODEHBA is the most repeatable on ionosphere (0.49) and EHBA on cancer (0.43). Many near-equivalent subsets exist, so stability of the *subset* is a weak criterion; stability of the *quality* is better.
4. **Generalisation.** Test accuracy hardly follows CV fitness. On cancer all variants lie within 0.961–0.965; on ionosphere the best test result belongs to SFS. Only on telescope does search quality map directly to test performance, because the CV-optimal subset is also near-optimal on the test set (Spearman 0.99 across all 1 023 subsets).
5. **Reproducibility of the sources.** Every paper needed interpretation, and two equations were defective or unusable (EHBA Eq. 10; ODEHBA Eq. 13 on [0, 1]); DM-HBA's published pseudocode differs from its own code ([chapter 7](07-paper-flaws.md)).

## 6.2 Variant by variant

| Variant | Quality, own settings | Quality, equal budget | Cost (calls vs HBA) | Telescope optimum found | Assessment |
|---|---|---|---|---|---|
| **EHBA** | best on cancer and ionosphere | best (ionosphere), 2nd (cancer) | 2.0× | 100 % | Best quality per call among the enhanced variants. Its gain is **not** only extra budget. Depends on placeholder F_s/CR and on a replaced equation. |
| **ODEHBA** | 2nd on both | 3rd (cancer), 2nd (ionosphere), truncated schedule | 3.3–4.1× | 100 % | Equal-best quality at the highest cost; its calls overstate real compute where masks repeat. Most repeatable subsets. Orthogonal experiments carry the benefit; the opposition term is nearly constant on [0, 1]. |
| **DM-HBA** | 3rd (cancer), 6th (ionosphere) | 1st (cancer), 6th (ionosphere) | 1.0× | 77 % | A "free" improvement on cancer; no gain on ionosphere (indistinguishable from random). Strongly dataset-dependent. |
| **IHBA** | 3rd–4th | on par with or below HBA | 1.8–1.9× | 100 % | Gain comes from extra evaluations (hybrid pass fires in most iterations). |
| **HBA** | middle | middle | 1.0× | 70 % | Solid reference; beaten by EHBA/ODEHBA on both datasets. |
| **α4CycρHBA** | last or near last | same | 1.0× | 27 % | No benefit over random search here. The α4 schedule is below HBA's final α after 10 % of the run; no ablation tests whether this is the cause. |
| Random | 5th–7th | same | 1.0× | 63 % | Surprisingly competitive; beats DM-HBA and α4CycρHBA on ionosphere. |
| SFS | worst CV on cancer | — | 0.01–0.06× | 100 % (deterministic) | Cheap and, on ionosphere, best on the test set. |

## 6.3 Cost versus benefit

* **Quality per call.** The share of runs that reach HBA's median final quality, and how quickly, differs more than the final medians do. On cancer EHBA reaches it in 93 % of runs (median 850 calls), ODEHBA in 83 % (445), DM-HBA in 63 % (295), IHBA in 63 % (1 191), α4CycρHBA and Random in only 17 %. On ionosphere ODEHBA reaches it in every run (median 1 149 calls) and EHBA in 77 % (598). SFS reaches it never on these two datasets because its own final fitness is worse.
* **Real compute.** In distinct evaluations ODEHBA costs 1.8–3.9× HBA and IHBA 3.0–3.4×; EHBA 1.7–2.8×. Random search is the most expensive in distinct evaluations (5–7×) because nearly every sample is new, whereas α4CycρHBA's search collapses early and evaluates the fewest distinct subsets.
* **What the extra cost buys.** EHBA and ODEHBA buy a statistically significant, but modest, improvement in the *cross-validated* objective (e.g. cancer 0.0272–0.0274 vs HBA 0.0299; ionosphere 0.092–0.094 vs 0.103). Whether it is worth 2–4× the evaluations depends on how expensive each evaluation is; with a few milliseconds per KNN evaluation, the improvement is cheap, with an expensive classifier it may not be.

## 6.4 Why equal-budget comparison matters

In Protocol B IHBA looks clearly better than HBA on both datasets. In Protocol A, with the same 3 030 calls, the advantage vanishes (cancer) or reverses (ionosphere). The iteration-matched comparisons in the source papers cannot separate algorithmic merit from extra evaluations; for EHBA and ODEHBA the equal-budget test confirms that the gain is real, for IHBA it does not.

## 6.5 Search quality, over-fitting and the test set

A wrapper search optimises a noisy estimate of generalisation error. On ionosphere (263 training samples, 34 features) the variants that optimise hardest (EHBA, ODEHBA) obtain the best CV fitness yet test accuracy no better than HBA's, and SFS's small 5-feature subset is best on the test set. This is consistent with selection over-fitting the CV score; with 88 test samples it is suggestive only. A nested-CV or repeated-split design would be needed to settle it.

## 6.6 Lessons from the baselines

* **Random search is hard to beat on ionosphere** by DM-HBA and α4CycρHBA, and reaches the telescope optimum in 63 % of runs. For small D, a metaheuristic must beat uniform sampling to justify itself; two of six variants do not.
* **SFS** is two orders of magnitude cheaper than the metaheuristics, finds the exhaustive optimum on telescope and is competitive on the test sets, but is clearly worse in CV fitness on cancer: it cannot find combinations of features that are only useful together.
* **Exhaustive search** on D = 10 is the only place where success rates are *exact*; it shows that the three strongest variants are reliable global optimisers there and that α4CycρHBA often is not.

## 6.7 Relation to the source papers' claims

The source papers claim superiority over HBA on continuous benchmarks. In this feature-selection setting, EHBA's and ODEHBA's claims are supported (also at equal budget), IHBA's only at the cost of extra evaluations, DM-HBA's on one of two non-trivial datasets, and α4CycρHBA's not at all. These findings concern one problem class, short runs and untuned parameters, and should not be read as a refutation of the papers.

## 6.8 Practical guidance (hedged)

* If objective evaluations are cheap and the best CV subset is the goal: EHBA, then ODEHBA.
* If the budget is tight or the number of features is small: random search or SFS are strong first choices; run a metaheuristic only if it beats them on a validation set.
* Report budget in objective calls, not iterations.
* Do not rely on a single CV score to choose among near-equal subsets; confirm on held-out data.

## 6.9 Future work

* Ablations that were not run: EHBA printed vs corrected Eq. 10; DM-HBA with a fixed small β; α4CycρHBA with a rescaled schedule and spiral; ODEHBA with a centred ([−1, 1]) decoding; ODEHBA with a calibrated iteration count under equal budget.
* More datasets, larger D (> 100), other classifiers, nested cross-validation or repeated splits.
* Longer runs (T = 500–1 000) to compare with the papers' regime; tuning of F_s/CR, λ and ρ.
* A distinct-evaluation budget as an alternative cost model.
