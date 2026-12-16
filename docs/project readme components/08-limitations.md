# 8. Limitations and threats to validity

## 8.1 Study design

* **Three datasets, small dimensions (10–34), one classifier (KNN, k = 5) and one fitness definition (α = 0.99).** Conclusions about the *ranking* of variants may not carry over to other classifiers, larger D or different objectives.
* **One train/test split per dataset**, non-stratified, seed 42. Test sets are small (143 and 88 samples for cancer and ionosphere): one misclassified sample moves balanced accuracy by about 0.6–0.9 points (cancer) and 0.9–1.6 points (ionosphere), so test-level differences are mostly within noise. The 30 seeds vary the *search*, not the data split.
* **Selection bias.** CV fitness is the quantity being optimised; the CV fitness of the best mask is optimistically biased, and on ionosphere the best CV scores do not give the best test scores. Held-out test accuracy is the unbiased estimate, but the test sets are small.
* **Short runs.** T = 100 and N = 30 (3 030 calls) against 500–1 000 iterations in the papers. Rankings in the papers' long-run regime may differ.
* **No hyper-parameter tuning.** All variants use paper defaults or documented placeholders (EHBA F_s, CR; DM-HBA λ; α4CycρHBA constants tuned for T ≈ 500). Variants differ in how well their defaults suit this problem.

## 8.2 Problem formulation

* **[0, 1] decoding with a 0.5 threshold** is shared by all variants but is not neutral: HBA-type moves scale with the coordinates (not translation invariant), ODEHBA's opposition degenerates to the all-ones mask, EHBA's opposite learning is biased towards small subsets, and IHBA's chaotic map is clipped. A different decoding (e.g. [−1, 1] with a threshold at 0) could change the ranking.
* **α = 0.99** makes the feature-count term a tie-breaker; a stronger sparsity weight would reward different variants.
* **Stratified random search is a strong baseline** for sparse optima (subset sizes uniform on 1…D); a coin-flip sampler would be weaker.

## 8.3 Implementation

* **Interpretations of underspecified papers** (listed in [chapter 7](07-paper-flaws.md)) are the author's, not the papers'. Where an equation was defective it was replaced (EHBA Eq. 10) or kept literal and flagged (ODEHBA Eq. 13).
* **Effect of the EHBA fix not isolated:** it coincided with the data corrections, and no "printed vs corrected" ablation exists.
* **IHBA has now been re-audited** against the publisher-hosted article text and Algorithm 2. Its Eq. 13 notation and hybrid-block nesting remain interpretive; the HBA baseline was cross-checked only through the other papers' reproductions of its equations.
* **ODEHBA shortcut:** the orthogonal part is skipped for badgers equal to the best. This lowers the call count relative to a literal implementation.
* **Update-order differences** (synchronous vs sequential, `<` vs `<=`) follow each source and are not harmonised; they contribute to differences between variants.

## 8.4 Protocol and measurement

* **Protocol A is derived, not designed:** iteration counts come from Protocol B's average cost. ODEHBA's front-loaded cost leaves its schedule truncated (90 %, 100 % and 47 % of runs); EHBA's last iteration is partly consumed. Protocol A's ODEHBA is therefore not the published algorithm.
* **Budget unit.** Calls include cache hits. For small search spaces (telescope) most calls of ODEHBA are repeats, so call counts overstate its real compute; counting unique masks would favour it.
* **Timing.** The recorded multi-seed execution used 14 worker processes on 16 logical CPUs. Each worker sets KNN and CV `n_jobs` to 1, and the initializer limits native BLAS/OpenMP pools to one thread. The TOML value `knn.n_jobs = 10` is overridden in this execution path. Seconds remain indicative and depend on hardware, scheduling and cache behaviour.
* **"Reach the reference" on cancer and ionosphere** is measured against the best value found by any run, not a proven optimum; only telescope has an exhaustive ground truth.

## 8.5 Statistics

* n = 30 runs per method on one split; Holm-corrected Mann–Whitney tests are per dataset and protocol; no cross-dataset inference; SFS (n = 1) cannot be tested. A non-significant result is not evidence of equivalence.
* Many pairwise comparisons per dataset (21 pairs per metric and protocol), so power per pair is limited.

## 8.6 Housekeeping

* The configuration fingerprint covers hyper-parameters but not data or code; stale results can be silently resumed unless the result files are deleted after a change.
* `multiseed_smoke.json` in the cancer artifact folder is produced by the notebook's smoke-test cell and is not a result.
* The ODEHBA docstring still gives C as 6 (the default used is 2.0); the EHBA module retains a commented-out copy of the replaced formula.
