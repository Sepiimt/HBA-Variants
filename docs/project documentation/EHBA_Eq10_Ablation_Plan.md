# EHBA Equation 10 Ablation Plan

**Status:** Proposed; not yet run. No ablation result is claimed in the reviewed documentation.

## Research question

How much of EHBA's observed performance in this repository is attributable to replacing the dynamic-opposite-learning initialization formula printed in Huang and Hu (2024) with the corrected form used in `src/hba/optimizers/ehba.py`?

## Why this ablation matters

The published expression transcribed in the implementation audit is

$[P_{opp}^{paper}=P\,r_8\{r_9(L_b+U_b-P)\}-P.]$

With \(L_b=0\), \(U_b=1\), and \(P\in[0,1]^D\), every coordinate is non-positive. After clipping to the search bounds, each opposite candidate becomes the zero vector, which decodes to the empty feature mask. The problem class assigns the empty mask a fitness of 1.000001. Because non-empty masks have objective values no greater than 1, these paper-literal opposite candidates are expected to be discarded during the “best N of 2N” initialization filter, apart from edge cases involving empty original candidates.

The implemented expression is

$[P_{opp}^{corrected} = P+r_8\{r_9(L_b+U_b-P)-P\}.]$

It generates non-trivial candidates within the bounds. However, the corrected form's isolated contribution has not yet been measured.

## Experimental arms

1. **Paper-literal:** implement the formula as printed, then apply the same bound clipping as the current optimizer.
2. **Corrected:** preserve the current `P + r8 * (r9 * (lb + ub - P) - P)` formula.

All other EHBA behavior must remain identical: initialization of the original population, random-number generator and seed handling, DE pass, HBA/honey-stage moves, acceptance rule, clipping, cache, KNN objective and evaluation accounting.

A useful implementation detail is to expose the choice as an explicit config/constructor parameter, e.g. `dol_mode="paper" | "corrected"`, rather than maintaining two diverging optimizer classes.

## Protocol

- Datasets: cancer, ionosphere and telescope.
- Seeds: 0–29, matched between the two arms.
- Shared parameters: N=30, T=100, beta=6, C=2, Fs=0.5, CR=0.9, quantum beta from 1.0 to 0.5, Laplace offspring 1, equal-fitness acceptance as in the existing EHBA configuration.
- Protocol B: each arm runs its own 100-iteration setting (2N initialization evaluations plus 2N per iteration, subject to the same cache and call-counting behavior).
- Protocol A: each arm receives the same 3,030 objective-call cap; use the existing Protocol-A schedule for EHBA and report actual iterations and whether the cap truncates the final iteration.
- Keep the train/test split, CV folds, feature preprocessing and objective function exactly fixed.

## Outcomes to report

Primary:

- CV fitness: median, IQR, mean and standard deviation across matched seeds.
- Paired per-seed difference in final CV fitness (corrected minus paper-literal), with a paired non-parametric analysis or a bootstrap interval; do not treat independent-run assumptions as automatic when seeds are matched.

Secondary:

- Number of selected features.
- Objective calls and unique masks.
- Calls to reach the original HBA median quality.
- Best-so-far convergence against objective-call count.
- Held-out test metrics, reported as a secondary check only and interpreted cautiously because each dataset has one fixed small split.

For telescope, also report the proportion of runs reaching the exhaustive optimum; because many methods already reach it, this is mainly a sanity check rather than the primary discriminator.

## Checks before interpreting results

- Unit-test the two equations on representative vectors and verify that the paper-literal branch clips to all zeros under [0,1] bounds.
- Confirm both arms consume equivalent numbers of objective calls under each protocol; cache-hit counts and unique-mask counts can differ, but the hard budget must count calls in the same way.
- Verify that each seed uses the same initial random population and that the variant-specific random draws are not shifted by unrelated code paths. Ideally, pre-generate and pass the initial population and random streams or record the seed plus RNG draw contract.
- Confirm the configuration fingerprint includes the `dol_mode` setting so resumed runs cannot silently mix arms.
- Aggregate both arms from raw per-seed records, not hand-entered summary values.

## Interpretation guardrails

- If the corrected arm wins, that supports the corrected initialization as a contributor under this particular setup; it does not prove that the entire EHBA advantage is caused by Eq. 10.
- If both arms perform similarly, the existing EHBA advantage may be driven mainly by the DE pass and other stages, or the initial opposite candidates may not survive selection often enough to matter.
- If the paper-literal arm loses only in unique evaluations but not in final fitness, the primary effect may be wasted computation rather than solution quality.
- Do not generalize from these three datasets to continuous benchmark functions or other classifiers.
