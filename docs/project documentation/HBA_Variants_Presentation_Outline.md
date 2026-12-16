# HBA Variants — 11-Slide Presentation Outline

**Purpose:** Present the research question, implementation design, experimental protocol, principal findings, and limitations in a 10–12 slide academic presentation. This is an outline, not a finished slide deck.

## Slide 1 — Title and research question
**Title:** Honey Badger Algorithm Variants for KNN Feature Selection

- Six HBA implementations: HBA, α4CycρHBA, EHBA, IHBA, ODEHBA and DM-HBA.
- Two baselines: subset-size-stratified random search and sequential forward selection (SFS).
- Main question: do published HBA improvements remain useful on a discrete, expensive wrapper problem when objective-evaluation cost is controlled?

**Visual:** One compact pipeline graphic: continuous optimizer → binary mask → scaled KNN → 5-fold CV objective.

## Slide 2 — Why compare objective calls, not only iterations?
- Each objective call means a complete 5-fold CV evaluation of one feature subset.
- Variants have unequal per-iteration costs: EHBA evaluates 2N candidates per iteration; IHBA adds conditional hybrid passes; ODEHBA can cost up to N(M+3).
- Iteration-matched comparisons can therefore conflate search quality with extra evaluations.

**Visual:** Side-by-side bar chart of Protocol-B objective calls relative to HBA.

## Slide 3 — Feature-selection formulation
- Continuous position: \(x\in[0,1]^D\).
- Decode with threshold 0.5: \(m_j=\mathbb{1}[x_j\ge0.5]\).
- Objective: \(f(m)=0.99(1-BA_{CV})+0.01(k/D)\).
- Empty masks receive a fixed penalty; CV folds are fixed and stratified; the test set is kept outside search.

**Visual:** Small example position vector transformed into a binary mask and selected feature list.

## Slide 4 — What the six variants change
- HBA: reference digging and honey phases.
- α4CycρHBA: logarithmic density schedule and cycloid trajectory.
- EHBA: dynamic opposite-learning initialization, DE, quantum search and Laplace crossover.
- IHBA: cubic-map initialization, random-individual perturbation, tangent search and DE on stagnation.
- ODEHBA: equilibrium pool, DE, Lévy opposition and orthogonal experiments.
- DM-HBA: population-mean guidance and a dynamic attraction coefficient.

**Visual:** A six-row mechanism matrix, not six full equations.

## Slide 5 — Experimental design
- Datasets: Breast Cancer Wisconsin Diagnostic (D=30), Ionosphere (D=34), MAGIC Gamma Telescope (D=10).
- One fixed 75/25 split per dataset (seed 42); search objective uses 5-fold stratified CV (seed 42).
- N=30, T=100, 30 random seeds (0–29) for stochastic methods; SFS is deterministic.
- Same training split and objective for every method.

**Visual:** Dataset table with samples, features and search-space size.

## Slide 6 — Two budget protocols
- **Protocol B:** each method runs its own configured 100 iterations.
- **Protocol A:** hard cap of 3,030 objective calls, equal to HBA's N(T+1) cost.
- Protocol-A iteration counts are derived from measured Protocol-B average cost; variable-cost methods can be truncated.
- Calls include cache hits; unique masks measure distinct evaluated subsets.

**Visual:** Two-panel concept: equal iterations vs equal calls; mark ODEHBA's variable cost.

## Slide 7 — Main result: CV search quality
- EHBA and ODEHBA have the best median CV fitness on cancer and ionosphere.
- Their advantage over HBA persists under Protocol A.
- IHBA's Protocol-B improvement largely disappears under equal calls.
- DM-HBA is competitive on cancer but weak on ionosphere; α4CycρHBA is consistently weak in this setting.
- On telescope, six stochastic methods tie at the exhaustive optimum; α4CycρHBA reaches it in only 27% of runs.

**Visual:** Two compact CV-fitness dot/box plots for cancer and ionosphere, plus telescope success-rate bars.

## Slide 8 — Cost and baselines
- EHBA costs 2× HBA's calls; ODEHBA costs 3.3–4.1×.
- ODEHBA's unique-mask cost is lower than its call count suggests because cache hits are frequent.
- Random search is a strong baseline because subset size is sampled uniformly.
- SFS uses only 165 / 189 / 40 calls (cancer / ionosphere / telescope) and finds the telescope optimum.

**Visual:** Calls vs unique evaluations for HBA, EHBA, ODEHBA, random, SFS.

## Slide 9 — Search quality versus held-out performance
- Cancer: test balanced accuracy is tightly grouped; omnibus test is not significant.
- Ionosphere: omnibus test is significant, but no pairwise comparison survives Holm correction; SFS has the highest median test BA.
- Telescope: exhaustive enumeration shows a strong CV/test relationship; weaker variants sometimes miss the global CV optimum.
- Interpret test comparisons cautiously: only one fixed split per dataset.

**Visual:** CV fitness vs test BA scatter for the telescope exhaustive search, with a callout for the single-split limitation.

## Slide 10 — Source-paper audit and unresolved ablations
- EHBA's printed Eq. 10 maps to non-positive values on [0,1] and clips to empty masks; the implementation uses a corrected dynamic-opposite form.
- ODEHBA's Lévy opposition often creates all-ones masks under [0,1] bounds; orthogonal search does much of the useful work.
- IHBA Eq. 13 requires an implementation interpretation; its cubic map is projected back to bounds.
- **Not yet measured:** EHBA printed-versus-corrected Eq. 10 ablation. Do not claim its performance effect until that experiment is run.

**Visual:** Three-column table: issue, implementation decision, evidence/status.

## Slide 11 — Conclusions and next steps
- EHBA and ODEHBA are strongest on the two non-trivial datasets, and keep an advantage under equal objective-call budget.
- There is no universal winner; conclusions are specific to KNN, three datasets, one split, and the tested parameters.
- Next: matched-seed EHBA Eq. 10 ablation; repeated splits / nested CV; additional classifiers and higher-dimensional datasets; direct SciPy dependency in `requirements.txt`.

**Closing statement:** A variant should be judged by the quality it achieves per evaluation, not by iteration count alone.

---

## Suggested timing

| Slides | Focus | Time |
|---|---|---:|
| 1–3 | Question and formulation | 3 min |
| 4–6 | Algorithms and protocol | 4 min |
| 7–9 | Results and interpretation | 5 min |
| 10–11 | Source audit and conclusion | 3 min |
| **Total** |  | **15 min** |

## Presentation cautions

- Do not present EHBA's corrected Eq. 10 as a proven cause of its performance; the ablation has not been run.
- Do not say that all test-set results are statistically identical: the Ionosphere omnibus Kruskal–Wallis test is significant, although no pairwise contrast survives Holm correction.
- Do not call the telescope dataset a discriminating benchmark: its 1,023 non-empty subsets were exhaustively evaluated, and six stochastic methods tie at the optimum in median rank.
- Distinguish objective calls from unique masks whenever discussing compute cost.
