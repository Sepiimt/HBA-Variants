# 7. Flaws and ambiguities in the source papers

Re-implementing six algorithms from their papers exposed typos, undefined quantities, internally inconsistent pseudocode and mismatches between a paper and its own code. This chapter lists them, how each was handled and how firmly each is established. The per-variant pages in [chapter 3](03-algorithms/README.md) give the same items next to the equations.

**Status legend.** *Confirmed* — checked in the paper (or code) in this project. *Resolved* — a decision was taken and implemented. *Open* — the choice remains a limitation. *Interpretation* — the source is ambiguous and the implementation records an explicit choice.

## 7.1 Problems common to several papers

| Problem | Where | Consequence for this study |
|---|---|---|
| **Iteration-matched comparisons.** Competitors are run for the same number of iterations although the proposed variant evaluates the objective 2–30× more often per iteration. | EHBA (2N per iteration), ODEHBA (N(M + 3)), IHBA (hybrid passes) | The reported advantages mix algorithmic merit with extra budget. Protocol A of this study removes the budget confound. |
| **Complexity analyses that hide constants.** Asymptotic orders match HBA's while the number of evaluations per iteration is 2× to ≈ D×. | EHBA (§3.6), ODEHBA (§3.5) | Cost must be measured, not read off the paper. |
| **Constants tuned to an iteration budget or a function suite**, not stated as such. | α4CycρHBA (T ≈ 500), DM-HBA (λ per dimension), EHBA/ODEHBA (T = 1 000) | Behaviour at T = 100 on a discrete problem differs from the paper's. |
| **Equations designed for symmetric continuous bounds** (CEC: [−100, 100]) applied unchanged to other ranges. | EHBA Eq. 10, ODEHBA Eq. 13, IHBA's chaotic map | Operators can degenerate on [0, 1] (see below). |
| **Evaluated only on continuous benchmark suites**; no discrete or noisy objective. | all | Transfer to feature selection is an empirical question (this study). |
| **Name clashes.** "IHBA", "EHBA" and similar abbreviations denote different algorithms in different papers. | IHBA | Full citations are given for every variant. |

## 7.2 EHBA (Huang & Hu, 2024)

| Item | Problem | Handling | Status |
|---|---|---|---|
| Eq. 10 | Printed dynamic opposite learning formula is `P·r8·(r9·(Ub + Lb − P)) − P`; on [0, 1] it is ≤ 0 and clips to the all-zero vector (30/30 opposite points decode to the empty mask), on [−100, 100] it yields `−P − r8·r9·P²`. It is a null or nonsensical operator. | Replaced by `P + r8·(r9·(Lb + Ub − P) − P)` | **Confirmed** (analytically and numerically); **Resolved**; effect of the change alone not isolated |
| Eq. 8 | Omits the smell intensity I | Restored | **Confirmed** |
| Eq. 11 | `p_r2 − p_r2` | `p_r2 − p_r3` | **Confirmed** |
| Eqs. 19–20 | `o − o` | `|o1 − o2|` | **Confirmed** |
| F_s, CR | Undefined / absent; Table 2 lists only β and C | 0.5 and 0.9 (conventional DE values) | **Confirmed gap**; **Open** |
| Algorithm 1 | Two consecutive `Else`; reuses r1 so that Eq. 22 can never be selected | Follow the Step-Six text and Fig. 2 | **Confirmed**; Resolved |
| Eq. 13 vs text | `<` in the equation, "not inferior" in the text | `<` | Confirmed; minor |
| Eq. 18 | One random number serves both as branch selector and magnitude, so λ has a gap and is not Laplace-distributed | Literal | **Open** |
| Eqs. 15–16 | P and P̄ undefined | P̄ = population mean | Interpretation |
| §3.2 | "substituted for the optimal individual" | DE pass with greedy selection | Interpretation |

## 7.3 ODEHBA (Huang et al., 2024)

| Item | Problem | Handling | Status |
|---|---|---|---|
| Eq. 13 | `a + b − x·Levy` assumes bounds centred on 0; on [0, 1] it is ≈ 1 (all-features mask in 92–97 % of draws) | Literal | **Confirmed numerically**; **Open** |
| Eq. 14 | `M = 2^log2(D+1)` equals D + 1, not a valid array size | Ceiling to the next power of two | **Confirmed**; Resolved |
| Eq. 15 | The orthogonal operator ⊕ is not defined beyond the L8(2⁷) example | Standard orthogonal crossover with factor analysis | **Confirmed gap**; interpretation |
| Eq. 9 | Lévy exponent `1/a` (should be β) | Mantegna's 1/β | **Confirmed** |
| Eqs. 19–20 | d_i not redefined for pool guides | Literal Eq. 3 | Interpretation |
| §3.5 | Complexity ignores the M evaluations per orthogonal experiment | Measured | **Confirmed** |
| Experiments | Iteration-matched across all 14 competitors | Protocol A addresses this | **Confirmed** |

## 7.4 α4CycρHBA (Zhang et al., 2024)

| Item | Problem | Handling | Status |
|---|---|---|---|
| Constants | 2/9 makes α4 start at 2 only for T ≈ 512; spiral multiplier depends on the absolute iteration | Literal (`alpha_mode = "paper"`) | **Confirmed**; **Open** |
| Table 2 | Digging term keeps `F·β·I·x_prey`; the spiral term has no random factors | Literal | **Confirmed** |
| Honey phase | Not described in the text | α4 used (Fig. 10) | **Confirmed** (flowchart) |
| Replacement | Not in the step list | Greedy `<` (Fig. 10: "retain optimal individuals") | Consistent with the flowchart |

## 7.5 DM-HBA (Yasear, 2026)

| Item | Problem | Handling | Status |
|---|---|---|---|
| Algorithm 1 vs authors' code | Pseudocode updates I_i and the prey inside the loop; the MATLAB code computes I once per iteration, freezes the prey and updates the best after the sweep | Follow the code | **Confirmed** by reading the repository |
| β schedule | The prose describes β growing towards 6, which happens only for large λ; at the adopted λ = 0.2, β ≤ 1.09 | Literal; reported as a property | **Confirmed**; Open |
| Ablation | No fixed small-β control | Not added | Open |

## 7.6 IHBA (He, Chang & Chen, 2025)

The publisher-hosted article text and Algorithm 2 have now been re-audited against the implementation. The remaining issues are **interpretations**, not unverified carry-overs: Eq. 13 uses $x_{\mathrm{best}}$ where the elite loop requires an individual position (implemented as $x_i$, with $optS$ frozen at the start of the pass); the rendered Algorithm 2 leaves the hybrid-block nesting unclear (implemented once after the full sweep when stagnation reaches three, and again on later stagnant iterations); and the cubic map at $\rho=3$ can leave $[0,1]$, so the implementation applies absolute value and clipping. See [the IHBA page](03-algorithms/ihba.md) for the full comparison.

## 7.7 Which of these choices could change the conclusions?

* **Likely to matter:** EHBA's opposite-learning replacement and its F_s/CR placeholders (EHBA is the top-ranked variant); ODEHBA's degenerate opposition on [0, 1]; α4CycρHBA's T-dependent constants (the weakest variant).
* **Probably minor:** typo corrections that restore the original HBA terms (EHBA Eq. 8), array-size ceiling, Mantegna exponent.
* **Not examined:** the Laplace-gap in EHBA, IHBA's chaotic-map clipping, DM-HBA's λ.

No component-level ablation was run, so none of these statements is a measured effect size.
