# EHBA — differential mutation, dynamic opposite learning, quantum local search, Laplace crossover

> Huang & Hu, *Differential mutation incorporated quantum honey badger algorithm with dynamic opposite learning and Laplace crossover for fuzzy front-end product design*, Biomimetics 9(1) (2024) 21. Line of improvement: **multi-strategy hybridisation**. Implementation: `optimizers/ehba.py`.

## Idea

Four add-ons to HBA: a better initial population through dynamic opposite learning (DOL); a differential-mutation (DE/rand/1/bin) pass in every iteration; and, in place of the honey phase, either a **quantum local search** or a **dynamic Laplace crossover** chosen by an iteration-dependent probability.

## Algorithm

```text
init       P_init ~ U(lb, ub);  P_dobl = P_init + r8·(r9·(lb + ub − P_init) − P_init)      (see deviations)
           keep the best N of the 2N points
each iteration
  DE pass  v = x_r1 + F_s·(x_r2 − x_r3);  u_j = v_j if (rand < CR or j = j_rand) else x_ij;
           x_i ← u if f(u) < f(x_i)                                                       (Eqs. 11–13)
  w = 1 − t/T
  per badger i (sequential, live prey):
     r < 0.5       : digging, x_new = x_prey + F·β·I·x_prey + F·r3·α·d·|cos(2π r4)·(1 − cos(2π r5))|
     r1 > w        : quantum local search
                     β_q = (β_max − β_min)·(T − t)/T + β_min          (1.0 → 0.5)
                     Q = φ·P̄ + (1 − φ)·x_prey,  x_new = Q ± β_q·|P̄ − x_i|·ln(1/u)
     otherwise     : Laplace crossover, b = 1 if r2 ≤ w else 0.5
                     λ = −b·ln ε (ε ≤ ½), +b·ln ε (ε > ½);  x_new = o1 + λ·|o1 − o2|
                     o1 = random badger, o2 = prey
  accept x_new if f ≤ f(x_i); update prey if f ≤ f(prey)
```

P̄ is the mean of the population (with greedy replacement the population holds each lineage's best position, so this equals the QPSO "mean best position").

## Implementation and cost

Cost: 2N initial evaluations + 2N per iteration (one DE pass, one move per badger) = **6 060** calls in Protocol B, i.e. twice HBA. Positions are clipped to the bounds.

| Parameter | Value | Source |
|---|---|---|
| β, C | 6, 2 | paper, Table 2 |
| F_s | 0.5 | **placeholder** (paper: "adaptive", undefined) |
| CR | 0.9 | **placeholder** (paper gives none) |
| β_max, β_min | 1.0, 0.5 | paper, Eq. 14 |
| Laplace offspring | 1 (centred on the random badger) | choice (paper silent) |

## Deviations from the paper and status

| # | Item | Paper | Implementation | Status |
|---|---|---|---|---|
| 1 | Eq. 8 | omits the intensity I | `F·β·I·x_prey` as in the original HBA | Typo, **confirmed**; restored |
| 2 | Eq. 10 (dynamic opposite learning) | `P·r8·(r9·(Ub + Lb − P)) − P` | `P + r8·(r9·(Lb + Ub − P) − P)` | **Replaced.** As printed, the expression equals `P·(r8·r9·(1 − P) − 1) ≤ 0` on [0, 1] and clips to zeros (30/30 opposite points decode to the empty mask); on symmetric bounds it yields `−P − r8·r9·P²`. The replacement is the standard dynamic opposite learning form (Xu et al., 2020, as used via ref. [43] of the paper) and stays inside the bounds. The effect of this change alone was **not isolated** experimentally. |
| 3 | Eq. 11 | `p_r2 − p_r2` | `p_r2 − p_r3` | Typo, confirmed |
| 4 | Eqs. 19–20 | `o − o` | `|o1 − o2|` with o1 = random badger, o2 = prey | Typo, confirmed; offspring choice is ours |
| 5 | F_s, CR | not specified (Table 2 lists only β and C) | 0.5, 0.9 | **Open — limitation**; ODEHBA, by contrast, uses its paper's DE values |
| 6 | Algorithm 1 pseudocode | two consecutive `Else`; reuses r1 for the Laplace branch (Eq. 22 unreachable) | follows the Step-Six text (r2) and Fig. 2 | Resolved |
| 7 | Eq. 13 vs text | equation `<`, text "not inferior" | `<` | Minor, follows the equation |
| 8 | Eq. 15 | symbols P, P̄ undefined | P̄ = population mean | Interpretation |
| 9 | Eq. 18 | one random number ε for branch and magnitude | literal | Open: λ has a gap, (−0.69b, 0) ∪ [0.69b, ∞), so it is not Laplace-distributed |
| 10 | §3.2 "substituted for the optimal individual" | ambiguous | DE pass with greedy selection (Algorithm 1) | Interpretation |
| 11 | Complexity O(c·T·N·D + 2N) | | 2N evaluations per iteration | Constant factor 2 not visible in the paper |

## Observed behaviour in this study

Best median CV fitness on cancer and ionosphere in Protocol B; at equal budget it is best on ionosphere and second on cancer (behind DM-HBA, whose median it does not significantly differ from); finds the telescope optimum in every run. It costs 2× HBA in calls.
