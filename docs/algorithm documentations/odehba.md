# ODEHBA — orthogonal opposition-based learning, differential evolution, equilibrium pool

> Huang, Zhou, Deng, Zhao, Luo & Wei, *Orthogonal opposition-based learning honey badger algorithm with differential evolution for global optimization and engineering design problems*, Alexandria Eng. J. 91 (2024) 348–367. Line of improvement: **opposition/orthogonal learning + differential evolution**. Implementation: `optimizers/odehba.py`.

## Idea

(i) The guide of each badger is drawn from an **equilibrium pool** (the four best individuals and their mean) instead of always being the best; (ii) the freshly generated population is passed through **differential evolution**; (iii) every individual then gets two extra learning candidates, an **opposition** point with Lévy scaling and an **orthogonal-experiment** combination with the best individual, and keeps the better of the two if it improves it.

## Algorithm (one iteration)

```text
1  sort the population; pool = {best, 2nd, 3rd, 4th, mean of the four}; α = C·exp(−t/T)
2  HBA candidates (all badgers, synchronous), guide C_eq drawn uniformly from the pool:
     r < 0.5 : x_new = C_eq + F·β·I·C_eq + F·r3·α·d·|cos(2π r4)|·|1 − cos(2π r5)|      (Eq. 19)
     else    : x_new = C_eq + F·r7·α·d                                                (Eq. 20)
     d = x_prey − x_i  (Eq. 3 read literally; option d = C_eq − x_i not used)
3  DE on the candidates:  v = x_r1 + F0·(x_r2 − x_r3)  (r1 ≠ r2 ≠ r3 ≠ i),
     u_j = v_j if rand < CR else candidate_j;  x_i ← u if f(u) < f(x_i)               (Eqs. 16–17)
4  OOBL per badger (skipped for a badger identical to the current best):
     opposition  x_obl = lb + ub − x_i·Levy                                           (Eq. 13)
     orthogonal  rows of an orthogonal array with M = 2^⌈log2(D+1)⌉ rows;
                 level 0 → x_best, level 1 → x_i; evaluate all M combinations;
                 factor analysis predicts the best level per variable; evaluate it too   (Eq. 15)
     take the better of x_obl and the best orthogonal point; x_i ← it if f < f(x_i)
Levy = 0.05·x/|y|^(1/β),  x ~ N(0, σ_x²), y ~ N(0, 1), β = 1.5   (Mantegna)
```

## Cost

Each iteration costs N evaluations for DE plus, per badger, 1 (opposition) + M (array rows) + 1 (prediction) = M + 2, i.e. **N(M + 3)** at most, with M = 16 / 32 / 64 for D = 10 / 30 / 34. Badgers equal to the best skip the orthogonal part, so the real cost falls as the population converges: ≈ 3.3–4.1 × HBA's calls in Protocol B. A literal implementation without the skip would spend even more calls (all on already-cached masks).

| Parameter | Value |
|---|---|
| β, C | 6, 2 |
| F0, CR | 0.3, 0.3 (paper, §4.2) |
| Lévy β | 1.5 |
| OED factor analysis | on |
| replacement | strict (`<`) |

## Deviations from the paper and status

| Item | Paper | Implementation | Status |
|---|---|---|---|
| OED operator ⊕ | only Eq. 15 and the L8(2⁷) table | standard orthogonal crossover (OLPSO, ref. [61]) with factor analysis | **Underspecified**; factor analysis is our addition (+1 evaluation per badger) |
| Eq. 14 | `M = 2^log2(D+1)` (= D + 1, not an array size) | next power of two, matching the L8(2⁷) example | Necessary deviation |
| Eq. 13 | `a + b − x·Levy`, designed for ranges centred on 0 | literal | **Open — limitation.** On [0, 1] the point is ≈ 1 almost everywhere: it decodes to the **all-features mask in 92–97 % of draws** (D = 10, 30, 34), so the opposition half of OOBL is a nearly constant "select everything" probe and the orthogonal part does the real work. A [−1, 1] decoding would avoid this but was not used (it would change all variants). |
| Eq. 9 | exponent printed `1/a` | Mantegna's `1/β`, β = 1.5 | Typo, confirmed |
| d_i for the pool | not redefined; Eq. 3 gives `x_prey − x_i` | kept literally | Interpretation (`d_from_guide` option exists) |
| Eq. 17 | no forced crossover index | per dimension, none forced | Faithful |
| Stage order and selection | terse pseudocode | HBA candidates feed DE; trials compared with the previous individual; then OOBL | Matches §3.1.3 and §3.2 |
| Skipping the best badger's orthogonal experiments | not in the paper | skipped (all array rows would equal x_best) | **Efficiency shortcut**; makes the call count lower than a literal reading |
| Complexity analysis | O(T·N·D) + O(T·N²) | N(M + 3) evaluations per iteration | The M-fold evaluation cost is not visible in the paper |
| Comparison methodology | all 14 algorithms run 1 000 iterations | — | Iteration-matched; ODEHBA therefore uses several times more evaluations than its competitors |

## Observed behaviour in this study

Second-best quality on cancer and ionosphere (and the most repeatable subsets on ionosphere), optimum on telescope in every run, at the highest cost (3.3–4.1× HBA's calls, 1.8–3.9× its distinct evaluations). Under equal budget it stays in the top group although its schedule is truncated ([chapter 4](../04-experimental-protocol.md)).
