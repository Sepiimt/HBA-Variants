# α4CycρHBA — elementary-function density factor and cycloid spiral

> Zhang et al., *Improved honey badger algorithm based on elementary function density factors and mathematical spirals in polar coordinate system*, Artif. Intell. Rev. 57 (2024) 55. Line of improvement: **search-trajectory modification**. Implementation: `optimizers/alpha4.py` (code name `alpha4`).

## Idea

Two changes to HBA's search trajectory: (i) the density factor α = C·exp(−t/T) is replaced by α4, a logarithmic function that decays to exactly 0 at the end of the run; (ii) in the digging phase the random cardioid term is replaced by a deterministic **cycloid** (the "Cyc" variant of several spirals tested in the paper).

## Algorithm

```text
density   α4 = (2/9) · ln(t/T) / ln(1/C)                                (Eq. 11)
spiral    l  = 0.05·π·t
          x4 = 10·(l − sin l)/160,   y4 = 10·(1 − cos l)/10
          s  = sqrt(x4² + y4²) / 2.65 · 5
digging   x_new = x_prey + F·β·I_i·x_prey + F·α4·d_i·s                  (Table 2)
honey     x_new = x_prey + F·r7·α4·d_i                                  (Eq. 7 with α4; Fig. 10)
```

The new digging term contains no r3, r4 or r5: the spiral multiplier `s` is the same for all badgers in an iteration, so the only randomness left in that term is F and the intensity I.

## Implementation

Synchronous update, strict `<` replacement, cost N(T + 1) = 3 030 calls. `alpha_mode = "paper"` (Eq. 11 as published) was used in all experiments; a `"normalized"` mode that rescales α4 to start at ≈ 2 for any T exists but was **not** used.

| Parameter | Value |
|---|---|
| β, C | 6, 2 |
| alpha_mode | paper |

## Behaviour of the schedule at T = 100

| t | 1 | 10 | 50 | 100 |
|---|---:|---:|---:|---:|
| HBA α = 2·e^(−t/T) | 1.98 | 1.81 | 1.21 | 0.74 |
| α4 = (2/9)·log₂(T/t) | 1.48 | 0.74 | 0.22 | 0 |

α4 falls below HBA's *final* value after only 10 % of the run and is ≈ 0.22 at mid-run. The constant 2/9 equals 2/log₂(512), so the schedule starts at ≈ 2 only for T ≈ 500 (the paper's setting); at T = 100 it starts at 1.48 and at T = 1 000 at 2.2. The spiral multiplier also depends on the absolute iteration (l = 0.05π·t) and peaks near 10 at T = 500 but near 4 at T = 100. Both constants are implemented literally.

## Deviations from the paper and status

| Item | Paper | Implementation | Status |
|---|---|---|---|
| First coefficient of the digging term | printed garbled in the text layer of some copies | `F·β·I·x_prey`, as in the original HBA | **Confirmed** in Table 2 of the PDF |
| Honey phase | not spelled out in the text | uses α4 | **Confirmed** by Fig. 10 (α is updated by Eq. 11 before both branches) |
| Individual replacement | not mentioned in the step list | greedy `<`, synchronous | **Consistent** with Fig. 10 ("retain optimal individuals"); synchronous vs sequential is not specified |
| Constants tuned for ≈ 500 iterations | 2/9, 2.65, 5, 0.05π | literal | **Open — limitation**: at T = 100 the behaviour differs from the paper's; a spiral rescaling was not applied |
| No randomness in the spiral term | Table 2 | literal | Open — property of the method |

## Observed behaviour in this study

The weakest variant on all three datasets: indistinguishable from random search on cancer, significantly worse than random on ionosphere, 27 % optimum-finding rate on telescope ([chapter 5](../05-results/README.md)). The fast-decaying α4 and the deterministic spiral are the most plausible causes (the search collapses early: it evaluates the fewest distinct masks of all variants), but no ablation isolates them.
