# 3. Algorithms

All optimisers share one interface (`BaseOptimizer`): a seeded random generator, a population of *N* positions in [lb, ub]^D, bound clipping, best-so-far tracking and an evaluation counter. The binary problem object ([chapter 2](../02-problem-and-data.md)) owns the cache, the call counter and the hard budget cap, so every method is charged identically.

## 3.1 Notation

```text
N, T         population size (30), maximum iterations (100)
t            iteration index, 1-based
x_i          position of badger i;  x_prey = best position found so far
α            density factor;  β attraction strength;  C = 2
I_i          smell intensity;  d_i = x_prey − x_i
F            direction flag, +1 or −1 with equal probability
r, r1 … r9   uniform random numbers in [0, 1]
```

## 3.2 Comparison of the implementations

| | HBA | α4CycρHBA | EHBA | IHBA | ODEHBA | DM-HBA |
|---|---|---|---|---|---|---|
| Line of improvement | baseline | trajectory | multi-strategy | conditional hybrid | orthogonal/opposition + DE | dynamic parameters + mean guidance |
| Initialisation | uniform | uniform | dynamic opposite learning, best N of 2N | cubic chaos, best N of 2N | uniform | uniform |
| Update style | synchronous | synchronous | DE pass synchronous, moves sequential | sequential, live prey | HBA candidates and DE synchronous, OOBL sequential | sequential, prey and intensity frozen per iteration |
| Replacement | `<` | `<` | DE `<`, moves `<=` | `<=` | `<` | `<` |
| Objective calls per iteration | N | N | 2N | N, plus N per hybrid pass | up to N(M + 3), M = 16/32/64 | N |
| Calls in Protocol B (cancer) | 3 030 | 3 030 | 6 060 | ≈ 5 565 | ≈ 10 900 | 3 030 |

## 3.3 Verification status of each implementation

| Variant | Checked against | Outcome |
|---|---|---|
| [HBA](hba.md) | the equations as reproduced in the EHBA, ODEHBA, α4CycρHBA and DM-HBA papers (the original paper was not re-read for this documentation) | consistent |
| [α4CycρHBA](alpha4cycrhohba.md) | paper PDF (Eq. 11, Table 2, Fig. 10) | all open items resolved |
| [EHBA](ehba.md) | paper PDF | several typos and gaps; one equation replaced |
| [IHBA](ihba.md) | publisher-hosted article text and Algorithm 2; Eq. 13 notation and hybrid-block nesting remain interpretive | re-audited; open interpretations documented |
| [ODEHBA](odehba.md) | paper PDF | gaps filled; literal Eq. 13 retained and flagged |
| [DM-HBA](dmhba.md) | paper PDF **and the authors' MATLAB reference code** | implementation follows the code; paper pseudocode differs |

[Baselines](baselines.md) (random search, SFS) complete the set. A catalogue of every paper-level problem with its status is in [chapter 7](../07-paper-flaws.md).

## 3.4 Common caveats

* **Decoding.** All variants optimise on [0, 1]^D and decode with a 0.5 threshold. Several operators are sensitive to the origin and range ([chapter 8](../08-limitations.md)).
* **Cost.** "Calls" differ widely between variants at equal iterations, which is why Protocol A exists.
* **Stochastic details.** Random numbers are drawn per badger (F, phase selector) or per dimension (r3, r4, r5, r7) as in the original HBA; this convention is shared by all variants.
