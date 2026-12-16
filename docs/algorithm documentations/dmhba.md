# DM-HBA — dynamic mean-based honey badger algorithm

> Yasear, *Dynamic mean-based honey badger algorithm …*, J. Comput. Des. Eng. 13(1) (2026) 395–461, doi:10.1093/jcde/qwaf135 (advance access December 2025). Reference code: authors' MATLAB repository (see the paper's data-availability statement). Line of improvement: **dynamic parameters and population guidance**. Implementation: `optimizers/dmhba.py` (code name `dmhba`).

## Idea

Two changes to HBA's digging phase: the strongly attracting prey is replaced by the **mean of the current population**, and the attraction strength β grows from 0 over the run (β(t) = β_max·(1 − exp(−λ·t/T))).

## Algorithm

```text
β(t)   = 6·(1 − exp(−λ·t/T)),   λ = 0.2                                   (Eq. 9)
x_m    = mean of the live population, recomputed for each badger           (Eq. 10)
digging: x_new = x_m + F·β(t)·I·x_m + F·r3·α·d·|cos(2π r4)·(1 − cos(2π r5))|   (Eq. 11)
honey  : x_new = x_prey + F·r7·α·d          (unchanged HBA)
α = C·exp(−t/T),  d = x_prey − x_i
```

## Implementation

Following the authors' reference code, not the paper's pseudocode: the intensity I_i is computed **once per iteration** from the population at the start of the iteration, the prey is **frozen** for the whole sweep and the best solution is updated **after** the sweep; badgers are updated in place one after another (so the mean x_m uses already-updated neighbours); replacement is strict `<`. F and the phase selector are per badger, r3, r4, r5, r7 per dimension. Cost: N(T + 1) = 3 030 calls.

| Parameter | Value |
|---|---|
| C | 2 |
| λ | 0.2 (the paper's overall choice) |
| β_max | 6 |

## Behaviour of the schedule

With λ = 0.2, β(t) rises only from 0.01 at t = 1 to 0.57 at t = T/2 and 1.09 at t = T, never approaching 6 (that happens only for large λ). The default is therefore HBA with a **much weaker, growing attraction term** plus mean guidance. The paper's sensitivity study found the best λ to depend on the dimension (λ = 5 on 30-D, 0.2 on 50-D, 0.1 on 100-D functions) and picked 0.2 by total count; for these low-dimensional feature-selection problems λ is best treated as a hyper-parameter (not tuned here).

## Paper vs reference code, and status

| Item | Paper (Algorithm 1) | Authors' code (= this implementation) | Status |
|---|---|---|---|
| Intensity I_i | per badger, inside the loop | once per iteration, from the iteration-start population | **Verified** by reading the repository's `DM_HBA.m` |
| Prey / best update | inside the loop | prey frozen; best updated after the sweep | **Verified** |
| Mean x_m | live, per badger | live, per badger | Agree |
| Ablation | the paper's ablation (D-HBA: dynamic β only; M-HBA: mean guidance only) reports that dynamic β alone gives only occasional improvement over HBA, while mean guidance helps more on multimodal functions | — | The confound "small β" vs "dynamic β" is **not separated** by a fixed small-β control; not tested here either |
| Origin dependence | — | the β·I·x_m term scales with coordinates, so it is not translation invariant | Open — property shared by all HBA variants |

## Observed behaviour in this study

Dataset-dependent: ties ODEHBA on cancer at one third of the calls (and has the best median at equal budget), but is among the two worst on ionosphere, where it is not distinguishable from random search; finds the telescope optimum in 77 % of runs. It costs the same as HBA.
