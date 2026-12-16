# HBA — Honey Badger Algorithm (baseline)

> Hashim, Houssein, Hussain, Mabrouk & Al-Atabany, *Honey badger algorithm: new metaheuristic algorithm for solving optimization problems*, Math. Comput. Simul. 192 (2022) 84–110. Implementation: `optimizers/hba.py`.

## Idea

Badgers move around the best position (the prey) in one of two modes chosen per badger with probability ½: **digging**, a heart-shaped move scaled by a smell intensity, and the **honey phase**, a straight move towards the prey. The step size shrinks through the density factor α.

## Algorithm

```text
init       x_i = lb + r1·(ub − lb)
density    α = C·exp(−t/T)                         C = 2
intensity  I_i = r2 · S / (4π d_i²),  S = ‖x_i − x_{i+1}‖²,  d_i = ‖x_prey − x_i‖²
digging    x_new = x_prey + F·β·I_i·x_prey + F·r3·α·d_i·|cos(2π r4)·(1 − cos(2π r5))|     (r < 0.5)
honey      x_new = x_prey + F·r7·α·d_i                                                     (r ≥ 0.5)
```

`d_i` in the update is the vector `x_prey − x_i`; in the intensity the squared Euclidean norm is used, giving one scalar per badger (the same reading as the DM-HBA authors' reference code). The neighbour `x_{i+1}` is the next badger in the population ring.

## Implementation

* All candidates are generated **synchronously** from the population and prey at the start of the iteration, evaluated, then accepted with strict improvement (`<`). The prey is updated after the sweep.
* F and the phase selector are drawn once per badger; r3, r4, r5 and r7 per dimension.
* Cost: N initial evaluations plus N per iteration = N(T + 1) = **3 030** calls. This is also the budget of Protocol A.

| Parameter | Value |
|---|---|
| β | 6 |
| C | 2 |

## Status

The baseline was cross-checked against the equations as reproduced in the four variant papers read for this documentation; no inconsistencies were found. The original publication itself was not re-audited here.
