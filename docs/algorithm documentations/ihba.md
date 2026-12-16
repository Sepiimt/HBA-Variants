# IHBA — cubic chaos, perturbation, elite tangent search and differential mutation

> He, Chang & Chen, *Improved Honey Badger Algorithm Based on Elite Tangent Search and Differential Mutation*, Processes 13(1) (2025) 256. Line of improvement: **conditional hybrid search**. Implementation: `optimizers/ihba.py`.
> *Not to be confused with other algorithms abbreviated IHBA.*

> **Verification status:** the repository does not bundle the paper PDF, but the publisher-hosted article text and Algorithm 2 have since been re-audited against the implementation. The article leaves some details of Eq. 13 and the hybrid block's pseudocode nesting open to interpretation; those choices are identified below.

## Idea

Keep HBA's moves, but (i) start from a chaotic, filtered population, (ii) sometimes guide a badger by a random individual instead of the prey (a "perturbation" that fades over the first half of the run), and (iii) when the best solution has not improved for three iterations, run an extra **hybrid pass** over the whole population: elite individuals take a tangent-search step away from/around the best, the rest receive a differential mutation.

## Algorithm

```text
init        z ← cubic map  z_{k+1} = ρ·z_k·(1 − z_k²),  ρ = 3;  z ← clip(|z|, 0, 1);  2N points, keep best N
each iteration  (m = 2 − 2t/T, α = C·exp(−t/T))
  per badger i, sequential with live prey:
     A = 2·m·r − m;  base = a random individual if |A| ≥ 1 else x_prey;  d = base − x_i
     r < 0.5 : x_new = base + F·β·I·base + F·r3·α·d·|cos(2π r4)·(1 − cos(2π r5))|
     else    : x_new = base + F·r7·α·d
     accept if f ≤ f(x_i); update prey if f ≤ f(prey)
  stagnation counter: reset when the best improves, else +1
  if counter ≥ 3: hybrid pass
     elite (best N/2):   θ ~ U(0, π/2.1);  step = ±10·‖x_best‖·ln(1 + 10·D/t)
                         x_new = x_i + step·tan θ·(x_i − x_best)                   (Eq. 13b)
                         x_new = x_i + step·tan θ·(r·x_i − x_best)  if x_i = x_best (Eq. 13a)
     others (worst N/2): x_new = x_a + F0·(x_b − x_c),  F0 = 0.4                    (DE/rand/1)
     each accepted with ≤; counter reset only if the best improved
```

## Implementation and cost

Initialisation costs 2N; each iteration costs N; each hybrid pass N more. Because the counter is not reset after a pass unless the best improves, a stalled search triggers a pass in every following iteration. In the experiments this happened in most iterations, which is why IHBA costs ≈ 1.8–1.9× HBA (≈ 5 500–5 900 calls).

| Parameter | Value |
|---|---|
| β, C | 6, 2 |
| ρ | 3.0 (paper), outputs clipped |
| F0 | 0.4 |
| stagnation limit | 3 |
| accept equal | yes |

## Paper checks and implementation interpretations

| Item | Article / implementation detail | Status |
|---|---|---|
| Eq. 13 notation | The article writes $x_{\mathrm{best}}$ in the position updated and in the comparison with $optS$, although the elite loop requires a per-individual position. The implementation interprets the updated position as the elite member $x_i$ and freezes $optS$ as the global best at the start of the hybrid pass. If $x_i=optS$, it uses $x_{new}=x_i+step\tan(\theta)(u x_i-optS)$, $u\sim U(0,1)$; otherwise it uses $x_{new}=x_i+step\tan(\theta)(x_i-optS)$. | **Interpretation, re-audited** |
| Cubic map | The article sets $\rho=3$. This map can leave $[0,1]$; the implementation applies $|z|$ and clips to $[0,1]$ before mapping to the decision bounds. The bound $\rho\le 3\sqrt{3}/2\approx2.598$ is sufficient to keep one map step within $[0,1]$ for every input in that interval; it is an interval-preservation bound, not proof that the map is chaotic at $\rho=2.598$. | **Implementation adaptation** |
| Hybrid-pass placement | The article triggers the hybrid strategy after three consecutive unchanged-best iterations, but the nesting of that block in the rendered Algorithm 2 is not fully clear. The implementation runs one hybrid pass after the full individual-update sweep once the counter reaches 3; if no improvement follows, it can run again on each subsequent stagnant iteration. | **Interpretation** |
| Step size | $step=10\,sign(rand-0.5)\,\|optS\|\log(1+10D/t)$ and $\theta\sim U(0,\pi/2.1)$. Candidates are clipped to the bounds before evaluation; clipping can collapse large tangent steps onto a boundary. | **Confirmed in article and code** |
| Sequential updates / `<=` | The main per-individual update is sequential; equal-fitness candidates are accepted, matching the article's Algorithm 2 comparison. | **Confirmed** |
| Perturbation window | With $A=2mr-m$ and $m=2-2t/T$, random-individual guidance ($|A|\ge1$) is possible only while $m\ge1$, i.e. in the first half of the run. | **Derived from the published equation** |

## Observed behaviour in this study

Third on ionosphere and fourth on cancer (behind DM-HBA) in Protocol B (and 100 % optimum-finding on telescope), but at equal budget its advantage over HBA disappears (cancer 0.02986 vs 0.02993) or reverses (ionosphere 0.10632 vs 0.10339).
