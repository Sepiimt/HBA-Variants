# Baselines — random search and sequential forward selection

Implementation: `optimizers/random.py`, `optimizers/sfs.py`. Both operate directly on masks and share the problem object (cache, call counter) with the metaheuristics.

## Stratified random search

Each candidate is drawn by first choosing the subset size k uniformly from {1, …, D} and then a uniformly random subset of that size. This avoids the pathology of coin-flip sampling (subset sizes concentrated around D/2) and makes sparse subsets, which are where the optima lie here, as likely as dense ones. It is therefore a **fairly strong baseline** for this problem, not a naive one. Budget: 3 030 calls (the same as HBA). 30 seeds.

## Sequential forward selection (SFS)

Start from the empty set; at each step evaluate adding every unused feature and add the best; stop when the objective no longer improves (`min_delta = 0`). Deterministic, so run once per dataset. The theoretical upper bound is D(D + 1)/2 evaluations (465 / 595 / 55 for D = 30 / 34 / 10); the observed early-stopping costs were 165 / 189 / 40 calls on cancer / ionosphere / telescope. SFS cannot undo a choice, so it can miss subsets whose features only pay off together; on telescope it nevertheless reaches the global optimum.
