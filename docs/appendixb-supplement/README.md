# Formal verification of Appendix B

The project uses Lean 4.37.0 and mathlib revision
`b19a33db3379b26e9dd8e640ee93c4f0548fca0a` (tag `v4.37.0`).

With the Lean toolchain manager Elan available, run the following commands
from the project directory.

```sh
lake exe cache get
lake env lean AppendixBFormalization.lean
```

The source ends with Lean's axiom audit for the principal declarations.

## Statement map

| Paper claim | Lean declaration |
| --- | --- |
| Frame constraint (B1) in column coordinates | `AppendixB.frame_iff_pullback` |
| Trace cost (B2) and the covariance reflection | `AppendixB.traceCost_eq_trace`, `AppendixB.quadratic_congruence` |
| Uniform bounds and reduction to a compact frame set | `AppendixB.uniform_quadratic_bounds`, `AppendixB.appendixB_exactness` |
| Terminal-cost identity | `AppendixB.CostExactness.terminal` |
| Attainment and the averaged minimum (B3) | `AppendixB.CostExactness.attained`, `AppendixB.CostExactness.averageMinimum` |
| Sign convention in (B3) | `AppendixB.target_eq_negative_average` |
| Finite grids, approximation (B5) and grid-restricted infimum | `AppendixB.GridConstant.finite_range`, `AppendixB.CostExactness.gridApprox`, `AppendixB.CostExactness.gridInfimum` |
| Joint infimum and optimizing outer variables (B4) | `AppendixB.appendixB_joint` |
| Equality criterion for a time-independent frame | `AppendixB.CostExactness.fixedFrameEquality` |

The theorem `AppendixB.appendixB_covariance` starts with the covariance
before reflection. It takes the positive horizon and the continuity
and positive definiteness of the covariance as hypotheses. It uses
`AppendixB.TracePrinciple` for the cited symplectic trace minimization
principle (18) with `k = 1`. Here `IsLeast` encodes both the optimal
value and pointwise attainment. The symbol `ν` is the supplied
symplectic eigenvalue appearing in that hypothesis.

The finite-dimensional Euclidean space is represented as the orthogonal
sum of position and momentum coordinates. A frame is a pair of columns.
The selector is proved from compactness and measurability in the source.
The outer index ranges over the admissible data and can carry the time
horizon and feedback gain. The regularizer is passed as a real-valued
function of that index. The outer infimum is taken in the extended reals,
and the optimizing-parameter equivalence is stated over real costs.
