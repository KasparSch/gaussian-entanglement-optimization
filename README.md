# Optimal entanglement protocols for continuously measured oscillators

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25497915.svg)](https://doi.org/10.5281/zenodo.25497915)

Code and data for the paper *Optimal nonequilibrium state preparation for
bipartite Gaussian entanglement* by Kaspar Schmerling, Klemens Winkler, Uroš Delić,
Andreas Kugi and Andreas Deutschmann-Olek (TU Wien and University of Vienna).

Two levitated nanoparticles are held in separate optical tweezers, coupled through
the Coulomb force and continuously measured. The trap stiffnesses and the coupling
can be modulated in time, and a measurement-based feedback force can act on the
particles. This repository computes the periodic modulation and the feedback gain
that maximise the entanglement (logarithmic negativity) of:
- the **conditional** state Σ (what an observer holding the measurement record sees);
- the **unconditional** state Ψ = Σ + Ξ (what remains after the record is discarded).

Each problem is a periodic optimal-control problem, transcribed by multiple
shooting and solved with CasADi/IPOPT.

Everything here is self-contained:
- `src/entopt/` is the package that computed every number in the paper;
- the notebooks are the studies behind each figure;
- `data/` holds the result archives the published figures were drawn from.

## Install

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate elsewhere
pip install -r requirements.txt   # pinned versions + the package itself (editable)
jupyter lab
```

Run the notebooks from this directory; every path in them is relative to it.
Drawing the figures with `USE_LATEX = True` (the default in `07_paper_figures.ipynb`)
needs a LaTeX installation.

## Contents

| notebook | paper | what it computes | writes |
|---|---|---|---|
| [`01_mass_ratio.ipynb`](01_mass_ratio.ipynb) | Fig. 3; Fig. 7 (appendix) | entanglement against the mass ratio m₂/m₁ for the three control scenarios, plus the protocol at the chosen ratio | `sweep_mass_ratio[_integral].npz`, `mass_ratio_trace[_integral].npz` |
| [`02_modulation_depth_peak.ipynb`](02_modulation_depth_peak.ipynb) | Fig. 4(a), top row | peak entanglement over the orbit on a grid of modulation budgets | `sweep_modulation_depth.npz` |
| [`03_modulation_depth_average.ipynb`](03_modulation_depth_average.ipynb) | Fig. 4(a), bottom row | the same grid for the period-averaged entanglement | `sweep_modulation_depth_integral.npz` |
| [`04_joint_vs_sequential.ipynb`](04_joint_vs_sequential.ipynb) | Fig. 4(b) | at one budget: drive and feedback optimised jointly, against drive first and feedback second, at equal feedback cost | `joint_vs_sequential.npz` |
| [`05_excess_tradeoff.ipynb`](05_excess_tradeoff.ipynb) | Fig. 5 | the same budget, re-solved for a range of excess-noise weights | `excess_tradeoff.npz` |
| [`06_star_mode_scaling.ipynb`](06_star_mode_scaling.ipynb) | Fig. 6(b) | star topologies of 2–5 oscillators | `star_mode_scaling.npz` |
| [`07_paper_figures.ipynb`](07_paper_figures.ipynb) | all of the above | draws the figures from the archives; no optimisation | `figures/*.pgf` |

`01_mass_ratio.ipynb` is run twice for the paper:
- `COST = "integral-logneg"` (the default) gives the period average, Fig. 3;
- `COST = "singular"` gives the peak, Fig. 7.

The control scenarios are:
- **conditional** — no feedback;
- **unconditional, 1 actuator** — one feedback field acting on both particles, marked (·)ˢ in the paper;
- **unconditional, 2 actuators** — one field per particle, marked (·)ᵈ.

Other files:

| file | |
|---|---|
| `src/entopt/` | the package: models, Riccati/Lyapunov dynamics, the periodic NLP, initial guesses, verification, plotting |
| `docs/optimisation-problem.md` | every optimisation problem stated exactly: dynamics, objective, every cost term and constraint |
| `docs/positive-definiteness.md` | how Ξ ⪰ 0 is enforced (Cholesky factor) |
| `docs/appendixb-supplement/` | Lean 4 formalisation of Appendix B (exactness of the integral cost), machine-checked with mathlib; see its README |
| `data/` | the result archives the paper was drawn from |
| `figures/` | the paper's figures, as written by `07_paper_figures.ipynb` from `data/` |
| `paper_macros.tex` | the paper's LaTeX macros, used by the figure labels |

## Reproducing the results

There are three levels.

**1. Redraw the figures from the shipped data.** Run `07_paper_figures.ipynb`. This
takes about a minute. The `.pgf` files it writes to `figures/` are byte-identical to
the ones in the paper.

**2. Quick rerun of every study.** Every computing notebook has a switch at the top
of its configuration cell, `QUICK = True` (the default). A quick run:
- keeps every physical parameter, bound, weight and solver setting of the paper;
- coarsens only the grids (e.g. a 3 × 3 budget grid instead of 10 × 10, 7 mass
  ratios instead of 100, star sizes 2–3 instead of 2–5) and does one round of
  continuation instead of three;
- writes to `data/quick/`, so the shipped archives are never overwritten.

To redraw the figures from these results, set `DATA_DIR = "data/quick"` in
`07_paper_figures.ipynb`; they then go to `figures/quick/`. Run the notebooks in this
order, because later ones read earlier archives:

1. `01_mass_ratio.ipynb`, twice: with `COST = "integral-logneg"` and with `COST = "singular"`.
2. `02_modulation_depth_peak.ipynb` seeds its outer grid from the `"singular"` mass sweep, if present.
3. `03_modulation_depth_average.ipynb`.
4. `04_joint_vs_sequential.ipynb` and `05_excess_tradeoff.ipynb` start from the archive of 03.
5. `06_star_mode_scaling.ipynb`.
6. `07_paper_figures.ipynb`.

The quick runs show the same qualitative findings. The values are lower and the
curves rougher in places, because a coarse grid finds fewer of the resonance lobes
that continuation between neighbouring points picks up.

**3. Full rerun.** Set `QUICK = False`. Notebooks 02 and 03 are 300 optimisations
each (3 scenarios × 10 × 10), and 01 is 300 per cost, each followed by continuation
passes. Expect hours per notebook. The five-mode star in 06 alone is a large NLP.
The results are written to `data/`, replacing the shipped archives.

The optimisations are nonconvex, so the solver finds local optima. To reduce the
dependence on the starting point, each sweep retries failed points from several
seeds and then continues from neighbouring solutions. Different library versions
can still move individual grid points to a different local optimum. The pinned
versions in `requirements.txt` are the ones the paper used. Points that fail are
stored as `NaN` and drawn as gaps. No archive value has been edited by hand.

## Parameters

The physical parameters are the preset `ground_state_cooling` in
`src/entopt/parameters.py`, in SI units:

| quantity | value |
|---|---|
| mass of particle 1, m₁ | 2.8 × 10⁻¹⁷ kg |
| mass ratio m₂/m₁ | 0.6136 (Figs. 4, 5; the optimum of Fig. 3), swept 0.1–10 in 01 |
| trap stiffness, c₁ = c₂ | 1.2 × 10⁻⁶ N/m |
| Coulomb coupling, g | 0.15 c |
| damping rate, γ₁ = γ₂ | 2π × 4.8 × 10⁻⁷ s⁻¹ |
| thermal force noise | fluctuation–dissipation, S_th,i = 2 mᵢ k_B Θ γᵢ at Θ = 295 K |
| back-action force noise, S_ff | 1.37 × 10⁻⁴¹ N²/Hz |
| imprecision noise, S_nn | 2.12 × 10⁻²⁸ m²/Hz / η, with detection efficiency η = 0.35 |
| actuation, C_NV | (1.25, −0.75) × 10⁻¹⁷ N/V |

The package normalises these internally (Appendix A of the paper). The time unit is
1/Ω₀, where Ω₀ = 2.17 × 10⁵ s⁻¹ is the lower normal-mode frequency without modulation
at m₂/m₁ = 0.6136.

Everything else is set in the configuration cell at the top of each notebook,
with a comment per setting:
- the horizon: one drive period, 125 RK4 steps, with the period itself optimised;
- the modulation bounds;
- the entanglement cost, `"singular"` (peak) or `"integral-logneg"` (period average);
- the regularisation weights (see the next section);
- the solver options.

### Weights in the code and in the paper

The code divides every penalty by the dimension it sums over:
- state terms by 2n = 4;
- control terms by the number of feedback fields m;
- gain entries by 2nm;
- the drive by its 3 channels.

`docs/optimisation-problem.md`, Sec. 4.4, explains why. A weight in the code is
therefore a weight *per quadrature or per field*. The paper's Eq. (23) writes the
plain trace.

| code | value | paper |
|---|---|---|
| `Q_C` (excess noise) | 0.1 I | W_x = Q_C / 4 = **0.025 I**, the α = 0.025 of Fig. 5 |
| `R_C` (control) | 0.1 I | W_u = R_C / m = **0.1** (single field), **0.05 I** (dual field) |
| `S_C` (control rate) | 3.2 × 10⁻⁶ I | regulariser, not part of J^lqr |
| `TIKHONOV_GAIN`, γ₂ | 5 × 10⁻⁴ | regulariser on ‖K‖², not part of J^lqr |
| `WEIGHT_MODULATION`, γ₄ | 1.9 × 10⁻⁴ | regulariser on the drive |

The excess-noise weights of Fig. 5 are `q` = 0 … 4 in `05_excess_tradeoff.ipynb`,
that is α = q/4 = 0 … 1. In Fig. 4(b), the feedback cost J^lqr in the panel titles
is Eq. (23) evaluated at these nominal weights. The weights the protocols were
*solved* with are the nominal ones times a factor λ, chosen so that the joint and the
sequential protocol have the same cost (`04_joint_vs_sequential.ipynb`).

The star study (06) uses its own dimensionless parameter set, defined in its
configuration cell.

Each archive in `data/` also stores, in its metadata, the full parameter set, the
horizon, the cost, the bounds and the git revision it was computed at.

```python
from entopt import load_result
arrays, metadata = load_result("data/sweep_modulation_depth_integral.npz")
print(metadata["parameters"], metadata["cost"])
```

## Using the package directly

```python
import numpy as np
from entopt import *

model   = CoupledOscillatorPair(load_preset("ground_state_cooling"))
horizon = PeriodicHorizon(period=2 * np.pi, n_steps=125)

guess = conditional_initial_guess(
    model, horizon, sinusoidal_modulation(horizon.stage_grid(), nu_amplitude=0.3)
)
solution = (
    PeriodicEntanglementProblem(model, horizon, modulation_bounds=ModulationBounds(nu_max=0.3))
    .build(guess)
    .solve(SolverOptions.quiet())
)
print(solution.summary())
assert not solution.check()     # consistency checks: orbit closure, witness vs. eigenvalues, ...
```

## Citation and licence

If you use this code or data, please cite the paper and this archive:

> K. Schmerling, K. Winkler, U. Delić, A. Kugi, and A. Deutschmann-Olek,
> *Code and data for: Optimal nonequilibrium state preparation for bipartite
> Gaussian entanglement*, Zenodo (2026),
> [doi:10.5281/zenodo.25497915](https://doi.org/10.5281/zenodo.25497915).

This DOI always resolves to the latest version. Each release also has its own
DOI, listed on the Zenodo record; v1.0.0 is
[10.5281/zenodo.25497916](https://doi.org/10.5281/zenodo.25497916).
`CITATION.cff` has the same metadata ("Cite this repository" on GitHub).

The code and data are licensed under the GNU General Public License v3.0; see
`LICENSE`.
