# The optimisation problems, stated exactly

This document writes down, in continuous time, every problem `entopt` solves:
the dynamics, the objective, every cost term, and every equality and inequality
constraint. The last sections map each item to the code that implements it and
to the discrete rows it becomes after transcription.

Nothing here is approximate except where it says so.

> Companion: [`positive-definiteness.md`](positive-definiteness.md) covers how
> **(I7)** and **(I8)** — the covariance cone and the uncertainty relation — are
> encoded for a solver that only speaks in smooth scalar inequalities, why the
> obvious encodings fail, and what each one costs.

> Rendering: this file uses LaTeX. GitHub, JupyterLab and VS Code (with the
> built-in Markdown preview) all render `$…$` and `$$…$$` natively.

---

## 1. Notation

| symbol | meaning | shape |
|---|---|---|
| $n$ | number of modes ($2$ for the oscillator pair) | |
| $\mathbf r = (x_1\ldots x_n,\, p_1\ldots p_n)^{\mathsf T}$ | quadrature vector | $2n$ |
| $\boldsymbol\Sigma(t)$ | conditional (filtered) covariance | $2n\times 2n$ |
| $\boldsymbol\Xi(t)$ | excess-noise covariance from feedback | $2n\times 2n$ |
| $\boldsymbol\Sigma_{\mathrm u} = \boldsymbol\Sigma + \boldsymbol\Xi$ | unconditional covariance | $2n\times 2n$ |
| $\mathbf p(t) = (\nu_1,\nu_2,\xi)$ | parametric modulation | $n_{\mathrm p}=3$ |
| $\mathbf K(t)$ | feedback gain, $\mathbf u = -\mathbf K\hat{\mathbf r}$ | $n_{\mathrm c}\times 2n$ |
| $\mathbf V(t)$ | symplectic witness | $2n\times 2$ |
| $\mathbf J = \begin{pmatrix}0 & I\\ -I & 0\end{pmatrix}$ | symplectic form | $2n\times 2n$ |
| $\mathbf J_1 = \begin{pmatrix}0 & 1\\ -1 & 0\end{pmatrix}$ | symplectic form of one mode | $2\times 2$ |
| $\boldsymbol\Theta$ | partial transpose, $\operatorname{diag}(1,\ldots,1,\ldots,-1)$ | $2n\times 2n$ |
| $T$ | limit-cycle period | |
| $\nu_{\mathrm{vac}}$ | vacuum symplectic eigenvalue | |

Covariance convention:

$$\Sigma_{ij} = \tfrac12\langle\{r_i, r_j\}\rangle - \langle r_i\rangle\langle r_j\rangle,$$

so the vacuum is $\boldsymbol\Sigma = \nu_{\mathrm{vac}}\mathbb 1$ with
$\nu_{\mathrm{vac}} = \hbar/2$, which the normalisation sends to $1/2$.
Every symplectic eigenvalue obeys $\nu \geq \nu_{\mathrm{vac}}$.

The plant is the linear Gaussian system

$$
\begin{aligned}
d\mathbf r &= \mathbf A(\mathbf p)\,\mathbf r\,dt + \mathbf B(\mathbf p)\,\mathbf u\,dt + \mathbf G(\mathbf p)\,d\mathbf W,\\
d\mathbf y &= \mathbf C(\mathbf p)\,\mathbf r\,dt + \mathbf R(\mathbf p)^{1/2}\,d\mathbf V,
\end{aligned}
$$

where the matrices depend on $\mathbf p(t)$ — that dependence is what makes this
a control problem rather than a static one.

---

## 2. Dynamics

### 2.1 Conditional covariance — filtering Riccati equation

$$
\dot{\boldsymbol\Sigma}
= \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^{\mathsf T}
+ \mathbf G\mathbf G^{\mathsf T}
- \boldsymbol\Sigma\,\mathbf C^{\mathsf T}\mathbf R^{-1}\mathbf C\,\boldsymbol\Sigma
\tag{D1}
$$

$\boldsymbol\Sigma$ is the covariance given one measurement record. It does not
depend on $\mathbf K$: filter and controller separate.

### 2.2 Excess noise — Lyapunov equation

Discarding the record and applying $\mathbf u = -\mathbf K\hat{\mathbf r}$
leaves the conditional *mean* $\hat{\mathbf r}$ performing a random walk driven
by the innovation. Its second moment
$\boldsymbol\Xi = \mathbb E[\hat{\mathbf r}\hat{\mathbf r}^{\mathsf T}]$ obeys

$$
\dot{\boldsymbol\Xi}
= (\mathbf A - \mathbf B\mathbf K)\boldsymbol\Xi
+ \boldsymbol\Xi(\mathbf A - \mathbf B\mathbf K)^{\mathsf T}
+ \boldsymbol\Sigma\,\mathbf C^{\mathsf T}\mathbf R^{-1}\mathbf C\,\boldsymbol\Sigma
\tag{D2}
$$

The driving term is the *measurement information rate*
$\boldsymbol\Sigma\mathbf C^{\mathsf T}\mathbf R^{-1}\mathbf C\boldsymbol\Sigma \succeq 0$,
not the process noise. Since it is positive semidefinite and
$\boldsymbol\Xi(0)\succeq 0$, the exact flow keeps $\boldsymbol\Xi(t)\succeq 0$
for all $t$.

### 2.3 The unconditional state

$$\boldsymbol\Sigma_{\mathrm u} = \boldsymbol\Sigma + \boldsymbol\Xi \tag{D3}$$

Because $\boldsymbol\Xi\succeq 0$ and symplectic eigenvalues are monotone in the
Loewner order,

$$
\tilde\nu(\boldsymbol\Sigma_{\mathrm u}) \geq \tilde\nu(\boldsymbol\Sigma)
\quad\Longrightarrow\quad
\boxed{\;\mathcal E_{\mathcal N}(\boldsymbol\Sigma_{\mathrm u}) \leq \mathcal E_{\mathcal N}(\boldsymbol\Sigma)\;}
\quad\text{at every instant.}
\tag{P1}
$$

Discarding the measurement record cannot create entanglement. **(P1) is a hard
consequence of (D2)–(D3), not an assumption**; any solution violating it is
wrong.

---

## 3. The objective

### 3.1 Logarithmic negativity

$$
\mathcal E_{\mathcal N}(\boldsymbol\Sigma)
= -\ln\!\left(\frac{\tilde\nu_{\min}(\boldsymbol\Sigma)}{\nu_{\mathrm{vac}}}\right),
$$

where $\tilde\nu_{\min}$ is the smallest symplectic eigenvalue of the partially
transposed state — the smallest positive $\nu$ solving

$$\det\!\left(\boldsymbol\Theta\boldsymbol\Sigma\boldsymbol\Theta - i\nu\mathbf J\right) = 0 .$$

### 3.2 The variational form actually used

Eigenvalues are not smooth, so the optimiser uses Williamson's variational
characterisation:

$$
2\tilde\nu_{\min}(\boldsymbol\Sigma)
= \min_{\substack{\mathbf V\in\mathbb R^{2n\times 2}\\ \mathbf V^{\mathsf T}\mathbf J\mathbf V = \mathbf J_1}}
\operatorname{tr}\!\left(\mathbf V^{\mathsf T}\boldsymbol\Theta\boldsymbol\Sigma\boldsymbol\Theta\mathbf V\right).
\tag{W}
$$

The witness $\mathbf V$ becomes a decision variable and the objective becomes
smooth and polynomial. Minimising over $\mathbf V$ *and* over the controls at
once is legitimate because both minimisations point the same way — for the
integral placement that needs the argument in §3.3.

Three costs, chosen by `EntanglementCost` (`cost=` on the problem, `COST` in
every optimisation notebook):

$$
\Phi_{\text{singular}} = \operatorname{tr}\!\left(\mathbf V^{\mathsf T}\boldsymbol\Theta\,\boldsymbol\Sigma_\star(0)\,\boldsymbol\Theta\mathbf V\right),
\qquad
\Phi_{\text{integral}} = \frac1T\int_0^T \operatorname{tr}\!\left(\mathbf V(t)^{\mathsf T}\boldsymbol\Theta\,\boldsymbol\Sigma_\star(t)\,\boldsymbol\Theta\mathbf V(t)\right)dt,
$$

$$
\Phi_{\text{integral-logneg}} = \frac1T\int_0^T \ln\frac{\operatorname{tr}\!\left(\mathbf V(t)^{\mathsf T}\boldsymbol\Theta\,\boldsymbol\Sigma_\star(t)\,\boldsymbol\Theta\mathbf V(t)\right)}{2\nu_{\mathrm{vac}}}\,dt
\;\xrightarrow{\ \text{at the witness optimum}\ }\;
-\frac1T\int_0^T\mathcal E_{\mathcal N}\,dt .
$$

The first has one witness at $t=0$ (`WitnessPlacement.TERMINAL`), the other two
one per stage (`PER_STAGE`); discretised, the integrals are the rectangle rule
with weights $\Delta t/T$. `"integral"` minimises the mean of
$\tilde\nu_{\min}$ and `"integral-logneg"` maximises the mean of
$\mathcal E_{\mathcal N}$ — §3.3 shows why both lifts are exact and why they
differ. For the logarithm the physicality row of §5.2 is tightened from
$\operatorname{tr}(\cdot)\geq 0$ to $\operatorname{tr}(\cdot)\geq 2\nu_{\mathrm{vac}}\cdot 10^{-6}$
(`LOG_COST_FLOOR`), since IPOPT holds inequalities only up to its slacks and
$\ln$ needs a strictly positive argument; the bound excludes only
$\mathcal E_{\mathcal N} > 13.8$. `PeriodicSolution.optimised_log_negativity`
reports the figure each cost optimises — the peak for `"singular"`, the
period average for both integral costs — and the sweeps store that value.

with the target chosen by `EntanglementTarget`:

$$
\boldsymbol\Sigma_\star =
\begin{cases}
\boldsymbol\Sigma & \text{(conditional)}\\
\boldsymbol\Sigma + \boldsymbol\Xi & \text{(unconditional)}
\end{cases}
$$

### 3.3 Why the integral placement optimises the average eigenvalue

*The argument below is stated for the **discretised** problem, which is what the
solver actually minimises. With full proofs — including the equality conditions
of (W), the continuity lemma behind the local-solution statement, the lift for
general monotone stage costs, and the continuous-time statement (§7 there: the
witness becomes a function, the infimum is already attained among
piecewise-constant witnesses, so the transcription loses nothing beyond
quadrature and shooting error) — it is written up in
[`integral-cost-justification.pdf`](integral-cost-justification.pdf)
(source: `integral-cost-justification.tex`).*

For the terminal placement, (W) applies directly: one witness, one covariance.
The integral placement needs one more step, and it rests entirely on the
transcription giving **every stage its own witness**.

Write the discretised objective as

$$
\Phi(u, \mathbf V_0,\dots,\mathbf V_{N-1}) = \sum_{k=0}^{N-1} w_k\, f_k(u,\mathbf V_k),
\qquad
f_k(u,\mathbf V) = \operatorname{tr}\!\left(\mathbf V^{\mathsf T}\boldsymbol\Theta\,\boldsymbol\Sigma_\star(t_k;u)\,\boldsymbol\Theta\mathbf V\right),
\qquad w_k = \Delta t/T > 0,
$$

where $u$ collects every control variable (modulation, gains, period) and
$\mathcal S = \{\mathbf V : \mathbf V^{\mathsf T}\mathbf J\mathbf V = \mathbf J_1\}$.

**Claim.** $\displaystyle\min_{u,\ \mathbf V_k\in\mathcal S}\Phi
= \min_u \sum_k w_k\, 2\tilde\nu_{\min}(t_k;u)$, with the same minimisers $u$.

1. *The inner problem separates.* For fixed $u$, $\mathbf V_k$ appears only in
   the $k$-th term, the feasible set is the product $\mathcal S^N$, and it does
   not depend on $u$. The minimum of a sum of functions of disjoint variables
   over a product set is the sum of the minima, and the weights are positive, so
   $$\min_{\mathbf V_0,\dots,\mathbf V_{N-1}\in\mathcal S}\ \Phi
   = \sum_k w_k \min_{\mathbf V\in\mathcal S} f_k(u,\mathbf V)
   = \sum_k w_k\, 2\tilde\nu_{\min}(t_k;u)$$
   by (W) at every stage. The minima are attained: $\boldsymbol\Theta$ is an
   orthogonal involution, so $\boldsymbol\Theta\boldsymbol\Sigma_\star\boldsymbol\Theta \succ 0$
   whenever $\boldsymbol\Sigma_\star \succ 0$, which is Williamson's setting.
2. *Joint minimisation is iterated minimisation.*
   $\inf_{u,\mathbf V}\Phi = \inf_u \inf_{\mathbf V}\Phi$ holds for any
   function, so the joint problem has the optimal value and the optimal $u$ of
   the reduced one.

The right-hand side is the rectangle rule for $\tfrac{2}{T}\int_0^T\tilde\nu_{\min}\,dt$,
which on a periodic grid is the trapezoidal rule. It converges as
$N\to\infty$ because $\tilde\nu_{\min}(t)$ is continuous — Lipschitz in fact,
but not smooth where two symplectic eigenvalues cross, so expect ordinary
rather than spectral convergence there.

**The separate witnesses are the whole argument.** One witness shared by all
stages would give $\min_{\mathbf V}\sum_k w_k f_k \geq \sum_k w_k\min_{\mathbf V} f_k$
— an *upper bound* on the average, tight only if every stage happens to be
minimised by the same $\mathbf V$, which a time-varying orbit generally is not.

**The certificate checks every stage, not just the average.** Each $f_k\geq 2\tilde\nu_{\min}(t_k)$
for any feasible witness, so

$$\Phi - \sum_k w_k\,2\tilde\nu_{\min}(t_k) = \sum_k w_k\big(f_k - 2\tilde\nu_{\min}(t_k)\big)$$

is a sum of non-negative gaps. `witness_consistency()` comparing the two sides
to zero therefore certifies that **each** inner minimisation was solved. It
fails exactly when (W) is not what was solved — in practice when
`witness_bound` binds and the feasible set is $\mathcal S$ intersected with a box.

**Local solutions.** IPOPT returns a local solution, and the claim above is
about global minima. The two directions differ:

- If $u^\ast$ is a local minimiser of the reduced objective, then $u^\ast$ with
  its optimal witnesses is a local minimiser of $\Phi$, since
  $\Phi(u,\mathbf V)\geq\sum_k w_k 2\tilde\nu_{\min}(t_k;u)\geq\sum_k w_k 2\tilde\nu_{\min}(t_k;u^\ast)$
  nearby. Nothing is lost by lifting.
- Conversely, a local minimiser $(u^\ast,\mathbf V^\ast)$ of $\Phi$ whose
  witnesses pass the certificate is a local minimiser of the reduced objective
  **provided the optimal witnesses move continuously with $u$** — true where
  $\tilde\nu_{\min}(t_k)$ is a simple symplectic eigenvalue at every stage. (The
  optimal witness is never unique — it is determined up to a symplectic
  rotation within its pair — but that orbit is compact and varies continuously.)
  At a crossing the optimal witness can jump to the other pair, the reduced
  objective has a kink, and a stationary point of $\Phi$ need not be locally
  optimal for it.

**What it is not: the average of $\mathcal E_{\mathcal N}$.** The integral cost
averages $\tilde\nu_{\min}$, and $\mathcal E_{\mathcal N} = -\ln(\tilde\nu_{\min}/\nu_{\mathrm{vac}})$
is a convex function of it, so by Jensen

$$\frac1T\int_0^T\mathcal E_{\mathcal N}\,dt\;\geq\;-\ln\!\left(\frac{\overline{\tilde\nu_{\min}}}{\nu_{\mathrm{vac}}}\right).$$

The integral cost maximises the right-hand side, a lower bound on the mean
entanglement, and the two orderings differ in two ways that matter. First, a
decrease of $\tilde\nu_{\min}$ is worth $\delta\mathcal E_{\mathcal N} = -\delta\tilde\nu/\tilde\nu$,
more where $\tilde\nu$ is already small, while the average is indifferent to
where the decrease happens. Second, stages with $\tilde\nu_{\min}>\nu_{\mathrm{vac}}$
are separable, yet lowering $\tilde\nu_{\min}$ there still reduces the cost:
the optimiser can spend control making a separable stretch *less separable*,
which buys no entanglement.

**The same lift optimises the mean of $\mathcal E_{\mathcal N}$ exactly, if that is
the goal.** Since $-\ln$ is strictly decreasing, $\min_{\mathbf V}f_k$ and
$\max_{\mathbf V}\big(-\ln f_k\big)$ have the same minimiser, and the separation
argument is unchanged, so

$$\min_{u,\ \mathbf V_k\in\mathcal S}\ \sum_k w_k \ln\frac{f_k(u,\mathbf V_k)}{2\nu_{\mathrm{vac}}}
\;=\; -\max_u\ \sum_k w_k\,\mathcal E_{\mathcal N}(t_k;u).$$

It is smooth wherever $f_k > 0$, which `enforce_physical_cost` already imposes.
This is `cost="integral-logneg"`. Its consistency check reports the gap without
dividing by the reference: the gap is already a difference of logarithms, i.e.
relative, and the reference $-\overline{\mathcal E_{\mathcal N}}$ can pass
through zero. A clipped objective $\max(0,\mathcal E_{\mathcal N})$ that ignores
separable stretches is exact as well but not smooth, would need a smoothed
maximum, and is not implemented.

---

## 4. Regularisation

Both schemes integrate over one period, so the weights do not depend on the
discretisation.

### 4.1 Scalar scheme — `CostWeights`

$$
L_{\text{scalar}}
= \frac{\gamma_1}{2n}\,\bigl\langle\operatorname{tr}\boldsymbol\Xi\bigr\rangle
+ \frac{\gamma_2}{2nm}\,\bigl\langle\|\mathbf K\|_F^2\bigr\rangle
+ \frac{\gamma_3}{2nm}\,\Bigl\langle\bigl\|\tfrac{d\mathbf K}{d(t/T)}\bigr\|_F^2\Bigr\rangle
+ \frac{\gamma_4}{d}\,\bigl\langle|\mathbf p|^2\bigr\rangle,
\qquad \gamma_i \geq 0 ,
$$

where $\langle\cdot\rangle = \frac1T\int_0^T\!\cdot\,dt$, $2n$ is the state
dimension, $m$ the number of control channels and $d$ the number of modulated
parameters — see [§4.4](#44-every-penalty-is-a-mean).

Convenient, but dimensionally inhomogeneous — it adds a phase-space area to a
squared gain — and it weights every quadrature and every actuator identically.

### 4.2 Quadratic / LQG scheme — `QuadraticCostWeights`

With $\mathbf u = -\mathbf K\hat{\mathbf r}$ and
$\boldsymbol\Xi = \mathbb E[\hat{\mathbf r}\hat{\mathbf r}^{\mathsf T}]$, the
expected quadratic costs are

$$
\begin{aligned}
L_{\text{quad}}
&= \underbrace{\frac{1}{2n}\bigl\langle\operatorname{tr}\!\left(\mathbf Q_{\mathrm c}\boldsymbol\Xi\right)\bigr\rangle}_{\mathbb E[\hat{\mathbf r}^{\mathsf T}\mathbf Q_{\mathrm c}\hat{\mathbf r}]}
 + \underbrace{\frac{1}{m}\bigl\langle\operatorname{tr}\!\left(\mathbf K^{\mathsf T}\mathbf R_{\mathrm c}\mathbf K\,\boldsymbol\Xi\right)\bigr\rangle}_{\mathbb E[\mathbf u^{\mathsf T}\mathbf R_{\mathrm c}\mathbf u]}\\[4pt]
&\quad + \underbrace{\frac{T^2}{m}\bigl\langle\operatorname{tr}\!\left(\mathbf M^{\mathsf T}\mathbf S_{\mathrm c}\mathbf M\,\boldsymbol\Xi\right)\bigr\rangle}_{\mathbb E[\dot{\mathbf u}^{\mathsf T}\mathbf S_{\mathrm c}\dot{\mathbf u}],\ \text{per cycle}}
 + \frac{\gamma_2}{2nm}\bigl\langle\|\mathbf K\|_F^2\bigr\rangle
 + \frac{\gamma_4}{d}\bigl\langle|\mathbf p|^2\bigr\rangle,
\end{aligned}
$$

with $\mathbf Q_{\mathrm c}\succeq 0$, $\mathbf R_{\mathrm c}\succ 0$,
$\mathbf S_{\mathrm c}\succ 0$, $\gamma_2,\gamma_4 \geq 0$.

#### Why $\gamma_2\|\mathbf K\|_F^2$ is there

It is not an LQG term. The control cost
$\operatorname{tr}(\mathbf K^{\mathsf T}\mathbf R_{\mathrm c}\mathbf K\,\boldsymbol\Xi)$
weights the gain *by the state it acts on*, which is physically right — gain
applied along a direction the state never explores costs nothing, because it
does nothing. But it means the cost is **blind on the null space of
$\boldsymbol\Xi$**: if $\boldsymbol\Xi\mathbf v = 0$ then any gain of the form
$\mathbf k\mathbf v^{\mathsf T}$ is free, however large.

That is a flat direction in the NLP, and the optimiser finds it. On the detuned
mass-ratio points ($\operatorname{cond}\boldsymbol\Xi \approx 80$),
$\|\mathbf K\|$ grew from $0.2$ to $350$ while the objective changed by $0.3\%$,
with IPOPT regularising an indefinite Hessian ($\lg r_g \approx -5$) and taking
ever larger steps that bought nothing. It never converged.

$\|\mathbf K\|_F^2$ has no null space. A small $\gamma_2$ removes the degeneracy
and selects the minimum-norm gain among the otherwise equally good ones. The
scalar scheme never needed it because its control cost *was*
$\|\mathbf K\|_F^2$; the correction to the physically proper form is what exposed
the gap.

A hard box on $\mathbf K$ (I4) also cures the symptom, but it asserts an actuator
limit the model does not have — and it showed: the bound was active at exactly
its value in every run, so the reported optimum was the bound rather than a
stationary point.

**Choosing $\gamma_2$.** It is a regulariser, not a cost, so it should be as
small as still removes the flat direction. Measured on the two detuned
mass-ratio points at $N = 125$:

| $m_2/m_1$ | $\gamma_2$ | iterations | $\mathcal E_{\mathcal N}$ | $\max\lvert\mathbf K\rvert$ |
|---|---|---|---|---|
| 2.000 | $0$ | 3000 (failed) | $-0.577$ | 1758 |
| 2.000 | $5\times10^{-4}$ | **95** | $+0.00156$ | 26.0 |
| 2.000 | $5\times10^{-2}$ | 84 | $-0.00409$ | 2.29 |
| 0.737 | $0$ | 3000 (failed) | $-0.571$ | 2599 |
| 0.737 | $5\times10^{-4}$ | **73** | $+0.1358$ | 8.60 |
| 0.737 | $5\times10^{-2}$ | 70 | $+0.1323$ | 1.88 |

$5\times10^{-4}$ buys the whole 30-40x reduction in iterations at no cost in
objective; $5\times10^{-2}$ converges no faster and distorts the answer, flipping
$\mathcal E_{\mathcal N}$ from $+0.0016$ to $-0.0041$ at $m_2/m_1 = 2$. The
notebooks use $5\times10^{-4}$ (`TIKHONOV_GAIN`). Removing the flat direction also
keeps the solver out of the near-singular region, which is why the
$\boldsymbol\Xi$ checks pass again as a side effect.

The runs predate the normalisation: the penalty was $\gamma_2\int_0^T\|\mathbf
K\|_F^2\,dt$ and the weights read $10^{-5}$ and $10^{-3}$. The values above are
those same strengths in the present units, where the term is
$\frac{\gamma_2}{2nm}\langle\|\mathbf K\|_F^2\rangle$ -- a factor
$2\pi\cdot 8 = 50.3$ at this reference ([§4.4](#44-every-penalty-is-a-mean)).

#### The control-rate matrix

Differentiating $\mathbf u = -\mathbf K\hat{\mathbf r}$ gives

$$\dot{\mathbf u} = -\dot{\mathbf K}\hat{\mathbf r} - \mathbf K\dot{\hat{\mathbf r}},$$

and the conditional mean follows the Kalman–Bucy filter

$$d\hat{\mathbf r} = (\mathbf A - \mathbf B\mathbf K)\hat{\mathbf r}\,dt
 + \mathbf L\left(d\mathbf y - \mathbf C\hat{\mathbf r}\,dt\right),
\qquad \mathbf L = \boldsymbol\Sigma\mathbf C^{\mathsf T}\mathbf R^{-1},$$

whose innovation $d\mathbf y - \mathbf C\hat{\mathbf r}\,dt$ has zero mean. Hence

$$\dot{\mathbf u}
 = -\underbrace{\left[\dot{\mathbf K} + \mathbf K(\mathbf A - \mathbf B\mathbf K)\right]}_{\textstyle \mathbf M}\hat{\mathbf r}
 \;-\; \mathbf K\mathbf L\,\boldsymbol\xi,
\qquad
\mathbb E\!\left[\dot{\mathbf u}^{\mathsf T}\mathbf S_{\mathrm c}\dot{\mathbf u}\right]
 = \operatorname{tr}\!\left(\mathbf M^{\mathsf T}\mathbf S_{\mathrm c}\mathbf M\,\boldsymbol\Xi\right).$$

Two points about this.

**The second term of $\mathbf M$ is not optional.** It survives when
$\dot{\mathbf K} = 0$: a *constant* gain still produces a moving control signal,
because $\mathbf u = -\mathbf K\hat{\mathbf r}$ moves whenever the state does.
Penalising $\dot{\mathbf K}$ alone measures how fast the gain *schedule* varies,
which is a different and narrower question — relevant if the hardware
implementing a time-varying gain is itself rate-limited. Both are available:
`ControlRateMode.SIGNAL` (default) uses the full $\mathbf M$,
`ControlRateMode.GAIN` uses $\dot{\mathbf K}$ alone.

**The innovation term is dropped, and not because it is zero-mean.**
$\boldsymbol\xi$ is *white*, so
$\mathbb E[\boldsymbol\xi\boldsymbol\xi^{\mathsf T}]$ is a delta function and the
contribution of $-\mathbf K\mathbf L\boldsymbol\xi$ to
$\mathbb E[\dot{\mathbf u}^{\mathsf T}\mathbf S\dot{\mathbf u}]$ is formally
infinite — the derivative of a diffusion is not a stochastic process. What makes
it finite in reality is the actuator's finite bandwidth, which this model does
not carry; the predictable part $\mathbf M\hat{\mathbf r}$ is what a finite cost
can hold. If actuator noise-following matters for a given experiment, it belongs
in the model as a filtered actuation channel, not in this cost.

The two schemes coincide when $\mathbf Q_{\mathrm c} = \gamma_1\mathbb 1$ and the
others vanish, since $\operatorname{tr}(\mathbb 1\,\boldsymbol\Xi) = \operatorname{tr}\boldsymbol\Xi$.

The modulation penalty $\frac{\gamma_4}{d}\langle|\mathbf p|^2\rangle$ belongs to **both**
schemes and to **every** problem, conditional and unconditional alike: it is the
only term that acts on $\mathbf p$, and without it the optimiser is indifferent
between any two drives reaching the same entanglement. Raising it selects the
smoothest, lowest-amplitude one. It is `modulation` on either weights object and
`WEIGHT_MODULATION` in every notebook.

### 4.3 Total objective

$$\min\ \Phi + L, \qquad L\in\{L_{\text{scalar}},\, L_{\text{quad}}\}$$

over $\mathbf p(\cdot)$, $\mathbf V(\cdot)$, and where present $\mathbf K(\cdot)$
and $T$.

### 4.4 Every penalty is a mean

Both halves of the objective are averages now, so the period no longer shifts
the balance between them and an isotropic weight means the same thing at any
size.

**Per unit time.** Each penalty carries $\frac1T\int_0^T\!\cdot\,dt$ rather than
the integral itself. Without it a free period buys a cheaper regulariser simply
by being shorter — the entanglement term is already an average (or a single
instant), so the two halves would trade against each other through $T$. Since
$\Delta t = T/N$, dividing by $T$ is dividing by $N$, so the weights are
independent of the grid as well.

**Per quadrature or channel.** Each penalty is divided by the dimension it
traces over: $2n$ for the state terms, $m$ for the control ones, $2nm$ for the
gain's entries, $d$ for the drive. So $q$ in $\mathbf Q_c = q\,\mathbb 1_{2n}$
now charges the excess noise *per quadrature*, rather than summing $2n$ of them
against an entanglement term — one bipartition's $\tilde\nu_{\min}$ — that does
not grow at all.

That makes the weight portable; it does not make the *balance* size-independent,
and it is worth knowing which way the residual goes. Measured on the star family
(same weights, same modulation budget, $n-1$ channels, weights converted so that
$n = 2$ reproduces the old calibration):

| $n$ | $2n$ | $\Phi$ | $L$ | $L/\Phi$ | mean $\mathrm{tr}\,\boldsymbol\Xi$ | before |
|---|---|---|---|---|---|---|
| 2 | 4 | 0.702 | 0.146 | 0.208 | 1.99 | 0.199 |
| 3 | 6 | 0.619 | 0.103 | 0.166 | 2.22 | 0.191 |
| 4 | 8 | 0.602 | 0.090 | 0.149 | 2.58 | 0.220 |
| 5 | 10 | 0.600 | 0.080 | 0.134 | 2.85 | 0.243 |

The drift reversed: the regulariser used to grow 22% relative to $\Phi$ over
this range and now shrinks by 36%. The reason is in the last two columns.
$\mathrm{tr}\,\boldsymbol\Xi$ grows like $2.0 \to 2.9$, far slower than $2n$,
because the penalty holds the *total* excess-noise budget roughly fixed while
the state gets bigger — so dividing by $2n$ divides by more than the trace
actually gained. Neither convention is neutral for this family; the difference
is that under this one a weight has a size-independent *meaning*, which is what
you need when carrying a calibration from two modes to five. Expect to raise it
somewhat as $n$ grows if you want the same relative pull. (The four runs carry
the solver's tolerance note on the conditional block, so read them as a
comparison, not as published numbers.)

**Per cycle, for the rates.** A derivative in real time is not scale-free:
halving the period doubles $\dot{\mathbf K}$, so $\langle\|\dot{\mathbf K}\|^2\rangle$
would still fall like $1/T^2$. The rate is therefore measured against the phase
$t/T$, which is the $T^2$ in §4.2. The penalty asks how much the gain moves
*over a cycle*; it no longer represents an actuator's slew rate, so bound the
period if that bandwidth is the real constraint.

Measured on the zero-modulation corner, where nothing physical fixes the period
($T$ free in $[0.8, 1.2]\times 2\pi$):

| $T/2\pi$ | entanglement term | $L$ |
|---|---|---|
| 0.80 | 0.623342 | 0.010408 |
| 1.00 | 0.623828 | 0.010403 |
| 1.20 | 0.624065 | 0.010601 |

$L$ is flat to 1.9% and not monotone; before the normalisation it was strictly
proportional to $T$. What still moves the period is the entanglement term
itself, which is physics: a time-varying gain does marginally better over a
shorter cycle.

**Converting old weights.** A weight written under the previous convention is
weaker by exactly the factor it now divides by. At the two-mode reference
($T = 2\pi$, $2n = 4$, $m = 2$, $d = 3$) that is $\times 25.1$ for the state
terms, $\times 12.6$ for the control, $\times 50.3$ for $\gamma_2$,
$\times 18.8$ for $\gamma_4$, and $\times n_{\text{gain}}/T$ or
$\times m/T$ for the rates, whose per-cycle rescaling partly cancels it. The
shipped notebooks were converted this way, so they compute what they did
before.

### 4.5 Transcribing in frequency instead of in time

Sections 1-4 describe the problem; they say nothing about how the unknown
*functions* become unknown *numbers*. There are two ways, and the package
implements both. Section 7's dictionary is the first one.

**Shooting** samples each function on a stage grid and imposes the dynamics as
one-step defects, closed periodically:

$$x_{k+1} = F(x_k, \mathbf p_k, \mathbf K_k, \Delta t),\qquad x_N \equiv x_0 .$$

**Harmonic balance** expands each function in the harmonics of the drive,

$$x(\theta) = \hat x_0 + \sum_{m=1}^{M}\left[\hat a_m\cos m\theta + \hat b_m\sin m\theta\right],
\qquad \theta = \frac{2\pi t}{T},$$

and imposes the differential equation on those harmonics. Writing $\mathcal P$
for the projection onto the retained ones and $D$ for differentiation in
$\theta$ — which is exact, and mixes each harmonic's pair while annihilating the
mean —

$$2\pi\,D\hat x \;-\; T\,\mathcal P\!\left[f\big(x(\theta),\mathbf p(\theta),\mathbf K(\theta)\big)\right] \;=\; 0 .$$

Every periodic unknown is expanded this way, not only the state: the drive
$\mathbf p(t)$ and the feedback gain $\mathbf K(t)$ are trigonometric
polynomials too, and each takes its own band $M_x$, $M_p$, $M_K$. They are not
doing the same job. The drive is what is being designed, and a small $M_p$ is
often the point — a protocol with three harmonics is one an experiment can
generate — while the state carries the *response*, and the quadratic right-hand
side doubles the band before the projection sees it. At 48 stages with
$(M_x, M_p, M_K) = (12, 4, 8)$ that is 285 unknowns against shooting's 632.

The base frequency $1/T$ is a variable like any other, and it is where this
transcription is tidiest: it appears once, as the scalar $T$ multiplying
$\mathcal P[f]$ above, rather than rescaling every step of an integrator.

Three differences follow, and they are the reasons to care.

**Periodicity stops being a constraint.** A truncated Fourier series is periodic
whatever its coefficients are, so the closing defect $x_N = x_0$ has no
counterpart: there is no orbit that almost closes.

**The period is one scalar.** It multiplies an otherwise constant differentiation
matrix, rather than entering through every step of an integrator. Written
multiplied through by $T$, as above, a free period enters *bilinearly*.

**The accuracy knob changes, and so does its rate.** Refining the stage grid buys
the integrator's order; adding harmonics buys spectral convergence when the
orbit is smooth. Measured on the two-mode pair with a fixed sinusoidal drive,
the residual the truncation discards falls by about a factor ten per two
harmonics:

| $M$ | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|
| discarded residual | $7.5\times10^{-2}$ | $6.3\times10^{-3}$ | $4.7\times10^{-4}$ | $3.9\times10^{-5}$ | $2.3\times10^{-6}$ | $1.9\times10^{-7}$ |
| $\Phi$ | 1.212887 | 1.206634 | 1.204255 | 1.204039 | 1.2040277 | 1.2040269 |

and the sample grid does not enter: the same $M$ on a 32-point and a 96-point
grid agrees to nine digits. The grid's only job is to de-alias the quadratic
terms when the residual is projected back, and once it does, what is left is the
truncation.

#### What stays on the grid

Everything pointwise. A bound on a Fourier coefficient is not a bound on the
signal it builds, so the boxes move from $\text{lbx}/\text{ubx}$ into the
constraint rows, one per sample; $\boldsymbol\Xi\succeq 0$, the witness terms
and the uncertainty residuals are imposed exactly as in the time domain. The
grid therefore does not disappear — it stops carrying the unknowns.

Two cases need care.

A channel *pinned* to a single value ($\max|\mathbf p^g| = 0$ is the common one)
cannot be imposed sample by sample: $N$ equalities on $2M+1$ coefficients is
consistent but rank deficient, and a solver answers that with "not enough
degrees of freedom" rather than with the obvious solution. The only band-limited
signal that is constant at every sample is that constant, so such a channel is
fixed on its coefficients instead.

And the drive's limit stops being a box at all, because the drive is no longer a
table. $\max|\mathbf p|\leq A$ can be read three ways, and `modulation_bound`
chooses:

$$\underbrace{a_0^2+\sum_m\left(a_m^2+b_m^2\right)\leq A^2}_{\texttt{energy}},\qquad
\underbrace{|a_0|+\sum_m\sqrt{a_m^2+b_m^2}\leq A}_{\texttt{amplitude}},\qquad
\underbrace{|p(t_k)|\leq A \text{ on a fine grid}}_{\texttt{samples}} .$$

The first is a *power* budget: by Parseval the mean square is
$a_0^2+\tfrac12\sum(a_m^2+b_m^2)$, so it limits how hard the drive is worked and
not how far it swings. The second bounds the peak everywhere, by the triangle
inequality, and is conservative because the harmonics cannot all peak at one
instant. The third is the box, evaluated — tightest, and only as good as the
grid it is evaluated on, with an overshoot of about $(M\pi/N)^2/2$ between the
points: 4.8% at $M=8$ on 48 samples, 0.3% at four times finer
(`box_oversampling`, which also governs the state and gain boxes).

The three agree on a single harmonic with no mean, where power, sum of
magnitudes and peak are the same number, and part company as soon as there is a
DC offset — which for a stiffness modulation is a static shift, so usually.
Measured at $A = 0.3$ with eight harmonics and the drive optimised:

| bound | $\mathcal E_{\mathcal N}$ | peak | 2-norm | 1-norm | rows | iterations |
|---|---|---|---|---|---|---|
| `energy` | $-0.0044$ | 0.468 | 0.300 | 0.510 | 943 | 36 |
| `amplitude` | $-0.1260$ | 0.300 | 0.300 | 0.301 | 970 | 303 |
| `samples` | $-0.0042$ | 0.301 | 0.359 | 0.684 | 1516 | 34 |

Two implementation notes, both learned the hard way. `amplitude` is written as
an epigraph — a magnitude variable per harmonic with $t_m^2\geq a_m^2+b_m^2$ and
$\sum_m t_m\leq A$ — because a sum of square roots has unbounded curvature where
a harmonic vanishes, and a solver handed that walked out of the region where the
model is defined at all ($\nu<-1$ makes $\sqrt{1+\nu}$ imaginary). And the
coefficients carry box bounds $|a_m|,|b_m|\leq A$ regardless: they are implied
by either norm, so they change nothing at the solution, but a solver honours
*variable* bounds at every iterate while a single nonlinear row it need only
satisfy at the end — which took one solve from 1750 iterations to 36. An exact
sup-norm constraint is an LMI (Fejér–Riesz) and would need a different solver.

#### The failure mode, and the number that catches it

The transcription solves *its own* equations exactly at every truncation: the
residual's projection onto the retained harmonics is zero to machine precision
whether there are two of them or twenty. So a converged solve says nothing about
accuracy, and the diagnostic has to be the part the projection cannot see —
`PeriodicSolution.harmonic_residual()`, the discarded residual relative to the
right-hand side. `check()` reports it above $10^{-3}$.

It matters because the smoothness that buys spectral convergence is not always
there. Two things in this problem are rough, and both are visible as $1/m$ tails
in the spectrum of a shooting solution:

* **a drive on its box.** The optimal modulation is clipped — measured at 67% of
  the period on the bound — and a clipped signal is only piecewise smooth.
* **a free feedback gain.** $\mathbf K(t)$ is a free function with only a small
  smoothness penalty, and the optimiser uses every scale the grid allows; the
  excess-noise block it drives inherits that.

In those regimes the frequency-domain problem returns the best *band-limited*
protocol, which is a smaller feasible set and a lower objective — a defensible
question to ask of hardware that cannot switch sharply, but a different one.

#### What the band limit does not do

It does not remove the need for a penalty on the gain. The degeneracy that
$\gamma_2\lVert\mathbf K\rVert_F^2$ exists for belongs to $\boldsymbol\Xi$, not
to $\mathbf K$: with $\operatorname{cond}(\boldsymbol\Xi)\approx 3\times10^{11}$
the control cost $\operatorname{tr}(\mathbf K^{\mathsf T}\mathbf R_{\mathrm c}
\mathbf K\boldsymbol\Xi)$ is blind along its null space whatever the bandwidth.

What the band limit does change is that **one** penalty now suffices, and the
one to keep is the rate — which in this basis is a weight on harmonic order,
$\sum_m m^2(a_m^2+b_m^2)$. Measured on the two-mode pair at $M = 8$:

| | $\Phi$ | $\max\lVert\mathbf K\rVert_F$ | discarded | band-edge/mean |
|---|---|---|---|---|
| signal-rate + Tikhonov | 1.100664 | 3.60 | $3.8\times10^{-2}$ | 0.162 |
| gain-rate + Tikhonov | 1.106229 | 4.98 | $4.4\times10^{-2}$ | 0.032 |
| gain-rate only | 1.105530 | 5.15 | $4.4\times10^{-2}$ | 0.029 |
| Tikhonov only | 1.078460 | 9.71 | $1.9\times10^{-1}$ | 0.392 |
| neither | 1.077983 | 17.98 | $2.0\times10^{-1}$ | 0.271 |

With a rate penalty the Tikhonov term changes the objective by a thousandth and
$\lVert\mathbf K\rVert$ by five percent. Without one, the gain's band-edge
content jumps an order of magnitude and takes the truncation error with it —
which is the same statement as §4.5's caveat, seen from the regulariser's side.

---

## 5. Constraints

### 5.1 Equality constraints

| | constraint | applies to |
|---|---|---|
| **E1** | $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^{\mathsf T} + \mathbf G\mathbf G^{\mathsf T} - \boldsymbol\Sigma\mathbf C^{\mathsf T}\mathbf R^{-1}\mathbf C\boldsymbol\Sigma$ | always |
| **E2** | $\dot{\boldsymbol\Xi} = (\mathbf A - \mathbf B\mathbf K)\boldsymbol\Xi + \boldsymbol\Xi(\mathbf A - \mathbf B\mathbf K)^{\mathsf T} + \boldsymbol\Sigma\mathbf C^{\mathsf T}\mathbf R^{-1}\mathbf C\boldsymbol\Sigma$ | unconditional |
| **E3** | $\boldsymbol\Sigma(0) = \boldsymbol\Sigma(T)$ | always |
| **E4** | $\boldsymbol\Xi(0) = \boldsymbol\Xi(T)$ | unconditional |
| **E5** | $\mathbf V(t)^{\mathsf T}\mathbf J\mathbf V(t) = \mathbf J_1$ | at each witness |

$\mathbf V^{\mathsf T}\mathbf J\mathbf V - \mathbf J_1$ is antisymmetric, so E5
carries exactly **one** independent scalar equation per witness, not four.

### 5.2 Inequality constraints

| | constraint | why | default |
|---|---|---|---|
| **I1** | $\Sigma_{ii}(t)\geq 0$, $\Xi_{ii}(t)\geq \Xi_{\min}$ | variances are non-negative | on |
| **I2** | $\Xi_{ii}(t)\leq \Xi_{\max}$ | caps the control energy | off ($\infty$) |
| **I3** | $\lvert p_j(t)\rvert \leq p_j^{\max}$ | modulation budget | on |
| **I4** | $K_{\min}\leq K_{ij}(t)\leq K_{\max}$ | actuator limits | off ($\pm\infty$); prefer $\gamma_2$, §4.2 |
| **I5** | $\lvert V_{ij}\rvert \leq V_{\max}$ | conditioning of the witness | on ($10$) |
| **I6** | $\operatorname{tr}(\mathbf V^{\mathsf T}\boldsymbol\Theta\boldsymbol\Sigma_\star\boldsymbol\Theta\mathbf V)\geq 0$ | the objective equals $2\tilde\nu_{\min}>0$ | on |
| **I7** | $\boldsymbol\Xi(t) = \mathbf L\mathbf L^{\mathsf T}$, $L_{kk}\geq\epsilon$ | $\boldsymbol\Xi$ is a covariance; forces (P1) | **on** |
| **I8** | $\nu_{\min}(\boldsymbol\Sigma)\geq\nu_{\mathrm{vac}}$, $\nu_{\min}(\boldsymbol\Sigma_{\mathrm u})\geq\nu_{\mathrm{vac}}$ | uncertainty relation | off |
| **I9** | $s_{\min}\leq T/T_{\text{nom}}\leq s_{\max}$ | keeps a free period in one resonance lobe | on when $T$ is free |

**I7 is not optional physics.** Only the *diagonal* of $\boldsymbol\Xi$ is bounded
by I1, and without I7 a discretised periodic orbit can make the off-diagonals
large enough to turn $\boldsymbol\Xi$ indefinite. Both $\boldsymbol\Sigma$ and
$\boldsymbol\Sigma+\boldsymbol\Xi$ then remain valid states while the feedback is
credited with removing noise it cannot remove, and (P1) is violated. It is
enforced through Sylvester's criterion for *semi*definiteness:

$$\det \boldsymbol\Xi_{\mathcal I\mathcal I} \geq 0 \quad\text{for every index set } \mathcal I \subseteq \{1,\ldots,2n\},$$

i.e. **all** principal minors, not just the leading ones —
$\operatorname{diag}(0,-1)$ passes the leading-minor test and is not
positive semidefinite.

**I8** uses the closed form available for two modes. With the mode-wise block
form $\boldsymbol\Sigma = \begin{pmatrix}\mathbf A & \mathbf C\\ \mathbf C^{\mathsf T} & \mathbf B\end{pmatrix}$
and the seralian $\Delta = \det\mathbf A + \det\mathbf B + 2\det\mathbf C$, the
symplectic eigenvalues satisfy

$$\nu_+^2 + \nu_-^2 = \Delta, \qquad \nu_+^2\nu_-^2 = \det\boldsymbol\Sigma,$$

so $\nu_{\min}\geq\nu_{\mathrm{vac}}$ is exactly the pair of polynomial
conditions

$$\Delta \geq 2\nu_{\mathrm{vac}}^2 \qquad\text{and}\qquad \nu_{\mathrm{vac}}^4 - \Delta\,\nu_{\mathrm{vac}}^2 + \det\boldsymbol\Sigma \geq 0 .$$

### 5.3 A condition that is checked, not constrained

The optimised orbit must also be **reachable**. The closed loop

$$\dot{\mathbf r} = \left(\mathbf A(\mathbf p(t)) - \mathbf B(\mathbf p(t))\mathbf K(t)\right)\mathbf r$$

is $T$-periodic; write $\boldsymbol\Phi(T,0)$ for its monodromy matrix. The orbit
attracts iff

$$\rho\!\left(\boldsymbol\Phi(T,0)\right) < 1 . \tag{S1}$$

A periodic solution of (D2) exists whether or not (S1) holds — but if it fails,
that orbit *repels*, and switching the protocol on from any real starting state
runs away from it. (S1) is a spectral radius, awkward to differentiate, so it is
not imposed as a constraint; it is computed exactly after the solve and reported.

### 5.4 A condition on the *model*, not the solution — stabilisability

(S1) asks whether the gain the optimiser found stabilises the loop. There is a
prior question: whether **any** gain does. If some mode of $\mathbf A$ cannot be
reached from $\mathbf B$ at all, no $\mathbf K$ moves it, and if that mode is not
already damped then (D2) has no bounded $T$-periodic solution — the unconditional
problem is infeasible, not merely hard.

The Popov–Belevitch–Hautus test settles it. $(\mathbf A,\mathbf B)$ is
controllable iff $[\mathbf A - \lambda\mathbb 1,\ \mathbf B]$ has full row rank at
every eigenvalue $\lambda$ of $\mathbf A$, so the *distance* to uncontrollability
is how close that matrix comes to losing rank:

$$\mu = \min_{\lambda\in\sigma(\mathbf A)}
\frac{\sigma_{\min}\!\left(\left[\mathbf A - \lambda\mathbb 1,\ \mathbf B\right]\right)}
{\lVert[\mathbf A,\ \mathbf B]\rVert} . \tag{S2}$$

$\mu = 0$ means some mode is uncontrollable. Because the oscillators here are
almost undamped ($\gamma \sim 10^{-9}$ in normalised units), uncontrollable is
effectively unstabilisable: the mode neither decays nor responds.

**Two different ways to lose it**, and the shipped system meets both.

*Orthogonality*, in the mass sweep. One actuator applies force along the fixed
direction $\mathbf C_{NV}\propto(1.25,-0.75)$; as $m_2/m_1$ moves away from $1$
the normal-mode shapes rotate, and at $m_2/m_1 = 1.1778$ one mode turns exactly
orthogonal to it — $\mu = 1.1\times10^{-6}$. Runs at nearby ratios exhaust the
iteration limit, and the guess builder's relaxation diverges outright at the zero.

*Degeneracy*, in the coupling sweep. The two oscillators are **identical**, so as
$g\to 0$ their normal modes converge to the same frequency. A single input cannot
control a degenerate pair however well it aligns with each mode taken separately:
that is a statement about the geometric multiplicity of $\lambda$, not about
angles. The coupling is what lifts the degeneracy, so

$$\mu \;\propto\; g \qquad (\text{one actuator}),$$

falling to $6.9\times10^{-4}$ at $g/\overline{c} = 0.01$ while two actuators hold
$\mu \approx 0.26$ across the whole range.

That second mechanism is why (S2) is written as a rank condition rather than the
per-eigenvector projection
$\mu_i = \lVert\mathbf w_i^{\mathsf H}\mathbf B\rVert / (\lVert\mathbf w_i\rVert\lVert\mathbf B\rVert)$.
The projection is exact only for *distinct* eigenvalues; for a repeated one the
eigenvectors are not unique, so it can read comfortably non-zero on a system that
is uncontrollable. On the coupling sweep it reports a flat $0.17$ from
$g/\overline{c} = 0.005$ to $0.3$ — identical numbers for a point that converges
and one that cannot. `GaussianModel.mode_controllability` still computes it,
because knowing *which* mode is in trouble is useful, but
`controllability_margin` implements (S2).

$\mu$ is a property of $(\mathbf A,\mathbf B)$ at the operating point, so it is
knowable *before* any solve — and that is what makes it useful rather than merely
explanatory. `PeriodicEntanglementProblem.build` warns below
$\mu = 7\times10^{-3}$, and `unconditional_initial_guess` raises with the margin
quoted when a settling relaxation diverges.

The mass-ratio sweep uses it as a **precondition**: a point with
$\mu < \texttt{SKIP\_BELOW\_MARGIN}$ is recorded as *uncontrollable* and never
handed to IPOPT, since the only available outcome there is an exhausted
iteration budget. Those points are counted separately from convergence failures
— "no solution exists" and "the solver did not find one" are different claims,
and collapsing them into one `NaN` loses exactly the information needed to tell
whether a sweep is trustworthy. The conditional problem carries no feedback and
is never skipped.

The threshold is calibrated against both sweeps at once, which is the point of
having one scale for two mechanisms:

| point | $\mu$ | outcome |
|---|---|---|
| $g/\overline{c} = 0.30$ | $1.9	imes10^{-2}$ | converged |
| $m_2/m_1 = 1.45$ | $1.1	imes10^{-2}$ | converged |
| $m_2/m_1 = 1.0156$ | $9.0	imes10^{-3}$ | converged |
| $g/\overline{c} = 0.107$ | $7.3	imes10^{-3}$ | converged |
| $m_2/m_1 = 1.0619$ | $6.1	imes10^{-3}$ | **failed** |
| $m_2/m_1 = 1.1233$ | $2.7	imes10^{-3}$ | **failed** |
| $g/\overline{c} = 0.01$ | $6.9	imes10^{-4}$ | **failed** |
| $m_2/m_1 = 1.1778$ | $1.1	imes10^{-6}$ | uncontrollable |

The two groups are separated by only 18%, so this is not a bright line: $\mu$
above the threshold is not a promise of convergence — only $\mu$ below it is a
proof of infeasibility.

**The same question, asked as an energy.** (S2) is a yes/no question with a
distance attached. The reachability Gramian answers the quantitative one — not
*can* the actuators reach a direction, but *what does it cost* — and the mass
sweep records both at every point:

$$\mathbf W(T) = \int_0^T e^{\mathbf A s}\,\mathbf B\mathbf B^{\mathsf T}\,
e^{\mathbf A^{\mathsf T} s}\,\mathrm ds ,
\qquad
\lambda = \frac{\lambda_{\min}(\mathbf W)}{\lambda_{\max}(\mathbf W)} . \tag{S2′}$$

The states reachable from rest with control energy $\int_0^T\lVert u\rVert^2\mathrm dt \leq 1$
are the ellipsoid $\{x : x^{\mathsf T}\mathbf W^{-1}x \leq 1\}$, so reaching a
unit direction $v$ costs $1/(v^{\mathsf T}\mathbf W v)$ and the worst direction
costs $1/\lambda_{\min}(\mathbf W)$. A singular $\mathbf W$ is a direction no
amount of energy reaches — the same statement as $\mu = 0$. Dividing by
$\lambda_{\max}$ makes it the eccentricity of that ellipsoid: dimensionless, in
$[0,1]$, unchanged by rescaling $\mathbf B$ or the state units.

**Over one drive period, not over all time.** The infinite-horizon Gramian
solving $\mathbf A\mathbf W + \mathbf W\mathbf A^{\mathsf T} + \mathbf B\mathbf B^{\mathsf T} = 0$
is the more familiar object and the wrong one here. It needs a Hurwitz
$\mathbf A$, which these oscillators satisfy only barely — the shipped damping
puts $\mathrm{Re}\,\lambda \approx -2.5\times10^{-9}$ — and the resulting
$\mathbf W \sim 1/\gamma \sim 10^{8}$ reports how long the ringdown lasts rather
than how well the actuators reach. Halving $\gamma$ doubles it while changing
nothing about the actuation. The finite-horizon Gramian over one period asks
what the periodic problem itself asks. It is computed by Van Loan's identity —
one matrix exponential of $\begin{bmatrix}-\mathbf A & \mathbf B\mathbf B^{\mathsf T}\\ 0 & \mathbf A^{\mathsf T}\end{bmatrix}T$,
no quadrature error — in `GaussianModel.controllability_gramian`, with
`gramian_margin` returning $\lambda$.

**The two measures are one measure.** $\mu$ is linear in the perturbation that
destroys controllability and $\mathbf W$ is quadratic in it, so they are tied by
$\mu \propto \sqrt\lambda$ — measured on 400 mass ratios,

$$\mu = (0.216 \pm 0.031)\sqrt\lambda \quad(\text{one actuator}),
\qquad
\mu = (0.390 \pm 0.050)\sqrt\lambda \quad(\text{two}),$$

over $\lambda$ from $2.9\times10^{-1}$ down to $9.6\times10^{-7}$. The
proportionality is a statement about **one** system as its parameters move, and
the prefactor is set by the actuator geometry — so the scenarios have their own,
and pooling them fits a constant that describes none of them. Recording both
measures is therefore not independent evidence, and the constancy of the ratio
within a scenario is itself the check: where it drifts, one of the two is
reading its own noise floor rather than the physics.

Which makes each useful for a different job:

| | $\mu$ (S2) | $\lambda$ (S2′) |
|---|---|---|
| answers | is a mode unreachable? | what does the worst direction cost? |
| units | dimensionless distance to rank loss | dimensionless; $1/\lambda_{\min}$ is an energy |
| at $m_2/m_1 = 1.1778$ | $1.1\times10^{-6}$ | $2.5\times10^{-11}$ |
| resolution | linear — keeps its digits | quadratic — spends half of them |

The skip decision is taken on $\mu$ for the reason in the last row: at the
controllability zero it still reads a clean $10^{-6}$ where $\lambda$ is already
at $10^{-11}$, and a system one order worse would push $\lambda$ under what a
double-precision matrix exponential can resolve. $\lambda$ is what makes the
loss legible — at the worst single-actuator ratio, reaching the worst unit
direction within one period costs $1/\lambda_{\min}(\mathbf W) = 3.4\times10^{4}$
against $9.9\times10^{-2}$ at the most favourable ratio, a factor of $3\times10^5$
in energy.

Both freeze the modulation at one sample — by default the undriven system. A
periodically driven system can be controllable when every frozen system along
its orbit is not, so both are **conservative** for the problem actually solved:
they can report trouble the optimiser then works around, but they do not miss
trouble that is there.

### 5.5 A condition on the coordinates — purity in the ideal limit

Everything above assumes the normalised coordinates really are a symplectic
rescaling: that $\nu_{\mathrm{vac}} = 1/2$, that the noise strengths carry the
right factors, and that $\mathbf\Lambda$ satisfies
$\mathbf\Lambda^{\mathsf T}\mathbf J\mathbf\Lambda = \hbar\mathbf J$. If any of
that is off by a constant, the optimiser still solves *a* problem — just not this
one, and the error is invisible in the trajectories.

There is a sharp test. Send the system to its ideal limit: damping
$\gamma_k \to 0$, thermal noise $S_{\mathrm{th}} \to 0$, coupling $g \to 0$, and
detectors to the quantum limit,

$$\eta_k = \frac{\hbar^2 C_{mV,k}^2}{4 S_{ff,k} S_{nn,k}} = 1 . \tag{S3}$$

What remains is Hamiltonian evolution, which is symplectic, plus a measurement
that extracts exactly as much information as its back-action injects. Neither can
turn a pure state mixed, so for **any** modulation $\mathbf p(t)$,

$$\nu_k\big(\boldsymbol\Sigma(t)\big) = \nu_{\mathrm{vac}}
\quad\text{for every mode } k \text{ and every } t, \tag{S4}$$

where $\nu_k$ is taken on the $(x_k,p_k)$ block **without** the partial
transpose — this is purity, not entanglement.

For a single mode the condition behind (S4) is explicit. With
$\mathbf Q = q\,\mathbf e_p\mathbf e_p^{\mathsf T}$ and
$\mathbf S = s\,\mathbf e_x\mathbf e_x^{\mathsf T}$,

$$\frac{d}{dt}\det\boldsymbol\Sigma = \Sigma_{xx}\left(q - s\det\boldsymbol\Sigma\right),$$

which vanishes at $\det\boldsymbol\Sigma = \nu_{\mathrm{vac}}^2 = 1/4$ exactly
when $q = s/4$ — back-action balanced against information gain. That is (S3)
rewritten, and it is what the normalisation has to reproduce.

Note what (S4) does *not* say: $\boldsymbol\Sigma$ is far from constant. The
measurement squeezes it and the drive rotates it, by ~70% of the vacuum scale on
the shipped parameters. Only its symplectic spectrum is frozen, so the check
reports the excursion as well — a run that stood still would satisfy (S4) while
testing nothing.

`check_normalisation` runs this before each optimisation. On the shipped presets
the residual is $3\times10^{-9}$, pure RK4 truncation falling as $\Delta t^4$; a
5% error in the back-action scaling registers as $4\times 10^{-2}$. It needs the
normalised model: unnormalised, $\lVert\mathbf A\rVert$ exceeds the largest
$|\lambda(\mathbf A)|$ by $2\times10^{11}$, and no explicit integrator can follow
that — which is the reason the normalisation exists.

---

## 6. The problems, assembled

### Problem C — conditional entanglement

$$
\begin{aligned}
\min_{\mathbf p(\cdot),\,\mathbf V(\cdot),\,(T)} \quad & \Phi[\boldsymbol\Sigma,\mathbf V] + \frac{\gamma_4}{d}\bigl\langle|\mathbf p|^2\bigr\rangle\\
\text{s.t.}\quad & \text{E1, E3, E5}\\
& \text{I1, I3, I5, I6, (I8), (I9)}
\end{aligned}
$$

Notebook `01_conditional_entanglement.ipynb`.

### Problem U — unconditional entanglement

$$
\begin{aligned}
\min_{\mathbf p(\cdot),\,\mathbf K(\cdot),\,\mathbf V(\cdot),\,(T)} \quad & \Phi[\boldsymbol\Sigma + \boldsymbol\Xi,\mathbf V] + L\\
\text{s.t.}\quad & \text{E1, E2, E3, E4, E5}\\
& \text{I1, I2, I3, I4, I5, I6, I7, (I8), (I9)}\\
\text{checked}\quad & \text{P1, S1}
\end{aligned}
$$

Notebook `02_unconditional_entanglement.ipynb`. Fixing $\mathbf p(\cdot)$ and
optimising only $\mathbf K(\cdot)$ is the restricted version; the combined
problem is a relaxation of it and can only do better.

### Problem S — sweeps

Problem C or U solved independently at each point of a grid, with the three
control scenarios — conditional, unconditional with one actuator, unconditional
with two — swept over the *same* grid and stored in one archive so they can be
compared on a shared scale. Points failing their checks are recorded as `NaN`.

| grid | axes | notebook |
|---|---|---|
| modulation budget | $\max\lvert\nu\rvert$, $\max\lvert\xi\rvert$ | `03` |
| mass imbalance | $m_2/m_1$ | `04` |
| apparatus | $g/\overline{c}$, $\eta$ | `07` |

The last one holds the modulation budget fixed and sweeps the *hardware*
instead: the static coupling, quoted as a fraction of the mean spring constant
so the axis is preset-independent, against the detector efficiency (S3). Both
are physical constants and therefore NLP parameters, so the whole grid reuses
one compiled solver per scenario. Efficiency is realised by the imprecision that
produces it, $S_{nn} = \hbar^2C_{mV}^2/(4S_{ff}\eta)$, holding the back-action
fixed — the knob an experiment actually has. It moves the conditional state as
well as the feedback, since a better record is a better filter, and it cannot
exceed $1$: that bound is the detector's own uncertainty relation, not a
modelling choice.

Changing $g$ moves the normal modes, so $\Omega_0$ is recomputed at every point
and the horizon stays one period of the slowest mode. It also moves the
controllability margin (S2), so a single actuator can lose a mode at some
couplings and not others; those points are skipped rather than optimised.

### Problem T — three modes, a named bipartition

Problem U on a six-dimensional state, with three trap modulations
$\mathbf p = (\nu_1,\nu_2,\nu_3)$, no coupling modulation, three measurement
records and two feedback channels. Notebook `08`.

The objective is unchanged in form but not in meaning. With $n = 3$ there is no
"the" entanglement: $\boldsymbol\Theta$ has to name a bipartition, and (W) then
measures that split alone. The default is $1|23$, so $\boldsymbol\Theta$
transposes mode 1:

$$\boldsymbol\Theta_{1|23} = \operatorname{diag}(1,1,1,\,-1,1,1).$$

The other two splits are computed after the solve rather than assumed: a protocol
that maximises one can suppress another, and on the shipped chain it does —
$1|23 = +0.441$ against $3|12 = -0.023$ at the same operating point.

Two structural points carry over from §5.4 with sharper teeth.

*Two channels cannot span three force directions.* Some direction is always
unactuated. Which one depends on $\mathbf C_{NV}$, and if its column span happens
to be the span of two normal modes, the third is unreachable and $\mu = 0$
exactly. For the symmetric chain the modes are $(1,1,1)$, $(1,0,-1)$ and
$(1,-2,1)$, so the natural "common mode and gradient" choice is precisely the
degenerate one — and the two columns are perfectly independent, so a rank check
on $\mathbf C_{NV}$ does not catch it.

*(I8) is unavailable.* The closed-form uncertainty-relation constraint is written
for two modes. Here the only guard on $\nu_{\min}\geq\nu_{\mathrm{vac}}$ is grid
resolution, so it is checked after the solve and refined until it holds.

(I7) also grows: $\boldsymbol\Xi\succeq 0$ is **57** principal minors per stage
against 11 for two modes. It remains non-optional — without it the solver returns
matrices that are not covariances at all.

### Problem T* — a star of oscillators

Problem T with the chain replaced by a **star**: one centre sprung to every leaf
with the same $g$, each leaf sprung to nothing else. Notebook `08` runs the whole family
at once, $n = 2,\ldots,5$, with every physical parameter held equal but the
size -- at $n=2$ a star is simply a coupled pair, so the family joins
continuously onto Problem U. Only the traps are modulated, every position is measured, and the
default split is the centre against all the leaves.

The symmetry that defines the star also constrains the actuation. Permuting the
leaves is an exact symmetry, so the leaf-antisymmetric modes are $n-2$-fold
degenerate:

$$\omega(n=4) = (1,\ 1.072,\ 1.072,\ 1.265), \qquad
\omega(n=5) = (1,\ 1.072,\ 1.072,\ 1.072,\ 1.323).$$

By the rank form of (S2), a repeated eigenvalue of multiplicity $m$ needs at
least $m$ independent inputs — no alignment of fewer will do. Measured margins
for the shipped actuation patterns:

| channels | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| $n=3$ | $2.1\times10^{-2}$ | $1.6\times10^{-1}$ | | |
| $n=4$ | $4.5\times10^{-4}$ | $1.6\times10^{-2}$ | $1.4\times10^{-1}$ | |
| $n=5$ | $4.7\times10^{-17}$ | $2.4\times10^{-4}$ | $1.3\times10^{-2}$ | $1.2\times10^{-1}$ |

$n-1$ channels is the smallest count that clears the warning threshold at every
size, and is the default. The $4.7\times10^{-17}$ entry is the degeneracy stated
numerically: two inputs against three degenerate modes is uncontrollable exactly,
not approximately.

These are also the sizes at which the encoding of (I7) stops being a detail.
All principal minors would be 247 rows per stage at $n=4$ and **1013** at $n=5$;
the factor form is 36 and 55, and a cone-preserving integrator makes it 36 and 55
*in total*. See [`positive-definiteness.md`](positive-definiteness.md).

### Problem P — choosing the period

$$T^\star = \arg\max_{T\in\mathcal T}\ \mathcal E_{\mathcal N}\big(\text{solution of Problem C or U at fixed } T\big)$$

over a *grid* $\mathcal T$, one independent solve per point. Notebook
`00_choose_the_period.ipynb`; see §7.

---

## 7. The period as a decision variable

Making $T$ free is the natural thing to want, and it is genuinely delicate. Two
reasons:

1. **Resonance.** Parametric amplification of a mode at $\Omega$ wants the drive
   at $2\Omega$. With two normal modes $\Omega_\pm$ there are resonances at
   $\pi/\Omega_\pm$ and at the combination frequencies, so
   $\mathcal E_{\mathcal N}(T)$ is sharp and multi-modal. A gradient solver finds
   whichever lobe it starts in.
2. **Coupling.** $T$ multiplies *every* shooting defect, so it couples to all
   $N\cdot\dim x$ equality constraints at once.

Three things make it tractable, and all three are on by default.

**Scaling.** The variable is the dimensionless $s = T/T_{\text{nom}}$, starting
at $s = 1$, never $T$ itself. ($T$ is $2\pi$ in normalised units and
$\sim 3\times 10^{-5}$ in SI; IPOPT conditions its trust region on raw variable
values.)

**A narrow box** (I9), default $s\in[0.85, 1.15]$. Widening it does not find a
better optimum, it finds a *different lobe* — which is the scan's job.

**An optional anchor,** $\lambda(s-1)^2$ added to the objective, for when a
refinement becomes erratic.

Because the integrator already takes $\Delta t$ as an argument, a free period
needs no time-rescaling of the ODE: it enters only through

$$\Delta t = \frac{T_{\text{nom}}\,s}{N},$$

which is then used in every shooting defect and every quadrature weight.

**Recommended workflow.** Scan coarsely (notebook `00`) to see the landscape and
count the lobes, pick one, then set `OPTIMISE_PERIOD = True` with a narrow window
around it for a genuinely *local* refinement. `PeriodScan.resonance_width()`
reports how wide the chosen peak is: a narrow peak is a physical result — it says
the experiment would have to hold the drive period to that precision — not a
numerical nuisance.

---

## 7a. Solving it efficiently

The transcription is what costs, not the solve. On the 125-stage conditional
problem (1633 variables, 1252 constraints):

| stage | time |
|---|---|
| relaxing the initial guess | 0.14 s |
| transcribing the NLP (symbolic) | 0.01 s |
| `casadi.nlpsol` construction | **1.65 s** |
| IPOPT itself | 0.16 s |

A sweep that rebuilds per point therefore spends ~95% of its time compiling the
same problem repeatedly. Three consequences shape the design:

**Everything that varies across a sweep is a parameter or a solve-time
argument.** The physical constants $\mathbf c$ and the nominal period
$T_{	ext{nom}}$ enter as the NLP parameter vector

$$\mathbf p_{	ext{NLP}} = (\mathbf c,\ T_{	ext{nom}}) \in \mathbb R^{n_{\mathrm{phys}}+1},$$

so a mass sweep and a period scan both reuse one compiled solver. The box bounds
$\mathbf p^{\max}$ live in $	exttt{lbx}/	exttt{ubx}$ and the starting point
in $	exttt{x0}$, which are arguments to the solver call — so a
modulation-depth sweep needs no rebuild either. Measured: **2.3×** on a mass
sweep, and the saving grows with the number of points.

**`expand` pays for itself only under reuse.** Expanding the MX graph to SX costs
~1.6 s once but makes each solve 0.58 s instead of 2.1 s. For a single solve it
is a wash; across a sweep it dominates.

**Not every knob helps.** `hessian_approximation = "limited-memory"` looks
attractive for a problem this size and is a trap here: the exact Hessian is
sparse and cheap, and L-BFGS turned a 38-iteration solve into 800 without
converging. `mu_strategy = "adaptive"` is a genuine ~20% win and is the default.
`jit` needs a C toolchain and rarely repays its compile time. The largest
remaining win would be an HSL linear solver (`ma27`/`ma57`) in place of MUMPS,
which needs a separately licensed library.

**Warm starting is not free.** Seeding a solve with the previous point's primal
*and* dual variables helps only when the two problems are genuinely close.
IPOPT's "very good starting point" settings ($	exttt{bound\_push} = 10^{-8}$)
assume the *same* problem; across a sweep the previous solution belongs to a
neighbouring one, and pinning the iterate to its bounds drives the solver into
restoration. Measured on the three-scenario mass sweep: with aggressive warm
starting, 5 of 7 two-actuator points failed with
`Maximum_Iterations_Exceeded`/`Restoration_Failed`, and the single-actuator
points that *did* converge landed on worse local optima
($\mathcal E_{\mathcal N} = -0.0099$ warm against $+0.0122$ fresh at
$m_2/m_1 = 1$). The same points solve in 313 iterations from a cold start.

So `warm_start` uses the moderate push values ($10^{-4}$), and the sweep
notebooks default it **off**. Turn it on for fine grids, where consecutive
points really are close, and check the results move the way you expect.

Loosening `tol` from IPOPT's $10^{-8}$ to $10^{-6}$ is a safer lever: it cut that
same solve from 313 to 145 iterations with the entanglement unchanged in the
fourth decimal.

---

## 8. Discretisation

Direct multiple shooting on a uniform grid $t_k = k\,\Delta t$,
$\Delta t = T/N$, with $\mathbf p$ and $\mathbf K$ piecewise constant on each
interval (zero-order hold) and the state propagated by a fixed-step Runge–Kutta
step $F$.

| continuous | discrete | rows |
|---|---|---|
| E1, E2 | $F(x_k, \mathbf p_k, \mathbf K_k, \Delta t) - x_{k+1} = 0,\ k = 0\ldots N-2$ | $(N-1)\dim x$ |
| E3, E4 | $F(x_{N-1}, \mathbf p_{N-1}, \mathbf K_{N-1}, \Delta t) - x_0 = 0$ | $\dim x$ |
| E5 | $\left(\mathbf V_k^{\mathsf T}\mathbf J\mathbf V_k - \mathbf J_1\right)_{01} = 0$ | 1 per witness |
| I1–I5, I9 | box bounds on variables | — |
| I6 | $\operatorname{tr}(\mathbf V_k^{\mathsf T}\boldsymbol\Theta\boldsymbol\Sigma_{\star,k}\boldsymbol\Theta\mathbf V_k)\geq 0$ | 1 per witness |
| I7 | all principal minors of $\boldsymbol\Xi_k \geq 0$ | 11 per stage ($n=2$) |
| I8 | the two polynomial residuals, per physical block | 2–4 per stage |
| $\frac1T\int_0^T\!(\cdot)\,dt$ | $\frac1N\sum_k (\cdot)$ | — |
| $\frac{d}{d(t/T)}$ | $N\,(\cdot_k - \cdot_{k-1})$ | — |
| $\dot{\mathbf K}$ | $(\mathbf K_k - \mathbf K_{k-1})/\Delta t$, wrapping at $k = 0$ | — |

Decision variables: per stage $x_k$ ($10$ or $20$), $\mathbf K_k$
($n_{\mathrm c}\cdot 2n$), $\mathbf p_k$ ($n_{\mathrm p}$), and $\mathbf V_k$
($4n$) when the witness is per-stage; one trailing $\mathbf V$ when it is
terminal; one scalar $s$ when the period is free.

The zero-order hold caps the *overall* accuracy at first order in $\Delta t$
whenever the input varies, whatever the Runge–Kutta order — refine the grid
rather than the scheme.

---

## 9. Where each item lives in the code

| item | code |
|---|---|
| D1, D2 | `entopt.riccati.conditional_ode`, `unconditional_ode` |
| $\mathbf A,\mathbf B,\mathbf C,\mathbf G,\mathbf R$ | `entopt.models.CoupledOscillatorPair` |
| $\mathcal E_{\mathcal N}$, $\tilde\nu$ | `entopt.gaussian.logarithmic_negativity`, `symplectic_eigenvalues` |
| $\Phi$ (W) | `PeriodicEntanglementProblem.build`, `_covariance` |
| $L_{\text{scalar}}$, $L_{\text{quad}}$ | `CostWeights`, `QuadraticCostWeights`, `_regularisation` |
| $\mathbf M = \dot{\mathbf K} + \mathbf K(\mathbf A - \mathbf B\mathbf K)$ | `ControlRateMode`, `_control_rate_matrix` |
| E1–E4 | `build`, shooting-defect loop |
| E5 | `build`, `add_witness` |
| I1, I2 | `_covariance_bounds`, `ExcessNoiseBounds` |
| I3, I4, I5 | `ModulationBounds`, `GainBounds`, `witness_bound` |
| I6 | `enforce_physical_cost` |
| I7 | `enforce_excess_psd`, `PsdEncoding`, `_principal_minor_residuals` |
| I8 | `enforce_uncertainty_relation`, `_uncertainty_residuals` |
| I9, free $T$ | `optimise_period`, `PeriodBounds` |
| $\gamma_4$ | `modulation` on either weights object |
| solver reuse | `PeriodicEntanglementProblem.parameter_values`, `set_modulation_bounds`, `set_initial_guess`, `attempt_solve` |
| P1 | `PeriodicSolution.entanglement_monotonicity_violation` |
| S1 | `PeriodicSolution.floquet_spectral_radius`, `entopt.control.closed_loop_monodromy` |
| S2 | `GaussianModel.mode_controllability`, `controllability_margin` |
| S3, S4 | `check_normalisation`, `CoupledOscillatorParameters.ideal_limit`, `measurement_efficiency` |
| Problem P | `entopt.scan_period`, `PeriodScan` |
| reachability | `entopt.verify_limit_cycle` |
| all checks | `PeriodicSolution.check` |

---

## 10. What a trustworthy solution satisfies

`PeriodicSolution.check()` returns an empty list only if all of:

1. IPOPT converged, rather than stopping at its iteration limit;
2. the witness is not pinned to I5, so the objective really equals $2\tilde\nu_{\min}$;
3. the objective agrees with a direct eigenvalue computation;
4. every stage is a valid covariance matrix;
5. $\nu_{\min}(\boldsymbol\Sigma)\geq\nu_{\mathrm{vac}}$ and $\nu_{\min}(\boldsymbol\Sigma_{\mathrm u})\geq\nu_{\mathrm{vac}}$;
6. $\boldsymbol\Xi\succeq 0$;
7. $\mathcal E_{\mathcal N}(\boldsymbol\Sigma_{\mathrm u})\leq\mathcal E_{\mathcal N}(\boldsymbol\Sigma)$ pointwise — (P1);
8. $\rho(\boldsymbol\Phi(T,0)) < 1$ — (S1);
9. the period, if free, did not run into its box (I9).

`verify_limit_cycle` then confirms separately that starting from the algebraic
steady state and switching the protocol on actually converges to the orbit.

Two checks come *before* any of that, because they are about the model rather
than the solution.  The normalisation has to reproduce the vacuum exactly (S4),
or every number above is measured against the wrong scale -- `check_normalisation`
settles it in a second, and every notebook runs it.  And if $\mu \approx 0$ (S2) the unconditional problem has no bounded
solution to find, and `check()` never gets the chance to say so. Read the
controllability margin before reading a non-convergence as a solver failure.

Two resolutions should always be compared before a number is believed. With
`substeps > 1` the residual distance reported by `verify_limit_cycle` *is* the
transcription error — how far the shooting map's fixed point sits from the true
continuous limit cycle.
