# Keeping a covariance a covariance

Every state in this project is a covariance matrix, and a covariance matrix is
positive semidefinite. That is not a modelling nicety: it is what makes
$\boldsymbol\Xi$ a spread rather than a credit, and it is the single hypothesis
behind (P1), the bound that says discarding a measurement record cannot create
entanglement.

The trouble is that $\boldsymbol\Xi \succeq 0$ is a **conic** condition and a
nonlinear program only speaks in smooth scalar inequalities. Every way of
translating one into the other costs something, and the interesting question is
what.

This document records what was tried, what broke, and what the numbers were. The
short version is in the table at the end.

> Related: [`optimisation-problem.md`](optimisation-problem.md) states the
> constraint as **(I7)** and lists where it lives in the code.

---

## 1. Why this is hard

$\mathbb S^n_+$, the cone of positive semidefinite matrices, is convex but not
polyhedral. Its boundary is where eigenvalues touch zero, and eigenvalues are not
differentiable functions of the matrix at a degeneracy. So the three obvious
routes each fail differently:

* **Constrain the eigenvalues.** $\lambda_{\min}(\boldsymbol\Xi)\geq 0$ is exactly
  right and is not differentiable where the minimum is attained twice — which is
  precisely where the optimiser wants to sit.
* **Constrain determinants.** Smooth and polynomial, but a determinant is a
  *product* of eigenvalues, so its scale bears no fixed relation to theirs. §3 is
  about what that costs.
* **Use a conic solver.** Correct, and unavailable: the rest of the problem is
  non-convex — a Riccati flow, a bilinear feedback term, a period that
  multiplies every defect. IPOPT is the right tool for the problem as a whole,
  and it does not know about cones.

---

## 2. Leading minors — wrong, and it showed

Sylvester's criterion says a symmetric matrix is positive **definite** iff its
$n$ *leading* principal minors are positive. It is tempting because it is only
$n$ constraints.

It does not characterise positive **semi**definiteness, and the counterexample is
two-dimensional:

$$\mathbf X = \begin{pmatrix} 0 & 0\\ 0 & -1\end{pmatrix},
\qquad \Delta_1 = 0,\quad \Delta_2 = 0 .$$

Both leading minors are $\geq 0$ and $\mathbf X$ has an eigenvalue of $-1$. The
gap is not exotic: it opens exactly on the boundary of the cone, where a
minimiser under pressure will go.

This was not a hypothetical here. An early version constrained the *leading*
minors of $\boldsymbol\Sigma$ and the solver drove $\boldsymbol\Sigma$ singular,
walking into the blind spot rather than around it. An optimiser is an adversary
for any constraint that is merely usually right.

---

## 3. All principal minors — right, and exponential

A symmetric matrix is positive semidefinite iff **every** principal minor is
non-negative — all $2^n - 1$ of them, not just the leading ones. Skipping the
$1\times1$ minors, which are the diagonal entries the box bounds already pin,
leaves $2^n - n - 1$ constraints.

That is exact. It is also the encoding this project used up to now, and it has
two costs.

### 3.1 The count, and the size of each row

Measured symbolic expression size for the whole encoding of an $n\times n$ block:

| $n$ | modes | rows | expression nodes |
|---|---|---|---|
| 4 | 2 | 11 | 153 |
| 6 | 3 | 57 | 5 205 |
| 8 | 4 | 247 | 297 409 |

Two separate explosions compound. The number of minors is exponential in $n$, and
each minor is a determinant of degree up to $n$ — the $6\times6$ determinant alone
is a 720-term Laplace expansion. At four modes, merely *constructing* the
symbolic rows took 6.8 s before IPOPT had seen anything.

Reducing the count alone does not help. Constraining only the leading minors —
setting aside that it is the wrong condition — cuts 57 rows to 5 but only 5 205
nodes to 2 395, because the full $n\times n$ determinant survives in both. The
row count is not what is expensive.

### 3.2 The tolerance mismatch, which is worse

Even with an exact encoding, a solver satisfies constraints only to its own
tolerance. IPOPT's default `constr_viol_tol` is $10^{-4}$, and the constraint
here is a *determinant*.

A determinant of a $k\times k$ block has the units of a variance to the $k$-th
power. A residual of $-10^{-4}$ on a $4\times4$ minor therefore says nothing
directly about how negative any eigenvalue is; the two are related by the other
eigenvalues, which the constraint does not see. On these problems that slack
turned out to be worth a genuinely negative eigenvalue:

| | min eig $\boldsymbol\Xi$, all minors |
|---|---|
| 2 modes, 40 steps | $-3.96\times10^{-5}$ |
| 3 modes, 40 steps | $-4.30\times10^{-4}$ |

The second failed the post-solve check outright. Tightening IPOPT's `tol` from
$10^{-6}$ to $10^{-8}$ left the violation *bit-identical*, which is the signature
of a scaling problem rather than a convergence one.

So the exact encoding is exact only in the limit of exact arithmetic. Nothing in
it prevents a small violation, and a small violation of a determinant is not a
small violation of the physics.

---

## 4. What does not work

Worth recording, because each is the natural next idea.

**The variational trick.** The objective already uses Williamson's variational
form (W): $2\tilde\nu_{\min} = \min_{\mathbf V}\operatorname{tr}(\cdots)$, with
$\mathbf V$ promoted to a decision variable. The same move on
$\lambda_{\min}(\boldsymbol\Xi) = \min_{|\mathbf v| = 1}\mathbf v^{\mathsf T}\boldsymbol\Xi\mathbf v$
does **not** work. In (W) both minimisations point the same way, so letting the
optimiser choose $\mathbf V$ computes the eigenvalue. As a constraint,
$\mathbf v^{\mathsf T}\boldsymbol\Xi\mathbf v \geq 0$ with $\mathbf v$ free is a
*relaxation*: the optimiser picks the $\mathbf v$ that satisfies it, not the one
that tests it. It would need a minimax, which IPOPT does not do.

**Diagonal dominance.** A diagonally dominant matrix with non-negative diagonal is
positive semidefinite, and dominance is nearly linear. But it is *sufficient, not
necessary* — an inner approximation of the cone. It would forbid legitimate
squeezed states, and the whole point of the optimisation is to find states near
the boundary.

**Spectral shift.** Constraining $\boldsymbol\Xi \succeq \epsilon\mathbb 1$ makes
the condition strict and well posed, but by the same determinant encoding, so it
inherits every problem in §3.

---

## 5. The factor form, which is what we use

Carry a lower-triangular $\mathbf L$ as extra decision variables at each stage and
impose

$$\boldsymbol\Xi = \mathbf L\mathbf L^{\mathsf T},
\qquad L_{kk} \geq \epsilon . \tag{I7}$$

Any $\mathbf L\mathbf L^{\mathsf T}$ is positive semidefinite for *any*
$\mathbf L$. Membership of the cone stops being something the solver is tested on
and becomes something it cannot avoid. Only the lower triangle of the residual is
imposed — the residual of a symmetric difference is symmetric, so imposing all
$n^2$ entries would duplicate rows and leave the constraint Jacobian rank
deficient.

**Size.** $n(n+1)/2$ rows, each **quadratic**:

| $n$ | modes | rows | nodes | versus all minors |
|---|---|---|---|---|
| 4 | 2 | 10 | 60 | $2.6\times$ smaller |
| 6 | 3 | 21 | 154 | $34\times$ |
| 8 | 4 | 36 | 312 | $953\times$ |

Cubic growth instead of exponential, and degree 2 instead of degree $n$ — which
is what a Newton-type solver's Hessian actually feels.

**Measured, same problems and same guesses:**

| | build | solve | rows | iterations | $\mathcal E_{\mathcal N}$ | min eig $\boldsymbol\Xi$ |
|---|---|---|---|---|---|---|
| 2 modes, minors | 0.23 s | 4.67 s | 1242 | 126 | $+0.090843$ | $-3.96\times10^{-5}$ |
| 2 modes, factor | 0.05 s | 3.36 s | 1202 | 70 | $+0.090593$ | $+4.8\times10^{-12}$ |
| 3 modes, minors | 7.17 s | 29.52 s | 3962 | 120 | $+0.444499$ | $-4.30\times10^{-4}$ |
| 3 modes, factor | 0.06 s | 17.78 s | 2522 | 113 | $+0.442834$ | $+2.4\times10^{-12}$ |

The objectives agree to $2.5\times10^{-4}$ and $1.7\times10^{-3}$: it is a
re-writing of the same feasible set, not a different problem. They do not agree
*exactly*, and cannot — the problem is non-convex, and two encodings of one
feasible set reach different local optima.

The package default is `PsdEncoding.CHOLESKY`, and every notebook that
constrains $\boldsymbol\Xi$ exposes it as `PSD_ENCODING`. Setting it to
`"minors"` restores the previous encoding exactly, which is the way to reproduce
a number recorded before the change — the two agree to about $10^{-3}$, not to
machine precision, for the reason above.

### 5.1 What it costs

*More variables.* $n(n+1)/2$ per stage — 1648 against 1248 total for a 40-step
two-mode problem. A good trade against 57 dense degree-6 rows, but not free.

*Uniqueness needs a floor.* $\mathbf L$ and $-\mathbf L$ give the same
$\boldsymbol\Xi$, and more generally $\mathbf L\mathbf Q$ for any orthogonal
$\mathbf Q$. Restricting to lower-triangular with a positive diagonal makes the
factor unique — for $\boldsymbol\Xi \succ 0$ — which is what $L_{kk}\geq\epsilon$
is for. Its job is to remove a degeneracy, **not** to impose a physical margin,
so it is left at $10^{-9}$: with $\det\boldsymbol\Xi = \prod L_{kk}^2$, that is a
determinant floor of $10^{-108}$ at three modes, i.e. nothing.

*It excludes exactly-singular $\boldsymbol\Xi$.* Strictly, (I7) with a positive
floor is $\boldsymbol\Xi \succ 0$. Where $\boldsymbol\Xi$ is genuinely singular
the factorisation is not unique and the constraint Jacobian loses rank. In
practice the measured minimum eigenvalue sits at $10^{-12}$ — the solver goes to
the boundary and stops there, which is the correct behaviour.

### 5.2 The guess has to be factorable

A starting point now needs an $\mathbf L$, so the relaxation's
$\boldsymbol\Xi$ has to be factorable. Two cases arise and are treated
differently on purpose:

* **Round-off negative, or exactly zero.** A discretised orbit can sit a
  round-off below the cone, and the settling relaxation can hand over
  $\boldsymbol\Xi = 0$. Both are lifted by the smallest shift that factors. A
  guess is only a starting point; the solver will move it.
* **Substantially indefinite.** Refused. Shifting would succeed numerically and
  produce a starting point unrelated to the state that was asked for, which is
  worse than failing.

The threshold is relative: $\lambda_{\min} < -10^{-8}\lVert\boldsymbol\Xi\rVert$
is refused. This caught something real on its first run — at the
near-uncontrollable operating point $m_2/m_1 = 1.1233$ the relaxation returns
$\boldsymbol\Xi$ with $\lambda_{\min} = -39.6$ against a scale of $24$. That guess
was never a state. The minor encoding had been accepting it silently.

---

### 5.2b How many stages need it?

(I7) is imposed at every stage by default, which is $N$ times more rows than the
matrix itself needs. Two cheaper choices exist, and they rest on different
arguments -- `psd_stages`:

`all`
  Every stage. The only setting that needs no argument at all.

`objective`
  Only the stages the objective reads: one for a terminal witness, all of them
  for a per-stage one. The wager is that the *flow* keeps the rest inside the
  cone, which it does exactly, and that an explicit step inherits that to within
  its truncation error.

`first`
  Stage 0 alone. Sound when the integrator preserves the cone (§7), because the
  shooting defects then carry $\boldsymbol\Xi_0\succeq 0$ to every other stage
  at any feasible point. With an explicit step it is the same wager as
  `objective`, made over a whole period rather than one stage.

The wager is worth testing rather than assuming, because the optimiser is not a
passive integrator: where a stage is unconstrained it has both the freedom, via
$\mathbf K$, and the incentive -- entanglement is cheaper with negative noise --
to go looking.

**Measured.** Solved with `objective`, then the minimum eigenvalue of
$\boldsymbol\Xi$ taken over *every* stage, including the ones nothing
constrained:

| | steps | 40 | 60 | 80 | 125 |
|---|---|---|---|---|---|
| 2 modes | rk2 | $-8.7	imes10^{2}$ | $-4.1	imes10^{4}$ | $-1.4	imes10^{3}$ | $-1.9	imes10^{3}$ |
| 2 modes | rk4 | $-2.0	imes10^{2}$ | $-4.2	imes10^{2}$ | $+2.8	imes10^{-4}$ | $+1.5	imes10^{-4}$ |
| 3 modes | rk2 | $-3.3	imes10^{3}$ | $-3.3	imes10^{3}$ | $+5.6	imes10^{-4}$ | $+3.8	imes10^{-4}$ |
| 3 modes | rk4 | $-1.7	imes10^{2}$ | $+4.1	imes10^{-4}$ | $+3.3	imes10^{-4}$ | $+2.2	imes10^{-4}$ |

So the answer is *yes, above a threshold*, and the threshold moves with the
integrator and the problem: rk4 needs 80 steps at two modes and 60 at three; rk2
needs 80 at three modes and had not succeeded by 125 at two.

Above the threshold the saving is free in the strictest sense -- the objective
agrees to six decimals and the minimum eigenvalue matches to the digit, for about
a third fewer rows (5273 against 7877 at three modes, 125 steps).

Below it, nothing is subtle. The eigenvalue does not drift a little; it reaches
$-10^{4}$, the solve exhausts its iteration limit, and the result is not a
covariance matrix at all -- `logarithmic_negativity` refuses it. That is the
optimiser exploiting an unguarded region, not an integrator accumulating error,
and it is the same mechanism that produced the $-1.3$ eigenvalue when only the
diagonal was bounded.

The failure being loud is the one comforting part: `check()` catches it, so this
cannot quietly corrupt a sweep. The safe way to use `objective` is therefore to
solve one representative point both ways, confirm they agree, and only then
spend the saving -- or to use a cone-preserving integrator (§7), where `first`
needs no such argument.

### 5.3 Why not make the factor the state?

The obvious next step is to stop carrying $\boldsymbol\Xi$ at all: let
$\mathbf L$ *be* the state and write the dynamics in square-root form. The
project already does exactly that for $\boldsymbol\Sigma$ --
`OdeType.CONDITIONAL_SQRT` -- so the machinery exists.

Differentiating $\boldsymbol\Xi = \mathbf L\mathbf L^{\mathsf T}$ gives

$$\dot{\mathbf L} = \mathbf F\mathbf L
+ 	frac12\,\mathbf S\,\mathbf L^{-\mathsf T}
+ \mathbf L\boldsymbol\Omega,
\qquad \boldsymbol\Omega^{\mathsf T} = -\boldsymbol\Omega . 	ag{5.1}$$

Two things in that equation decide the matter.

**The inverse is unavoidable.** The source enters $\boldsymbol\Xi$ additively
but $\mathbf L$ quadratically, so it has to be *divided* by the factor. This is
not an artefact of the derivation; the same $\mathbf L^{-1}\mathbf G\mathbf
G^{\mathsf T}\mathbf L^{-\mathsf T}$ term sits in `_sqrt_derivative` today.
Whether that is harmless depends entirely on how close to the boundary the state
lives, and the two blocks of this problem differ completely:

| on a converged orbit | min eigenvalue | condition number |
|---|---|---|
| $\boldsymbol\Sigma$ | $3.29	imes10^{-1}$ | $7.1$ |
| $\boldsymbol\Xi$ | $9.8	imes10^{-12}$ | $4.5	imes10^{11}$ |

Process noise holds $\boldsymbol\Sigma$ in the interior, so its factor inverts
harmlessly. $\boldsymbol\Xi$ sits *on* the boundary, where $\mathbf L^{-1}$
carries entries around $3	imes10^{5}$ and the derivative the NLP needs scales
like $\mathbf L^{-2}$, so around $10^{11}$.

That is structural, not bad luck. The driving term
$\boldsymbol\Sigma\mathbf C^{\mathsf T}\mathbf R^{-1}\mathbf C\boldsymbol\Sigma$
has rank equal to the number of measurement records -- 2 of 4 for two modes, 3 of
6 for three -- so the conditional mean is only kicked in the directions actually
measured; and the regularisation is *minimising* $\operatorname{tr}(\mathbf
Q_{\mathrm c}\boldsymbol\Xi)$, so the optimiser presses $\boldsymbol\Xi$ down
until the cone stops it.

**The gauge has to be fixed.** $\boldsymbol\Omega$ is free because
$\mathbf L$ and $\mathbf L\mathbf Q$ describe the same state for any orthogonal
$\mathbf Q$. Left unfixed that is an exact symmetry of the flow *and* of the
periodicity constraint, i.e. a $15$-dimensional manifold of equivalent solutions
at three modes and a rank-deficient KKT system. Requiring $\mathbf L$ lower
triangular removes it -- that is what `_lower_triangular_half_diagonal` is -- at
the price of more divisions.

So the hybrid of §5 is not a compromise for want of a better idea. It avoids the
inverse specifically: the *dynamics* still act on $\boldsymbol\Xi$, where no
inverse appears anywhere, and $\mathbf L$ only has to **exist**, never to be
differentiated through a flow.

The version of the idea that does work avoids (5.1) altogether by never writing a
differential equation for $\mathbf L$ -- see §7.

## 6. The related constraint: the uncertainty relation

(I8), $\nu_{\min}(\boldsymbol\Sigma)\geq\nu_{\mathrm{vac}}$, is the same class of
problem — a spectral condition needing a polynomial encoding — and is *not*
solved by the factor form, because it is not a cone membership. For two modes
there is a closed form in the two invariants
$\Delta = \sum\det(\text{blocks})$ and $\det\boldsymbol\Sigma$; for three modes
there is no such convenient pair, so `enforce_uncertainty_relation` rejects
$n \neq 2$ and the only guard is grid resolution.

That shows in practice: the three-mode notebook reports
$\nu_{\min} = 0.499978$ against a vacuum of $0.5$ at 60 steps. It is a
discretisation artefact — the exact Riccati flow preserves the relation — which is
exactly the situation §7 is about.

---

## 7. What is left: fix the integrator, not the constraint

Every violation described above is a **discretisation** artefact. The continuous
flow already preserves everything:

$$\dot{\boldsymbol\Xi} = \mathbf F\boldsymbol\Xi + \boldsymbol\Xi\mathbf F^{\mathsf T} + \mathbf S,
\qquad \mathbf S = \boldsymbol\Sigma\mathbf C^{\mathsf T}\mathbf R^{-1}\mathbf C\boldsymbol\Sigma \succeq 0,$$

so $\boldsymbol\Xi(0)\succeq 0 \Rightarrow \boldsymbol\Xi(t)\succeq 0$ for all
$t$. An explicit Runge–Kutta step does not know that and steps outside a cone the
true dynamics never leave. The factor form of §5 stops such a point being
*recorded* as the answer; it does not stop the step.

The structural fix is an integrator that cannot leave. Over one step with
$\mathbf F$ and $\mathbf S$ frozen the exact update is

$$\boldsymbol\Xi^+ = \boldsymbol\Phi\,\boldsymbol\Xi\,\boldsymbol\Phi^{\mathsf T}
+ \int_0^h e^{\mathbf F s}\,\mathbf S\,e^{\mathbf F^{\mathsf T} s}\,ds,
\qquad \boldsymbol\Phi = e^{\mathbf F h}. \tag{7.1}$$

The first term is a **congruence**, and a congruence maps
$\mathbb S^n_+$ into itself. The second is an integral of positive semidefinite
matrices. Both are in the cone, so their sum is.

The important part is that this survives approximation. Replace $\boldsymbol\Phi$
by *any* approximation $\hat{\boldsymbol\Phi}$ — a truncated series, an RK
propagator — and $\hat{\boldsymbol\Phi}\boldsymbol\Xi\hat{\boldsymbol\Phi}^{\mathsf T}$
is still a congruence, hence still in the cone. Replace the integral by any
quadrature with **positive weights**,
$\sum_j w_j\,\hat{\boldsymbol\Phi}_j\mathbf S\hat{\boldsymbol\Phi}_j^{\mathsf T}$
with $w_j > 0$, and it is still a sum of positive semidefinite terms. So
cone preservation is *unconditional in the accuracy*: it comes from the algebraic
form of the update, not from how well it approximates the flow. Fourth order is
available with positive weights — two-point Gauss–Legendre — so accuracy need not
be sacrificed for it.

Optionally the same update can be run on a factor directly, $\mathbf L^+$ from a
QR of $[\hat{\boldsymbol\Phi}\mathbf L,\ \sqrt{w_j}\,\hat{\boldsymbol\Phi}_j\mathbf G]$
— the array form familiar from square-root Kalman filtering, which additionally
halves the condition number exponent, $\kappa(\mathbf L) = \sqrt{\kappa(\boldsymbol\Xi)}$.

### 7.1 Measured

Prototyped and tested against RK4 on the excess-noise flow. Three questions, in
the order that decides them.

**Does it stay in the cone?** Started rank deficient — which is where the optimum
actually is, §5.3 — and propagated over one period with $\boldsymbol\Sigma(t)$
and $\mathbf K(t)$ taken from a converged orbit:

| steps per period | RK4, min eig | congruence, min eig |
|---|---|---|
| 20 | $-3.21\times10^{-1}$ | $+3.9\times10^{-17}$ |
| 40 | $-1.53\times10^{-2}$ | $+3.9\times10^{-17}$ |
| 80 | $+3.9\times10^{-17}$ | $+3.9\times10^{-17}$ |

RK4 leaves the cone badly at the resolutions the sweeps actually use. The
congruence update never leaves it, at any resolution — as promised, this is
algebra rather than accuracy.

**Is it as accurate?** With frozen coefficients, against the exact Van Loan
solution, so this measures the scheme and not the sampling:

| steps | RK4 | order | congruence(4) | order | congruence(2) | order |
|---|---|---|---|---|---|---|
| 40 | $1.21\times10^{-4}$ | 3.97 | $1.90\times10^{-5}$ | 4.22 | $8.77\times10^{-3}$ | 2.34 |
| 80 | $7.60\times10^{-6}$ | 4.00 | $1.15\times10^{-6}$ | 4.04 | $2.08\times10^{-3}$ | 2.08 |
| 160 | $4.75\times10^{-7}$ | 4.00 | $7.19\times10^{-8}$ | 4.00 | $5.20\times10^{-4}$ | 2.00 |

Fourth order, and $6.6\times$ more accurate than RK4 at the same step count. It is
not a trade of accuracy for structure. The propagator truncation sets the order,
so the series has to be carried to fourth: a second-order $\hat{\boldsymbol\Phi}$
gives a second-order scheme, as the last column shows.

**Can CasADi differentiate it?** Yes, including the QR array form:

| one step | expression nodes | Jacobian nodes |
|---|---|---|
| RK4 | 1 287 | 23 625 |
| congruence(2) | 1 334 | 12 822 |
| congruence(4) | 2 296 | 29 818 |
| QR array form | 2 374 | 31 536 |

As implemented, inside the full transcription and after two rounds of tuning --
the powers of $\mathbf F h$ shared across the step's three propagators, and
$\boldsymbol\Sigma$ at the quadrature nodes taken from a cubic Hermite
interpolant of the one RK4 pass rather than re-integrated to each node:

| 3 modes, 40 steps | rows | iterations | ms/iteration | solve | min eig $\boldsymbol\Xi$ |
|---|---|---|---|---|---|
| rk4 | 2522 | 113 | 169 | 19.1 s | $+2.4	imes10^{-12}$ |
| congruence | **1703** | **47** | 461 | 21.7 s | $+3.3	imes10^{-4}$ |

A third fewer rows and 2.4x fewer iterations, at 2.7x the cost per iteration --
so 13% slower overall at three modes, down from 68% before tuning. The
per-iteration cost is structural: the congruence needs several $n	imes n$
products where RK4's Lyapunov right-hand side needs one. The row count, by
contrast, no longer grows with $N$ at all, so the balance keeps shifting in its
favour as the grid or the mode count grows.

The fourth-order congruence costs 26% more Jacobian than RK4 for $6.6\times$ the
accuracy. The QR form — carrying $\mathbf L$ itself, triangularised each step —
builds and differentiates without complaint, which was the open feasibility
question.

**And the constraint nearly disappears.** This is worth the most. In direct
multiple shooting each $\boldsymbol\Xi_k$ is a free variable tied to its
neighbour by a defect $\mathbf x_{k+1} = \mathbf F(\mathbf x_k)$. If $\mathbf F$
preserves the cone then at any *feasible* point $\boldsymbol\Xi_0\succeq 0$
implies $\boldsymbol\Xi_k\succeq 0$ for every $k$, by induction along the
defects. So (I7) need only be imposed on **one stage** instead of all $N$ — 21
rows instead of $125\times21$ on a typical run.

### 7.2 What else it would buy

* **PSD holds between stages, not only at them.** The constraints of §5 say
  nothing about the trajectory *within* a step; a congruence update does, and the
  first table above shows RK4 genuinely leaving.
* **Better conditioning**, if the factored array form is used:
  $\kappa(\mathbf L) = \sqrt{\kappa(\boldsymbol\Xi)}$, against the measured
  $\kappa(\boldsymbol\Xi) = 4.5\times10^{11}$.
* **The same argument covers $\boldsymbol\Sigma$**, with more work. The Riccati
  flow is not linear, but it linearises through the matrix fraction
  $\boldsymbol\Sigma = \mathbf X\mathbf Y^{-1}$ with
  $$\frac{d}{dt}\begin{pmatrix}\mathbf X\\ \mathbf Y\end{pmatrix}
  = \begin{pmatrix}\mathbf A & \mathbf Q\\ \mathbf S & -\mathbf A^{\mathsf T}\end{pmatrix}
  \begin{pmatrix}\mathbf X\\ \mathbf Y\end{pmatrix},$$
  whose coefficient matrix is Hamiltonian. A symplectic step keeps the propagator
  in $Sp(2n)$, and with it the uncertainty relation of §6 — currently unguarded
  at three modes.

### 7.3 What it would cost

* **A new integrator, not a new constraint.** `make_step_integrator` serves every
  ODE type through one interface; this needs a variant that knows
  $\boldsymbol\Xi$'s block is Lyapunov and treats it differently from the Riccati
  block beside it. It touches every shooting defect.
* **Results move.** A different discretisation is a different NLP. Every recorded
  number would need re-running and the grid-convergence study redone.
* **The matrix-fraction form for $\boldsymbol\Sigma$ doubles that block**:
  $\mathbf X$ and $\mathbf Y$ are $n\times n$ each, $72$ entries at three modes
  against $21$ packed, and $\mathbf Y$ can become ill-conditioned — the classical
  failure of matrix-fraction propagation, and the reason square-root Riccati
  forms exist.

### 7.4 Recommendation

The measurements came out better than expected. It is *more* accurate than RK4
rather than merely structurally safer, and the QR form differentiates — which
removes both objections that were doing the work when this section was first
written.

What remains is not doubt about the method but its blast radius: it replaces the
integrator, so every defect changes and every number needs re-running. That is a
deliberate, self-contained piece of work, not something to slip in beside other
changes.

The case for doing it, in order of weight:

1. (I7) collapses from every stage to one — the largest single reduction
   available anywhere in this transcription.
2. $\boldsymbol\Xi$ stays in the cone *between* stages, which no constraint at
   collocation points can promise and which RK4 demonstrably violates at the
   resolutions actually used.
3. Fourth-order accuracy at $6.6\times$ RK4's, for 26% more Jacobian.

The case for waiting: the factor form of §5 already removed every failure
actually observed, and the remaining artefact — the $2\times10^{-5}$
uncertainty-relation violation at three modes — is controlled by refining the
grid. Nothing is currently broken.

It becomes clearly worth it at four or more modes, where the uncertainty relation
has no closed form at all and the per-stage constraint count matters most.

---

## 8. Summary

| encoding | rows ($n$=4/6/8) | degree | exact? | violation seen |
|---|---|---|---|---|
| leading minors | 3 / 5 / 7 | up to $n$ | **no** — PD, not PSD | drove $\boldsymbol\Sigma$ singular |
| all principal minors | 11 / 57 / 247 | up to $n$ | yes | $-4\times10^{-5}$ … $-4\times10^{-4}$ |
| **factor $\mathbf L\mathbf L^{\mathsf T}$** | **10 / 21 / 36** | **2** | yes, structurally | $+2\times10^{-12}$ |
| diagonal dominance | $O(n)$ | 1 | sufficient only | — (excludes real states) |
| congruence integrator | **0** (one stage) | — | yes, structurally | prototyped: none |

The lesson worth keeping is not that determinants are slow. It is that a
constraint the solver is *tested* on may be violated by as much as the solver's
tolerance allows, and that a tolerance on a determinant is not a tolerance on an
eigenvalue. Where a property can be made structural, make it structural.
