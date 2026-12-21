import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.InnerProductSpace.ProdL2
import Mathlib.Analysis.Normed.Lp.MeasurableSpace
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Data.EReal.Basic
import Mathlib.MeasureTheory.Constructions.BorelSpace.Metric
import Mathlib.MeasureTheory.Constructions.BorelSpace.Metrizable
import Mathlib.MeasureTheory.Function.Floor
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.Tactic
import Mathlib.Topology.Order.Compact
import Mathlib.Topology.Order.ProjIcc
import Mathlib.Topology.UniformSpace.HeineCantor

/-!
# Appendix B: exactness of the integral cost

The symplectic trace minimization principle (18) is an explicit hypothesis.
The compact reduction, grid approximation, measurable selection, and elimination
of the frame variable are proved below.
-/

open Set Filter TopologicalSpace
open scoped Topology

namespace AppendixB

private noncomputable def radius (n : ℕ) : ℝ := 1 / ((n : ℝ) + 1)

private noncomputable def cell {Y : Type*} [MetricSpace Y] (d : ℕ → Y) :
    List (ℕ × ℕ) → Set Y
  | [] => univ
  | (n, i) :: l => Metric.closedBall (d i) (radius n) ∩ cell d l

private theorem isClosed_cell {Y : Type*} [MetricSpace Y] (d : ℕ → Y)
    (l : List (ℕ × ℕ)) : IsClosed (cell d l) := by
  induction l with
  | nil => exact isClosed_univ
  | cons a l ih =>
    rcases a with ⟨n, i⟩
    exact Metric.isClosed_closedBall.inter ih

/-- A closed relation on compact metric spaces with nonempty fibers has
a Borel selector. The proof uses nested closed sets and measurable first choices. -/
theorem exists_measurable_selector {X Y : Type*}
    [MetricSpace X] [CompactSpace X] [MeasurableSpace X] [BorelSpace X]
    [MetricSpace Y] [CompactSpace Y] [Nonempty Y] [SeparableSpace Y]
    [MeasurableSpace Y] [BorelSpace Y]
    {G : Set (X × Y)} (hG : IsClosed G) (hFiber : ∀ x, ∃ y, (x, y) ∈ G) :
    ∃ s : X → Y, Measurable s ∧ ∀ x, (x, s x) ∈ G := by
  classical
  let d := denseSeq Y
  let hit (l : List (ℕ × ℕ)) (x : X) := ∃ y ∈ cell d l, (x, y) ∈ G
  have hHit (l : List (ℕ × ℕ)) : IsClosed {x | hit l x} := by
    have hc : IsClosed (G ∩ (Prod.snd : X × Y → Y) ⁻¹' cell d l) :=
      hG.inter ((isClosed_cell d l).preimage continuous_snd)
    convert (hc.isCompact.image continuous_fst).isClosed using 1
    ext x
    constructor
    · rintro ⟨y, hy, hxy⟩
      exact ⟨(x, y), ⟨hxy, hy⟩, rfl⟩
    · rintro ⟨⟨u, y⟩, ⟨huy, hy⟩, rfl⟩
      exact ⟨y, hy, huy⟩
  let L := List (ℕ × ℕ)
  let : MeasurableSpace L := ⊤
  let : MeasurableSingletonClass L := ⟨fun _ => trivial⟩
  let pred (n : ℕ) (p : X × L) (i : ℕ) :=
    hit ((n, i) :: p.2) p.1 ∨ ¬ hit p.2 p.1
  have hex (n : ℕ) (p : X × L) : ∃ i, pred n p i := by
    by_cases h : hit p.2 p.1
    · obtain ⟨y, hy, hxy⟩ := h
      have hr : 0 < radius n := by unfold radius; positivity
      obtain ⟨i, hi⟩ := Metric.denseRange_iff.mp (denseRange_denseSeq Y) y (radius n) hr
      exact ⟨i, Or.inl ⟨y, ⟨(Metric.mem_closedBall.mpr (le_of_lt (by simpa only [dist_comm] using hi))), hy⟩, hxy⟩⟩
    · exact ⟨0, Or.inr h⟩
  let pick (n : ℕ) (p : X × L) : ℕ := Nat.find (hex n p)
  have hpick (n : ℕ) : Measurable (pick n) := by
    apply measurable_find (hex n)
    intro i
    have heq : {p : X × L | pred n p i} =
        ⋃ l : L, {x | pred n (x, l) i} ×ˢ {l} := by
      ext ⟨x, l⟩
      simp
    rw [heq]
    exact MeasurableSet.iUnion fun l =>
      (((hHit ((n, i) :: l)).measurableSet).union (hHit l).measurableSet.compl).prod
        (MeasurableSet.singleton l)
  let path (x : X) : ℕ → L :=
    Nat.rec [] (fun n l => (n, pick n (x, l)) :: l)
  have hpath (n : ℕ) : Measurable (fun x => path x n) := by
    induction n with
    | zero => exact measurable_const
    | succ n ih =>
      have h := (hpick n).comp (measurable_id.prodMk ih)
      exact (measurable_of_countable (fun p : ℕ × L => (n, p.1) :: p.2)).comp
        (h.prodMk ih)
  have hvalid (x : X) (n : ℕ) : hit (path x n) x := by
    induction n with
    | zero =>
      obtain ⟨y, hy⟩ := hFiber x
      exact ⟨y, trivial, hy⟩
    | succ n ih => exact (Nat.find_spec (hex n (x, path x n))).resolve_right (not_not_intro ih)
  let F (x : X) (n : ℕ) : Set Y := {y | (x, y) ∈ G} ∩ cell d (path x n)
  have hAll (x : X) : (⋂ n, F x n).Nonempty := by
    apply IsCompact.nonempty_iInter_of_sequence_nonempty_isCompact_isClosed (F x)
    · intro n y hy
      exact ⟨hy.1, hy.2.2⟩
    · intro n
      obtain ⟨y, hy, hxy⟩ := hvalid x n
      exact ⟨y, hxy, hy⟩
    · exact ((hG.preimage (continuous_const.prodMk continuous_id)).inter
        (isClosed_cell d (path x 0))).isCompact
    · intro n
      exact (hG.preimage (continuous_const.prodMk continuous_id)).inter
        (isClosed_cell d (path x n))
  choose s hs using hAll
  have hIn (x : X) (n : ℕ) : s x ∈ F x n := mem_iInter.mp (hs x) n
  let center (n : ℕ) (x : X) := d (pick n (x, path x n))
  have hm (n : ℕ) : Measurable (center n) :=
    (measurable_of_countable d).comp ((hpick n).comp (measurable_id.prodMk (hpath n)))
  refine ⟨s, measurable_of_tendsto_metrizable hm ?_, fun x => (hIn x 0).1⟩
  rw [tendsto_pi_nhds]
  intro x
  apply tendsto_iff_dist_tendsto_zero.mpr
  apply squeeze_zero (fun _ => dist_nonneg) _ tendsto_one_div_add_atTop_nhds_zero_nat
  intro n
  rw [dist_comm]
  exact Metric.mem_closedBall.mp (hIn x (n + 1)).2.1

end AppendixB

open Set MeasureTheory Filter
open scoped Topology

namespace AppendixB

abbrev Time (T : ℝ) := Set.Icc (0 : ℝ) T

/-- Extend a function on the time interval by its endpoint values. -/
noncomputable def extendTime {T : ℝ} (hT : 0 ≤ T) (g : Time T → ℝ) (t : ℝ) : ℝ :=
  g (Set.projIcc 0 T hT t)

@[simp] theorem extendTime_at {T : ℝ} (hT : 0 ≤ T) (g : Time T → ℝ)
    (t : Time T) : extendTime hT g t = g t := by
  simp [extendTime, Set.projIcc_of_mem, t.property]

noncomputable def average {T : ℝ} (hT : 0 ≤ T) (g : Time T → ℝ) : ℝ :=
  (∫ t in 0..T, extendTime hT g t) / T

theorem average_mono {T : ℝ} (hT : 0 ≤ T) {g h : Time T → ℝ}
    (hg : IntervalIntegrable (extendTime hT g) volume 0 T)
    (hh : IntervalIntegrable (extendTime hT h) volume 0 T)
    (hle : ∀ t, g t ≤ h t) : average hT g ≤ average hT h := by
  apply div_le_div_of_nonneg_right _ hT
  exact intervalIntegral.integral_mono_on hT hg hh
    (fun t _ => hle (Set.projIcc 0 T hT t))

theorem average_add_const {T : ℝ} (hT : 0 < T) {g : Time T → ℝ} (c : ℝ)
    (hg : IntervalIntegrable (extendTime hT.le g) volume 0 T) :
    average hT.le (fun t => g t + c) = average hT.le g + c := by
  unfold average
  rw [show extendTime hT.le (fun t => g t + c) =
      fun t => extendTime hT.le g t + c from rfl,
    intervalIntegral.integral_add hg intervalIntegrable_const, intervalIntegral.integral_const]
  simp only [sub_zero, smul_eq_mul]
  rw [add_div, mul_comm T c, mul_div_cancel_right₀ _ (ne_of_gt hT)]

private theorem intervalIntegrable_of_bounded {T : ℝ} (hT : 0 ≤ T)
    {g : Time T → ℝ} (hg : Measurable g) {M : ℝ} (hM : ∀ t, ‖g t‖ ≤ M) :
    IntervalIntegrable (extendTime hT g) volume 0 T := by
  apply (intervalIntegrable_iff_integrableOn_Icc_of_le hT).2
  apply Measure.integrableOn_of_bounded (ne_of_lt isCompact_Icc.measure_lt_top)
  · exact (hg.comp continuous_projIcc.measurable).aestronglyMeasurable
  · exact Filter.Eventually.of_forall (fun t => hM (Set.projIcc 0 T hT t))

section CompactCost

variable {X Y : Type*} [MetricSpace X] [CompactSpace X]
  [MetricSpace Y] [CompactSpace Y] [Nonempty Y]
  {L : X × Y → ℝ} (hL : Continuous L)

noncomputable def minCost (L : X × Y → ℝ) (x : X) : ℝ :=
  sInf (range (fun y => L (x, y)))

include hL

omit [CompactSpace X] in
theorem exists_minCost (x : X) :
    ∃ y, L (x, y) = minCost L x ∧ ∀ z, L (x, y) ≤ L (x, z) := by
  obtain ⟨y, _, hy⟩ := (isCompact_univ (X := Y)).exists_isMinOn (f := fun y => L (x, y))
    univ_nonempty (hL.comp (continuous_const.prodMk continuous_id)).continuousOn
  have hmin (z : Y) : L (x, y) ≤ L (x, z) := hy (mem_univ z)
  have hlo : IsLeast (range (fun z => L (x, z))) (L (x, y)) :=
    ⟨⟨y, rfl⟩, by rintro _ ⟨z, rfl⟩; exact hmin z⟩
  exact ⟨y, hlo.csInf_eq.symm, hmin⟩

omit [CompactSpace X] in
theorem minCost_le (x : X) (y : Y) : minCost L x ≤ L (x, y) := by
  obtain ⟨z, hz, h⟩ := exists_minCost hL x
  rw [← hz]
  exact h y

theorem time_oscillation {ε : ℝ} (he : 0 < ε) :
    ∃ δ > 0, (∀ x u y, dist x u < δ → dist (L (x, y)) (L (u, y)) < ε) ∧
      (∀ x u, dist x u < δ → dist (minCost L x) (minCost L u) < ε) := by
  obtain ⟨δ, hd, hδ⟩ := Metric.uniformContinuous_iff.mp (CompactSpace.uniformContinuous_of_continuous hL) ε he
  have h (x u : X) (y : Y) (hxu : dist x u < δ) :
      dist (L (x, y)) (L (u, y)) < ε := by
    apply hδ
    simpa [Prod.dist_eq, dist_self, max_eq_left dist_nonneg] using hxu
  refine ⟨δ, hd, h, ?_⟩
  intro x u hxu
  obtain ⟨a, ha, _⟩ := exists_minCost hL x
  obtain ⟨b, hb, _⟩ := exists_minCost hL u
  have h₁ := h x u a hxu
  have h₂ := h x u b hxu
  rw [Real.dist_eq, abs_lt] at h₁ h₂ ⊢
  constructor
  · have := minCost_le hL u a
    linarith
  · have := minCost_le hL x b
    linarith

theorem continuous_minCost : Continuous (minCost L) := by
  apply UniformContinuous.continuous
  rw [Metric.uniformContinuous_iff]
  intro ε he
  obtain ⟨δ, hd, _, h⟩ := time_oscillation hL he
  exact ⟨δ, hd, fun x u hxu => h x u hxu⟩

theorem exists_measurable_argmin
    [MeasurableSpace X] [BorelSpace X]
    [MeasurableSpace Y] [BorelSpace Y] [TopologicalSpace.SeparableSpace Y] :
    ∃ s : X → Y, Measurable s ∧ ∀ x, L (x, s x) = minCost L x := by
  apply exists_measurable_selector (G := {p | L p = minCost L p.1})
  · exact isClosed_eq hL ((continuous_minCost hL).comp continuous_fst)
  · intro x
    obtain ⟨y, hy, _⟩ := exists_minCost hL x
    exact ⟨y, hy⟩

end CompactCost

/-- The trajectory is constant on each of the finitely many grid cells
intersecting the finite interval. The last cell is clipped at the endpoint. -/
def GridConstant {T : ℝ} {Y : Type*} (s : Time T → Y) : Prop :=
  ∃ δ > 0, ∀ t u : Time T, ⌊(t : ℝ) / δ⌋ = ⌊(u : ℝ) / δ⌋ → s t = s u

theorem exists_grid_approx {T : ℝ} (hT : 0 < T) {Y : Type*}
    [MetricSpace Y] [CompactSpace Y] [Nonempty Y]
    [MeasurableSpace Y] {L : Time T × Y → ℝ} (hL : Continuous L)
    {ε : ℝ} (he : 0 < ε) :
    ∃ s : Time T → Y, Measurable s ∧ GridConstant s ∧
      ∀ t, L (t, s t) ≤ minCost L t + ε := by
  classical
  let : CompactSpace (Time T) := isCompact_iff_compactSpace.mp isCompact_Icc
  obtain ⟨δ, hd, hLδ, hmδ⟩ := time_oscillation hL (show 0 < ε / 2 by positivity)
  have hMin (k : ℤ) := exists_minCost hL (Set.projIcc 0 T hT.le ((k : ℝ) * δ))
  choose y hy using hMin
  let k (t : Time T) : ℤ := ⌊(t : ℝ) / δ⌋
  let s (t : Time T) : Y := y (k t)
  refine ⟨s, (measurable_of_countable y).comp
    (Int.measurable_floor.comp (measurable_subtypeVal.div_const δ)), ⟨δ, hd, ?_⟩, ?_⟩
  · intro t u hu
    exact congrArg y hu
  · intro t
    let u := Set.projIcc 0 T hT.le ((k t : ℝ) * δ)
    have hlow : (k t : ℝ) * δ ≤ (t : ℝ) :=
      (le_div_iff₀ hd).mp (Int.floor_le _)
    have hhigh : (t : ℝ) < ((k t : ℝ) + 1) * δ :=
      (div_lt_iff₀ hd).mp (Int.lt_floor_add_one _)
    have hk : 0 ≤ k t := Int.floor_nonneg.mpr (div_nonneg t.property.1 hd.le)
    have hu : (u : ℝ) = (k t : ℝ) * δ := by
      have hnonneg : 0 ≤ (k t : ℝ) * δ := mul_nonneg (by exact_mod_cast hk) hd.le
      simp [u, Set.projIcc_of_mem, show (k t : ℝ) * δ ∈ Icc 0 T from
        ⟨hnonneg, hlow.trans t.property.2⟩]
    have htu : dist t u < δ := by
      change dist (t : ℝ) (u : ℝ) < δ
      rw [hu, Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr hlow)]
      linarith
    have h₁ := hLδ t u (s t) htu
    have h₂ := hmδ t u htu
    have h₃ : L (u, s t) = minCost L u := (hy (k t)).1
    rw [Real.dist_eq, abs_lt] at h₁ h₂
    linarith

/-- A measurable selector taking its values in a compact frame set has
an integrable cost for every continuous integrand on the product. -/
theorem intervalIntegrable_compact_cost {T : ℝ} (hT : 0 ≤ T) {Y : Type*}
    [MetricSpace Y] [CompactSpace Y] [Nonempty Y]
    [MeasurableSpace Y] [BorelSpace Y]
    {L : Time T × Y → ℝ} (hL : Continuous L) {s : Time T → Y} (hs : Measurable s) :
    IntervalIntegrable (extendTime hT (fun t => L (t, s t))) volume 0 T := by
  let : CompactSpace (Time T) := isCompact_iff_compactSpace.mp isCompact_Icc
  let : Nonempty (Time T) := ⟨⟨0, le_rfl, hT⟩⟩
  obtain ⟨p, _, hp⟩ := (isCompact_univ (X := Time T × Y)).exists_isMaxOn
    univ_nonempty hL.norm.continuousOn
  exact intervalIntegrable_of_bounded hT (hL.measurable.comp (measurable_id.prodMk hs))
    (fun t => hp (mem_univ (t, s t)))

end AppendixB

open Set

namespace AppendixB

theorem GridConstant.finite_range {T : ℝ} {Y : Type*} {s : Time T → Y}
    (hs : GridConstant s) : (range s).Finite := by
  classical
  obtain ⟨δ, hd, heq⟩ := hs
  let k (t : Time T) : ℤ := ⌊(t : ℝ) / δ⌋
  have hk : (range k).Finite := by
    refine (finite_Icc (0 : ℤ) ⌊T / δ⌋).subset ?_
    rintro _ ⟨t, rfl⟩
    exact ⟨Int.floor_nonneg.mpr (div_nonneg t.property.1 hd.le),
      Int.floor_mono (div_le_div_of_nonneg_right t.property.2 hd.le)⟩
  let : Finite (range k) := hk
  let u (j : range k) : Time T := j.property.choose
  have hu (j : range k) : k (u j) = j := j.property.choose_spec
  refine (Set.finite_range (s ∘ u)).subset ?_
  rintro _ ⟨t, rfl⟩
  let j : range k := ⟨k t, mem_range_self t⟩
  exact ⟨j, heq _ _ (hu j)⟩

end AppendixB

open Set MeasureTheory

namespace AppendixB

variable {F : Type*} [MeasurableSpace F] {T : ℝ}

def AdmissibleCost (hT : 0 ≤ T) (f : Time T × F → ℝ) (s : Time T → F) : Prop :=
  Measurable s ∧ IntervalIntegrable (extendTime hT (fun t => f (t, s t))) volume 0 T

noncomputable def costAverage (hT : 0 ≤ T) (f : Time T × F → ℝ) (s : Time T → F) : ℝ :=
  average hT (fun t => f (t, s t))

private theorem eq_sInf_of_approx {C : Set ℝ} {a : ℝ}
    (hLower : ∀ c ∈ C, a ≤ c) (hNear : ∀ ε > 0, ∃ c ∈ C, c ≤ a + ε) :
    sInf C = a := by
  have hb : BddBelow C := ⟨a, hLower⟩
  obtain ⟨c, hc, _⟩ := hNear 1 zero_lt_one
  apply le_antisymm _ (le_csInf ⟨c, hc⟩ hLower)
  by_contra! h
  obtain ⟨d, hd, hε⟩ := hNear ((sInf C - a) / 2) (by linarith)
  have := csInf_le hb hd
  linarith

/-- Fixed-trajectory claims for the terminal and averaged costs. -/
structure CostExactness (hT : 0 < T) (f : Time T × F → ℝ) (m : Time T → ℝ) : Prop where
  terminal : IsLeast (range (fun s => f (⟨T, hT.le, le_rfl⟩, s)))
    (m ⟨T, hT.le, le_rfl⟩)
  continuousValue : Continuous m
  lower : ∀ s, AdmissibleCost hT.le f s → average hT.le m ≤ costAverage hT.le f s
  attained : ∃ s, AdmissibleCost hT.le f s ∧
    (∀ t, f (t, s t) = m t) ∧ costAverage hT.le f s = average hT.le m
  gridApprox : ∀ ε > 0, ∃ s, AdmissibleCost hT.le f s ∧ GridConstant s ∧
    (∀ t, f (t, s t) ≤ m t + ε) ∧ costAverage hT.le f s ≤ average hT.le m + ε
  gridInfimum : sInf (costAverage hT.le f '' {s | AdmissibleCost hT.le f s ∧ GridConstant s}) =
    average hT.le m
  fixedFrameEquality : ∀ s : F, costAverage hT.le f (fun _ => s) = average hT.le m ↔
    ∀ t, f (t, s) = m t

/-- Reduce a continuous integrand to a compact family that contains a
pointwise minimizer at every time. -/
theorem exactness_of_compact_family [TopologicalSpace F] [BorelSpace F]
    (hT : 0 < T) {f : Time T × F → ℝ} (hf : Continuous f) {m : Time T → ℝ}
    (hLower : ∀ t s, m t ≤ f (t, s))
    {D : Type*} [MetricSpace D] [CompactSpace D] [Nonempty D]
    [TopologicalSpace.SeparableSpace D] [MeasurableSpace D] [BorelSpace D]
    (embed : D → F) (hembed : Continuous embed)
    (hminimizer : ∀ t, ∃ s : D, f (t, embed s) = m t) :
    CostExactness hT f m := by
  let : CompactSpace (Time T) := isCompact_iff_compactSpace.mp isCompact_Icc
  let L (p : Time T × D) : ℝ := f (p.1, embed p.2)
  have hL : Continuous L := hf.comp (continuous_fst.prodMk (hembed.comp continuous_snd))
  have hEq (t : Time T) : minCost L t = m t := by
    obtain ⟨s, hs⟩ := hminimizer t
    refine le_antisymm ((minCost_le hL t s).trans_eq hs) ?_
    obtain ⟨z, hz, _⟩ := exists_minCost hL t
    exact (hLower t (embed z)).trans_eq hz
  have hm : Continuous m := (funext hEq) ▸ continuous_minCost hL
  have hmInt : IntervalIntegrable (extendTime hT.le m) volume 0 T :=
    (hm.comp continuous_projIcc).intervalIntegrable _ _
  have hlow (s) (hs : AdmissibleCost hT.le f s) : average hT.le m ≤ costAverage hT.le f s :=
    average_mono hT.le hmInt hs.2 (fun t => hLower t (s t))
  have hterminal (t : Time T) : IsLeast (range (fun s => f (t, s))) (m t) := by
    obtain ⟨s, hs⟩ := hminimizer t
    exact ⟨⟨embed s, hs⟩, by rintro _ ⟨s, rfl⟩; exact hLower t s⟩
  have hAtt : ∃ s, AdmissibleCost hT.le f s ∧
      (∀ t, f (t, s t) = m t) ∧ costAverage hT.le f s = average hT.le m := by
    obtain ⟨y, hy, hopt⟩ := exists_measurable_argmin hL
    have heq (t) : L (t, y t) = m t := (hopt t).trans (hEq t)
    refine ⟨embed ∘ y, ⟨hembed.measurable.comp hy, intervalIntegrable_compact_cost hT.le hL hy⟩,
      heq, ?_⟩
    exact congrArg (average hT.le) (funext heq)
  have hGrid (ε : ℝ) (he : 0 < ε) : ∃ s, AdmissibleCost hT.le f s ∧ GridConstant s ∧
      (∀ t, f (t, s t) ≤ m t + ε) ∧ costAverage hT.le f s ≤ average hT.le m + ε := by
    obtain ⟨y, hy, ⟨δ, hd, hδ⟩, hNear⟩ := exists_grid_approx hT hL he
    have hInt := intervalIntegrable_compact_cost hT.le hL hy
    have hNear' (t) : L (t, y t) ≤ m t + ε := by simpa only [hEq] using hNear t
    refine ⟨embed ∘ y, ⟨hembed.measurable.comp hy, hInt⟩,
      ⟨δ, hd, fun t u hu => congrArg embed (hδ t u hu)⟩, hNear', ?_⟩
    exact (average_mono hT.le hInt (hmInt.add intervalIntegrable_const) hNear').trans_eq
      (average_add_const hT ε hmInt)
  refine ⟨hterminal _, hm, hlow, hAtt, hGrid, ?_, ?_⟩
  · apply eq_sInf_of_approx
    · rintro _ ⟨s, hs, rfl⟩
      exact hlow s hs.1
    · intro ε he
      obtain ⟨s, hs, hg, _, hu⟩ := hGrid ε he
      exact ⟨_, ⟨s, ⟨hs, hg⟩, rfl⟩, hu⟩
  · intro s
    constructor
    · intro h t
      refine le_antisymm ?_ (hLower t s)
      by_contra! ht
      have hs : Continuous (fun u : Time T => f (u, s)) :=
        hf.comp (continuous_id.prodMk continuous_const)
      have hStrict := intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
        hT (hm.comp continuous_projIcc).continuousOn (hs.comp continuous_projIcc).continuousOn
        (fun u _ => hLower (Set.projIcc 0 T hT.le u) s)
        ⟨t, t.property, by
          change extendTime hT.le m t < extendTime hT.le (fun u => f (u, s)) t
          simpa only [extendTime_at] using ht⟩
      exact (ne_of_lt ((div_lt_div_iff_of_pos_right hT).2 hStrict)) h.symm
    · intro h
      exact congrArg (average hT.le) (funext h)

theorem CostExactness.averageMinimum {hT : 0 < T}
    {f : Time T × F → ℝ} {m : Time T → ℝ} (h : CostExactness hT f m) :
    IsLeast (costAverage hT.le f '' {s | AdmissibleCost hT.le f s}) (average hT.le m) := by
  obtain ⟨s, hs, _, he⟩ := h.attained
  refine ⟨⟨s, hs, he⟩, ?_⟩
  rintro _ ⟨u, hu, rfl⟩
  exact h.lower u hu

end AppendixB

open Set
open scoped RealInnerProductSpace

namespace AppendixB

set_option maxHeartbeats 1500000

/-- The two blocks are the position and momentum coordinates, each of dimension n+1. -/
abbrev Phase (n : ℕ) :=
  WithLp 2 (EuclideanSpace ℝ (Fin (n + 1)) × EuclideanSpace ℝ (Fin (n + 1)))

variable {n : ℕ}

noncomputable def omega (v : Phase n) : Phase n :=
  WithLp.toLp 2 (v.snd, -v.fst)

theorem continuous_omega : Continuous (omega (n := n)) := by
  unfold omega
  exact (WithLp.prod_continuous_toLp 2 _ _).comp
    ((WithLp.continuous_snd 2 _ _).prodMk (WithLp.continuous_fst 2 _ _).neg)

theorem norm_omega (v : Phase n) : ‖omega v‖ = ‖v‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), WithLp.prod_norm_sq_eq_of_L2,
    WithLp.prod_norm_sq_eq_of_L2]
  simp [omega, add_comm]

noncomputable def pairing (u v : Phase n) : ℝ := ⟪u, omega v⟫

theorem pairing_skew (u v : Phase n) : pairing u v = -pairing v u := by
  unfold pairing
  change ⟪u.fst, v.snd⟫ + ⟪u.snd, -v.fst⟫ =
    -(⟪v.fst, u.snd⟫ + ⟪v.snd, -u.fst⟫)
  rw [inner_neg_right, inner_neg_right, real_inner_comm u.fst v.snd,
    real_inner_comm u.snd v.fst]
  ring

theorem pairing_self (u : Phase n) : pairing u u = 0 := by
  linarith [pairing_skew u u]

/-- A frame is given by its first and second column. -/
def frameSet (n : ℕ) : Set (Phase n × Phase n) := {s | pairing s.1 s.2 = 1}

abbrev Frame (n : ℕ) := frameSet n

noncomputable def frameNormSq (s : Phase n × Phase n) : ℝ :=
  ‖s.1‖ ^ 2 + ‖s.2‖ ^ 2

/-- Pullback of the standard symplectic form to the two columns. -/
noncomputable def pullback (s : Phase n × Phase n) : Matrix (Fin 2) (Fin 2) ℝ :=
  fun i j => pairing (![s.1, s.2] i) (![s.1, s.2] j)

theorem frame_iff_pullback (s : Phase n × Phase n) :
    s ∈ frameSet n ↔ pullback s = !![0, 1; -1, 0] := by
  constructor
  · intro hs
    change pairing s.1 s.2 = 1 at hs
    ext i j
    fin_cases i <;> fin_cases j <;> simp [pullback, pairing_self, hs, pairing_skew s.2 s.1]
  · intro hs
    have := congrFun (congrFun hs 0) 1
    simpa [pullback, frameSet] using this

theorem isClosed_frameSet : IsClosed (frameSet n) :=
  isClosed_eq (continuous_fst.inner (continuous_omega.comp continuous_snd)) continuous_const

theorem frame_norm_lower (s : Frame n) : 2 ≤ frameNormSq s.1 := by
  have hp : (1 : ℝ) ≤ ‖s.1.1‖ * ‖s.1.2‖ := by
    have h := real_inner_le_norm s.1.1 (omega s.1.2)
    rw [norm_omega] at h
    -- use the defining equality of the subtype
    have he : ⟪s.1.1, omega s.1.2⟫ = 1 := s.property
    linarith
  unfold frameNormSq
  nlinarith [sq_nonneg (‖s.1.1‖ - ‖s.1.2‖)]

theorem exists_unit_frame (n : ℕ) : ∃ s : Frame n, ‖s.1.1‖ = 1 ∧ ‖s.1.2‖ = 1 := by
  let e : EuclideanSpace ℝ (Fin (n + 1)) := EuclideanSpace.single 0 1
  have he : ‖e‖ = 1 := by simp [e]
  let a : Phase n := WithLp.toLp 2 (e, 0)
  let b : Phase n := WithLp.toLp 2 (0, e)
  have han : ‖a‖ = 1 := by simp [a, he]
  have hbn : ‖b‖ = 1 := by simp [b, he]
  have hab : (a, b) ∈ frameSet n := by
    change pairing a b = 1
    simp [pairing, omega, a, b, he]
  exact ⟨⟨(a, b), hab⟩, han, hbn⟩

noncomputable def quadratic (A : Phase n →L[ℝ] Phase n) (v : Phase n) : ℝ := ⟪v, A v⟫

/-- Orthogonal congruence, represented as Δ⁻¹ A Δ. For the sign flip
of the paper Δ⁻¹ = Δ. -/
noncomputable def congruence (Δ : Phase n ≃ₗᵢ[ℝ] Phase n)
    (A : Phase n →L[ℝ] Phase n) : Phase n →L[ℝ] Phase n :=
  Δ.symm.toLinearIsometry.toContinuousLinearMap * A * Δ.toLinearIsometry.toContinuousLinearMap

theorem quadratic_congruence (Δ : Phase n ≃ₗᵢ[ℝ] Phase n)
    (A : Phase n →L[ℝ] Phase n) (v : Phase n) :
    quadratic (congruence Δ A) v = quadratic A (Δ v) := by
  change ⟪v, Δ.symm (A (Δ v))⟫ = ⟪Δ v, A (Δ v)⟫
  simpa only [Δ.apply_symm_apply] using (Δ.inner_map_map v (Δ.symm (A (Δ v)))).symm

theorem continuous_congruence (Δ : Phase n ≃ₗᵢ[ℝ] Phase n) :
    Continuous (congruence Δ) :=
  (continuous_const.mul continuous_id).mul continuous_const

/-- This is the trace of the covariance pulled back to the columns. -/
noncomputable def traceCost (A : Phase n →L[ℝ] Phase n) (s : Frame n) : ℝ :=
  quadratic A s.1.1 + quadratic A s.1.2

noncomputable def pulledCovariance (A : Phase n →L[ℝ] Phase n) (s : Frame n) :
    Matrix (Fin 2) (Fin 2) ℝ :=
  fun i j => ⟪![s.1.1, s.1.2] i, A (![s.1.1, s.1.2] j)⟫

theorem traceCost_eq_trace (A : Phase n →L[ℝ] Phase n) (s : Frame n) :
    traceCost A s = (pulledCovariance A s).trace := by
  simp [Matrix.trace, Matrix.diag, Fin.sum_univ_two, pulledCovariance, traceCost, quadratic]

theorem continuous_quadratic {X : Type*} [TopologicalSpace X]
    {A : X → Phase n →L[ℝ] Phase n} (hA : Continuous A) :
    Continuous (fun p : X × Phase n => quadratic (A p.1) p.2) :=
  continuous_snd.inner ((hA.comp continuous_fst).clm_apply continuous_snd)

theorem continuous_traceCost {X : Type*} [TopologicalSpace X]
    {A : X → Phase n →L[ℝ] Phase n} (hA : Continuous A) :
    Continuous (fun p : X × Frame n => traceCost (A p.1) p.2) := by
  have ha := continuous_fst.comp (continuous_subtypeVal.comp (continuous_snd :
    Continuous (fun p : X × Frame n => p.2)))
  have hb := continuous_snd.comp (continuous_subtypeVal.comp (continuous_snd :
    Continuous (fun p : X × Frame n => p.2)))
  exact ((continuous_quadratic hA).comp (continuous_fst.prodMk ha)).add
    ((continuous_quadratic hA).comp (continuous_fst.prodMk hb))

private theorem uniform_homogeneous_bounds {X V : Type*}
    [TopologicalSpace X] [CompactSpace X] [Nonempty X]
    [NormedAddCommGroup V] [NormedSpace ℝ V] [ProperSpace V]
    (q : X × V → ℝ) (hq : Continuous q) (u₀ : V) (hu₀ : ‖u₀‖ = 1)
    (hPD : ∀ t v, v ≠ 0 → 0 < q (t, v))
    (hScale : ∀ t (a : ℝ) v, q (t, a • v) = a ^ 2 * q (t, v)) :
    ∃ c C : ℝ, 0 < c ∧ c ≤ C ∧
      ∀ t v, c * ‖v‖ ^ 2 ≤ q (t, v) ∧ q (t, v) ≤ C * ‖v‖ ^ 2 := by
  let U := Metric.sphere (0 : V) 1
  have hU : IsCompact U := isCompact_sphere _ _
  have hn (v : V) (hv : v ∈ U) : ‖v‖ = 1 := by
    simpa [U, dist_zero_right, Metric.mem_sphere] using hv
  have hUn : U.Nonempty := ⟨u₀, by simpa [U, Metric.mem_sphere, dist_zero_right] using hu₀⟩
  let D : Set (X × V) := univ ×ˢ U
  have hD : IsCompact D := isCompact_univ.prod hU
  have hDn : D.Nonempty := univ_nonempty.prod hUn
  obtain ⟨p, hp, hpmin⟩ := hD.exists_isMinOn hDn hq.continuousOn
  obtain ⟨w, hw, hwmax⟩ := hD.exists_isMaxOn hDn hq.continuousOn
  have hc : 0 < q p := hPD p.1 p.2 (by intro h; simpa [h] using hn p.2 hp.2)
  refine ⟨q p, q w, hc, hpmin hw, fun t v => ?_⟩
  by_cases hv : v = 0
  · have hzero : q (t, (0 : V)) = 0 := by simpa using hScale t 0 u₀
    simp [hv, hzero]
  · have hnz := norm_ne_zero_iff.mpr hv
    let u := ‖v‖⁻¹ • v
    have hun : ‖u‖ = 1 := by simp [u, norm_smul, hnz]
    have hu : (t, u) ∈ D := ⟨mem_univ _, by simpa [U, Metric.mem_sphere, dist_zero_right] using hun⟩
    have hvu : ‖v‖ • u = v := by simp [u, smul_smul, hnz]
    have heq : q (t, v) = ‖v‖ ^ 2 * q (t, u) := by
      simpa only [hvu] using hScale t ‖v‖ u
    have hlow : q p ≤ q (t, u) := hpmin hu
    have hhigh : q (t, u) ≤ q w := hwmax hu
    rw [heq, mul_comm (q p), mul_comm (q w)]
    exact ⟨mul_le_mul_of_nonneg_left hlow (sq_nonneg _),
      mul_le_mul_of_nonneg_left hhigh (sq_nonneg _)⟩

/-- Uniform spectral bounds obtained by applying the extreme value theorem to the unit sphere. -/
theorem uniform_quadratic_bounds {X : Type*} [TopologicalSpace X] [CompactSpace X]
    [Nonempty X] {A : X → Phase n →L[ℝ] Phase n} (hA : Continuous A)
    (hPD : ∀ t v, v ≠ 0 → 0 < quadratic (A t) v) :
    ∃ c C : ℝ, 0 < c ∧ c ≤ C ∧
      ∀ t v, c * ‖v‖ ^ 2 ≤ quadratic (A t) v ∧ quadratic (A t) v ≤ C * ‖v‖ ^ 2 := by
  obtain ⟨s, hs, _⟩ := exists_unit_frame n
  apply uniform_homogeneous_bounds (fun p : X × Phase n => quadratic (A p.1) p.2)
    (continuous_quadratic hA) s.1.1 hs hPD
  intro t a v
  simp only [quadratic, map_smul, real_inner_smul_left, real_inner_smul_right]
  ring

end AppendixB

open Set MeasureTheory

namespace AppendixB

set_option maxHeartbeats 900000

variable {n : ℕ} {T : ℝ}

/-- The covariance argument is the partially transposed covariance ΔΣ⋆Δ. -/
noncomputable def logTrace (A : Phase n →L[ℝ] Phase n) (s : Frame n) : ℝ :=
  Real.log (traceCost A s)

/-- Equation (18), in its k = 1 case, with attainment included in IsLeast. -/
def TracePrinciple (A : Time T → Phase n →L[ℝ] Phase n) (ν : Time T → ℝ) : Prop :=
  ∀ t, IsLeast (range (traceCost (A t))) (2 * ν t)

abbrev Admissible (hT : 0 ≤ T) (A : Time T → Phase n →L[ℝ] Phase n)
    (s : Time T → Frame n) : Prop :=
  AdmissibleCost hT (fun p => logTrace (A p.1) p.2) s

noncomputable abbrev J (hT : 0 ≤ T) (A : Time T → Phase n →L[ℝ] Phase n)
    (s : Time T → Frame n) : ℝ :=
  costAverage hT (fun p => logTrace (A p.1) p.2) s

noncomputable def logSpectrum (ν : Time T → ℝ) (t : Time T) : ℝ :=
  Real.log (2 * ν t)

noncomputable def target (hT : 0 ≤ T) (ν : Time T → ℝ) : ℝ :=
  average hT (logSpectrum ν)

abbrev Exactness (hT : 0 < T) (A : Time T → Phase n →L[ℝ] Phase n)
    (ν : Time T → ℝ) : Prop :=
  CostExactness hT (fun p => logTrace (A p.1) p.2) (logSpectrum ν)

theorem appendixB_exactness (hT : 0 < T) {A : Time T → Phase n →L[ℝ] Phase n}
    (hA : Continuous A) (hPD : ∀ t v, v ≠ 0 → 0 < quadratic (A t) v)
    {ν : Time T → ℝ} (h18 : TracePrinciple A ν) : Exactness hT A ν := by
  classical
  let : CompactSpace (Time T) := isCompact_iff_compactSpace.mp isCompact_Icc
  let : Nonempty (Time T) := ⟨⟨0, le_rfl, hT.le⟩⟩
  obtain ⟨c, C, hc, hcC, hbounds⟩ := uniform_quadratic_bounds hA hPD
  have htrace (t : Time T) (s : Frame n) :
      c * frameNormSq s.1 ≤ traceCost (A t) s ∧
        traceCost (A t) s ≤ C * frameNormSq s.1 := by
    unfold frameNormSq traceCost
    simp only [mul_add]
    exact ⟨add_le_add (hbounds t s.1.1).1 (hbounds t s.1.2).1,
      add_le_add (hbounds t s.1.1).2 (hbounds t s.1.2).2⟩
  have hfpos (t : Time T) (s : Frame n) : 0 < traceCost (A t) s := by
    have h := mul_le_mul_of_nonneg_left (frame_norm_lower s) hc.le
    linarith [(htrace t s).1]
  obtain ⟨s₀, ha, hb⟩ := exists_unit_frame n
  have hC (t : Time T) : 2 * ν t ≤ 2 * C := by
    have h₁ := (h18 t).2 (mem_range_self s₀)
    have h₂ := (htrace t s₀).2
    simp only [frameNormSq, ha, hb] at h₂
    linarith
  let R : ℝ := 2 * C / c
  let D : Set (Phase n × Phase n) := frameSet n ∩ {s | frameNormSq s ≤ R}
  have hDclosed : IsClosed D :=
    isClosed_frameSet.inter (isClosed_le
      ((continuous_fst.norm.pow 2).add (continuous_snd.norm.pow 2)) continuous_const)
  have hDcompact : IsCompact D := by
    refine ((isCompact_closedBall (0 : Phase n) (R + 1)).prod
      (isCompact_closedBall (0 : Phase n) (R + 1))).of_isClosed_subset hDclosed ?_
    intro s hs
    have hsum : ‖s.1‖ ^ 2 + ‖s.2‖ ^ 2 ≤ R := hs.2
    refine ⟨?_, ?_⟩
    · simp only [Metric.mem_closedBall, dist_zero_right]
      nlinarith [sq_nonneg (‖s.1‖ - 1), sq_nonneg ‖s.2‖, norm_nonneg s.1]
    · simp only [Metric.mem_closedBall, dist_zero_right]
      nlinarith [sq_nonneg (‖s.2‖ - 1), sq_nonneg ‖s.1‖, norm_nonneg s.2]
  let embed (s : D) : Frame n := ⟨s.1, s.2.1⟩
  have hembed : Continuous embed := continuous_subtypeVal.subtype_mk _
  have hkeep (t : Time T) (s : Frame n) (hs : traceCost (A t) s = 2 * ν t) :
      s.1 ∈ D :=
    ⟨s.2, (le_div_iff₀ hc).2 (by linarith [(htrace t s).1, hC t])⟩
  have hminimizer (t : Time T) : ∃ s : D, traceCost (A t) (embed s) = 2 * ν t := by
    obtain ⟨s, hs⟩ := (h18 t).1
    exact ⟨⟨s.1, hkeep t s hs⟩, hs⟩
  let : CompactSpace D := isCompact_iff_compactSpace.mp hDcompact
  let : Nonempty D := ⟨(hminimizer ⟨0, le_rfl, hT.le⟩).choose⟩
  have hpos (t : Time T) : 0 < 2 * ν t := by
    obtain ⟨s, hs⟩ := hminimizer t
    rw [← hs]
    exact hfpos t (embed s)
  have hLower (t : Time T) (s : Frame n) : logSpectrum ν t ≤ logTrace (A t) s :=
    Real.log_le_log (hpos t) ((h18 t).2 (mem_range_self s))
  have hlog : Continuous (fun p : Time T × Frame n => logTrace (A p.1) p.2) :=
    (continuous_traceCost hA).log (fun p => ne_of_gt (hfpos p.1 p.2))
  exact exactness_of_compact_family hT hlog hLower embed hembed
    (fun t => by
      obtain ⟨s, hs⟩ := hminimizer t
      exact ⟨s, congrArg Real.log hs⟩)

/-- Apply the exactness theorem directly to the covariance before reflection. -/
theorem appendixB_covariance (hT : 0 < T)
    (Δ : Phase n ≃ₗᵢ[ℝ] Phase n) {covariance : Time T → Phase n →L[ℝ] Phase n}
    (hcovariance : Continuous covariance) (hPD : ∀ t v, v ≠ 0 → 0 < quadratic (covariance t) v)
    {ν : Time T → ℝ} (h18 : TracePrinciple (congruence Δ ∘ covariance) ν) :
    Exactness hT (congruence Δ ∘ covariance) ν := by
  apply appendixB_exactness hT ((continuous_congruence Δ).comp hcovariance) _ h18
  intro t v hv
  change 0 < quadratic (congruence Δ (covariance t)) v
  rw [quadratic_congruence]
  exact hPD t (Δ v) (fun h => hv (Δ.injective (h.trans Δ.map_zero.symm)))

theorem target_eq_negative_average {ν : Time T → ℝ} {hT : 0 ≤ T} :
    target hT ν = -average hT (fun t => -logSpectrum ν t) := by
  unfold target average
  rw [show extendTime hT (fun t => -logSpectrum ν t) =
       fun t => -extendTime hT (logSpectrum ν) t from rfl, intervalIntegral.integral_neg]
  rw [neg_div, neg_neg]

/-- Outer infimum and optimizing parameters, with a frame-independent regularizer.
The extended real infimum also applies to an unbounded or empty outer problem. -/
theorem eliminate_frame {P : Type*} {S : P → Type*}
    (j : ∀ p, S p → ℝ) (m r : P → ℝ)
    (hLower : ∀ p s, m p ≤ j p s) (hAttain : ∀ p, ∃ s, j p s = m p) :
    (⨅ p : P, ⨅ s : S p, ((j p s + r p : ℝ) : EReal)) =
      (⨅ p : P, ((m p + r p : ℝ) : EReal)) ∧
    (∀ p, (∃ s : S p, ∀ q u, j p s + r p ≤ j q u + r q) ↔
      ∀ q, m p + r p ≤ m q + r q) := by
  constructor
  · congr 1
    funext p
    obtain ⟨s, hs⟩ := hAttain p
    refine le_antisymm ?_ (le_iInf fun u => ?_)
    · exact (iInf_le _ s).trans_eq (by rw [hs])
    · exact EReal.coe_le_coe_iff.mpr (add_le_add (hLower p u) le_rfl)
  · intro p
    constructor
    · rintro ⟨s, hs⟩ q
      obtain ⟨u, hu⟩ := hAttain q
      exact (add_le_add (hLower p s) (le_refl (r p))).trans ((hs q u).trans_eq (by rw [hu]))
    · intro hp
      obtain ⟨s, hs⟩ := hAttain p
      refine ⟨s, fun q u => ?_⟩
      rw [hs]
      exact (hp q).trans (add_le_add (hLower q u) (le_refl (r q)))

abbrev AdmissibleFrames (hT : 0 ≤ T) (A : Time T → Phase n →L[ℝ] Phase n) :=
  {s : Time T → Frame n // Admissible hT A s}

set_option maxHeartbeats 2000000 in
/-- (B4) specialized to the averaged cost and its admissible frame trajectories. -/
theorem appendixB_joint {P : Type*} (T : P → ℝ) (hT : ∀ p, 0 < T p)
    (A : ∀ p, Time (T p) → Phase n →L[ℝ] Phase n) (ν : ∀ p, Time (T p) → ℝ)
    (r : P → ℝ) (h : ∀ p, Exactness (hT p) (A p) (ν p)) :
    (⨅ p : P, ⨅ s : AdmissibleFrames (hT p).le (A p),
      ((J (hT p).le (A p) s.1 + r p : ℝ) : EReal)) =
      (⨅ p : P, ((target (hT p).le (ν p) + r p : ℝ) : EReal)) ∧
    (∀ p,
      (∃ s : AdmissibleFrames (hT p).le (A p),
        ∀ q (u : AdmissibleFrames (hT q).le (A q)),
          J (hT p).le (A p) s.1 + r p ≤ J (hT q).le (A q) u.1 + r q) ↔
      ∀ q, target (hT p).le (ν p) + r p ≤ target (hT q).le (ν q) + r q) := by
  let S (p : P) := AdmissibleFrames (hT p).le (A p)
  let j (p : P) (s : S p) := J (hT p).le (A p) s.1
  let m (p : P) := target (hT p).le (ν p)
  have hlow (p : P) (s : S p) : m p ≤ j p s :=
    CostExactness.lower (h p) s.1 s.2
  have hex (p : P) : ∃ s : S p, j p s = m p := by
    obtain ⟨s, hs, _, he⟩ := CostExactness.attained (h p)
    exact ⟨⟨s, hs⟩, he⟩
  exact eliminate_frame j m r hlow hex

end AppendixB

#print axioms AppendixB.frame_iff_pullback
#print axioms AppendixB.traceCost_eq_trace
#print axioms AppendixB.exists_measurable_selector
#print axioms AppendixB.GridConstant.finite_range
#print axioms AppendixB.appendixB_covariance
#print axioms AppendixB.CostExactness.averageMinimum
#print axioms AppendixB.target_eq_negative_average
#print axioms AppendixB.appendixB_joint
