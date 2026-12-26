-- Формализация временной асимметрии IQE в расслоении (чистый Lean 4 Core, без Mathlib).
-- Все 4 леммы используют только аксиомы линейно упорядоченной абелевой группы,
-- поэтому справедливы над ℤ, ℚ и ℝ без изменений.

def imax (x y : Int) : Int := if x ≤ y then y else x
def imin (x y : Int) : Int := if x ≤ y then x else y

theorem imax_comm (x y : Int) : imax x y = imax y x := by
  unfold imax; by_cases h1 : x ≤ y <;> by_cases h2 : y ≤ x <;> simp [h1, h2] <;> omega

theorem imin_comm (x y : Int) : imin x y = imin y x := by
  unfold imin; by_cases h1 : x ≤ y <;> by_cases h2 : y ≤ x <;> simp [h1, h2] <;> omega

theorem imax_tri (x y z : Int) :
    imax x z - z ≤ (imax x y - y) + (imax y z - z) := by
  unfold imax
  by_cases h1 : x ≤ z <;> by_cases h2 : x ≤ y <;> by_cases h3 : y ≤ z <;>
    simp [h1, h2, h3] <;> omega

theorem imin_tri (x y z : Int) :
    z - imin x z ≤ (y - imin x y) + (z - imin y z) := by
  unfold imin
  by_cases h1 : x ≤ z <;> by_cases h2 : x ≤ y <;> by_cases h3 : y ≤ z <;>
    simp [h1, h2, h3] <;> omega

structure Interval where
  a : Int
  b : Int
  h : a ≤ b

def len (I : Interval) : Int := I.b - I.a

def dCoord (u v : Interval) : Int :=
  (imax u.b v.b - imin u.a v.a) - len v

-- Лемма 1a: неотрицательность
theorem dCoord_nonneg (u v : Interval) : 0 ≤ dCoord u v := by
  unfold dCoord len imax imin
  by_cases hb : u.b ≤ v.b <;> by_cases ha : u.a ≤ v.a <;>
    simp [hb, ha] <;> omega

-- Лемма 1b: рефлексивность
theorem dCoord_self (u : Interval) : dCoord u u = 0 := by
  unfold dCoord len imax imin
  simp

-- Лемма 1c: нулевой барьер <=> вложенность интервалов (причинный конус)
theorem dCoord_eq_zero_iff (u v : Interval) :
    dCoord u v = 0 ↔ (v.a ≤ u.a ∧ u.b ≤ v.b) := by
  unfold dCoord len imax imin
  by_cases hb : u.b ≤ v.b <;> by_cases ha : u.a ≤ v.a <;>
    simp [hb, ha] <;> omega

-- Лемма 1d: неравенство треугольника (многошаговость)
theorem dCoord_triangle (u v w : Interval) :
    dCoord u w ≤ dCoord u v + dCoord v w := by
  have h1 := imax_tri u.b v.b w.b
  have h2 := imin_tri u.a v.a w.a
  unfold dCoord len at *
  omega

-- Лемма 2: точное разложение Ходжа (антисимметричная часть — кограница потенциала)
theorem dCoord_antisymm (u v : Interval) :
    dCoord u v - dCoord v u = len u - len v := by
  have hc1 := imax_comm u.b v.b
  have hc2 := imin_comm u.a v.a
  unfold dCoord at *
  rw [hc1, hc2]
  omega

-- Многомерный случай (список интервалов = состояние e = (b, f))
def pot : List Interval → Int
  | [] => 0
  | x :: xs => len x + pot xs

def dIQE : List Interval → List Interval → Int
  | u :: us, v :: vs => dCoord u v + dIQE us vs
  | _, _ => 0

theorem dIQE_antisymm (us vs : List Interval) (hlen : us.length = vs.length) :
    dIQE us vs - dIQE vs us = pot us - pot vs := by
  induction us generalizing vs with
  | nil =>
    cases vs with
    | nil => simp [dIQE, pot]
    | cons _ _ => simp at hlen
  | cons u us ih =>
    cases vs with
    | nil => simp at hlen
    | cons v vs =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      have hsub := ih vs hlen
      have hc := dCoord_antisymm u v
      simp only [dIQE, pot]
      omega

-- Лемма 3: критерий обратимости = совпадение потенциала Φ
theorem reversible_iff_equipotential (us vs : List Interval) (hlen : us.length = vs.length) :
    dIQE us vs = dIQE vs us ↔ pot us = pot vs := by
  have h := dIQE_antisymm us vs hlen
  omega

-- Лемма 4: телескопическая сумма асимметрии вдоль пути (закон Гесса и сдвиг слоя F)
def pathAsym (Φ : α → Int) : List α → Int
  | [] => 0
  | [_] => 0
  | x :: y :: rest => (Φ x - Φ y) + pathAsym Φ (y :: rest)

theorem pathAsym_telescope (Φ : α → Int) (x : α) (rest : List α) :
    pathAsym Φ (x :: rest) = Φ x - Φ (rest.getLastD x) := by
  induction rest generalizing x with
  | nil => simp [pathAsym]
  | cons y ys ih =>
    have h := ih y
    simp only [pathAsym, List.getLastD_cons]
    omega

-- Следствие 4a: в замкнутом цикле тотального пространства E асимметрия строго 0
theorem closed_cycle_zero_asym (Φ : α → Int) (x : α) (rest : List α)
    (hclosed : rest.getLastD x = x) :
    pathAsym Φ (x :: rest) = 0 := by
  rw [pathAsym_telescope, hclosed]
  omega

-- Следствие 4b: для цикла в базе B (b_n = b_0) с открытым слоем (f_0 -> f_n)
-- асимметрия цикла равна ровно перепаду потенциала на концах слоя F_x
theorem getLastD_append_singleton (xs : List α) (d x : α) :
    (xs ++ [x]).getLastD d = x := by
  induction xs generalizing d with
  | nil => rfl
  | cons y ys ih =>
    simp only [List.cons_append, List.getLastD_cons]
    exact ih y

theorem base_cycle_fiber_drop {B F : Type} (Φ : B × F → Int)
    (b0 : B) (f0 fn : F) (mid : List (B × F)) :
    pathAsym Φ ((b0, f0) :: (mid ++ [(b0, fn)])) = Φ (b0, f0) - Φ (b0, fn) := by
  rw [pathAsym_telescope]
  rw [getLastD_append_singleton]

#print axioms dIQE_antisymm
#print axioms reversible_iff_equipotential
#print axioms closed_cycle_zero_asym
#print axioms base_cycle_fiber_drop
