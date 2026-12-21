/-!
  H2QEvo_PR_Invariants.lean
  =========================
  Self-contained, zero-dependency, literal zero-assumption Lean 4.36.0 formal
  verification suite covering all three merged H2Q-Evo PR streams:

    1. PR #11 — Memory Manager & Daemon Loop Invariants
       - `bounded_append_len_le` (+ multi-step `bounded_fold_len_le`)
       - `aggregate_conservation` (+ `evicted_failure_still_flagged`)
       - `checkpoint_seq_injective` (+ `checkpoint_same_second_distinct`, `checkpoint_trace_nodup`)
       - `stream_cap_bounded` (+ `stream_zero_cap_truncated_iff`)

    2. PR #12 — Topo Engine, Causal Shift & Base36 Invariants
       - `padic_prec_mask_safe` (+ `padic_congruence_class_bounded`)
       - `truncation_counter_bound` (+ `prop_counters_disjoint_bound`)
       - `causal_shift_index_safe` (+ `causal_shift_window_nonempty`)
       - `base36_roundtrip_nonneg` (+ `base36_encode_decode_roundtrip`)

    3. PR #5 Extracted Quantum Layer — Exact Algebraic & QEC Invariants
       - `hadamard_vs_rx_separation`
       - `u3_bad_formula_not_unit`
       - `u3_correct_quat_norm_scaled` (+ `u3_correct_quat_unit_norm`, `u3_correct_quat_matches_matrix`)
       - `bitflip_3qubit_syndrome_recovery` (+ `bitflip_3qubit_majority_recovery`)
       - `bitflip_phase_error_undetected` (+ `bitflip_z0_commutes_stabilizers`)
       - `depolarizing_kraus_trace_preserved` (+ `depolarizing_kraus_matrix_completeness`)
       - `mat2g_det_mul`
       - `quat_to_mat_mul_hom`
       - `quat_det_eq_norm`
       - `quat_euler_4sq_norm` (+ `quat_unit_closure`)

  Zero imports, zero placeholders, and every headline theorem depends on `[]` (no assumptions).
-/

namespace H2QEvo

/-! ## Section 0: Zero-Assumption Nat, Bool, List, Div/Mod, and Int Foundations -/

private theorem nat_zero_add : ∀ n : Nat, 0 + n = n
  | 0 => rfl
  | n + 1 => congrArg Nat.succ (nat_zero_add n)

private theorem nat_succ_add : ∀ m n : Nat, (m + 1) + n = (m + n) + 1
  | _, 0 => rfl
  | m, n + 1 => congrArg Nat.succ (nat_succ_add m n)

private theorem nat_add_comm : ∀ m n : Nat, m + n = n + m
  | m, 0 => (nat_zero_add m).symm
  | m, n + 1 => Eq.trans (congrArg Nat.succ (nat_add_comm m n)) (nat_succ_add n m).symm

private theorem nat_add_assoc : ∀ a b c : Nat, (a + b) + c = a + (b + c)
  | _, _, 0 => rfl
  | a, b, c + 1 => congrArg Nat.succ (nat_add_assoc a b c)

private theorem nat_add_right_cancel : ∀ {a b c : Nat}, a + c = b + c → a = b
  | _, _, 0, h => h
  | _, _, _ + 1, h => nat_add_right_cancel (Nat.succ.inj h)

private theorem nat_add_left_cancel {a b c : Nat} (h : c + a = c + b) : a = b :=
  nat_add_right_cancel (Eq.trans (nat_add_comm a c) (Eq.trans h (nat_add_comm c b)))

private theorem nat_sub_zero (n : Nat) : n - 0 = n := rfl

private theorem nat_zero_sub : ∀ n : Nat, 0 - n = 0
  | 0 => rfl
  | n + 1 => congrArg Nat.pred (nat_zero_sub n)

private theorem nat_sub_succ_succ : ∀ m n : Nat, (m + 1) - (n + 1) = m - n
  | _, 0 => rfl
  | m, n + 1 => congrArg Nat.pred (nat_sub_succ_succ m n)

private theorem nat_le_refl (n : Nat) : n ≤ n := Nat.le.refl

private theorem nat_le_trans {a b c : Nat} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c :=
  Nat.le_trans h1 h2

private theorem nat_add_sub_cancel : ∀ m n : Nat, (m + n) - n = m
  | _, 0 => rfl
  | m, n + 1 => Eq.trans (nat_sub_succ_succ (m + n) n) (nat_add_sub_cancel m n)

private theorem nat_add_sub_cancel_left (m n : Nat) : (m + n) - m = n :=
  Eq.trans (congrArg (fun x => x - m) (nat_add_comm m n)) (nat_add_sub_cancel n m)

private theorem nat_sub_add_cancel : ∀ {m n : Nat}, n ≤ m → (m - n) + n = m
  | _, 0, _ => rfl
  | 0, _ + 1, h => absurd h (Nat.not_succ_le_zero _)
  | m + 1, n + 1, h =>
    have hmn : n ≤ m := Nat.le_of_succ_le_succ h
    calc ((m + 1) - (n + 1)) + (n + 1)
        = (m - n) + (n + 1) := congrArg (fun x => x + (n + 1)) (nat_sub_succ_succ m n)
      _ = ((m - n) + n) + 1 := rfl
      _ = m + 1 := congrArg Nat.succ (nat_sub_add_cancel hmn)

private theorem nat_sub_eq_zero_of_le : ∀ {m n : Nat}, m ≤ n → m - n = 0
  | 0, n, _ => nat_zero_sub n
  | _ + 1, 0, h => absurd h (Nat.not_succ_le_zero _)
  | m + 1, n + 1, h =>
    Eq.trans (nat_sub_succ_succ m n) (nat_sub_eq_zero_of_le (Nat.le_of_succ_le_succ h))

private theorem nat_sub_pos_of_lt : ∀ {m n : Nat}, m < n → 0 < n - m
  | 0, _, h => h
  | _ + 1, 0, h => absurd h (Nat.not_succ_le_zero _)
  | m + 1, n + 1, h =>
    (nat_sub_succ_succ n m).symm ▸ nat_sub_pos_of_lt (Nat.le_of_succ_le_succ h)

private theorem nat_sub_lt_self : ∀ {m n : Nat}, 0 < m → 0 < n → m - n < m
  | 0, _, hm, _ => absurd hm (Nat.lt_irrefl 0)
  | _, 0, _, hn => absurd hn (Nat.lt_irrefl 0)
  | m + 1, n + 1, _, _ =>
    match Nat.lt_or_ge n m with
    | Or.inl hlt => by
      have hmpos : 0 < m := Nat.lt_of_le_of_lt (Nat.zero_le n) hlt
      match n with
      | 0 =>
        rw [nat_sub_succ_succ]
        exact Nat.lt_succ_self m
      | k + 1 =>
        rw [nat_sub_succ_succ]
        exact Nat.lt_trans (nat_sub_lt_self hmpos (Nat.zero_lt_succ k)) (Nat.lt_succ_self m)
    | Or.inr hge => by
      rw [nat_sub_succ_succ, nat_sub_eq_zero_of_le hge]
      exact Nat.zero_lt_succ m

private theorem nat_zero_mul : ∀ n : Nat, 0 * n = 0
  | 0 => rfl
  | n + 1 => nat_zero_mul n

private theorem nat_one_mul : ∀ n : Nat, 1 * n = n
  | 0 => rfl
  | n + 1 => congrArg Nat.succ (nat_one_mul n)

private theorem nat_mul_one : ∀ n : Nat, n * 1 = n := nat_zero_add

private theorem nat_add_mul : ∀ a b c : Nat, (a + b) * c = a * c + b * c
  | _, _, 0 => rfl
  | a, b, c + 1 =>
    let ih := nat_add_mul a b c
    calc (a + b) * (c + 1)
        = (a + b) * c + (a + b) := rfl
      _ = (a * c + b * c) + (a + b) := congrArg (fun x => x + (a + b)) ih
      _ = a * c + (b * c + (a + b)) := nat_add_assoc _ _ _
      _ = a * c + ((b * c + a) + b) := congrArg (fun x => a * c + x) (nat_add_assoc _ _ _).symm
      _ = a * c + ((a + b * c) + b) := congrArg (fun x => a * c + (x + b)) (nat_add_comm _ _)
      _ = a * c + (a + (b * c + b)) := congrArg (fun x => a * c + x) (nat_add_assoc _ _ _)
      _ = (a * c + a) + (b * c + b) := (nat_add_assoc _ _ _).symm
      _ = a * (c + 1) + b * (c + 1) := rfl

private theorem nat_mul_add : ∀ a b c : Nat, a * (b + c) = a * b + a * c
  | _, _, 0 => rfl
  | a, b, c + 1 =>
    calc a * (b + (c + 1))
        = a * (b + c) + a := rfl
      _ = (a * b + a * c) + a := congrArg (fun x => x + a) (nat_mul_add a b c)
      _ = a * b + (a * c + a) := nat_add_assoc _ _ _

private theorem nat_mul_assoc : ∀ a b c : Nat, (a * b) * c = a * (b * c)
  | _, _, 0 => rfl
  | a, b, c + 1 =>
    calc (a * b) * (c + 1)
        = (a * b) * c + a * b := rfl
      _ = a * (b * c) + a * b := congrArg (fun x => x + a * b) (nat_mul_assoc a b c)
      _ = a * (b * c + b) := (nat_mul_add a (b * c) b).symm

private theorem nat_mul_comm (a b : Nat) : a * b = b * a := Nat.mul_comm a b

private theorem nat_add_add_comm (a b c d : Nat) : (a + b) + (c + d) = (a + c) + (b + d) :=
  calc (a + b) + (c + d)
      = a + (b + (c + d)) := nat_add_assoc a b (c + d)
    _ = a + ((b + c) + d) := congrArg (fun x => a + x) (nat_add_assoc b c d).symm
    _ = a + ((c + b) + d) := congrArg (fun x => a + (x + d)) (nat_add_comm b c)
    _ = a + (c + (b + d)) := congrArg (fun x => a + x) (nat_add_assoc c b d)
    _ = (a + c) + (b + d) := (nat_add_assoc a c (b + d)).symm

private theorem nat_mul_le_mul_left : ∀ {a b : Nat}, a ≤ b → ∀ k : Nat, k * a ≤ k * b
  | _, _, _, 0 => by
    rw [nat_zero_mul, nat_zero_mul]
    exact nat_le_refl 0
  | a, b, h, k + 1 => by
    have ih := nat_mul_le_mul_left h k
    have hstep1 : (k + 1) * a = k * a + a :=
      Eq.trans (nat_add_mul k 1 a) (congrArg (fun x => k * a + x) (nat_one_mul a))
    have hstep2 : (k + 1) * b = k * b + b :=
      Eq.trans (nat_add_mul k 1 b) (congrArg (fun x => k * b + x) (nat_one_mul b))
    rw [hstep1, hstep2]
    exact Nat.add_le_add ih h

private theorem nat_length_append {α : Type} : ∀ xs ys : List α, (xs ++ ys).length = xs.length + ys.length
  | [], ys => (nat_zero_add ys.length).symm
  | _ :: xs, ys =>
    Eq.trans (congrArg Nat.succ (nat_length_append xs ys)) (nat_succ_add xs.length ys.length).symm

private theorem nat_length_drop {α : Type} : ∀ (k : Nat) (xs : List α), (xs.drop k).length = xs.length - k
  | 0, _ => rfl
  | k + 1, [] => (nat_zero_sub (k + 1)).symm
  | k + 1, _ :: xs =>
    Eq.trans (nat_length_drop k xs) (nat_sub_succ_succ xs.length k).symm

private theorem nat_length_take_le {α : Type} : ∀ (k : Nat) (xs : List α), (xs.take k).length ≤ k
  | 0, _ => Nat.zero_le 0
  | _ + 1, [] => Nat.zero_le _
  | k + 1, _ :: xs => Nat.succ_le_succ (nat_length_take_le k xs)

private theorem nat_take_zero {α : Type} : ∀ xs : List α, xs.take 0 = []
  | [] => rfl
  | _ :: _ => rfl

private theorem bool_or_true_right : ∀ b : Bool, (b || true) = true
  | false => rfl
  | true => rfl

private theorem bool_or_false_right : ∀ b : Bool, (b || false) = b
  | false => rfl
  | true => rfl

private theorem bool_or_assoc : ∀ a b c : Bool, ((a || b) || c) = (a || (b || c))
  | false, _, _ => rfl
  | true, _, _ => rfl

/-! ### Zero-Assumption `Nat.div` and `Nat.mod` Theorems (via `eq_1` only) -/

private theorem nat_div_go_fuel_irrel (y : Nat) (hy : 0 < y) :
    ∀ (f1 f2 x : Nat) (h1 : x < f1) (h2 : x < f2),
      Nat.div.go y hy f1 x h1 = Nat.div.go y hy f2 x h2
  | 0, _, x, h1, _ => absurd h1 (Nat.not_lt_zero x)
  | _, 0, x, _, h2 => absurd h2 (Nat.not_lt_zero x)
  | f1 + 1, f2 + 1, x, h1, h2 => by
    rw [Nat.div.go.eq_1, Nat.div.go.eq_1]
    exact
      match Nat.lt_or_ge x y with
      | Or.inl hlt => by
        rw [dite_eq_right (Nat.not_le_of_lt hlt), dite_eq_right (Nat.not_le_of_lt hlt)]
      | Or.inr hge => by
        rw [dite_eq_left hge, dite_eq_left hge]
        have hxpos : 0 < x := Nat.lt_of_lt_of_le hy hge
        have hsub : x - y < x := nat_sub_lt_self hxpos hy
        exact congrArg Nat.succ (nat_div_go_fuel_irrel y hy f1 f2 (x - y)
          (Nat.lt_of_lt_of_le hsub (Nat.le_of_lt_succ h1))
          (Nat.lt_of_lt_of_le hsub (Nat.le_of_lt_succ h2)))

private theorem nat_mod_go_fuel_irrel (y : Nat) (hy : 0 < y) :
    ∀ (f1 f2 x : Nat) (h1 : x < f1) (h2 : x < f2),
      Nat.modCore.go y hy f1 x h1 = Nat.modCore.go y hy f2 x h2
  | 0, _, x, h1, _ => absurd h1 (Nat.not_lt_zero x)
  | _, 0, x, _, h2 => absurd h2 (Nat.not_lt_zero x)
  | f1 + 1, f2 + 1, x, h1, h2 => by
    rw [Nat.modCore.go.eq_1, Nat.modCore.go.eq_1]
    exact
      match Nat.lt_or_ge x y with
      | Or.inl hlt => by
        rw [dite_eq_right (Nat.not_le_of_lt hlt), dite_eq_right (Nat.not_le_of_lt hlt)]
      | Or.inr hge => by
        rw [dite_eq_left hge, dite_eq_left hge]
        have hxpos : 0 < x := Nat.lt_of_lt_of_le hy hge
        have hsub : x - y < x := nat_sub_lt_self hxpos hy
        exact nat_mod_go_fuel_irrel y hy f1 f2 (x - y)
          (Nat.lt_of_lt_of_le hsub (Nat.le_of_lt_succ h1))
          (Nat.lt_of_lt_of_le hsub (Nat.le_of_lt_succ h2))

private theorem nat_div_eq_of_lt' {x y : Nat} (hy : 0 < y) (h : x < y) : x / y = 0 := by
  change x.div y = 0
  rw [Nat.div.eq_1, dite_eq_left hy, Nat.div.go.eq_1, dite_eq_right (Nat.not_le_of_lt h)]

private theorem nat_div_eq_sub_div' {x y : Nat} (hy : 0 < y) (h : y ≤ x) :
    x / y = (x - y) / y + 1 := by
  change x.div y = (x - y).div y + 1
  rw [Nat.div.eq_1 x y, dite_eq_left hy, Nat.div.go.eq_1, dite_eq_left h,
      Nat.div.eq_1 (x - y) y, dite_eq_left hy]
  exact congrArg Nat.succ (nat_div_go_fuel_irrel y hy x (x - y).succ (x - y) _ _)

private theorem nat_mod_eq_modCore (x y : Nat) (hy : 0 < y) : x % y = Nat.modCore x y :=
  match x with
  | 0 => by
    change (0 : Nat) = Nat.modCore 0 y
    rw [Nat.modCore.eq_1, dite_eq_left hy, Nat.modCore.go.eq_1, dite_eq_right (Nat.not_le_of_lt hy)]
  | n + 1 => by
    change (if y ≤ n + 1 then Nat.modCore (n + 1) y else n + 1) = Nat.modCore (n + 1) y
    exact
      match Nat.lt_or_ge (n + 1) y with
      | Or.inl hlt => by
        rw [ite_eq_right (Nat.not_le_of_lt hlt),
            Nat.modCore.eq_1, dite_eq_left hy, Nat.modCore.go.eq_1, dite_eq_right (Nat.not_le_of_lt hlt)]
      | Or.inr hge => by
        rw [ite_eq_left hge]

private theorem nat_mod_eq_of_lt' {x y : Nat} (hy : 0 < y) (h : x < y) : x % y = x := by
  rw [nat_mod_eq_modCore x y hy, Nat.modCore.eq_1, dite_eq_left hy, Nat.modCore.go.eq_1,
      dite_eq_right (Nat.not_le_of_lt h)]

private theorem nat_mod_eq_sub_mod' {x y : Nat} (hy : 0 < y) (h : y ≤ x) :
    x % y = (x - y) % y := by
  rw [nat_mod_eq_modCore x y hy, nat_mod_eq_modCore (x - y) y hy,
      Nat.modCore.eq_1 x y, dite_eq_left hy, Nat.modCore.go.eq_1, dite_eq_left h,
      Nat.modCore.eq_1 (x - y) y, dite_eq_left hy]
  exact nat_mod_go_fuel_irrel y hy x (x - y).succ (x - y) _ _

private theorem nat_add_mul_mod_right (d b : Nat) (hb : 0 < b) :
    ∀ q : Nat, (d + b * q) % b = d % b
  | 0 => rfl
  | q + 1 => by
    have hge : b ≤ d + b * q + b := Nat.le_add_left b (d + b * q)
    change (d + (b * q + b)) % b = d % b
    rw [← nat_add_assoc, nat_mod_eq_sub_mod' hb hge, nat_add_sub_cancel]
    exact nat_add_mul_mod_right d b hb q

private theorem nat_add_mul_div_right (d b : Nat) (hb : 0 < b) :
    ∀ q : Nat, (d + b * q) / b = d / b + q
  | 0 => rfl
  | q + 1 => by
    have hge : b ≤ d + b * q + b := Nat.le_add_left b (d + b * q)
    change (d + (b * q + b)) / b = d / b + (q + 1)
    rw [← nat_add_assoc, nat_div_eq_sub_div' hb hge, nat_add_sub_cancel]
    exact congrArg Nat.succ (nat_add_mul_div_right d b hb q)

private theorem nat_div_add_mod_fuel (b : Nat) (hb : 0 < b) :
    ∀ (fuel n : Nat), n ≤ fuel → b * (n / b) + n % b = n
  | 0, n, h => by
    have hn0 : n = 0 := Nat.eq_zero_of_le_zero h
    rw [hn0, nat_div_eq_of_lt' hb hb, nat_mod_eq_of_lt' hb hb]
    rfl
  | fuel + 1, n, h =>
    match Nat.lt_or_ge n b with
    | Or.inl hlt => by
      rw [nat_div_eq_of_lt' hb hlt, nat_mod_eq_of_lt' hb hlt]
      exact nat_zero_add n
    | Or.inr hge => by
      have hpos : 0 < n := Nat.lt_of_lt_of_le hb hge
      have hlt_n : n - b < n := nat_sub_lt_self hpos hb
      have ih := nat_div_add_mod_fuel b hb fuel (n - b)
        (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hlt_n h))
      rw [nat_div_eq_sub_div' hb hge, nat_mod_eq_sub_mod' hb hge]
      calc b * ((n - b) / b + 1) + (n - b) % b
          = (b * ((n - b) / b) + b) + (n - b) % b := rfl
        _ = b * ((n - b) / b) + (b + (n - b) % b) := nat_add_assoc _ _ _
        _ = b * ((n - b) / b) + ((n - b) % b + b) :=
            congrArg (fun x => b * ((n - b) / b) + x) (nat_add_comm _ _)
        _ = (b * ((n - b) / b) + (n - b) % b) + b := (nat_add_assoc _ _ _).symm
        _ = (n - b) + b := congrArg (fun x => x + b) ih
        _ = n := nat_sub_add_cancel hge

private theorem nat_div_add_mod' (n b : Nat) (hb : 0 < b) : b * (n / b) + n % b = n :=
  nat_div_add_mod_fuel b hb n n (nat_le_refl n)

private theorem nat_div_lt_self' {n b : Nat} (hn : 0 < n) (hb : 1 < b) : n / b < n := by
  have hbpos : 0 < b := Nat.lt_trans (Nat.zero_lt_succ 0) hb
  match Nat.lt_or_ge n b with
  | Or.inl hlt =>
    rw [nat_div_eq_of_lt' hbpos hlt]
    exact hn
  | Or.inr hge =>
    have hsub_lt : n - b < n := nat_sub_lt_self hn hbpos
    have hmod_le : n % b ≤ n := Nat.le_of_lt (Nat.lt_of_lt_of_le (Nat.mod_lt n hbpos) hge)
    have hdm : b * (n / b) + n % b = n := nat_div_add_mod' n b hbpos
    have h2q_le : 2 * (n / b) ≤ b * (n / b) := by
      have : 2 * (n / b) = (n / b) * 2 := nat_mul_comm 2 (n / b)
      have : b * (n / b) = (n / b) * b := nat_mul_comm b (n / b)
      rw [nat_mul_comm 2 (n / b), nat_mul_comm b (n / b)]
      exact nat_mul_le_mul_left hb (n / b)
    have hq_pos : 0 < n / b := by
      rw [nat_div_eq_sub_div' hbpos hge]
      exact Nat.zero_lt_succ _
    have h2q_gt_q : n / b < 2 * (n / b) := by
      have heq : 2 * (n / b) = n / b + n / b :=
        calc 2 * (n / b)
            = (n / b) * 2 := nat_mul_comm 2 (n / b)
          _ = (n / b) * 1 + (n / b) := rfl
          _ = n / b + n / b := congrArg (fun x => x + n / b) (nat_mul_one (n / b))
      rw [heq]
      exact Nat.lt_add_of_pos_right hq_pos
    have hble : b * (n / b) ≤ n :=
      calc b * (n / b)
          ≤ b * (n / b) + n % b := Nat.le_add_right (b * (n / b)) (n % b)
        _ = n := hdm
    exact Nat.lt_of_lt_of_le h2q_gt_q (nat_le_trans h2q_le hble)

/-! ### Zero-Assumption `Int` Ring Foundation (via `Int.subNatNat` Quotient-Free Bridge) -/

private theorem int_subNatNat_eq_of_cross : ∀ {a b c d : Nat},
    a + d = b + c → Int.subNatNat a b = Int.subNatNat c d
  | a, b, c, d, hcross => by
    unfold Int.subNatNat
    cases hb : b - a with
    | zero =>
      have hba : b ≤ a := Nat.le_of_not_lt (fun hlt => by
        have hp : 0 < b - a := nat_sub_pos_of_lt hlt
        rw [hb] at hp
        exact Nat.lt_irrefl 0 hp)
      cases hd : d - c with
      | zero =>
        have hdc : d ≤ c := Nat.le_of_not_lt (fun hlt => by
          have hp : 0 < d - c := nat_sub_pos_of_lt hlt
          rw [hd] at hp
          exact Nat.lt_irrefl 0 hp)
        apply congrArg Int.ofNat
        have h1 : (a - b) + (b + d) = (c - d) + (b + d) :=
          calc (a - b) + (b + d)
              = ((a - b) + b) + d := (nat_add_assoc _ _ _).symm
            _ = a + d := congrArg (fun x => x + d) (nat_sub_add_cancel hba)
            _ = b + c := hcross
            _ = b + ((c - d) + d) := congrArg (fun x => b + x) (nat_sub_add_cancel hdc).symm
            _ = (b + (c - d)) + d := (nat_add_assoc _ _ _).symm
            _ = ((c - d) + b) + d := congrArg (fun x => x + d) (nat_add_comm b (c - d))
            _ = (c - d) + (b + d) := nat_add_assoc _ _ _
        exact nat_add_right_cancel h1
      | succ j =>
        have hcd : c < d := by
          match Nat.lt_or_ge c d with
          | Or.inl hlt => exact hlt
          | Or.inr hge =>
            have hz : d - c = 0 := nat_sub_eq_zero_of_le hge
            rw [hz] at hd
            exact Nat.noConfusion hd
        have hlt1 : b + c < b + d := Nat.add_lt_add_left hcd b
        have hle2 : b + d ≤ a + d := Nat.add_le_add_right hba d
        have hlt3 : a + d < a + d := Nat.lt_of_lt_of_le (hcross ▸ hlt1) hle2
        exact absurd hlt3 (Nat.lt_irrefl (a + d))
    | succ k =>
      have hab : a < b := by
        match Nat.lt_or_ge a b with
        | Or.inl hlt => exact hlt
        | Or.inr hge =>
          have hz : b - a = 0 := nat_sub_eq_zero_of_le hge
          rw [hz] at hb
          exact Nat.noConfusion hb
      cases hd : d - c with
      | zero =>
        have hdc : d ≤ c := Nat.le_of_not_lt (fun hlt => by
          have hp : 0 < d - c := nat_sub_pos_of_lt hlt
          rw [hd] at hp
          exact Nat.lt_irrefl 0 hp)
        have hlt1 : a + d < b + d := Nat.add_lt_add_right hab d
        have hle2 : b + d ≤ b + c := Nat.add_le_add_left hdc b
        have hlt3 : b + c < b + c := Nat.lt_of_lt_of_le (hcross.symm ▸ hlt1) hle2
        exact absurd hlt3 (Nat.lt_irrefl (b + c))
      | succ j =>
        have hcd : c < d := by
          match Nat.lt_or_ge c d with
          | Or.inl hlt => exact hlt
          | Or.inr hge =>
            have hz : d - c = 0 := nat_sub_eq_zero_of_le hge
            rw [hz] at hd
            exact Nat.noConfusion hd
        have hbk : b = a + (k + 1) := by
          have hc := nat_sub_add_cancel (Nat.le_of_lt hab)
          rw [hb, nat_add_comm] at hc
          exact hc.symm
        have hdj : d = c + (j + 1) := by
          have hc := nat_sub_add_cancel (Nat.le_of_lt hcd)
          rw [hd, nat_add_comm] at hc
          exact hc.symm
        have heq : (a + c) + (j + 1) = (a + c) + (k + 1) := by
          calc (a + c) + (j + 1)
              = a + (c + (j + 1)) := nat_add_assoc a c (j + 1)
            _ = a + d := congrArg (fun x => a + x) hdj.symm
            _ = b + c := hcross
            _ = (a + (k + 1)) + c := congrArg (fun x => x + c) hbk
            _ = a + ((k + 1) + c) := nat_add_assoc a (k + 1) c
            _ = a + (c + (k + 1)) := congrArg (fun x => a + x) (nat_add_comm (k + 1) c)
            _ = (a + c) + (k + 1) := (nat_add_assoc a c (k + 1)).symm
        have hjk : j = k := Nat.succ.inj (nat_add_left_cancel heq)
        exact congrArg Int.negSucc hjk.symm

private theorem int_subNatNat_cases (a b : Nat) :
    (∃ m : Nat, Int.subNatNat a b = Int.ofNat m ∧ a = m + b)
    ∨ (∃ k : Nat, Int.subNatNat a b = Int.negSucc k ∧ b = a + (k + 1)) := by
  unfold Int.subNatNat
  cases h : b - a with
  | zero =>
    have hba : b ≤ a := Nat.le_of_not_lt (fun hlt => by
      have hp : 0 < b - a := nat_sub_pos_of_lt hlt
      rw [h] at hp
      exact Nat.lt_irrefl 0 hp)
    exact Or.inl ⟨a - b, rfl, (nat_sub_add_cancel hba).symm⟩
  | succ k =>
    have hab : a ≤ b := by
      match Nat.lt_or_ge b a with
      | Or.inl hlt =>
        have hz : b - a = 0 := nat_sub_eq_zero_of_le (Nat.le_of_lt hlt)
        rw [hz] at h
        exact Nat.noConfusion h
      | Or.inr hge => exact hge
    have hb : b = a + (k + 1) := by
      have hc := nat_sub_add_cancel hab
      rw [h, nat_add_comm] at hc
      exact hc.symm
    exact Or.inr ⟨k, rfl, hb⟩

private theorem int_ofNat_eq_subNatNat (m : Nat) : Int.ofNat m = Int.subNatNat m 0 := by
  unfold Int.subNatNat
  rw [nat_zero_sub, nat_sub_zero]

private theorem int_negSucc_eq_subNatNat (k : Nat) : Int.negSucc k = Int.subNatNat 0 (k + 1) := by
  unfold Int.subNatNat
  rw [nat_sub_zero]

private theorem int_negOfNat_eq_subNatNat : ∀ m : Nat, Int.negOfNat m = Int.subNatNat 0 m
  | 0 => rfl
  | k + 1 => int_negSucc_eq_subNatNat k

private theorem int_add_subNatNat (a b c d : Nat) :
    Int.subNatNat a b + Int.subNatNat c d = Int.subNatNat (a + c) (b + d) :=
  match int_subNatNat_cases a b, int_subNatNat_cases c d with
  | Or.inl ⟨m, h1, ha⟩, Or.inl ⟨n, h2, hc⟩ => by
    rw [h1, h2]
    change Int.ofNat (m + n) = Int.subNatNat (a + c) (b + d)
    rw [int_ofNat_eq_subNatNat]
    apply int_subNatNat_eq_of_cross
    rw [ha, hc, nat_zero_add]
    exact (nat_add_add_comm m b n d).symm
  | Or.inl ⟨m, h1, ha⟩, Or.inr ⟨j, h2, hd⟩ => by
    rw [h1, h2]
    change Int.subNatNat m (j + 1) = Int.subNatNat (a + c) (b + d)
    apply int_subNatNat_eq_of_cross
    rw [ha, hd]
    calc m + (b + (c + (j + 1)))
        = (m + b) + (c + (j + 1)) := (nat_add_assoc _ _ _).symm
      _ = (j + 1) + ((m + b) + c) := by
            rw [nat_add_comm c (j + 1), ← nat_add_assoc, nat_add_comm (m + b) (j + 1), nat_add_assoc]
  | Or.inr ⟨k, h1, hb⟩, Or.inl ⟨n, h2, hc⟩ => by
    rw [h1, h2]
    change Int.subNatNat n (k + 1) = Int.subNatNat (a + c) (b + d)
    apply int_subNatNat_eq_of_cross
    rw [hb, hc]
    calc n + ((a + (k + 1)) + d)
        = (k + 1) + (a + (n + d)) := by
            rw [nat_add_comm n, nat_add_assoc (a + (k + 1)) d n, nat_add_comm d n,
                nat_add_comm a (k + 1), nat_add_assoc]
      _ = (k + 1) + ((a + n) + d) := congrArg (fun x => (k + 1) + x) (nat_add_assoc a n d).symm
      _ = (k + 1) + (a + (n + d)) := congrArg (fun x => (k + 1) + x) (nat_add_assoc a n d)
  | Or.inr ⟨k, h1, hb⟩, Or.inr ⟨j, h2, hd⟩ => by
    rw [h1, h2]
    change Int.negSucc (k + j).succ = Int.subNatNat (a + c) (b + d)
    rw [int_negSucc_eq_subNatNat]
    apply int_subNatNat_eq_of_cross
    rw [hb, hd, nat_zero_add]
    have hkj : (k + 1) + (j + 1) = (k + j).succ.succ := by
      change (k + 1) + (j + 1) = ((k + j) + 1) + 1
      exact nat_succ_add k (j + 1)
    calc (a + (k + 1)) + (c + (j + 1))
        = (a + c) + ((k + 1) + (j + 1)) := nat_add_add_comm a (k + 1) c (j + 1)
      _ = ((k + 1) + (j + 1)) + (a + c) := nat_add_comm _ _
      _ = (k + j).succ.succ + (a + c) := congrArg (fun x => x + (a + c)) hkj

private theorem int_neg_subNatNat (a b : Nat) :
    -(Int.subNatNat a b) = Int.subNatNat b a :=
  match int_subNatNat_cases a b with
  | Or.inl ⟨m, h1, ha⟩ => by
    rw [h1]
    change Int.negOfNat m = Int.subNatNat b a
    rw [int_negOfNat_eq_subNatNat]
    apply int_subNatNat_eq_of_cross
    rw [ha, nat_zero_add, nat_add_comm]
  | Or.inr ⟨k, h1, hb⟩ => by
    rw [h1]
    change Int.ofNat (k + 1) = Int.subNatNat b a
    rw [int_ofNat_eq_subNatNat]
    apply int_subNatNat_eq_of_cross
    rw [hb, nat_zero_add, nat_add_comm]

private theorem int_mul_subNatNat (a b c d : Nat) :
    Int.subNatNat a b * Int.subNatNat c d = Int.subNatNat (a * c + b * d) (a * d + b * c) :=
  match int_subNatNat_cases a b, int_subNatNat_cases c d with
  | Or.inl ⟨m, h1, ha⟩, Or.inl ⟨n, h2, hc⟩ => by
    rw [h1, h2]
    change Int.ofNat (m * n) = Int.subNatNat (a * c + b * d) (a * d + b * c)
    rw [int_ofNat_eq_subNatNat]
    apply int_subNatNat_eq_of_cross
    rw [nat_zero_add, ha, hc, nat_add_mul m b d, nat_mul_add b n d,
        nat_add_mul m b (n + d), nat_mul_add m n d, nat_mul_add b n d]
    calc m * n + ((m * d + b * d) + (b * n + b * d))
        = m * n + ((m * d + b * n) + (b * d + b * d)) :=
            congrArg (fun x => m * n + x) (nat_add_add_comm _ _ _ _)
      _ = (m * n + (m * d + b * n)) + (b * d + b * d) := (nat_add_assoc _ _ _).symm
      _ = ((m * n + m * d) + b * n) + (b * d + b * d) :=
            congrArg (fun x => x + (b * d + b * d)) (nat_add_assoc _ _ _).symm
      _ = (((m * n + m * d) + b * n) + b * d) + b * d := (nat_add_assoc _ _ _).symm
      _ = ((m * n + m * d) + (b * n + b * d)) + b * d :=
            congrArg (fun x => x + b * d) (nat_add_assoc _ _ _)
  | Or.inl ⟨m, h1, ha⟩, Or.inr ⟨j, h2, hd⟩ => by
    rw [h1, h2]
    change Int.negOfNat (m * (j + 1)) = Int.subNatNat (a * c + b * d) (a * d + b * c)
    rw [int_negOfNat_eq_subNatNat]
    apply int_subNatNat_eq_of_cross
    rw [nat_zero_add, ha, hd, nat_add_mul m b (c + (j + 1)), nat_mul_add m c (j + 1),
        nat_mul_add b c (j + 1), nat_add_mul m b c]
    calc ((m * c + m * (j + 1)) + (b * c + b * (j + 1))) + b * c
        = ((m * (j + 1) + m * c) + (b * c + b * (j + 1))) + b * c :=
            congrArg (fun x => (x + (b * c + b * (j + 1))) + b * c) (nat_add_comm _ _)
      _ = (m * (j + 1) + (m * c + (b * c + b * (j + 1)))) + b * c :=
            congrArg (fun x => x + b * c) (nat_add_assoc _ _ _)
      _ = m * (j + 1) + ((m * c + (b * c + b * (j + 1))) + b * c) := nat_add_assoc _ _ _
      _ = m * (j + 1) + (((m * c + b * c) + b * (j + 1)) + b * c) :=
            congrArg (fun x => m * (j + 1) + (x + b * c)) (nat_add_assoc _ _ _).symm
      _ = m * (j + 1) + ((m * c + b * c) + (b * (j + 1) + b * c)) :=
            congrArg (fun x => m * (j + 1) + x) (nat_add_assoc _ _ _)
      _ = m * (j + 1) + ((m * c + b * c) + (b * c + b * (j + 1))) :=
            congrArg (fun x => m * (j + 1) + ((m * c + b * c) + x)) (nat_add_comm _ _)
  | Or.inr ⟨k, h1, hb⟩, Or.inl ⟨n, h2, hc⟩ => by
    rw [h1, h2]
    change Int.negOfNat ((k + 1) * n) = Int.subNatNat (a * c + b * d) (a * d + b * c)
    rw [int_negOfNat_eq_subNatNat]
    apply int_subNatNat_eq_of_cross
    rw [nat_zero_add, hb, hc, nat_add_mul a (k + 1) (n + d), nat_mul_add a n d,
        nat_mul_add (k + 1) n d, nat_add_mul a (k + 1) d]
    calc a * d + ((a * n + a * d) + ((k + 1) * n + (k + 1) * d))
        = a * d + ((a * n + a * d) + ((k + 1) * d + (k + 1) * n)) :=
            congrArg (fun x => a * d + ((a * n + a * d) + x)) (nat_add_comm _ _)
      _ = a * d + (((a * n + a * d) + (k + 1) * d) + (k + 1) * n) :=
            congrArg (fun x => a * d + x) (nat_add_assoc _ _ _).symm
      _ = (a * d + ((a * n + a * d) + (k + 1) * d)) + (k + 1) * n := (nat_add_assoc _ _ _).symm
      _ = (k + 1) * n + (a * d + ((a * n + a * d) + (k + 1) * d)) := nat_add_comm _ _
      _ = (k + 1) * n + ((a * d + (a * n + a * d)) + (k + 1) * d) :=
            congrArg (fun x => (k + 1) * n + x) (nat_add_assoc _ _ _).symm
      _ = (k + 1) * n + (((a * n + a * d) + a * d) + (k + 1) * d) :=
            congrArg (fun x => (k + 1) * n + (x + (k + 1) * d)) (nat_add_comm _ _)
      _ = (k + 1) * n + ((a * n + a * d) + (a * d + (k + 1) * d)) :=
            congrArg (fun x => (k + 1) * n + x) (nat_add_assoc _ _ _)
  | Or.inr ⟨k, h1, hb⟩, Or.inr ⟨j, h2, hd⟩ => by
    rw [h1, h2]
    change Int.ofNat ((k + 1) * (j + 1)) = Int.subNatNat (a * c + b * d) (a * d + b * c)
    rw [int_ofNat_eq_subNatNat]
    apply int_subNatNat_eq_of_cross
    rw [nat_zero_add, hb, hd, nat_mul_add a c (j + 1), nat_add_mul a (k + 1) c,
        nat_add_mul a (k + 1) (c + (j + 1)), nat_mul_add a c (j + 1), nat_mul_add (k + 1) c (j + 1)]
    calc (k + 1) * (j + 1) + ((a * c + a * (j + 1)) + (a * c + (k + 1) * c))
        = ((a * c + a * (j + 1)) + (a * c + (k + 1) * c)) + (k + 1) * (j + 1) := nat_add_comm _ _
      _ = (a * c + a * (j + 1)) + ((a * c + (k + 1) * c) + (k + 1) * (j + 1)) := nat_add_assoc _ _ _
      _ = (a * c + a * (j + 1)) + (a * c + ((k + 1) * c + (k + 1) * (j + 1))) :=
            congrArg (fun x => (a * c + a * (j + 1)) + x) (nat_add_assoc _ _ _)
      _ = ((a * c + a * (j + 1)) + a * c) + ((k + 1) * c + (k + 1) * (j + 1)) := (nat_add_assoc _ _ _).symm
      _ = (a * c + (a * c + a * (j + 1))) + ((k + 1) * c + (k + 1) * (j + 1)) :=
            congrArg (fun x => x + ((k + 1) * c + (k + 1) * (j + 1))) (nat_add_comm _ _)
      _ = a * c + ((a * c + a * (j + 1)) + ((k + 1) * c + (k + 1) * (j + 1))) := nat_add_assoc _ _ _

private def iPos (z : Int) : Nat :=
  match z with
  | Int.ofNat n   => n
  | Int.negSucc _ => 0

private def iNeg (z : Int) : Nat :=
  match z with
  | Int.ofNat _   => 0
  | Int.negSucc k => k + 1

private theorem int_repr : ∀ z : Int, z = Int.subNatNat (iPos z) (iNeg z)
  | Int.ofNat n   => int_ofNat_eq_subNatNat n
  | Int.negSucc k => int_negSucc_eq_subNatNat k

private theorem int_add_assoc_z (x y z : Int) : (x + y) + z = x + (y + z) := by
  rw [int_repr x, int_repr y, int_repr z,
      int_add_subNatNat, int_add_subNatNat, int_add_subNatNat, int_add_subNatNat]
  apply int_subNatNat_eq_of_cross
  rw [nat_add_assoc (iPos x) (iPos y) (iPos z),
      nat_add_assoc (iNeg x) (iNeg y) (iNeg z)]
  exact nat_add_comm _ _

private theorem int_add_comm_z (x y : Int) : x + y = y + x := by
  rw [int_repr x, int_repr y, int_add_subNatNat, int_add_subNatNat]
  apply int_subNatNat_eq_of_cross
  rw [nat_add_comm (iPos x), nat_add_comm (iNeg y)]
  exact nat_add_comm _ _

private theorem int_add_zero_z (x : Int) : x + 0 = x := by
  rw [int_repr x]
  change Int.subNatNat (iPos x) (iNeg x) + Int.subNatNat 0 0 = Int.subNatNat (iPos x) (iNeg x)
  rw [int_add_subNatNat]
  rfl

private theorem int_zero_add_z (x : Int) : 0 + x = x :=
  Eq.trans (int_add_comm_z 0 x) (int_add_zero_z x)

private theorem int_neg_neg_z (x : Int) : -(-x) = x := by
  rw [int_repr x, int_neg_subNatNat, int_neg_subNatNat]

private theorem int_neg_zero_z : -(0 : Int) = 0 := rfl

private theorem int_add_neg_z (x : Int) : x + (-x) = 0 := by
  rw [int_repr x, int_neg_subNatNat, int_add_subNatNat, nat_add_comm (iNeg x) (iPos x)]
  exact Int.subNatNat_self (iPos x + iNeg x)

private theorem int_neg_add_z (x y : Int) : -(x + y) = (-x) + (-y) := by
  rw [int_repr x, int_repr y, int_add_subNatNat, int_neg_subNatNat,
      int_neg_subNatNat, int_neg_subNatNat, int_add_subNatNat]

private theorem int_mul_comm_z (x y : Int) : x * y = y * x := by
  rw [int_repr x, int_repr y, int_mul_subNatNat, int_mul_subNatNat]
  apply int_subNatNat_eq_of_cross
  rw [nat_mul_comm (iPos x) (iPos y), nat_mul_comm (iNeg x) (iNeg y),
      nat_mul_comm (iPos y) (iNeg x), nat_mul_comm (iNeg y) (iPos x),
      nat_add_comm (iNeg x * iPos y)]
  exact nat_add_comm _ _

private theorem int_mul_assoc_z (x y z : Int) : (x * y) * z = x * (y * z) := by
  rw [int_repr x, int_repr y, int_repr z,
      int_mul_subNatNat, int_mul_subNatNat, int_mul_subNatNat, int_mul_subNatNat]
  apply int_subNatNat_eq_of_cross
  rw [nat_add_mul, nat_add_mul, nat_add_mul, nat_add_mul,
      nat_mul_add, nat_mul_add, nat_mul_add, nat_mul_add,
      nat_mul_assoc, nat_mul_assoc, nat_mul_assoc, nat_mul_assoc,
      nat_mul_assoc, nat_mul_assoc, nat_mul_assoc, nat_mul_assoc]
  let a := iPos x; let b := iNeg x
  let c := iPos y; let d := iNeg y
  let e := iPos z; let f := iNeg z
  change ((a * (c * e) + b * (d * e)) + (a * (d * f) + b * (c * f)))
       + ((a * (c * f) + a * (d * e)) + (b * (c * e) + b * (d * f)))
       = ((a * (c * f) + b * (d * f)) + (a * (d * e) + b * (c * e)))
       + ((a * (c * e) + a * (d * f)) + (b * (c * f) + b * (d * e)))
  have hL : (a * (c * e) + b * (d * e)) + (a * (d * f) + b * (c * f))
          = (a * (c * e) + a * (d * f)) + (b * (c * f) + b * (d * e)) := by
    rw [nat_add_add_comm, nat_add_comm (b * (d * e)) (b * (c * f))]
  have hR : (a * (c * f) + b * (d * f)) + (a * (d * e) + b * (c * e))
          = (a * (c * f) + a * (d * e)) + (b * (c * e) + b * (d * f)) := by
    rw [nat_add_add_comm, nat_add_comm (b * (d * f)) (b * (c * e))]
  rw [hL, hR]
  exact nat_add_comm _ _

private theorem int_mul_add_z (x y z : Int) : x * (y + z) = x * y + x * z := by
  rw [int_repr x, int_repr y, int_repr z,
      int_add_subNatNat, int_mul_subNatNat, int_mul_subNatNat, int_mul_subNatNat,
      int_add_subNatNat]
  apply int_subNatNat_eq_of_cross
  rw [nat_mul_add, nat_mul_add, nat_mul_add, nat_mul_add]
  let a := iPos x; let b := iNeg x
  let c := iPos y; let d := iNeg y
  let e := iPos z; let f := iNeg z
  change ((a * c + a * e) + (b * d + b * f)) + ((a * d + b * c) + (a * f + b * e))
       = ((a * d + a * f) + (b * c + b * e)) + ((a * c + b * d) + (a * e + b * f))
  rw [nat_add_add_comm (a * c) (a * e) (b * d) (b * f),
      nat_add_add_comm (a * d) (a * f) (b * c) (b * e)]
  exact nat_add_comm _ _

private theorem int_add_mul_z (x y z : Int) : (x + y) * z = x * z + y * z :=
  calc (x + y) * z
      = z * (x + y) := int_mul_comm_z (x + y) z
    _ = z * x + z * y := int_mul_add_z z x y
    _ = x * z + y * z := by rw [int_mul_comm_z z x, int_mul_comm_z z y]

private theorem int_neg_mul_z (x y : Int) : (-x) * y = -(x * y) := by
  rw [int_repr x, int_repr y, int_neg_subNatNat, int_mul_subNatNat, int_mul_subNatNat,
      int_neg_subNatNat]
  apply int_subNatNat_eq_of_cross
  rw [nat_add_comm (iNeg x * iPos y) (iPos x * iNeg y),
      nat_add_comm (iPos x * iPos y) (iNeg x * iNeg y)]
  exact nat_add_comm _ _

private theorem int_mul_neg_z (x y : Int) : x * (-y) = -(x * y) :=
  calc x * (-y)
      = (-y) * x := int_mul_comm_z x (-y)
    _ = -(y * x) := int_neg_mul_z y x
    _ = -(x * y) := congrArg Neg.neg (int_mul_comm_z y x)

private theorem int_neg_mul_neg_z (x y : Int) : (-x) * (-y) = x * y := by
  rw [int_neg_mul_z, int_mul_neg_z, int_neg_neg_z]

private theorem int_mul_one_z (x : Int) : x * 1 = x := by
  rw [int_repr x]
  change Int.subNatNat (iPos x) (iNeg x) * Int.subNatNat 1 0 = Int.subNatNat (iPos x) (iNeg x)
  rw [int_mul_subNatNat]
  apply int_subNatNat_eq_of_cross
  rw [nat_mul_one, nat_mul_one,
      nat_mul_comm (iNeg x) 0, nat_zero_mul,
      nat_mul_comm (iPos x) 0, nat_zero_mul,
      nat_zero_add]
  exact nat_add_comm (iPos x) (iNeg x)

private theorem int_mul_zero_z (x : Int) : x * 0 = 0 := Int.mul_zero x

private theorem int_mul_mul_mul_comm (a b c d : Int) : (a * b) * (c * d) = (a * c) * (b * d) :=
  calc (a * b) * (c * d)
      = a * (b * (c * d)) := int_mul_assoc_z a b (c * d)
    _ = a * ((b * c) * d) := congrArg (fun x => a * x) (int_mul_assoc_z b c d).symm
    _ = a * ((c * b) * d) := congrArg (fun x => a * (x * d)) (int_mul_comm_z b c)
    _ = a * (c * (b * d)) := congrArg (fun x => a * x) (int_mul_assoc_z c b d)
    _ = (a * c) * (b * d) := (int_mul_assoc_z a c (b * d)).symm

private theorem int_add_add_comm (a b c d : Int) : (a + b) + (c + d) = (a + c) + (b + d) :=
  calc (a + b) + (c + d)
      = a + (b + (c + d)) := int_add_assoc_z a b (c + d)
    _ = a + ((b + c) + d) := congrArg (fun x => a + x) (int_add_assoc_z b c d).symm
    _ = a + ((c + b) + d) := congrArg (fun x => a + (x + d)) (int_add_comm_z b c)
    _ = a + (c + (b + d)) := congrArg (fun x => a + x) (int_add_assoc_z c b d)
    _ = (a + c) + (b + d) := (int_add_assoc_z a c (b + d)).symm

private theorem int_add4_perm (a b c d : Int) : ((a + b) + c) + d = (a + d) + (c + b) :=
  calc ((a + b) + c) + d
      = (a + b) + (c + d) := int_add_assoc_z (a + b) c d
    _ = (a + c) + (b + d) := int_add_add_comm a b c d
    _ = (a + c) + (d + b) := congrArg (fun x => (a + c) + x) (int_add_comm_z b d)
    _ = (a + d) + (c + b) := int_add_add_comm a c d b

private theorem int_ofNat_nonneg (n : Nat) : (0 : Int) ≤ Int.ofNat n := by
  change Int.NonNeg (Int.ofNat n - 0)
  have h : Int.ofNat n - 0 = Int.ofNat n := int_add_zero_z (Int.ofNat n)
  rw [h]
  exact Int.NonNeg.mk n


/-! ## Section 1: PR #11 — Memory Manager & Daemon Loop Invariants -/

/-- Bounded sliding-window append matching `collections.deque(maxlen=cap)` semantics. -/
def boundedAppend {α : Type} (cap : Nat) (xs : List α) (x : α) : List α :=
  let dropCount := (xs.length + 1) - cap
  (xs.drop dropCount) ++ [x]

private theorem drop_append_len_le {α : Type} (cap : Nat) (xs : List α) (x : α) (hcap : 1 ≤ cap) :
    (boundedAppend cap xs x).length ≤ cap := by
  unfold boundedAppend
  rw [nat_length_append, nat_length_drop]
  change (xs.length - ((xs.length + 1) - cap)) + 1 ≤ cap
  match Nat.lt_or_ge (xs.length + 1) cap with
  | Or.inl hlt =>
    have hzero : (xs.length + 1) - cap = 0 := nat_sub_eq_zero_of_le (Nat.le_of_lt hlt)
    rw [hzero]
    exact Nat.le_of_lt hlt
  | Or.inr hge =>
    have hsub : ((xs.length + 1) - cap) + cap = xs.length + 1 := nat_sub_add_cancel hge
    have hcap_split : (cap - 1) + 1 = cap := nat_sub_add_cancel hcap
    let d := (xs.length + 1) - cap
    have h1 : ((cap - 1) + d) + 1 = xs.length + 1 :=
      calc ((cap - 1) + d) + 1
          = (cap - 1) + (d + 1) := nat_add_assoc _ _ _
        _ = (cap - 1) + (1 + d) := congrArg (fun z => (cap - 1) + z) (nat_add_comm d 1)
        _ = ((cap - 1) + 1) + d := (nat_add_assoc _ _ _).symm
        _ = cap + d := congrArg (fun z => z + d) hcap_split
        _ = d + cap := nat_add_comm cap d
        _ = xs.length + 1 := hsub
    have hx : xs.length = (cap - 1) + d := (Nat.succ.inj h1).symm
    have hstep : xs.length - d = cap - 1 :=
      Eq.trans (congrArg (fun z => z - d) hx) (nat_add_sub_cancel (cap - 1) d)
    change (xs.length - d) + 1 ≤ cap
    rw [hstep, hcap_split]
    exact nat_le_refl cap

/-- PR #11 Theorem 1a: Appending to a bounded sliding window with `cap ≥ 1` preserves `len ≤ cap`. -/
theorem bounded_append_len_le {α : Type} (cap : Nat) (xs : List α) (x : α)
    (hcap : 1 ≤ cap) (_hlen : xs.length ≤ cap) :
    (boundedAppend cap xs x).length ≤ cap :=
  drop_append_len_le cap xs x hcap

/-- PR #11 Theorem 1b: Multi-step fold of `boundedAppend` preserves `len ≤ cap`. -/
theorem bounded_fold_len_le {α : Type} (cap : Nat) (hcap : 1 ≤ cap) :
    ∀ (xs : List α) (items : List α), xs.length ≤ cap →
      (items.foldl (boundedAppend cap) xs).length ≤ cap
  | _, [], hlen => hlen
  | xs, y :: ys, hlen =>
    bounded_fold_len_le cap hcap (boundedAppend cap xs y) ys
      (bounded_append_len_le cap xs y hcap hlen)

/-- Daemon state tracking bounded recent round outcomes plus conserved aggregates. -/
structure DaemonState where
  cap       : Nat
  retained  : List Bool   -- `true` = failed round, `false` = succeeded round
  evicted   : Nat
  anyFailed : Bool
  totalSeen : Nat

def initDaemon (cap : Nat) : DaemonState :=
  { cap := cap, retained := [], evicted := 0, anyFailed := false, totalSeen := 0 }

def stepDaemon (s : DaemonState) (failed : Bool) : DaemonState :=
  let dropCount := (s.retained.length + 1) - s.cap
  { cap       := s.cap
    retained  := (s.retained.drop dropCount) ++ [failed]
    evicted   := s.evicted + dropCount
    anyFailed := s.anyFailed || failed
    totalSeen := s.totalSeen + 1 }

def runDaemonFrom (s : DaemonState) : List Bool → DaemonState
  | []      => s
  | b :: bs => runDaemonFrom (stepDaemon s b) bs

def runDaemon (cap : Nat) (events : List Bool) : DaemonState :=
  runDaemonFrom (initDaemon cap) events

def anyTrue : List Bool → Bool
  | []      => false
  | b :: bs => b || anyTrue bs

def allFalse : List Bool → Bool
  | []          => true
  | true :: _   => false
  | false :: bs => allFalse bs

private theorem step_drop_le_len (cap len : Nat) (hcap : 1 ≤ cap) :
    (len + 1) - cap ≤ len :=
  match Nat.lt_or_ge (len + 1) cap with
  | Or.inl hlt =>
    have hzero : (len + 1) - cap = 0 := nat_sub_eq_zero_of_le (Nat.le_of_lt hlt)
    by
      rw [hzero]
      exact Nat.zero_le len
  | Or.inr hge => by
    have hsub : ((len + 1) - cap) + cap = len + 1 := nat_sub_add_cancel hge
    have hle : ((len + 1) - cap) + 1 ≤ ((len + 1) - cap) + cap := Nat.add_le_add_left hcap _
    rw [hsub] at hle
    exact Nat.le_of_succ_le_succ hle

private theorem stepDaemon_inv (s : DaemonState) (b : Bool) (hcap : 1 ≤ s.cap)
    (hcons : s.evicted + s.retained.length = s.totalSeen)
    (_hlen : s.retained.length ≤ s.cap) :
    (stepDaemon s b).cap = s.cap
    ∧ (stepDaemon s b).evicted + (stepDaemon s b).retained.length = (stepDaemon s b).totalSeen
    ∧ (stepDaemon s b).retained.length ≤ s.cap
    ∧ (stepDaemon s b).totalSeen = s.totalSeen + 1
    ∧ (stepDaemon s b).anyFailed = (s.anyFailed || b) := by
  refine ⟨rfl, ?_, ?_, rfl, rfl⟩
  · change (s.evicted + ((s.retained.length + 1) - s.cap))
      + (((s.retained.drop ((s.retained.length + 1) - s.cap)) ++ [b]).length)
      = s.totalSeen + 1
    rw [nat_length_append, nat_length_drop]
    have hdle : (s.retained.length + 1) - s.cap ≤ s.retained.length :=
      step_drop_le_len s.cap s.retained.length hcap
    have hcancel : (s.retained.length - ((s.retained.length + 1) - s.cap))
        + ((s.retained.length + 1) - s.cap) = s.retained.length :=
      nat_sub_add_cancel hdle
    calc (s.evicted + ((s.retained.length + 1) - s.cap))
          + ((s.retained.length - ((s.retained.length + 1) - s.cap)) + 1)
        = s.evicted + (((s.retained.length + 1) - s.cap)
          + ((s.retained.length - ((s.retained.length + 1) - s.cap)) + 1)) :=
          nat_add_assoc _ _ _
      _ = s.evicted + ((((s.retained.length + 1) - s.cap)
          + (s.retained.length - ((s.retained.length + 1) - s.cap))) + 1) :=
          congrArg (fun x => s.evicted + x) (nat_add_assoc _ _ _).symm
      _ = s.evicted + ((((s.retained.length - ((s.retained.length + 1) - s.cap))
          + ((s.retained.length + 1) - s.cap))) + 1) :=
          congrArg (fun x => s.evicted + (x + 1)) (nat_add_comm _ _)
      _ = s.evicted + (s.retained.length + 1) :=
          congrArg (fun x => s.evicted + (x + 1)) hcancel
      _ = (s.evicted + s.retained.length) + 1 := (nat_add_assoc _ _ _).symm
      _ = s.totalSeen + 1 := congrArg Nat.succ hcons
  · exact drop_append_len_le s.cap s.retained b hcap

private theorem runDaemonFrom_inv : ∀ (events : List Bool) (s : DaemonState),
    1 ≤ s.cap →
    s.evicted + s.retained.length = s.totalSeen →
    s.retained.length ≤ s.cap →
    (runDaemonFrom s events).evicted + (runDaemonFrom s events).retained.length
      = s.totalSeen + events.length
    ∧ (runDaemonFrom s events).totalSeen = s.totalSeen + events.length
    ∧ (runDaemonFrom s events).retained.length ≤ s.cap
    ∧ (runDaemonFrom s events).anyFailed = (s.anyFailed || anyTrue events)
  | [], s, _, hcons, hlen =>
    ⟨hcons, rfl, hlen, (bool_or_false_right s.anyFailed).symm⟩
  | b :: bs, s, hcap, hcons, hlen =>
    let ⟨hc', hcons', hlen', htot', hfail'⟩ := stepDaemon_inv s b hcap hcons hlen
    let hcap' : 1 ≤ (stepDaemon s b).cap := hc'.symm ▸ hcap
    let ⟨r1, r2, r3, r4⟩ := runDaemonFrom_inv bs (stepDaemon s b) hcap' hcons' hlen'
    let htot_eq : (stepDaemon s b).totalSeen + bs.length = s.totalSeen + (bs.length + 1) :=
      calc (stepDaemon s b).totalSeen + bs.length
          = (s.totalSeen + 1) + bs.length := congrArg (fun x => x + bs.length) htot'
        _ = s.totalSeen + (1 + bs.length) := nat_add_assoc _ _ _
        _ = s.totalSeen + (bs.length + 1) :=
            congrArg (fun x => s.totalSeen + x) (nat_add_comm 1 bs.length)
    ⟨Eq.trans r1 htot_eq,
     Eq.trans r2 htot_eq,
     hc' ▸ r3,
     Eq.trans r4 (Eq.trans (congrArg (fun x => x || anyTrue bs) hfail')
       (bool_or_assoc s.anyFailed b (anyTrue bs)))⟩

private theorem anyTrue_of_mem_true : ∀ {events : List Bool},
    (∃ b, b ∈ events ∧ b = true) → anyTrue events = true
  | [], ⟨_, hmem, _⟩ => nomatch hmem
  | true :: _, _ => rfl
  | false :: bs, ⟨b, hmem, hb⟩ =>
    match b, hmem, hb with
    | false, _, hb => Bool.noConfusion hb
    | true, hmem, _ => by
      change anyTrue bs = true
      cases hmem with
      | tail _ htail => exact anyTrue_of_mem_true ⟨true, htail, rfl⟩

/-- PR #11 Theorem 2a: Exact aggregate conservation & persistent failure latch over any event log. -/
theorem aggregate_conservation (cap : Nat) (events : List Bool) (hcap : 1 ≤ cap) :
    let final := runDaemon cap events
    final.evicted + final.retained.length = events.length
    ∧ final.totalSeen = events.length
    ∧ final.retained.length ≤ cap
    ∧ final.anyFailed = anyTrue events
    ∧ ((∃ b, b ∈ events ∧ b = true) → final.anyFailed = true) :=
  let ⟨r1, r2, r3, r4⟩ := runDaemonFrom_inv events (initDaemon cap) hcap rfl (Nat.zero_le cap)
  let h0 : 0 + events.length = events.length := nat_zero_add events.length
  ⟨Eq.trans r1 h0,
   Eq.trans r2 h0,
   r3,
   r4,
   fun hmem => Eq.trans r4 (anyTrue_of_mem_true hmem)⟩

/-- PR #11 Theorem 2b: Concrete post-eviction witness — after a failure is evicted from a cap-1
    window by a subsequent success, `retained = [false]` yet `anyFailed = true` and `evicted = 1`. -/
theorem evicted_failure_still_flagged :
    let final := runDaemon 1 [true, false]
    final.evicted = 1
    ∧ final.retained = [false]
    ∧ allFalse final.retained = true
    ∧ final.anyFailed = true :=
  ⟨rfl, rfl, rfl, rfl⟩

/-- PR #11 Theorem 3a: Monotone sequence IDs make `(ts, seq)` checkpoint keys strictly distinct
    even when wall-clock timestamps collide within the same second. -/
theorem checkpoint_seq_injective (ts₁ ts₂ seq₁ seq₂ : Nat) (h : seq₁ < seq₂) :
    (ts₁, seq₁) ≠ (ts₂, seq₂) := by
  intro heq
  have hseq : seq₁ = seq₂ := congrArg Prod.snd heq
  exact Nat.lt_irrefl seq₂ (hseq ▸ h)

/-- PR #11 Theorem 3b: Same-second checkpoints with distinct sequence IDs never overwrite. -/
theorem checkpoint_same_second_distinct (ts seq₁ seq₂ : Nat) (h : seq₁ ≠ seq₂) :
    (ts, seq₁) ≠ (ts, seq₂) :=
  fun heq => h (congrArg Prod.snd heq)

/-- Build checkpoint keys with strictly increasing sequence IDs across arbitrary timestamps. -/
def assignCheckpointKeys (startSeq : Nat) : List Nat → List (Nat × Nat)
  | []           => []
  | ts :: tsRest => (ts, startSeq) :: assignCheckpointKeys (startSeq + 1) tsRest

private theorem checkpoint_keys_seq_ge : ∀ (startSeq : Nat) (tsList : List Nat) (k : Nat × Nat),
    k ∈ assignCheckpointKeys startSeq tsList → startSeq ≤ k.snd
  | _, [], _, h => nomatch h
  | startSeq, ts :: tsRest, k, h => by
    change k ∈ (ts, startSeq) :: assignCheckpointKeys (startSeq + 1) tsRest at h
    cases h with
    | head => exact nat_le_refl startSeq
    | tail _ ht =>
      exact nat_le_trans (Nat.le_succ startSeq) (checkpoint_keys_seq_ge (startSeq + 1) tsRest k ht)

/-- PR #11 Theorem 3c: Every generated checkpoint key sequence is duplicate-free (`List.Nodup`)
    even if all wall-clock timestamps are identical. -/
theorem checkpoint_trace_nodup : ∀ (startSeq : Nat) (tsList : List Nat),
    (assignCheckpointKeys startSeq tsList).Nodup
  | _, [] => List.Pairwise.nil
  | startSeq, ts :: tsRest =>
    List.Pairwise.cons
      (fun m hm =>
        checkpoint_seq_injective ts m.fst startSeq m.snd
          (Nat.lt_of_succ_le (checkpoint_keys_seq_ge (startSeq + 1) tsRest m hm)))
      (checkpoint_trace_nodup (startSeq + 1) tsRest)

/-- Bounded stream accumulator for subprocess/log output capture. -/
structure StreamAcc where
  maxChars  : Nat
  stored    : List Char
  truncated : Bool

def initStream (maxChars : Nat) : StreamAcc :=
  { maxChars := maxChars, stored := [], truncated := false }

def streamPush (s : StreamAcc) (chunk : List Char) : StreamAcc :=
  if chunk.length ≤ s.maxChars - s.stored.length then
    { maxChars := s.maxChars, stored := s.stored ++ chunk, truncated := s.truncated }
  else
    { maxChars := s.maxChars,
      stored := s.stored ++ chunk.take (s.maxChars - s.stored.length),
      truncated := true }

def runStreamFrom (s : StreamAcc) : List (List Char) → StreamAcc
  | []        => s
  | c :: rest => runStreamFrom (streamPush s c) rest

def runStream (maxChars : Nat) (chunks : List (List Char)) : StreamAcc :=
  runStreamFrom (initStream maxChars) chunks

def anyNonEmpty : List (List Char) → Bool
  | []            => false
  | [] :: rs      => anyNonEmpty rs
  | (_ :: _) :: _ => true

private theorem streamPush_len_le (s : StreamAcc) (chunk : List Char)
    (hlen : s.stored.length ≤ s.maxChars) :
    (streamPush s chunk).maxChars = s.maxChars
    ∧ (streamPush s chunk).stored.length ≤ s.maxChars :=
  match Nat.lt_or_ge (s.maxChars - s.stored.length) chunk.length with
  | Or.inr hle => by
    unfold streamPush
    rw [ite_eq_left hle]
    refine ⟨rfl, ?_⟩
    rw [nat_length_append]
    have h1 : s.stored.length + chunk.length
        ≤ s.stored.length + (s.maxChars - s.stored.length) :=
      Nat.add_le_add_left hle s.stored.length
    have hsum : s.stored.length + (s.maxChars - s.stored.length) = s.maxChars :=
      Eq.trans (nat_add_comm s.stored.length (s.maxChars - s.stored.length))
        (nat_sub_add_cancel hlen)
    exact nat_le_trans h1 (Nat.le_of_eq hsum)
  | Or.inl hlt => by
    unfold streamPush
    rw [ite_eq_right (Nat.not_le_of_lt hlt)]
    refine ⟨rfl, ?_⟩
    rw [nat_length_append]
    have ht : (chunk.take (s.maxChars - s.stored.length)).length
        ≤ s.maxChars - s.stored.length :=
      nat_length_take_le _ _
    have h1 : s.stored.length + (chunk.take (s.maxChars - s.stored.length)).length
        ≤ s.stored.length + (s.maxChars - s.stored.length) :=
      Nat.add_le_add_left ht s.stored.length
    have hsum : s.stored.length + (s.maxChars - s.stored.length) = s.maxChars :=
      Eq.trans (nat_add_comm s.stored.length (s.maxChars - s.stored.length))
        (nat_sub_add_cancel hlen)
    exact nat_le_trans h1 (Nat.le_of_eq hsum)

private theorem runStreamFrom_len_le : ∀ (chunks : List (List Char)) (s : StreamAcc),
    s.stored.length ≤ s.maxChars →
    (runStreamFrom s chunks).stored.length ≤ s.maxChars
  | [], _, hlen => hlen
  | c :: rest, s, hlen =>
    let ⟨hmax, hlen'⟩ := streamPush_len_le s c hlen
    hmax ▸ runStreamFrom_len_le rest (streamPush s c) (hmax.symm ▸ hlen')

private theorem streamPush_zero_nil (t : Bool) :
    streamPush { maxChars := 0, stored := [], truncated := t } [] =
      { maxChars := 0, stored := [], truncated := t } := rfl

private theorem streamPush_zero_cons (t : Bool) (c : Char) (cs : List Char) :
    streamPush { maxChars := 0, stored := [], truncated := t } (c :: cs) =
      { maxChars := 0, stored := [], truncated := true } := by
  change (if cs.length.succ ≤ 0 then
            ({ maxChars := 0, stored := [] ++ (c :: cs), truncated := t } : StreamAcc)
          else
            ({ maxChars := 0, stored := [] ++ (c :: cs).take 0, truncated := true } : StreamAcc)) = _
  rw [ite_eq_right (Nat.not_succ_le_zero cs.length)]
  exact congrArg (fun x => ({ maxChars := 0, stored := x, truncated := true } : StreamAcc))
    (nat_take_zero (c :: cs))

private theorem runStreamFrom_zero : ∀ (chunks : List (List Char)) (t : Bool),
    (runStreamFrom { maxChars := 0, stored := [], truncated := t } chunks).stored = []
    ∧ (runStreamFrom { maxChars := 0, stored := [], truncated := t } chunks).truncated
        = (t || anyNonEmpty chunks)
  | [], t => ⟨rfl, (bool_or_false_right t).symm⟩
  | [] :: rest, t =>
    show (runStreamFrom (streamPush { maxChars := 0, stored := [], truncated := t } []) rest).stored = []
      ∧ (runStreamFrom (streamPush { maxChars := 0, stored := [], truncated := t } []) rest).truncated
        = (t || anyNonEmpty rest) from
    (streamPush_zero_nil t).symm ▸ runStreamFrom_zero rest t
  | (c :: cs) :: rest, t =>
    let ⟨hs, ht⟩ := runStreamFrom_zero rest true
    let hpush := streamPush_zero_cons t c cs
    ⟨show (runStreamFrom (streamPush { maxChars := 0, stored := [], truncated := t } (c :: cs)) rest).stored = [] from
       hpush.symm ▸ hs,
     show (runStreamFrom (streamPush { maxChars := 0, stored := [], truncated := t } (c :: cs)) rest).truncated
        = (t || true) from
       hpush.symm ▸ Eq.trans ht (Eq.trans rfl (bool_or_true_right t).symm)⟩

/-- PR #11 Theorem 4a: Bounded stream accumulator always satisfies `stored.length ≤ maxChars`. -/
theorem stream_cap_bounded (maxChars : Nat) (chunks : List (List Char)) :
    (runStream maxChars chunks).stored.length ≤ maxChars :=
  runStreamFrom_len_le chunks (initStream maxChars) (Nat.zero_le maxChars)

/-- PR #11 Theorem 4b: When `maxChars = 0`, nothing is stored and `truncated = true` iff
    at least one non-empty chunk arrived. -/
theorem stream_zero_cap_truncated_iff (chunks : List (List Char)) :
    (runStream 0 chunks).stored = []
    ∧ (runStream 0 chunks).truncated = anyNonEmpty chunks :=
  runStreamFrom_zero chunks false


/-! ## Section 2: PR #12 — Topo Engine, Causal Shift & Base36 Invariants -/

private theorem nat_pow2_pos : ∀ n : Nat, 0 < 2 ^ n
  | 0 => Nat.zero_lt_succ 0
  | n + 1 => Nat.mul_pos (nat_pow2_pos n) (Nat.zero_lt_succ 1)

private theorem nat_pow2_lt_succ (n : Nat) : 2 ^ n < 2 ^ (n + 1) := by
  change 2 ^ n < (2 ^ n) * 2
  have h2 : (2 ^ n) * 2 = 2 ^ n + 2 ^ n :=
    congrArg (fun x => x + 2 ^ n) (nat_mul_one (2 ^ n))
  rw [h2]
  exact Nat.lt_add_of_pos_right (nat_pow2_pos n)

private theorem nat_pow2_mono : ∀ {m n : Nat}, m ≤ n → 2 ^ m ≤ 2 ^ n
  | _, 0, h => by
    cases Nat.eq_zero_of_le_zero h
    exact nat_le_refl 1
  | _, n + 1, h =>
    match Nat.eq_or_lt_of_le h with
    | Or.inl heq => heq ▸ nat_le_refl _
    | Or.inr hlt =>
      nat_le_trans (nat_pow2_mono (Nat.le_of_lt_succ hlt)) (Nat.le_of_lt (nat_pow2_lt_succ n))

/-- PR #12 Theorem 5a: For all `1 ≤ p ≤ 31`, `0 < 2^p < 2^32` — proving `1u << p` in `topo_node.c`
    neither triggers 32-bit shift UB nor wraps modulus to `0`. -/
theorem padic_prec_mask_safe (p : Nat) (h : 1 ≤ p ∧ p ≤ 31) :
    0 < 2 ^ p ∧ 2 ^ p < 2 ^ 32 :=
  ⟨nat_pow2_pos p, Nat.lt_of_le_of_lt (nat_pow2_mono h.2) (nat_pow2_lt_succ 31)⟩

/-- PR #12 Theorem 5b: Congruence class `baseId % 2^p` is strictly bounded below both `2^p` and `2^32`. -/
theorem padic_congruence_class_bounded (baseId p : Nat) (h : 1 ≤ p ∧ p ≤ 31) :
    baseId % 2 ^ p < 2 ^ p ∧ baseId % 2 ^ p < 2 ^ 32 :=
  let ⟨hpos, hlt32⟩ := padic_prec_mask_safe p h
  let hmod := Nat.mod_lt baseId hpos
  ⟨hmod, Nat.lt_trans hmod hlt32⟩

/-- Edge traversal decision classes in `propagate_from_origin`. -/
inductive EdgeDecision where
  | pruned       -- Taylor decay below threshold (truncated)
  | traverseNew  -- unvisited neighbor queued
  | traverseSeen -- already visited neighbor skipped

structure PropCounters where
  steps   : Nat
  truncs  : Nat
  visited : Nat

def initPropCounters : PropCounters :=
  { steps := 0, truncs := 0, visited := 0 }

def stepPropCounters (c : PropCounters) : EdgeDecision → PropCounters
  | EdgeDecision.pruned       => { steps := c.steps + 1, truncs := c.truncs + 1, visited := c.visited }
  | EdgeDecision.traverseNew  => { steps := c.steps + 1, truncs := c.truncs,     visited := c.visited + 1 }
  | EdgeDecision.traverseSeen => { steps := c.steps + 1, truncs := c.truncs,     visited := c.visited }

def runPropFrom (c : PropCounters) : List EdgeDecision → PropCounters
  | []      => c
  | d :: ds => runPropFrom (stepPropCounters c d) ds

def runProp (ds : List EdgeDecision) : PropCounters :=
  runPropFrom initPropCounters ds

private theorem runPropFrom_disjoint : ∀ (ds : List EdgeDecision) (c : PropCounters),
    c.truncs + c.visited ≤ c.steps →
    (runPropFrom c ds).truncs + (runPropFrom c ds).visited ≤ (runPropFrom c ds).steps
  | [], _, h => h
  | EdgeDecision.pruned :: ds, c, h =>
    runPropFrom_disjoint ds (stepPropCounters c EdgeDecision.pruned) (by
      change (c.truncs + 1) + c.visited ≤ c.steps + 1
      rw [nat_succ_add]
      exact Nat.succ_le_succ h)
  | EdgeDecision.traverseNew :: ds, c, h =>
    runPropFrom_disjoint ds (stepPropCounters c EdgeDecision.traverseNew) (by
      change c.truncs + (c.visited + 1) ≤ c.steps + 1
      exact Nat.succ_le_succ h)
  | EdgeDecision.traverseSeen :: ds, c, h =>
    runPropFrom_disjoint ds (stepPropCounters c EdgeDecision.traverseSeen) (by
      change c.truncs + c.visited ≤ c.steps + 1
      exact nat_le_trans h (Nat.le_succ c.steps))

/-- PR #12 Theorem 6a: Truncations and newly visited nodes are disjointly accounted,
    so `truncs + visited ≤ steps` (no double-counting). -/
theorem prop_counters_disjoint_bound (ds : List EdgeDecision) :
    (runProp ds).truncs + (runProp ds).visited ≤ (runProp ds).steps :=
  runPropFrom_disjoint ds initPropCounters (nat_le_refl 0)

/-- PR #12 Theorem 6b: Recording truncation separately from edge step count ensures `truncs ≤ steps`. -/
theorem truncation_counter_bound (ds : List EdgeDecision) :
    (runProp ds).truncs ≤ (runProp ds).steps :=
  nat_le_trans (Nat.le_add_right _ _) (prop_counters_disjoint_bound ds)

/-- PR #12 Theorem 7a: Causal next-token shift `logits[t] → inputs[t+1]` is always in bounds
    and strictly excludes unshifted self-prediction `logits[t] → inputs[t]`. -/
theorem causal_shift_index_safe (seqLen t : Nat) (hseq : 2 ≤ seqLen) (ht : t < seqLen - 1) :
    t + 1 < seqLen ∧ t ≠ t + 1 :=
  let hseq_pos : 1 ≤ seqLen := nat_le_trans (Nat.le_succ 1) hseq
  let h1 : t + 1 < (seqLen - 1) + 1 := Nat.succ_lt_succ ht
  ⟨(nat_sub_add_cancel hseq_pos) ▸ h1,
   fun heq => Nat.lt_irrefl t (Eq.subst (motive := fun x => t < x) heq.symm (Nat.lt_succ_self t))⟩

/-- PR #12 Theorem 7b: Every sequence with `seqLen ≥ 2` has at least one valid shifted pair `(0, 1)`. -/
theorem causal_shift_window_nonempty (seqLen : Nat) (hseq : 2 ≤ seqLen) :
    0 < seqLen - 1 ∧ 1 < seqLen ∧ (0 : Nat) ≠ 1 :=
  let h0 : 0 < seqLen - 1 :=
    match seqLen, hseq with
    | n + 2, _ => Nat.zero_lt_succ n
  let ⟨h1, hne⟩ := causal_shift_index_safe seqLen 0 hseq h0
  ⟨h0, h1, hne⟩

/-- PR #12 Theorem 8a: Exact single-digit Base36 step roundtrip (`0 ≤ d < 36`) using Lean's
    native `Nat.mod` and `Nat.div` with zero extra assumptions. -/
theorem base36_roundtrip_nonneg (d q : Nat) (hd : d < 36) :
    (d + 36 * q) % 36 = d
    ∧ (d + 36 * q) / 36 = q
    ∧ (0 : Int) ≤ Int.ofNat (d + 36 * q) :=
  let h36 : 0 < 36 := Nat.zero_lt_succ 35
  ⟨Eq.trans (nat_add_mul_mod_right d 36 h36 q) (nat_mod_eq_of_lt' h36 hd),
   Eq.trans (nat_add_mul_div_right d 36 h36 q)
     (Eq.trans (congrArg (fun x => x + q) (nat_div_eq_of_lt' h36 hd)) (nat_zero_add q)),
   int_ofNat_nonneg (d + 36 * q)⟩

/-- Least-significant-digit-first Base36 encoder with explicit termination fuel. -/
def encodeBase36Fuel : Nat → Nat → List Nat
  | 0, _        => []
  | fuel + 1, n => if n < 36 then [n] else (n % 36) :: encodeBase36Fuel fuel (n / 36)

/-- Least-significant-digit-first Base36 decoder. -/
def decodeBase36 : List Nat → Nat
  | []      => 0
  | d :: ds => d + 36 * decodeBase36 ds

def allDigitsLt36 : List Nat → Prop
  | []      => True
  | d :: ds => d < 36 ∧ allDigitsLt36 ds

/-- PR #12 Theorem 8b: Whenever `n ≤ fuel`, Base36 `decode (encode n) = n`
    and every emitted digit satisfies `d < 36`. -/
theorem base36_encode_decode_roundtrip : ∀ (fuel n : Nat),
    n ≤ fuel →
    decodeBase36 (encodeBase36Fuel (fuel + 1) n) = n
    ∧ allDigitsLt36 (encodeBase36Fuel (fuel + 1) n)
  | fuel, n, hle =>
    match Nat.lt_or_ge n 36 with
    | Or.inl hlt => by
      unfold encodeBase36Fuel
      rw [ite_eq_left hlt]
      exact ⟨rfl, ⟨hlt, trivial⟩⟩
    | Or.inr hge => by
      unfold encodeBase36Fuel
      rw [ite_eq_right (Nat.not_lt_of_ge hge)]
      have h36 : 0 < 36 := Nat.zero_lt_succ 35
      have hqlt : n / 36 < n :=
        nat_div_lt_self' (Nat.lt_of_lt_of_le h36 hge) (Nat.succ_lt_succ (Nat.zero_lt_succ 34))
      match fuel with
      | 0 =>
        have hn0 : n = 0 := Nat.eq_zero_of_le_zero hle
        exact absurd (hn0 ▸ hge) (Nat.not_succ_le_zero 35)
      | f + 1 =>
        have hqle : n / 36 ≤ f := Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hqlt hle)
        have ⟨hdec, hdig⟩ := base36_encode_decode_roundtrip f (n / 36) hqle
        refine ⟨?_, ⟨Nat.mod_lt n h36, hdig⟩⟩
        show (n % 36) + 36 * decodeBase36 (encodeBase36Fuel (f + 1) (n / 36)) = n
        calc (n % 36) + 36 * decodeBase36 (encodeBase36Fuel (f + 1) (n / 36))
            = (n % 36) + 36 * (n / 36) := congrArg (fun x => (n % 36) + 36 * x) hdec
          _ = 36 * (n / 36) + (n % 36) := nat_add_comm _ _
          _ = n := nat_div_add_mod' n 36 h36


/-! ## Section 3: PR #5 Extracted Quantum Layer — Exact Algebraic & QEC Invariants -/

/-- Exact Gaussian integers `ℤ[i]` (zero floating point). -/
structure GaussZ where
  re : Int
  im : Int

namespace GaussZ

def zero    : GaussZ := ⟨0, 0⟩
def one     : GaussZ := ⟨1, 0⟩
def negOne  : GaussZ := ⟨-1, 0⟩
def imag    : GaussZ := ⟨0, 1⟩
def negImag : GaussZ := ⟨0, -1⟩

def add (a b : GaussZ) : GaussZ := ⟨a.re + b.re, a.im + b.im⟩
def sub (a b : GaussZ) : GaussZ := ⟨a.re - b.re, a.im - b.im⟩
def neg (a : GaussZ)   : GaussZ := ⟨-a.re, -a.im⟩
def conj (a : GaussZ)  : GaussZ := ⟨a.re, -a.im⟩
def mul (a b : GaussZ) : GaussZ := ⟨a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re⟩
def scaleInt (k : Int) (a : GaussZ) : GaussZ := ⟨k * a.re, k * a.im⟩

private theorem mk_eq {r1 i1 r2 i2 : Int} (hr : r1 = r2) (hi : i1 = i2) :
    (⟨r1, i1⟩ : GaussZ) = ⟨r2, i2⟩ :=
  match hr, hi with
  | rfl, rfl => rfl

private theorem mul_comm (a b : GaussZ) : mul a b = mul b a :=
  mk_eq
    (by
      change a.re * b.re + -(a.im * b.im) = b.re * a.re + -(b.im * a.im)
      rw [int_mul_comm_z a.re b.re, int_mul_comm_z a.im b.im])
    (by
      change a.re * b.im + a.im * b.re = b.re * a.im + b.im * a.re
      rw [int_mul_comm_z a.re b.im, int_mul_comm_z a.im b.re, int_add_comm_z])

private theorem sub_eq_add_neg (a b : GaussZ) : sub a b = add a (neg b) := rfl

private theorem neg_add (a b : GaussZ) : neg (add a b) = add (neg a) (neg b) :=
  mk_eq (int_neg_add_z a.re b.re) (int_neg_add_z a.im b.im)

private theorem neg_neg (a : GaussZ) : neg (neg a) = a :=
  mk_eq (int_neg_neg_z a.re) (int_neg_neg_z a.im)

private theorem mul_add (a b c : GaussZ) : mul a (add b c) = add (mul a b) (mul a c) :=
  mk_eq
    (calc a.re * (b.re + c.re) + -(a.im * (b.im + c.im))
        = (a.re * b.re + a.re * c.re) + -(a.im * b.im + a.im * c.im) := by
            rw [int_mul_add_z, int_mul_add_z]
      _ = (a.re * b.re + a.re * c.re) + (-(a.im * b.im) + -(a.im * c.im)) :=
            congrArg (fun x => (a.re * b.re + a.re * c.re) + x) (int_neg_add_z _ _)
      _ = (a.re * b.re + -(a.im * b.im)) + (a.re * c.re + -(a.im * c.im)) :=
            int_add_add_comm _ _ _ _)
    (calc a.re * (b.im + c.im) + a.im * (b.re + c.re)
        = (a.re * b.im + a.re * c.im) + (a.im * b.re + a.im * c.re) := by
            rw [int_mul_add_z, int_mul_add_z]
      _ = (a.re * b.im + a.im * b.re) + (a.re * c.im + a.im * c.re) :=
            int_add_add_comm _ _ _ _)

private theorem add_mul (a b c : GaussZ) : mul (add a b) c = add (mul a c) (mul b c) :=
  calc mul (add a b) c
      = mul c (add a b) := mul_comm (add a b) c
    _ = add (mul c a) (mul c b) := mul_add c a b
    _ = add (mul a c) (mul b c) := by rw [mul_comm c a, mul_comm c b]

private theorem mul_neg (a b : GaussZ) : mul a (neg b) = neg (mul a b) :=
  mk_eq
    (calc a.re * (-b.re) + -(a.im * (-b.im))
        = -(a.re * b.re) + -(-(a.im * b.im)) := by rw [int_mul_neg_z, int_mul_neg_z]
      _ = -(a.re * b.re + -(a.im * b.im)) := (int_neg_add_z _ _).symm)
    (calc a.re * (-b.im) + a.im * (-b.re)
        = -(a.re * b.im) + -(a.im * b.re) := by rw [int_mul_neg_z, int_mul_neg_z]
      _ = -(a.re * b.im + a.im * b.re) := (int_neg_add_z _ _).symm)

private theorem neg_mul (a b : GaussZ) : mul (neg a) b = neg (mul a b) :=
  calc mul (neg a) b
      = mul b (neg a) := mul_comm (neg a) b
    _ = neg (mul b a) := mul_neg b a
    _ = neg (mul a b) := congrArg neg (mul_comm b a)

private theorem mul_assoc (a b c : GaussZ) : mul (mul a b) c = mul a (mul b c) :=
  mk_eq
    (calc (a.re * b.re + -(a.im * b.im)) * c.re + -((a.re * b.im + a.im * b.re) * c.im)
        = ((a.re * b.re) * c.re + -((a.im * b.im) * c.re))
          + (-((a.re * b.im) * c.im) + -((a.im * b.re) * c.im)) := by
            rw [int_add_mul_z, int_add_mul_z, int_neg_mul_z, int_neg_add_z]
      _ = ((a.re * b.re) * c.re + -((a.re * b.im) * c.im))
          + (-((a.im * b.re) * c.im) + -((a.im * b.im) * c.re)) := by
            rw [int_add_add_comm,
                int_add_comm_z (-((a.im * b.im) * c.re)) (-((a.im * b.re) * c.im))]
      _ = (a.re * (b.re * c.re) + -(a.re * (b.im * c.im)))
          + (-(a.im * (b.re * c.im)) + -(a.im * (b.im * c.re))) := by
            rw [int_mul_assoc_z, int_mul_assoc_z, int_mul_assoc_z, int_mul_assoc_z]
      _ = a.re * (b.re * c.re + -(b.im * c.im))
          + -(a.im * (b.re * c.im + b.im * c.re)) := by
            rw [← int_mul_neg_z a.re, ← int_mul_add_z a.re, ← int_neg_add_z, ← int_mul_add_z a.im])
    (calc (a.re * b.re + -(a.im * b.im)) * c.im + (a.re * b.im + a.im * b.re) * c.re
        = ((a.re * b.re) * c.im + -((a.im * b.im) * c.im))
          + ((a.re * b.im) * c.re + (a.im * b.re) * c.re) := by
            rw [int_add_mul_z, int_add_mul_z, int_neg_mul_z]
      _ = ((a.re * b.re) * c.im + (a.re * b.im) * c.re)
          + ((a.im * b.re) * c.re + -((a.im * b.im) * c.im)) := by
            rw [int_add_add_comm,
                int_add_comm_z (-((a.im * b.im) * c.im)) ((a.im * b.re) * c.re)]
      _ = (a.re * (b.re * c.im) + a.re * (b.im * c.re))
          + (a.im * (b.re * c.re) + -(a.im * (b.im * c.im))) := by
            rw [int_mul_assoc_z, int_mul_assoc_z, int_mul_assoc_z, int_mul_assoc_z]
      _ = a.re * (b.re * c.im + b.im * c.re)
          + a.im * (b.re * c.re + -(b.im * c.im)) := by
            rw [← int_mul_add_z a.re, ← int_mul_neg_z a.im, ← int_mul_add_z a.im])

private theorem mul_mul_mul_comm (a b c d : GaussZ) :
    mul (mul a b) (mul c d) = mul (mul a c) (mul b d) :=
  calc mul (mul a b) (mul c d)
      = mul a (mul b (mul c d)) := mul_assoc a b (mul c d)
    _ = mul a (mul (mul b c) d) := congrArg (mul a) (mul_assoc b c d).symm
    _ = mul a (mul (mul c b) d) := congrArg (fun x => mul a (mul x d)) (mul_comm b c)
    _ = mul a (mul c (mul b d)) := congrArg (mul a) (mul_assoc c b d)
    _ = mul (mul a c) (mul b d) := (mul_assoc a c (mul b d)).symm

end GaussZ

/-- Exact 2×2 matrices over `ℤ[i]`. -/
structure Mat2G where
  a00 : GaussZ
  a01 : GaussZ
  a10 : GaussZ
  a11 : GaussZ

private theorem mat2g_mk_eq {a00 a01 a10 a11 b00 b01 b10 b11 : GaussZ}
    (h00 : a00 = b00) (h01 : a01 = b01) (h10 : a10 = b10) (h11 : a11 = b11) :
    Mat2G.mk a00 a01 a10 a11 = Mat2G.mk b00 b01 b10 b11 :=
  match h00, h01, h10, h11 with
  | rfl, rfl, rfl, rfl => rfl

def mId : Mat2G := ⟨GaussZ.one, GaussZ.zero, GaussZ.zero, GaussZ.one⟩
def mX  : Mat2G := ⟨GaussZ.zero, GaussZ.one, GaussZ.one, GaussZ.zero⟩
def mY  : Mat2G := ⟨GaussZ.zero, GaussZ.negImag, GaussZ.imag, GaussZ.zero⟩
def mZ  : Mat2G := ⟨GaussZ.one, GaussZ.zero, GaussZ.zero, GaussZ.negOne⟩

def mAdd (A B : Mat2G) : Mat2G :=
  ⟨GaussZ.add A.a00 B.a00, GaussZ.add A.a01 B.a01,
   GaussZ.add A.a10 B.a10, GaussZ.add A.a11 B.a11⟩

def mNeg (A : Mat2G) : Mat2G :=
  ⟨GaussZ.neg A.a00, GaussZ.neg A.a01, GaussZ.neg A.a10, GaussZ.neg A.a11⟩

def mScaleInt (k : Int) (A : Mat2G) : Mat2G :=
  ⟨GaussZ.scaleInt k A.a00, GaussZ.scaleInt k A.a01,
   GaussZ.scaleInt k A.a10, GaussZ.scaleInt k A.a11⟩

def mMul (A B : Mat2G) : Mat2G :=
  ⟨GaussZ.add (GaussZ.mul A.a00 B.a00) (GaussZ.mul A.a01 B.a10),
   GaussZ.add (GaussZ.mul A.a00 B.a01) (GaussZ.mul A.a01 B.a11),
   GaussZ.add (GaussZ.mul A.a10 B.a00) (GaussZ.mul A.a11 B.a10),
   GaussZ.add (GaussZ.mul A.a10 B.a01) (GaussZ.mul A.a11 B.a11)⟩

def mConjT (A : Mat2G) : Mat2G :=
  ⟨GaussZ.conj A.a00, GaussZ.conj A.a10,
   GaussZ.conj A.a01, GaussZ.conj A.a11⟩

def mDet (A : Mat2G) : GaussZ :=
  GaussZ.sub (GaussZ.mul A.a00 A.a11) (GaussZ.mul A.a01 A.a10)

private theorem int_det_cancel (p q r s t u : Int) :
    ((q + p) + (r + s)) + (((-q) + (-t)) + ((-u) + (-s)))
      = (p + (-t)) + ((-u) + r) :=
  calc ((q + p) + (r + s)) + (((-q) + (-t)) + ((-u) + (-s)))
      = ((p + q) + (r + s)) + (((-q) + (-t)) + ((-s) + (-u))) := by
        rw [int_add_comm_z q p, int_add_comm_z (-u) (-s)]
    _ = ((p + r) + (q + s)) + (((-q) + (-s)) + ((-t) + (-u))) := by
        rw [int_add_add_comm p q r s, int_add_add_comm (-q) (-t) (-s) (-u)]
    _ = (p + r) + ((q + s) + (((-q) + (-s)) + ((-t) + (-u)))) := int_add_assoc_z _ _ _
    _ = (p + r) + (((q + (-q)) + (s + (-s))) + ((-t) + (-u))) := by
        rw [← int_add_assoc_z (q + s), int_add_add_comm q s (-q) (-s)]
    _ = (p + r) + ((-t) + (-u)) := by
        rw [int_add_neg_z, int_add_neg_z, int_add_zero_z, int_zero_add_z]
    _ = (p + (-t)) + ((-u) + r) := by
        rw [int_add_add_comm, int_add_comm_z r (-u)]

/-- Exact multiplicativity of 2×2 determinant over `ℤ[i]` (`det(AB) = det(A)·det(B)`). -/
theorem mat2g_det_mul (A B : Mat2G) :
    mDet (mMul A B) = GaussZ.mul (mDet A) (mDet B) := by
  unfold mDet mMul
  rw [GaussZ.sub_eq_add_neg, GaussZ.sub_eq_add_neg, GaussZ.sub_eq_add_neg]
  rw [GaussZ.add_mul, GaussZ.mul_add, GaussZ.mul_add,
      GaussZ.add_mul, GaussZ.mul_add, GaussZ.mul_add,
      GaussZ.add_mul, GaussZ.mul_add, GaussZ.mul_add,
      GaussZ.neg_add, GaussZ.neg_add,
      GaussZ.neg_mul, GaussZ.neg_mul, GaussZ.mul_neg, GaussZ.mul_neg,
      GaussZ.neg_add, GaussZ.neg_neg]
  have g1 : GaussZ.mul (GaussZ.mul A.a00 B.a00) (GaussZ.mul A.a10 B.a01) =
            GaussZ.mul (GaussZ.mul A.a00 A.a10) (GaussZ.mul B.a00 B.a01) :=
    GaussZ.mul_mul_mul_comm ..
  have g2 : GaussZ.mul (GaussZ.mul A.a00 B.a00) (GaussZ.mul A.a11 B.a11) =
            GaussZ.mul (GaussZ.mul A.a00 A.a11) (GaussZ.mul B.a00 B.a11) :=
    GaussZ.mul_mul_mul_comm ..
  have g3 : GaussZ.mul (GaussZ.mul A.a01 B.a10) (GaussZ.mul A.a10 B.a01) =
            GaussZ.mul (GaussZ.mul A.a01 A.a10) (GaussZ.mul B.a01 B.a10) := by
    rw [GaussZ.mul_mul_mul_comm, GaussZ.mul_comm B.a10 B.a01]
  have g4 : GaussZ.mul (GaussZ.mul A.a01 B.a10) (GaussZ.mul A.a11 B.a11) =
            GaussZ.mul (GaussZ.mul A.a01 A.a11) (GaussZ.mul B.a10 B.a11) :=
    GaussZ.mul_mul_mul_comm ..
  have g5 : GaussZ.mul (GaussZ.mul A.a00 B.a01) (GaussZ.mul A.a10 B.a00) =
            GaussZ.mul (GaussZ.mul A.a00 A.a10) (GaussZ.mul B.a00 B.a01) := by
    rw [GaussZ.mul_mul_mul_comm, GaussZ.mul_comm B.a01 B.a00]
  have g6 : GaussZ.mul (GaussZ.mul A.a00 B.a01) (GaussZ.mul A.a11 B.a10) =
            GaussZ.mul (GaussZ.mul A.a00 A.a11) (GaussZ.mul B.a01 B.a10) :=
    GaussZ.mul_mul_mul_comm ..
  have g7 : GaussZ.mul (GaussZ.mul A.a01 B.a11) (GaussZ.mul A.a10 B.a00) =
            GaussZ.mul (GaussZ.mul A.a01 A.a10) (GaussZ.mul B.a00 B.a11) := by
    rw [GaussZ.mul_mul_mul_comm, GaussZ.mul_comm B.a11 B.a00]
  have g8 : GaussZ.mul (GaussZ.mul A.a01 B.a11) (GaussZ.mul A.a11 B.a10) =
            GaussZ.mul (GaussZ.mul A.a01 A.a11) (GaussZ.mul B.a10 B.a11) := by
    rw [GaussZ.mul_mul_mul_comm, GaussZ.mul_comm B.a11 B.a10]
  rw [g1, g2, g3, g4, g5, g6, g7, g8]
  exact GaussZ.mk_eq (int_det_cancel ..) (int_det_cancel ..)

/-- Exact integer quaternions `ℍ(ℤ)`. -/
structure QuatZ where
  w : Int
  x : Int
  y : Int
  z : Int

def qNorm (q : QuatZ) : Int :=
  q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z

def qMul (p q : QuatZ) : QuatZ :=
  ⟨p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z,
   p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y,
   p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x,
   p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w⟩

/-- Exact `SU(2)` isomorphism `q = (w, x, y, z) ↦ wI - i(xX + yY + zZ)` matching `from_quaternion`. -/
def quatToMat2G (q : QuatZ) : Mat2G :=
  ⟨⟨q.w, -q.z⟩, ⟨-q.y, -q.x⟩,
   ⟨q.y, -q.x⟩, ⟨q.w, q.z⟩⟩

/-- Scaled exact Hadamard `√2 · H = [[1, 1], [1, -1]]`. -/
def matH_s2 : Mat2G :=
  ⟨⟨1, 0⟩, ⟨1, 0⟩, ⟨1, 0⟩, ⟨-1, 0⟩⟩

/-- Scaled exact `-iH = √2 · (-iH) = [[-i, -i], [-i, i]] ∈ √2 · SU(2)`. -/
def matNegIH_s2 : Mat2G :=
  ⟨⟨0, -1⟩, ⟨0, -1⟩, ⟨0, -1⟩, ⟨0, 1⟩⟩

/-- Scaled exact `R_x(π/2) = √2 · R_x(π/2) = [[1, -i], [-i, 1]] ∈ √2 · SU(2)`. -/
def matRxPi2_s2 : Mat2G :=
  ⟨⟨1, 0⟩, ⟨0, -1⟩, ⟨0, -1⟩, ⟨1, 0⟩⟩

def qH_buggy_rx : QuatZ := ⟨1, 1, 0, 0⟩
def qH_correct  : QuatZ := ⟨0, 1, 0, 1⟩

private theorem int_neg2_ne_2 : (-2 : Int) ≠ 2 := fun h => Int.noConfusion h
private theorem int_0_ne_2 : (0 : Int) ≠ 2 := fun h => Nat.noConfusion (Int.ofNat.inj h)
private theorem nat_ne_of_gt {a b : Nat} (h : b < a) : a ≠ b :=
  fun heq => Nat.lt_irrefl b (heq ▸ h)

/-- PR #5 Theorem 9: Exact algebraic separation between Hadamard `H`, `R_x(π/2)` (`q = (1+i)/√2`),
    and the true `SU(2)` Hadamard representative `-iH` (`q = (i+k)/√2`). -/
theorem hadamard_vs_rx_separation :
    mDet matH_s2 = ⟨-2, 0⟩
    ∧ mDet matRxPi2_s2 = ⟨2, 0⟩
    ∧ mDet matH_s2 ≠ mDet matRxPi2_s2
    ∧ mMul matH_s2 matH_s2 = mScaleInt 2 mId
    ∧ mMul matRxPi2_s2 matRxPi2_s2 ≠ mScaleInt 2 mId
    ∧ quatToMat2G qH_buggy_rx = matRxPi2_s2
    ∧ quatToMat2G qH_correct = matNegIH_s2
    ∧ mDet matNegIH_s2 = ⟨2, 0⟩
    ∧ qNorm qH_correct = 2
    ∧ mMul matNegIH_s2 matNegIH_s2 = mNeg (mScaleInt 2 mId) :=
  ⟨rfl, rfl,
   fun h => int_neg2_ne_2 (congrArg GaussZ.re h),
   rfl,
   fun h => int_0_ne_2 (congrArg (fun M => M.a00.re) h),
   rfl, rfl, rfl, rfl, rfl⟩

/-- Old PR #5 `U₃(θ, φ, λ)` quaternion norm-squared scaled by `8` (with `c1 = √2·cos(θ/2)`,
    `s1 = √2·sin(θ/2)`, `sp = sin(φ)`, `sl = sin(λ)`, `cpl = cos(φ+λ)`). -/
def u3BadNormSqScaled8 (c1 s1 sp sl cpl : Int) : Int :=
  4 * (c1 * c1) + 4 * (s1 * s1 * sp * sp) + 4 * (s1 * s1 * sl * sl) + s1 * s1 * cpl * cpl

/-- PR #5 Theorem 10: At `(θ, φ, λ) = (π/2, π/2, π/2)` (`c1=1, s1=1, sp=1, sl=1, cpl=-1`),
    the old PR #5 `U₃` quaternion formula has norm² = `13/8 ≠ 1` (exact integer `13 ≠ 8`). -/
theorem u3_bad_formula_not_unit :
    u3BadNormSqScaled8 1 1 1 1 (-1) = 13
    ∧ u3BadNormSqScaled8 1 1 1 1 (-1) ≠ 8 :=
  ⟨rfl, fun h =>
    have h13 : (13 : Nat) = 8 := Int.ofNat.inj (Eq.trans (rfl : (13 : Int) = u3BadNormSqScaled8 1 1 1 1 (-1)) h)
    nat_ne_of_gt (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ
      (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ
        (Nat.zero_lt_succ 4))))))))) h13⟩

/-- Corrected exact `SU(2)` quaternion parameterization of `e^{-i(φ+λ)/2} U₃(θ, φ, λ)`,
    where `c1 = cos(θ/2), s1 = sin(θ/2), c2 = cos((φ+λ)/2), s2 = sin((φ+λ)/2),
    c3 = cos((φ-λ)/2), s3 = sin((φ-λ)/2)`. -/
def u3CorrectQuat (c1 s1 c2 s2 c3 s3 : Int) : QuatZ :=
  ⟨c1 * c2, -(s1 * s3), s1 * c3, c1 * s2⟩

/-- PR #5 Theorem 11a: Universal exact `SU(2)` unit-norm identity for `u3CorrectQuat`
    over ALL integers (and generalized to arbitrary denominator squares `S₁, S₂`). -/
theorem u3_correct_quat_norm_scaled (c1 s1 c2 s2 c3 s3 S1 S2 : Int)
    (h1 : c1 * c1 + s1 * s1 = S1)
    (h2 : c2 * c2 + s2 * s2 = S2)
    (h3 : c3 * c3 + s3 * s3 = S2) :
    qNorm (u3CorrectQuat c1 s1 c2 s2 c3 s3) = S1 * S2 := by
  unfold qNorm u3CorrectQuat
  calc (((c1 * c2) * (c1 * c2) + (-(s1 * s3)) * (-(s1 * s3)))
        + (s1 * c3) * (s1 * c3)) + (c1 * s2) * (c1 * s2)
      = (((c1 * c2) * (c1 * c2) + (s1 * s3) * (s1 * s3))
        + (s1 * c3) * (s1 * c3)) + (c1 * s2) * (c1 * s2) := by
          rw [int_neg_mul_neg_z]
    _ = (((c1 * c1) * (c2 * c2) + (s1 * s1) * (s3 * s3))
        + (s1 * s1) * (c3 * c3)) + (c1 * c1) * (s2 * s2) := by
          rw [int_mul_mul_mul_comm c1 c2 c1 c2,
              int_mul_mul_mul_comm s1 s3 s1 s3,
              int_mul_mul_mul_comm s1 c3 s1 c3,
              int_mul_mul_mul_comm c1 s2 c1 s2]
    _ = ((c1 * c1) * (c2 * c2) + (c1 * c1) * (s2 * s2))
        + ((s1 * s1) * (c3 * c3) + (s1 * s1) * (s3 * s3)) :=
          int_add4_perm _ _ _ _
    _ = (c1 * c1) * (c2 * c2 + s2 * s2) + (s1 * s1) * (c3 * c3 + s3 * s3) := by
          rw [← int_mul_add_z, ← int_mul_add_z]
    _ = (c1 * c1) * S2 + (s1 * s1) * S2 := by rw [h2, h3]
    _ = (c1 * c1 + s1 * s1) * S2 := (int_add_mul_z _ _ _).symm
    _ = S1 * S2 := congrArg (fun x => x * S2) h1

/-- PR #5 Theorem 11b: Unit-norm specialization (`S₁ = S₂ = 1`). -/
theorem u3_correct_quat_unit_norm (c1 s1 c2 s2 c3 s3 : Int)
    (h1 : c1 * c1 + s1 * s1 = 1)
    (h2 : c2 * c2 + s2 * s2 = 1)
    (h3 : c3 * c3 + s3 * s3 = 1) :
    qNorm (u3CorrectQuat c1 s1 c2 s2 c3 s3) = 1 :=
  Eq.trans (u3_correct_quat_norm_scaled c1 s1 c2 s2 c3 s3 1 1 h1 h2 h3) (int_mul_one_z 1)

/-- PR #5 Theorem 11c: Exact matrix match between `quatToMat2G (u3CorrectQuat ...)` and
    `e^{-i(φ+λ)/2} U₃(θ, φ, λ)`. -/
theorem u3_correct_quat_matches_matrix (c1 s1 c2 s2 c3 s3 : Int) :
    quatToMat2G (u3CorrectQuat c1 s1 c2 s2 c3 s3) =
      ⟨⟨c1 * c2, -(c1 * s2)⟩, ⟨-(s1 * c3), s1 * s3⟩,
       ⟨s1 * c3, s1 * s3⟩,    ⟨c1 * c2, c1 * s2⟩⟩ :=
  mat2g_mk_eq rfl (GaussZ.mk_eq rfl (int_neg_neg_z (s1 * s3)))
    (GaussZ.mk_eq rfl (int_neg_neg_z (s1 * s3))) rfl

/-- 3-qubit computational basis triple `(q0, q1, q2)` (`false` = `|0⟩`, `true` = `|1⟩`). -/
abbrev QubitTriple := Bool × Bool × Bool

inductive BitError where
  | none
  | x0
  | x1
  | x2

def encodeBit (b : Bool) : QubitTriple := (b, b, b)

def applyXError : BitError → QubitTriple → QubitTriple
  | BitError.none, t          => t
  | BitError.x0, (q0, q1, q2) => (!q0, q1, q2)
  | BitError.x1, (q0, q1, q2) => (q0, !q1, q2)
  | BitError.x2, (q0, q1, q2) => (q0, q1, !q2)

/-- Stabilizer parity syndrome `(Z₁Z₂, Z₂Z₃)` (`false` = `+1`, `true` = `-1`). -/
def bitflipSyndrome (t : QubitTriple) : Bool × Bool :=
  (xor t.1 t.2.1, xor t.2.1 t.2.2)

/-- Exact syndrome table from `qec_codes.py`. -/
def decodeBitflipSyndrome : Bool × Bool → BitError
  | (false, false) => BitError.none  -- (+1, +1)
  | (true,  false) => BitError.x0    -- (-1, +1)
  | (true,  true)  => BitError.x1    -- (-1, -1)
  | (false, true)  => BitError.x2    -- (+1, -1)

def recoverBitflip (t : QubitTriple) : QubitTriple :=
  applyXError (decodeBitflipSyndrome (bitflipSyndrome t)) t

def majorityVote (t : QubitTriple) : Bool :=
  match t with
  | (true,  true,  _)     => true
  | (true,  false, true)  => true
  | (false, true,  true)  => true
  | (true,  false, false) => false
  | (false, true,  false) => false
  | (false, false, true)  => false
  | (false, false, false) => false

/-- PR #5 Theorem 12a: Exhaustive verification over all 8 `(b, e)` pairs that the
    `[[3,1,1]]` bit-flip stabilizer syndrome table recovers the exact encoded state. -/
theorem bitflip_3qubit_syndrome_recovery : ∀ (b : Bool) (e : BitError),
    recoverBitflip (applyXError e (encodeBit b)) = encodeBit b
  | false, BitError.none => rfl
  | false, BitError.x0   => rfl
  | false, BitError.x1   => rfl
  | false, BitError.x2   => rfl
  | true,  BitError.none => rfl
  | true,  BitError.x0   => rfl
  | true,  BitError.x1   => rfl
  | true,  BitError.x2   => rfl

/-- PR #5 Theorem 12b: Majority-vote decoding recovers the logical bit `b` with 100% accuracy
    under any single-qubit `X` error. -/
theorem bitflip_3qubit_majority_recovery : ∀ (b : Bool) (e : BitError),
    majorityVote (recoverBitflip (applyXError e (encodeBit b))) = b
  | false, BitError.none => rfl
  | false, BitError.x0   => rfl
  | false, BitError.x1   => rfl
  | false, BitError.x2   => rfl
  | true,  BitError.none => rfl
  | true,  BitError.x0   => rfl
  | true,  BitError.x1   => rfl
  | true,  BitError.x2   => rfl

/-- Exact 3-qubit amplitude vector `Vec8` indexed by `Fin 8` (basis `|q0 q1 q2⟩`). -/
abbrev Vec8 := Fin 8 → Int

def bit0 (i : Fin 8) : Bool := i.val >= 4
def bit1 (i : Fin 8) : Bool := (i.val / 2) % 2 == 1
def bit2 (i : Fin 8) : Bool := i.val % 2 == 1

def applyZ0 (v : Vec8) : Vec8 :=
  fun i => if bit0 i then -(v i) else v i

def stabZZI (v : Vec8) : Vec8 :=
  fun i => if xor (bit0 i) (bit1 i) then -(v i) else v i

def stabIZZ (v : Vec8) : Vec8 :=
  fun i => if xor (bit1 i) (bit2 i) then -(v i) else v i

/-- Scaled `|+⟩_L = |000⟩ + |111⟩` (factor `1/√2`). -/
def plusL : Vec8 :=
  fun i => match i.val with
    | 0 => 1
    | 7 => 1
    | _ => 0

/-- Scaled `|-⟩_L = |000⟩ - |111⟩` (factor `1/√2`). -/
def minusL : Vec8 :=
  fun i => match i.val with
    | 0 => 1
    | 7 => -1
    | _ => 0

private theorem fin8_cases (P : Fin 8 → Prop)
    (h0 : P ⟨0, Nat.zero_lt_succ 7⟩)
    (h1 : P ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 6)⟩)
    (h2 : P ⟨2, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 5))⟩)
    (h3 : P ⟨3, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 4)))⟩)
    (h4 : P ⟨4, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 3))))⟩)
    (h5 : P ⟨5, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 2)))))⟩)
    (h6 : P ⟨6, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 1))))))⟩)
    (h7 : P ⟨7, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 0)))))))⟩)
    : ∀ i : Fin 8, P i
  | ⟨0, _⟩ => h0
  | ⟨1, _⟩ => h1
  | ⟨2, _⟩ => h2
  | ⟨3, _⟩ => h3
  | ⟨4, _⟩ => h4
  | ⟨5, _⟩ => h5
  | ⟨6, _⟩ => h6
  | ⟨7, _⟩ => h7
  | ⟨n + 8, hk⟩ =>
    absurd (Nat.le_of_succ_le_succ (Nat.le_of_succ_le_succ (Nat.le_of_succ_le_succ
      (Nat.le_of_succ_le_succ (Nat.le_of_succ_le_succ (Nat.le_of_succ_le_succ
        (Nat.le_of_succ_le_succ (Nat.le_of_succ_le_succ hk)))))))) (Nat.not_succ_le_zero n)

private def idx7 : Fin 8 :=
  ⟨7, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ
    (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 0)))))))⟩

/-- PR #5 Theorem 13a: `Z₁` flips `|+⟩_L` to the orthogonal state `|-⟩_L`, yet both states
    yield the identical stabilizer syndrome `(+1, +1)` — undetectable by bit-flip QEC. -/
theorem bitflip_phase_error_undetected :
    (∀ i : Fin 8, applyZ0 plusL i = minusL i)
    ∧ plusL idx7 ≠ minusL idx7
    ∧ (∀ i : Fin 8, stabZZI plusL i = plusL i)
    ∧ (∀ i : Fin 8, stabIZZ plusL i = plusL i)
    ∧ (∀ i : Fin 8, stabZZI minusL i = minusL i)
    ∧ (∀ i : Fin 8, stabIZZ minusL i = minusL i) :=
  ⟨fin8_cases _ rfl rfl rfl rfl rfl rfl rfl rfl,
   fun h => Int.noConfusion h,
   fin8_cases _ rfl rfl rfl rfl rfl rfl rfl rfl,
   fin8_cases _ rfl rfl rfl rfl rfl rfl rfl rfl,
   fin8_cases _ rfl rfl rfl rfl rfl rfl rfl rfl,
   fin8_cases _ rfl rfl rfl rfl rfl rfl rfl rfl⟩

private theorem commute_sign (p q : Bool) (x : Int) :
    (if p then -(if q then -x else x) else (if q then -x else x)) =
    (if q then -(if p then -x else x) else (if p then -x else x)) :=
  match p, q with
  | false, false => rfl
  | false, true  => rfl
  | true,  false => rfl
  | true,  true  => rfl

/-- PR #5 Theorem 13b: `Z₁` commutes pointwise with both `Z₁Z₂` and `Z₂Z₃` on every basis state. -/
theorem bitflip_z0_commutes_stabilizers (v : Vec8) (i : Fin 8) :
    stabZZI (applyZ0 v) i = applyZ0 (stabZZI v) i
    ∧ stabIZZ (applyZ0 v) i = applyZ0 (stabIZZ v) i :=
  ⟨commute_sign (xor (bit0 i) (bit1 i)) (bit0 i) (v i),
   commute_sign (xor (bit1 i) (bit2 i)) (bit0 i) (v i)⟩

/-- PR #5 Theorem 14a: Exact integer depolarizing Kraus trace preservation for both
    conventions in `noise_model.py`:
    - `(1-p)I + (p/3)(X+Y+Z)` scaled by `3D` (`p = a/D`, `a ≤ D`)
    - `(1-3p/4)I + (p/4)(X+Y+Z)` scaled by `4D` (`p = a/D`, `3a ≤ 4D`). -/
theorem depolarizing_kraus_trace_preserved (D a : Nat)
    (h1 : a ≤ D) (h2 : 3 * a ≤ 4 * D) :
    3 * (D - a) + a + a + a = 3 * D
    ∧ (4 * D - 3 * a) + a + a + a = 4 * D :=
  let ha3 : a + a + a = 3 * a :=
    calc a + a + a
        = (0 + a) + a + a := congrArg (fun x => x + a + a) (nat_zero_add a).symm
      _ = a * 3 := by
            have : (0 + a) = a * 1 := Eq.trans (nat_zero_add a) (nat_mul_one a).symm
            rw [this]; rfl
      _ = 3 * a := nat_mul_comm a 3
  ⟨calc 3 * (D - a) + a + a + a
       = 3 * (D - a) + (a + a) + a := congrArg (fun x => x + a) (nat_add_assoc _ _ _)
     _ = 3 * (D - a) + ((a + a) + a) := nat_add_assoc _ _ _
     _ = 3 * (D - a) + 3 * a := congrArg (fun x => 3 * (D - a) + x) ha3
     _ = 3 * ((D - a) + a) := (nat_mul_add 3 (D - a) a).symm
     _ = 3 * D := congrArg (fun x => 3 * x) (nat_sub_add_cancel h1),
   calc (4 * D - 3 * a) + a + a + a
       = (4 * D - 3 * a) + (a + a) + a := congrArg (fun x => x + a) (nat_add_assoc _ _ _)
     _ = (4 * D - 3 * a) + ((a + a) + a) := nat_add_assoc _ _ _
     _ = (4 * D - 3 * a) + 3 * a := congrArg (fun x => (4 * D - 3 * a) + x) ha3
     _ = 4 * D := nat_sub_add_cancel h2⟩

/-- PR #5 Theorem 14b: Exact 2×2 matrix Kraus completeness `∑ w_k · σ_k† σ_k = (∑ w_k) · I`. -/
theorem depolarizing_kraus_matrix_completeness (w0 w1 w2 w3 : Int) :
    mAdd (mAdd (mScaleInt w0 (mMul (mConjT mId) mId))
               (mScaleInt w1 (mMul (mConjT mX)  mX)))
         (mAdd (mScaleInt w2 (mMul (mConjT mY)  mY))
               (mScaleInt w3 (mMul (mConjT mZ)  mZ)))
    = mScaleInt (w0 + w1 + w2 + w3) mId := by
  have hI : mMul (mConjT mId) mId = mId := rfl
  have hX : mMul (mConjT mX)  mX  = mId := rfl
  have hY : mMul (mConjT mY)  mY  = mId := rfl
  have hZ : mMul (mConjT mZ)  mZ  = mId := rfl
  rw [hI, hX, hY, hZ]
  have hdiag : (w0 * 1 + w1 * 1) + (w2 * 1 + w3 * 1) = (w0 + w1 + w2 + w3) * 1 := by
    rw [int_mul_one_z, int_mul_one_z, int_mul_one_z, int_mul_one_z, int_mul_one_z]
    exact (int_add_assoc_z (w0 + w1) w2 w3).symm
  have hoff : (w0 * 0 + w1 * 0) + (w2 * 0 + w3 * 0) = (w0 + w1 + w2 + w3) * 0 := by
    rw [int_mul_zero_z, int_mul_zero_z, int_mul_zero_z, int_mul_zero_z, int_mul_zero_z]
    rfl
  exact mat2g_mk_eq
    (GaussZ.mk_eq hdiag hoff) (GaussZ.mk_eq hoff hoff)
    (GaussZ.mk_eq hoff hoff) (GaussZ.mk_eq hdiag hoff)

/-! Four-term integer permutation helpers for `quat_to_mat_mul_hom` -/

private theorem int_4_d_b_c (a b c d : Int) :
    ((a + b) + c) + d = (a + d) + (c + b) :=
  int_add4_perm a b c d

private theorem int_4_c_b_a_d (a b c d : Int) :
    ((a + b) + c) + d = (c + b) + (a + d) :=
  calc ((a + b) + c) + d
      = (a + b) + (c + d) := int_add_assoc_z (a + b) c d
    _ = (a + c) + (b + d) := int_add_add_comm a b c d
    _ = (c + a) + (b + d) := congrArg (fun x => x + (b + d)) (int_add_comm_z a c)
    _ = (c + b) + (a + d) := int_add_add_comm c a b d

/-- PR #5 Theorem 15a: Exact algebra homomorphism
    `quatToMat2G (qMul p q) = mMul (quatToMat2G p) (quatToMat2G q)`. -/
theorem quat_to_mat_mul_hom (p q : QuatZ) :
    quatToMat2G (qMul p q) = mMul (quatToMat2G p) (quatToMat2G q) := by
  apply mat2g_mk_eq
  · apply GaussZ.mk_eq
    · change ((p.w * q.w + -(p.x * q.x)) + -(p.y * q.y)) + -(p.z * q.z)
           = (p.w * q.w + -((-p.z) * (-q.z))) + ((-p.y) * q.y + -((-p.x) * (-q.x)))
      rw [int_neg_mul_neg_z, int_neg_mul_z, int_neg_mul_neg_z]
      exact int_4_d_b_c (p.w * q.w) (-(p.x * q.x)) (-(p.y * q.y)) (-(p.z * q.z))
    · change -(((p.w * q.z + p.x * q.y) + -(p.y * q.x)) + p.z * q.w)
           = (p.w * (-q.z) + (-p.z) * q.w) + ((-p.y) * (-q.x) + (-p.x) * q.y)
      rw [int_neg_add_z, int_neg_add_z, int_neg_add_z, int_neg_neg_z,
          int_mul_neg_z, int_neg_mul_z, int_neg_mul_neg_z, int_neg_mul_z]
      exact int_4_d_b_c (-(p.w * q.z)) (-(p.x * q.y)) (p.y * q.x) (-(p.z * q.w))
  · apply GaussZ.mk_eq
    · change -(((p.w * q.y + -(p.x * q.z)) + p.y * q.w) + p.z * q.x)
           = (p.w * (-q.y) + -((-p.z) * (-q.x))) + ((-p.y) * q.w + -((-p.x) * q.z))
      rw [int_neg_add_z, int_neg_add_z, int_neg_add_z, int_neg_neg_z,
          int_mul_neg_z, int_neg_mul_neg_z, int_neg_mul_z, int_neg_mul_z, int_neg_neg_z]
      exact int_4_d_b_c (-(p.w * q.y)) (p.x * q.z) (-(p.y * q.w)) (-(p.z * q.x))
    · change -(((p.w * q.x + p.x * q.w) + p.y * q.z) + -(p.z * q.y))
           = (p.w * (-q.x) + (-p.z) * (-q.y)) + ((-p.y) * q.z + (-p.x) * q.w)
      rw [int_neg_add_z, int_neg_add_z, int_neg_add_z, int_neg_neg_z,
          int_mul_neg_z, int_neg_mul_neg_z, int_neg_mul_z, int_neg_mul_z]
      exact int_4_d_b_c (-(p.w * q.x)) (-(p.x * q.w)) (-(p.y * q.z)) (p.z * q.y)
  · apply GaussZ.mk_eq
    · change ((p.w * q.y + -(p.x * q.z)) + p.y * q.w) + p.z * q.x
           = (p.y * q.w + -((-p.x) * (-q.z))) + (p.w * q.y + -(p.z * (-q.x)))
      rw [int_neg_mul_neg_z, int_mul_neg_z, int_neg_neg_z]
      exact int_4_c_b_a_d (p.w * q.y) (-(p.x * q.z)) (p.y * q.w) (p.z * q.x)
    · change -(((p.w * q.x + p.x * q.w) + p.y * q.z) + -(p.z * q.y))
           = (p.y * (-q.z) + (-p.x) * q.w) + (p.w * (-q.x) + p.z * q.y)
      rw [int_neg_add_z, int_neg_add_z, int_neg_add_z, int_neg_neg_z,
          int_mul_neg_z, int_neg_mul_z, int_mul_neg_z]
      exact int_4_c_b_a_d (-(p.w * q.x)) (-(p.x * q.w)) (-(p.y * q.z)) (p.z * q.y)
  · apply GaussZ.mk_eq
    · change ((p.w * q.w + -(p.x * q.x)) + -(p.y * q.y)) + -(p.z * q.z)
           = (p.y * (-q.y) + -((-p.x) * (-q.x))) + (p.w * q.w + -(p.z * q.z))
      rw [int_mul_neg_z, int_neg_mul_neg_z]
      exact int_4_c_b_a_d (p.w * q.w) (-(p.x * q.x)) (-(p.y * q.y)) (-(p.z * q.z))
    · change ((p.w * q.z + p.x * q.y) + -(p.y * q.x)) + p.z * q.w
           = (p.y * (-q.x) + (-p.x) * (-q.y)) + (p.w * q.z + p.z * q.w)
      rw [int_mul_neg_z, int_neg_mul_neg_z]
      exact int_4_c_b_a_d (p.w * q.z) (p.x * q.y) (-(p.y * q.x)) (p.z * q.w)

/-- PR #5 Theorem 15b: Determinant of `quatToMat2G q` equals the quaternion norm-squared `qNorm q`. -/
theorem quat_det_eq_norm (q : QuatZ) :
    mDet (quatToMat2G q) = ⟨qNorm q, 0⟩ := by
  apply GaussZ.mk_eq
  · change ((q.w * q.w + -((-q.z) * q.z)) + -(((-q.y) * q.y) + -((-q.x) * (-q.x))))
         = ((q.w * q.w + q.x * q.x) + q.y * q.y) + q.z * q.z
    rw [int_neg_mul_z, int_neg_neg_z, int_neg_mul_z, int_neg_mul_neg_z,
        int_neg_add_z, int_neg_neg_z, int_neg_neg_z]
    calc (q.w * q.w + q.z * q.z) + (q.y * q.y + q.x * q.x)
        = (q.w * q.w + q.y * q.y) + (q.z * q.z + q.x * q.x) := int_add_add_comm ..
      _ = (q.w * q.w + q.y * q.y) + (q.x * q.x + q.z * q.z) :=
          congrArg (fun x => (q.w * q.w + q.y * q.y) + x) (int_add_comm_z ..)
      _ = (q.w * q.w + q.x * q.x) + (q.y * q.y + q.z * q.z) := int_add_add_comm ..
      _ = ((q.w * q.w + q.x * q.x) + q.y * q.y) + q.z * q.z := (int_add_assoc_z ..).symm
  · change ((q.w * q.z + (-q.z) * q.w) + -(((-q.y) * (-q.x)) + (-q.x) * q.y)) = 0
    rw [int_neg_mul_z, int_neg_mul_neg_z, int_neg_mul_z,
        int_mul_comm_z q.z q.w, int_mul_comm_z q.y q.x,
        int_add_neg_z, int_add_neg_z]
    rfl

/-- PR #5 Theorem 15c: Euler's four-square identity — exact multiplicativity of quaternion
    squared norm over ALL integer quaternions `QuatZ`, derived directly from the `SU(2)`
    matrix homomorphism and 2×2 determinant multiplicativity. -/
theorem quat_euler_4sq_norm (p q : QuatZ) :
    qNorm (qMul p q) = qNorm p * qNorm q := by
  have hdet : (⟨qNorm (qMul p q), 0⟩ : GaussZ) = ⟨qNorm p * qNorm q, 0⟩ :=
    calc (⟨qNorm (qMul p q), 0⟩ : GaussZ)
        = mDet (quatToMat2G (qMul p q)) := (quat_det_eq_norm (qMul p q)).symm
      _ = mDet (mMul (quatToMat2G p) (quatToMat2G q)) := congrArg mDet (quat_to_mat_mul_hom p q)
      _ = GaussZ.mul (mDet (quatToMat2G p)) (mDet (quatToMat2G q)) := mat2g_det_mul ..
      _ = GaussZ.mul ⟨qNorm p, 0⟩ ⟨qNorm q, 0⟩ := by rw [quat_det_eq_norm p, quat_det_eq_norm q]
      _ = ⟨qNorm p * qNorm q, 0⟩ := by
          unfold GaussZ.mul
          apply GaussZ.mk_eq
          · change qNorm p * qNorm q + -(0 * 0) = qNorm p * qNorm q
            rw [int_mul_zero_z, int_neg_zero_z, int_add_zero_z]
          · change qNorm p * 0 + 0 * qNorm q = 0
            rw [int_mul_zero_z, int_mul_comm_z 0, int_mul_zero_z, int_add_zero_z]
  exact congrArg GaussZ.re hdet

/-- PR #5 Theorem 15d: Unit quaternions are closed under multiplication (`SU(2)` gate composition). -/
theorem quat_unit_closure (p q : QuatZ) (hp : qNorm p = 1) (hq : qNorm q = 1) :
    qNorm (qMul p q) = 1 :=
  calc qNorm (qMul p q)
      = qNorm p * qNorm q := quat_euler_4sq_norm p q
    _ = 1 * 1 := by rw [hp, hq]
    _ = 1 := rfl

end H2QEvo

/-! ## Audit for Every Headline Theorem -/

#print axioms H2QEvo.bounded_append_len_le
#print axioms H2QEvo.bounded_fold_len_le
#print axioms H2QEvo.aggregate_conservation
#print axioms H2QEvo.evicted_failure_still_flagged
#print axioms H2QEvo.checkpoint_seq_injective
#print axioms H2QEvo.checkpoint_same_second_distinct
#print axioms H2QEvo.checkpoint_trace_nodup
#print axioms H2QEvo.stream_cap_bounded
#print axioms H2QEvo.stream_zero_cap_truncated_iff
#print axioms H2QEvo.padic_prec_mask_safe
#print axioms H2QEvo.padic_congruence_class_bounded
#print axioms H2QEvo.prop_counters_disjoint_bound
#print axioms H2QEvo.truncation_counter_bound
#print axioms H2QEvo.causal_shift_index_safe
#print axioms H2QEvo.causal_shift_window_nonempty
#print axioms H2QEvo.base36_roundtrip_nonneg
#print axioms H2QEvo.base36_encode_decode_roundtrip
#print axioms H2QEvo.hadamard_vs_rx_separation
#print axioms H2QEvo.u3_bad_formula_not_unit
#print axioms H2QEvo.u3_correct_quat_norm_scaled
#print axioms H2QEvo.u3_correct_quat_unit_norm
#print axioms H2QEvo.u3_correct_quat_matches_matrix
#print axioms H2QEvo.bitflip_3qubit_syndrome_recovery
#print axioms H2QEvo.bitflip_3qubit_majority_recovery
#print axioms H2QEvo.bitflip_phase_error_undetected
#print axioms H2QEvo.bitflip_z0_commutes_stabilizers
#print axioms H2QEvo.depolarizing_kraus_trace_preserved
#print axioms H2QEvo.depolarizing_kraus_matrix_completeness
#print axioms H2QEvo.mat2g_det_mul
#print axioms H2QEvo.quat_to_mat_mul_hom
#print axioms H2QEvo.quat_det_eq_norm
#print axioms H2QEvo.quat_euler_4sq_norm
#print axioms H2QEvo.quat_unit_closure
