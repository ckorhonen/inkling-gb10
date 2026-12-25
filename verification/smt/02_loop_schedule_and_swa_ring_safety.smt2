; Theorem 2: Inkling-2-Mini 48-Visit Loop Schedule + SWA-1024 Ring Injectivity + Paged KV Bounds
; Proves by refutation (expected result: unsat).
(set-logic QF_LIA)

; Part A: 48-visit looped layer schedule (core_start=6, core_end=18, num_passes=3, block=6)
(declare-const v Int)
(assert (and (>= v 0) (< v 48)))

(define-fun phys_layer ((visit Int)) Int
  (ite (< visit 6) visit
  (ite (< visit 42) (+ 6 (mod (- visit 6) 12))
       (+ 18 (- visit 42)))))

(define-fun is_global ((visit Int)) Bool
  (= (mod (phys_layer visit) 6) 5))

(define-fun global_slot ((visit Int)) Int (div visit 6))
(define-fun local_slot ((visit Int)) Int (+ (* (div visit 6) 5) (mod visit 6)))

; Part B: SWA-1024 ring-buffer injectivity over ANY causal window [max(0, t-1023)..=t]
(declare-const t Int)
(declare-const p1 Int)
(declare-const p2 Int)
(assert (>= t 0))
(define-fun win_start () Int (ite (>= t 1023) (- t 1023) 0))
(assert (and (>= p1 win_start) (<= p1 t)))
(assert (and (>= p2 win_start) (<= p2 t)))

; Part C: Paged global KV addressing for any token pos < seq_len <= 1048576 (page_size=128)
(declare-const seq_len Int)
(declare-const pos Int)
(assert (and (>= seq_len 1) (<= seq_len 1048576)))
(assert (and (>= pos 0) (< pos seq_len)))
(define-fun num_pages () Int (+ (div (- seq_len 1) 128) 1))
(define-fun page_idx () Int (div pos 128))
(define-fun page_off () Int (mod pos 128))

; NEGATION of combined invariants:
(assert (or
    ; Physical layer out of [0, 24)
    (< (phys_layer v) 0)
    (>= (phys_layer v) 24)
    ; Global visit predicate must coincide identically with (v mod 6 == 5)
    (not (= (is_global v) (= (mod v 6) 5)))
    ; Global slot out of [0, 8)
    (and (is_global v) (or (< (global_slot v) 0) (>= (global_slot v) 8)))
    ; Local SWA slot out of [0, 40)
    (and (not (is_global v)) (or (< (local_slot v) 0) (>= (local_slot v) 40)))
    ; SWA-1024 ring-buffer collision between two distinct live positions p1 != p2
    (and (not (= p1 p2)) (= (mod p1 1024) (mod p2 1024)))
    ; Paged global KV out-of-bounds or address reconstruction mismatch
    (< page_idx 0)
    (>= page_idx num_pages)
    (< page_off 0)
    (>= page_off 128)
    (not (= (+ (* page_idx 128) page_off) pos))
))

(check-sat)
