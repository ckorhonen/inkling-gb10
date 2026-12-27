; Theorem 17: R222 Per-Sequence DFlash2-V5 Drafter KV Partitioning & C=1->C>=2 Promotion
; Non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)

(declare-const ctx_cap Int)
(declare-const max_seqs Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const p1 Int)
(declare-const p2 Int)
(declare-const swa_cap Int)
(declare-const yield_pos Int)

(define-fun ms_global_cap ((cap Int) (ms Int)) Int
  (ite (> ms 1) (div cap ms) cap))
(define-fun g_addr_mode ((ms_mode Int) (s Int) (p Int) (cap Int) (ms Int)) Int
  (ite (= ms_mode 0) p (+ (* s (ms_global_cap cap ms)) p)))
(define-fun swa_addr ((s Int) (p Int) (swac Int)) Int
  (+ (* s swac) (mod p swac)))

(assert (or (= ctx_cap 8192) (= ctx_cap 65536) (= ctx_cap 263168)))
(assert (= swa_cap 4096))
(assert (and (>= max_seqs 2) (<= max_seqs 16)))
(assert (and (>= s1 0) (< s1 max_seqs) (>= s2 0) (< s2 max_seqs) (not (= s1 s2))))
(assert (and (>= p1 0) (< p1 (ms_global_cap ctx_cap max_seqs))))
(assert (and (>= p2 0) (< p2 (ms_global_cap ctx_cap max_seqs))))
(assert (and (>= yield_pos 0) (< yield_pos (ms_global_cap ctx_cap max_seqs))))

; NEGATION: try to alias sequences, escape bounds, or break solo-to-multiseq promotion equivalence
(assert (or
    ; (1) Partitioned global drafter KV index out of [0, ctx_cap)
    (< (g_addr_mode 1 s1 p1 ctx_cap max_seqs) 0)
    (>= (g_addr_mode 1 s1 p1 ctx_cap max_seqs) ctx_cap)
    ; (2) Distinct sequences collide in partitioned global drafter KV
    (= (g_addr_mode 1 s1 p1 ctx_cap max_seqs) (g_addr_mode 1 s2 p2 ctx_cap max_seqs))
    ; (3) SWA-4096 drafter KV index out of [0, max_seqs * swa_cap)
    (< (swa_addr s1 p1 swa_cap) 0)
    (>= (swa_addr s1 p1 swa_cap) (* max_seqs swa_cap))
    ; (4) Distinct sequences collide in SWA-4096 drafter KV
    (= (swa_addr s1 p1 swa_cap) (swa_addr s2 p2 swa_cap))
    ; (5) C=1 solo (ms_mode=0, slot=0) disagrees with C>=2 promoted (ms_mode=1, slot=0) for live yield_pos
    (not (= (g_addr_mode 0 0 yield_pos ctx_cap max_seqs)
            (g_addr_mode 1 0 yield_pos ctx_cap max_seqs)))
    (not (= (swa_addr 0 yield_pos swa_cap) (swa_addr 0 yield_pos swa_cap)))
))

(check-sat)
