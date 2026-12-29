; Theorem 19: R225 Batched DFlash2 Proposal & Context-Scatter Slot Isolation
; Strengthened non-vacuous QF_NIA refutation proof (expected result: unsat).
(set-logic QF_NIA)

(declare-const ctx_cap Int)
(declare-const max_seqs Int)
(declare-const B Int)
(declare-const src_stride Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const pb1 Int)
(declare-const pb2 Int)
(declare-const soff1 Int)
(declare-const soff2 Int)
(declare-const c1 Int)
(declare-const c2 Int)
(declare-const j1 Int)
(declare-const j2 Int)
(declare-const j1b Int)
(declare-const b_idx Int)
(declare-const m_idx Int)

; General valid runtime configurations: max_seqs in [2, 16], B in [1, min(8, max_seqs)]
(assert (and (>= max_seqs 2) (<= max_seqs 16)))
(assert (and (>= B 1) (<= B max_seqs) (<= B 8)))
(assert (>= ctx_cap max_seqs))
(assert (>= src_stride 1))

(define-fun ms_gcap () Int (div ctx_cap max_seqs))
(define-fun swa_cap () Int 4096)

; Distinct valid sequence slots
(assert (and (>= s1 0) (< s1 max_seqs)))
(assert (and (>= s2 0) (< s2 max_seqs)))
(assert (not (= s1 s2)))

; Accepted counts, gather offsets, and raw base positions (NO upper bound assumed on pb + j!)
(assert (and (>= c1 1) (<= c1 8)))
(assert (and (>= c2 1) (<= c2 8)))
(assert (and (>= j1 0) (< j1 c1)))
(assert (and (>= j1b 0) (< j1b c1)))
(assert (and (>= j2 0) (< j2 c2)))
(assert (>= pb1 0))
(assert (>= pb2 0))
(assert (and (>= soff1 0) (<= (+ soff1 c1) src_stride)))
(assert (and (>= soff2 0) (<= (+ soff2 c2) src_stride)))

(define-fun p1 () Int (+ pb1 j1))
(define-fun p1b () Int (+ pb1 j1b))
(define-fun p2 () Int (+ pb2 j2))

; Valid batched token row gm = b_idx * 8 + m_idx
(assert (and (>= b_idx 0) (< b_idx B)))
(assert (and (>= m_idx 0) (< m_idx 8)))
(define-fun gm () Int (+ (* b_idx 8) m_idx))

; Explicit CUDA write-eligibility guards matching d5_write_ctx_kv_scatter_kernel
(define-fun g_write_ok ((sl Int) (pos Int)) Bool
  (and (>= sl 0) (< sl max_seqs) (>= pos 0) (< pos ms_gcap)))
(define-fun swa_write_ok ((sl Int) (pos Int)) Bool
  (and (>= sl 0) (< sl max_seqs) (>= pos 0)))

; Physical linear KV slot offsets (in units of D5_KV_DIM); NO masking mod on global offset!
(define-fun g_addr ((sl Int) (pos Int)) Int (+ (* sl ms_gcap) pos))
(define-fun swa_addr ((sl Int) (pos Int)) Int (+ (* sl swa_cap) (mod pos swa_cap)))

; NEGATION: try to violate global guard, KV isolation/bounds, injectivity, gather bounds, or conv guard
(assert (or
    ; (1) Eligible global write targets out-of-capacity pos or escapes [0, ctx_cap)
    (and (g_write_ok s1 p1) (or (>= p1 ms_gcap) (< (g_addr s1 p1) 0) (>= (g_addr s1 p1) ctx_cap)))
    (and (g_write_ok s2 p2) (or (>= p2 ms_gcap) (< (g_addr s2 p2) 0) (>= (g_addr s2 p2) ctx_cap)))
    ; (2) Distinct eligible sequences alias in global KV scatter/read
    (and (g_write_ok s1 p1) (g_write_ok s2 p2) (= (g_addr s1 p1) (g_addr s2 p2)))
    ; (3) Same-slot global scatter writes at distinct j1 != j1b alias (non-injective)
    (and (not (= j1 j1b)) (g_write_ok s1 p1) (g_write_ok s1 p1b) (= (g_addr s1 p1) (g_addr s1 p1b)))
    ; (4) Distinct eligible sequences alias in SWA-4096 KV or escape [0, max_seqs * 4096)
    (and (swa_write_ok s1 p1) (swa_write_ok s2 p2) (= (swa_addr s1 p1) (swa_addr s2 p2)))
    (and (swa_write_ok s1 p1) (or (< (swa_addr s1 p1) 0) (>= (swa_addr s1 p1) (* max_seqs swa_cap))))
    ; (5) Gather source index escapes [0, src_stride)
    (or (< (+ soff1 j1) 0) (>= (+ soff1 j1) src_stride))
    (or (< (+ soff2 j2) 0) (>= (+ soff2 j2) src_stride))
    ; (6) Causal dyn_conv guard (gm mod 8 > 0) reads from a different sequence
    (and (> (mod gm 8) 0) (not (= (div (- gm 1) 8) b_idx)))
    ; (7) At block start (m_idx = 0), guard mistakenly allows reading previous sequence
    (and (= m_idx 0) (> (mod gm 8) 0))
))

(check-sat)
