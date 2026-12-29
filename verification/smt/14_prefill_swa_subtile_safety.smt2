; Theorem 14: R221/R224/R226 Subtiled M<=8192 Prefill SWA-2048 Ring Safety (PF_SWA_SUBTILE=1024)
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)

(declare-const M Int)
(declare-const pos_base Int)
(declare-const sub Int)
(declare-const w Int)
(declare-const w1 Int)
(declare-const w2 Int)
(declare-const p Int)
(declare-const p_old Int)
(declare-const q Int)
(declare-const k Int)
(declare-const tok Int)

(assert (>= M 1))
(assert (<= M 8192))
(assert (>= pos_base 0))
(assert (or (= sub 0) (= sub 1024) (= sub 2048) (= sub 3072) (= sub 4096) (= sub 5120) (= sub 6144) (= sub 7168)))
(assert (< sub M))

(define-fun sub_m_of ((s Int)) Int
  (ite (< (- M s) 0) 0
  (ite (< 1024 (- M s)) 1024 (- M s))))
(define-fun sub_m () Int (sub_m_of sub))
(define-fun sub_pos () Int (+ pos_base sub))
(define-fun live_lo ((pos Int)) Int
  (ite (> (- pos 1023) 0) (- pos 1023) 0))

; Valid indices inside current subtile (p and p_old are guarded inside their clauses so pos_base=0 is satisfiable!)
(assert (and (>= w sub_pos) (< w (+ sub_pos sub_m))))
(assert (and (>= w1 sub_pos) (< w1 (+ sub_pos sub_m))))
(assert (and (>= w2 sub_pos) (< w2 (+ sub_pos sub_m))))
(assert (and (>= q sub_pos) (< q (+ sub_pos sub_m))))
(assert (and (>= k (live_lo q)) (<= k q)))
(assert (and (>= tok 0) (< tok M)))

; Subtile membership derived directly from sub_m_of over {0, 1024, 2048, 3072, 4096, 5120, 6144, 7168}
(define-fun in_sub0 ((m Int)) Bool (and (>= m 0) (< m (sub_m_of 0))))
(define-fun in_sub1 ((m Int)) Bool (and (> M 1024) (>= m 1024) (< m (+ 1024 (sub_m_of 1024)))))
(define-fun in_sub2 ((m Int)) Bool (and (> M 2048) (>= m 2048) (< m (+ 2048 (sub_m_of 2048)))))
(define-fun in_sub3 ((m Int)) Bool (and (> M 3072) (>= m 3072) (< m (+ 3072 (sub_m_of 3072)))))
(define-fun in_sub4 ((m Int)) Bool (and (> M 4096) (>= m 4096) (< m (+ 4096 (sub_m_of 4096)))))
(define-fun in_sub5 ((m Int)) Bool (and (> M 5120) (>= m 5120) (< m (+ 5120 (sub_m_of 5120)))))
(define-fun in_sub6 ((m Int)) Bool (and (> M 6144) (>= m 6144) (< m (+ 6144 (sub_m_of 6144)))))
(define-fun in_sub7 ((m Int)) Bool (and (> M 7168) (>= m 7168) (< m (+ 7168 (sub_m_of 7168)))))

; NEGATION: try to violate any SWA-2048 ring non-aliasing or subtile partition invariant
(assert (or
    ; (1) Subtile pre-write clobbers a live prior token p in [max(0, sub_pos - 1023), sub_pos - 1]
    (and (>= p (live_lo sub_pos)) (< p sub_pos) (= (mod w 2048) (mod p 2048)))
    ; (2) Two distinct tokens within the same subtile alias modulo 2048
    (and (not (= w1 w2)) (= (mod w1 2048) (mod w2 2048)))
    ; (3) A later write w > q in the same subtile overwrites a key k live for query q
    (and (> w q) (= (mod w 2048) (mod k 2048)))
    ; (4) In later subtiles (sub >= 1024), any earlier p_old < sub_pos aliased by w is strictly dead (q - p_old >= 1024)
    (and (>= sub 1024) (>= p_old 0) (< p_old sub_pos)
         (= (mod w 2048) (mod p_old 2048))
         (< (- q p_old) 1024))
    ; (5) Subtiles {0, 1024, ..., 7168} fail to cover [0, M) exhaustively or overlap
    (not (or (in_sub0 tok) (in_sub1 tok) (in_sub2 tok) (in_sub3 tok)
             (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub0 tok) (or (in_sub1 tok) (in_sub2 tok) (in_sub3 tok) (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub1 tok) (or (in_sub2 tok) (in_sub3 tok) (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub2 tok) (or (in_sub3 tok) (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub3 tok) (or (in_sub4 tok) (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub4 tok) (or (in_sub5 tok) (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub5 tok) (or (in_sub6 tok) (in_sub7 tok)))
    (and (in_sub6 tok) (in_sub7 tok))
))

(check-sat)
