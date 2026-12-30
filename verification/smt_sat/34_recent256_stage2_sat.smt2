; Premise-satisfiability witness for Theorem 34 (expected: sat).
(set-logic QF_UFLIA)
(declare-fun hot (Int) Bool)
(declare-const n Int) (declare-const t Int) (declare-const p Int)
(declare-const a Int) (declare-const x Int) (declare-const y Int)
(declare-const h Int) (declare-const seen Bool)

(define-fun cold ((u Int)) Bool
  (and (<= 0 u) (< u 200058) (not (hot u))))

(assert (and (<= 0 n 256) (<= 0 t 255) (<= 0 p 6)
             (<= 0 a 1535) (hot h)
             (=> (> n 0)
                 (and (cold y) (=> (= x y) seen)))))

(define-fun add () Bool
  (and (< n 256) (cold x) (not seen)))

(declare-const won Int) (declare-const i Int)
(declare-const j Int) (declare-const r Int)
(declare-const s Int)

(assert (and (<= 0 won 200057) (<= 0 i 200057)
             (<= 0 j 200057) (distinct j won) (>= s 0)))

(assert (and add (= n 255) (= t 255) (= p 6) (= i won)))
(check-sat)
