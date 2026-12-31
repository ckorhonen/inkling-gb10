; Theorem 42: CUDA object stamp and archive publication
; Non-vacuous QF_LIA refutation proof (expected result: unsat).
(set-logic QF_LIA)
(declare-const old Int) (declare-const want Int)
(declare-const obj Int) (declare-const stale Bool)
(declare-const more Bool) (declare-const othersOK Bool)
(declare-const cc Bool) (declare-const mv Bool)
(declare-const stampOK Bool) (declare-const ar Bool)
(declare-const libmv Bool)
; One arbitrary object, a coherent old stamp (0 = absent), one writer.
(assert (and (<= 0 old) (> want 0)
             (=> (> old 0) (= obj old))
             (=> (not more) othersOK)))

; Effective invalidation before workers, atomic renames, fresh archive temp.
(define-fun build () Bool (or (distinct old want) stale))
(define-fun work () Bool (or build more))
(define-fun moved () Bool (and build cc mv))
(define-fun after () Int (ite moved want obj))
(define-fun joined () Bool (and (or (not build) moved) othersOK))
(define-fun proceed () Bool (and joined (or (not work) stampOK)))
(define-fun stamp () Int (ite work (ite proceed want 0) old))
(define-fun publish () Bool (and proceed ar libmv))
(define-fun bad () Bool
 (or (and (> stamp 0) (distinct stamp after))
     (and work (not joined) (distinct stamp 0))
     (and (distinct old want) moved (= stamp old) (> old 0))
     (and publish (or (distinct after want) (distinct stamp want)
                      (not othersOK) (and stale (not moved))))
     (and (not work) (distinct after want))))

(assert bad)
(check-sat)
