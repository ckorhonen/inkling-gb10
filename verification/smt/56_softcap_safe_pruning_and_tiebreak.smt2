(set-logic QF_LIA)
; Ordered result keys, with equal numeric zeros identified.
; r is any potential winner, w witnesses the maximum lower bound.
(declare-const r Int)
(declare-const w Int)
(declare-const a Int)
(declare-const b Int)
(declare-const u Int)
(declare-const l Int)
(declare-const cut Int)
(declare-const pref Int)
(declare-const suff Int)
(declare-const certified Bool)
(declare-const finite Bool)
(declare-const n Int)

(assert (and (<= 0 r) (< r 200058)
             (<= 0 w) (< w 200058)))

(assert (and (<= 0 u) (< u 65536)
             (<= 0 l) (< l 65536)))

(assert (and (<= 0 cut) (<= cut l)))

; u is the tile upper bin, l the witness lower bin.
; Prefix/suffix enclosures follow from valid raw bounds.
(assert (=> (and certified finite)
            (and (<= a pref) (<= suff b))))

; cut is the first bin with P[cut] >= S[l].
(declare-const atCut Int)
(declare-const beforeCut Int)

(assert (>= atCut suff))
(assert (=> (> cut 0) (< beforeCut suff)))
(assert (=> (< u cut) (<= pref beforeCut)))
(assert (=> (>= u cut) (>= pref atCut)))

(define-fun beats ((x Int) (i Int) (y Int) (j Int)) Bool
  (or (> x y) (and (= x y) (< i j))))

(define-fun full () Bool
  (or (not certified) (<= n 0) (> n 2048)))

(define-fun keep () Bool
  (or full (not finite) (>= u cut)))

; A discarded row cannot win, tie, have an overlapping envelope,
; or be in an exhaustive / invalid case.
(push 1)
(assert (not keep))
(assert
  (or (beats a r b w)
      (= a b)
      (>= pref suff)
      (>= u l)
      full
      (not finite)))
(check-sat)
(pop 1)

; Any reduction tree of score/id pairs uses this same winner.
(declare-const c Int)
(declare-const k Int)

(define-fun val ((x Int) (y Int)) Int
  (ite (> x y) x y))

(define-fun id ((x Int) (i Int) (y Int) (j Int)) Int
  (ite (beats x i y j) i j))

(define-fun ab () Int (id a r b w))
(define-fun bc () Int (id b w c k))

(push 1)
(assert
  (or
    (distinct ab (id b w a r))
    (distinct (val (val a b) c)
              (val a (val b c)))
    (distinct (id (val a b) ab c k)
              (id a r (val b c) bc))
    (and (= a b) (< r w) (distinct ab r))))
(check-sat)
(pop 1)
