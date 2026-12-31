(set-logic QF_BV)

(declare-const x (_ BitVec 8))
(declare-const col (_ BitVec 12))
(declare-const c (_ BitVec 3))

(assert (= x #xff))
(assert (= col #xfff))
(assert (= c #b111))

(define-fun pair () (_ BitVec 16)
  (concat ((_ extract 6 3) x) col))

(define-fun good () (_ BitVec 8)
  (concat ((_ extract 7 7) x)
          ((_ extract 15 12) pair)
          ((_ extract 2 0) x)))

(define-fun missing () (_ BitVec 8)
  (bvand x #x87))

(assert (= pair #xffff))
(assert (= good x))
(assert (distinct missing x))

(check-sat)
