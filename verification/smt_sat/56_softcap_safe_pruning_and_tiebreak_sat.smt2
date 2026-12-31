(set-logic QF_LIA)
; Singleton raw intervals in distinct 16-row tiles.
(declare-const lowerID Int)
(declare-const higherID Int)
(declare-const U Int)
(declare-const L Int)
(declare-const a Int)
(declare-const b Int)
(declare-const P Int)
(declare-const S Int)
(declare-const u Int)
(declare-const cut Int)

(assert (and (= lowerID 10)
             (= higherID 500)
             (< lowerID higherID)))

(assert (and (= U 271) (= L 290) (< U L)))

; A possible monotone plateau, not a hardware measurement.
(assert (and (= a 30) (= b 30) (= P a) (= S b)))

(assert (and (= u 50055)
             (= cut 50055)
             (= (< u cut) (< P S))))

(define-fun old () Int
  (ite (< U L) higherID lowerID))

(define-fun exact () Int
  (ite (or (> a b) (and (= a b) (< lowerID higherID)))
       lowerID
       higherID))

(assert
  (and (distinct old exact)
       (>= u cut)
       (>= P S)
       (<= P S)))

(check-sat)
