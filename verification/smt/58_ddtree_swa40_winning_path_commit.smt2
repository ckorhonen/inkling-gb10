(set-logic QF_UFLIA)
(declare-const v Int)
(declare-const w Int)
(declare-const a Int)
(declare-const b Int)
(declare-const p Int)
(declare-const m Int)
(declare-fun win (Int) Int)

(define-fun loc ((x Int)) Int
  (+ (* 5 (div x 6)) (mod x 6)))

(define-fun visit ((s Int)) Int
  (+ (* 6 (div s 5)) (mod s 5)))

(define-fun valid ((x Int)) Bool
  (and (<= 0 x) (< x 48) (< (mod x 6) 5)))

(define-fun dst ((x Int) (i Int)) Int
  (+ (* 2048 (loc x)) (mod (+ p i) 2048)))

(assert
  (and (valid v)
       (valid w)
       (<= 0 a) (< a 8)
       (<= 0 b) (< b 8)
       (<= 0 p) (< p 2048)))

(assert
  (and (<= 1 m) (<= m 16)
       (< a m)
       (<= 0 (win a))
       (< (win a) m)))

(define-fun src ((s Int) (i Int)) Int
  (+ (* 16 (visit s)) (win i)))

(assert
  (or
    (distinct (src (loc v) a)
              (+ (* 16 v) (win a)))
    (< (loc v) 0)
    (>= (loc v) 40)
    (distinct (visit (loc v)) v)
    (and
      (= (dst v a) (dst w b))
      (or (distinct v w)
          (distinct a b)))))

(check-sat)
