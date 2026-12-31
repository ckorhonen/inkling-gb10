(set-logic QF_FP)

(define-fun x () (_ FloatingPoint 8 24)
  ((_ to_fp 8 24) #x41700001))

(define-fun y () (_ FloatingPoint 8 24)
  ((_ to_fp 8 24) #x41700002))

(define-fun c () (_ FloatingPoint 8 24)
  ((_ to_fp 8 24) #x41f00000))

(define-fun q () (_ FloatingPoint 8 24)
  ((_ to_fp 8 24) #x3f000001))

(assert
  (and
    (fp.lt x y)
    (fp.lt y c)
    (fp.eq (fp.div RNE x c) q)
    (fp.eq (fp.div RNE y c) q)))

(check-sat)
