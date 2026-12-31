(set-logic QF_LIRA)
; 0 absent 1 null 2 other type 3 unknown 4 nonfinite string
; 5 number 6 numeric string 7 none 8 minimal 9 low 10 medium 11 high 12 xhigh 13 max
(declare-const a Int) (declare-const b Int)
(declare-const x Real) (declare-const y Real)
(declare-const off Bool) (declare-const disabled Bool)
(declare-const tools Bool) (declare-const lastOK Bool)
(assert (and (<= 0 a 13) (<= 0 b 13)))
(define-fun clamp ((z Real)) Real (ite (< z 0.0) 0.0 (ite (> z 0.99) 0.99 z)))
(define-fun val ((c Int) (z Real)) Real
 (ite (< c 5) 0.9 (ite (<= c 6) (clamp z)
 (ite (= c 7) 0.0 (ite (= c 8) 0.1 (ite (= c 9) 0.2
 (ite (= c 10) 0.7 (ite (= c 11) 0.9 0.99))))))))
(define-fun src ((cut Int)) Int (ite (>= a cut) 1 (ite (>= b cut) 2 0)))
(define-fun out ((cut Int)) Real
 (ite (= (src cut) 1) (val a x) (ite (= (src cut) 2) (val b y) (ite off 0.0 0.9))))
(define-fun eligible () Bool (and off (not disabled) (not tools) lastOK))
(define-fun force ((cut Int)) Bool (and eligible (= (src cut) 0)))
(define-fun invalid ((c Int)) Bool (or (= c 3) (= c 4)))
(define-fun oldbad () Bool (or (invalid a) (and (< a 3) (invalid b))))
(define-fun want ((c Int) (z Real)) Real
 (ite (>= c 12) 0.99 (ite (= c 11) 0.9 (ite (= c 10) 0.7
 (ite (= c 9) 0.2 (ite (= c 8) 0.1 (ite (= c 7) 0.0
 (ite (<= z 0.0) 0.0 (ite (>= z 0.99) 0.99 z)))))))))
(assert (or
 (distinct (force 3) (and eligible (< a 3) (< b 3)))
 (distinct (force 5) (and eligible (< a 5) (< b 5)))
 (distinct (out 5) (ite (> a 4) (want a x)
                        (ite (> b 4) (want b y) (ite off 0.0 0.9))))
 (and oldbad (or (distinct (out 3) 0.9) (force 3)))
 (and (not oldbad) (or (distinct (out 3) (out 5)) (distinct (force 3) (force 5))))
 (and (force 5) (distinct (out 5) 0.0))
 (not (<= 0.0 (out 3) 0.99)) (not (<= 0.0 (out 5) 0.99))))
(check-sat)
