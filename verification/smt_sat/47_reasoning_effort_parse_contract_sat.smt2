(set-logic QF_LIRA)
; 0 absent 1 null 2 other type 3 unknown 4 nonfinite string
; 5 number 6 numeric string 7 none 8 minimal 9 low 10 medium 11 high 12 xhigh 13 max
(declare-const a Int) (declare-const b Int)
(declare-const x Real) (declare-const y Real)
(declare-const off Bool) (declare-const disabled Bool)
(declare-const tools Bool) (declare-const lastOK Bool)
(assert (and (<= 0 a 13) (<= 0 b 13)))
(assert (and (= a 4) (= b 2) off (not disabled) (not tools) lastOK))
(check-sat)
