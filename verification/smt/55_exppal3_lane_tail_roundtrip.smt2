(set-logic QF_BV)

(declare-const x (_ BitVec 8))
(declare-const i (_ BitVec 4))
(declare-const b (_ BitVec 8))
(declare-const c (_ BitVec 3))
(declare-const pal (_ BitVec 32))
(declare-const a (_ BitVec 64))
(declare-const d (_ BitVec 64))

(define-fun j () (_ BitVec 64)
  ((_ zero_extend 60) i))

(define-fun s () (_ BitVec 64)
  (bvmul j (_ bv4 64)))

(define-fun t () (_ BitVec 64)
  (bvmul j (_ bv3 64)))

(define-fun m () (_ BitVec 4)
  (concat ((_ extract 7 7) x)
          ((_ extract 2 0) x)))

(define-fun e () (_ BitVec 4)
  ((_ extract 6 3) x))

(define-fun col () (_ BitVec 12)
  (concat b i))

(define-fun pair () (_ BitVec 16)
  (concat e col))

(define-fun sm () (_ BitVec 64)
  (bvor
    (bvand a
      (bvnot (bvshl (_ bv15 64) s)))
    (bvshl ((_ zero_extend 60) m) s)))

(define-fun codes () (_ BitVec 64)
  (bvand #x0000ffffffffffff
    (bvor
      (bvand d
        (bvnot (bvshl (_ bv7 64) t)))
      (bvshl ((_ zero_extend 61) c) t))))

(define-fun u () (_ BitVec 4)
  ((_ extract 3 0) (bvlshr sm s)))

(define-fun k () (_ BitVec 3)
  ((_ extract 2 0) (bvlshr codes t)))

(define-fun lut ((z (_ BitVec 3))) (_ BitVec 4)
  ((_ extract 3 0)
    (bvlshr pal
      (bvshl ((_ zero_extend 29) z)
             (_ bv2 32)))))

(assert (= (lut #b111) #x0))

(assert
  (=> (distinct c #b111)
      (= (lut c) e)))

(define-fun mask () (_ BitVec 64)
  (bvand #x0000249249249249
    (bvand codes
      (bvand
        (bvlshr codes (_ bv1 64))
        (bvlshr codes (_ bv2 64))))))

(define-fun esc () Bool
  (= ((_ extract 0 0) (bvlshr mask t))
     #b1))

(declare-const rank (_ BitVec 32))
(declare-const end (_ BitVec 32))
(declare-const w (_ BitVec 16))

(assert (bvult rank end))
(assert (bvule end (_ bv679477248 32)))

(define-fun sh () (_ BitVec 16)
  (concat #x000
          ((_ extract 1 0) rank)
          #b00))

(define-fun packed () (_ BitVec 16)
  (bvor
    (bvand w
      (bvnot (bvshl #x000f sh)))
    (bvshl ((_ zero_extend 12) e) sh)))

(define-fun tail () (_ BitVec 4)
  ((_ extract 3 0) (bvlshr packed sh)))

(define-fun word () (_ BitVec 32)
  (bvlshr rank (_ bv2 32)))

(define-fun size () (_ BitVec 32)
  (bvlshr
    (bvadd end (_ bv3 32))
    (_ bv2 32)))

(define-fun re () (_ BitVec 4)
  (bvor (lut k)
        (ite esc tail #x0)))

(define-fun y () (_ BitVec 8)
  (concat ((_ extract 3 3) u)
          re
          ((_ extract 2 0) u)))

(assert
  (or
    (distinct y x)
    (bvuge word size)
    (distinct tail ((_ extract 15 12) pair))
    (distinct k c)
    (distinct esc (= c #b111))
    (distinct ((_ extract 11 0) pair) col)))

(check-sat)
