; Theorem 10: Parallel Heterogeneous Multi-LoRA Continuous Batching Isolation & Memory Safety
; Proves by refutation over Linear Integer Arithmetic (QF_LIA) (expected result: unsat).
(set-logic QF_LIA)

; Two distinct active sequences s1 != s2 in [0, max_seqs)
(declare-const max_seqs Int)
(declare-const s1 Int)
(declare-const s2 Int)
(assert (and (>= max_seqs 1) (<= max_seqs 16)))
(assert (and (>= s1 0) (< s1 max_seqs)))
(assert (and (>= s2 0) (< s2 max_seqs)))
(assert (not (= s1 s2)))

; 1. Paged global KV disjointness: allocator assigns distinct physical blocks blk1 != blk2
(declare-const blk1 Int)
(declare-const blk2 Int)
(declare-const off1 Int)
(declare-const off2 Int)
(assert (and (>= blk1 0) (>= blk2 0) (not (= blk1 blk2))))
(assert (and (>= off1 0) (< off1 128)))
(assert (and (>= off2 0) (< off2 128)))
(define-fun gkv_addr ((blk Int) (off Int)) Int (+ (* blk 128) off))

; 2. SWA-2048 ring buffer disjointness across concurrent sequences
(declare-const r1 Int)
(declare-const r2 Int)
(assert (and (>= r1 0) (< r1 2048)))
(assert (and (>= r2 0) (< r2 2048)))
(define-fun swa_addr ((seq Int) (ring_off Int)) Int (+ (* seq 2048) ring_off))

; 3. SConv4 state slot disjointness (stride = 6656 * 3 = 19968 floats)
(define-fun sconv_addr ((seq Int)) Int (* seq 19968))

; 4. Heterogeneous per-token LoRA isolation (base=-1 -> delta=0; distinct adapters -> distinct slots)
(declare-const a1 Int)
(declare-const a2 Int)
(declare-const slot1 Int)
(declare-const slot2 Int)
(declare-const max_loras Int)
(declare-const ref1 Int)
(declare-const evicted1 Bool)
(assert (and (>= max_loras 1) (<= max_loras 64)))
; Injective slot mapping for non-base adapters (slot >= 0) and base=-1
(assert (=> (= a1 -1) (= slot1 -1)))
(assert (=> (= a2 -1) (= slot2 -1)))
(assert (=> (>= a1 0) (and (>= slot1 0) (< slot1 max_loras))))
(assert (=> (>= a2 0) (and (>= slot2 0) (< slot2 max_loras))))
(assert (=> (and (>= a1 0) (>= a2 0) (not (= a1 a2))) (not (= slot1 slot2))))
; Eviction policy: only slots with ref_count == 0 may be evicted
(assert (=> evicted1 (= ref1 0)))
; Base token receives zero LoRA delta
(declare-const delta1 Int)
(assert (=> (= slot1 -1) (= delta1 0)))

; 5. Unified memory budget safety for max_seqs <= 16 concurrent sequences + 16 LoRAs + 1M KV12S
;    GB10 conservative ceiling = 109 GiB = 117037858816 B
;    Fixed: base 18889400000 + V5 drafter 990904320 + V5 global cap 2155872256 + workspace 4294967296 + 16 LoRAs 1467482112
;           + 1M KV12S 28135358464 = 55934086448 B
;    Per-seq: SWA-2048 BF16 (335544320) + SConv4 FP32 (3833856) + V5 local SWA-4096 KV (50331648) = 389709824 B
(define-fun gb10_ceiling () Int 117037858816)
(define-fun fixed_1m_kv12s () Int 55934086448)
(define-fun per_seq_bytes () Int 389709824)
(define-fun total_bytes () Int (+ fixed_1m_kv12s (* max_seqs per_seq_bytes)))

; NEGATION: try to find ANY violation of the 5 multi-seq heterogeneous LoRA invariants
(assert (or
    ; (1) Global KV physical address aliasing across distinct sequences
    (= (gkv_addr blk1 off1) (gkv_addr blk2 off2))
    ; (2) SWA-2048 ring buffer aliasing across distinct sequences
    (= (swa_addr s1 r1) (swa_addr s2 r2))
    ; (3) SConv4 recurrent state aliasing across distinct sequences
    (= (sconv_addr s1) (sconv_addr s2))
    ; (4a) Base request receives non-zero LoRA delta
    (and (= a1 -1) (not (= delta1 0)))
    ; (4b) Distinct adapters collide on the same GPU slot
    (and (>= a1 0) (>= a2 0) (not (= a1 a2)) (= slot1 slot2))
    ; (4c) Active leased adapter (ref1 >= 1) gets evicted
    (and (>= ref1 1) evicted1)
    ; (5) Total GB10 unified memory exceeds 109 GiB ceiling for max_seqs in 1..16
    (> total_bytes gb10_ceiling)
))

(check-sat)
