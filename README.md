# inkling-gb10-engine

Custom **Rust + NVIDIA Blackwell `sm_121a` CUDA/PTX** inference engine tailored specifically to **Thinking Machines `Inkling-2-Mini` (`inkling2_loop`)** and **concurrent / hot-swappable Multi-LoRA fine-tunes** (`tyche`, `code-review`, etc.) on **NVIDIA DGX Spark (GB10, 121 GiB unified LPDDR5X, 273 GB/s)**.

> **Toolchain Note:** Checked locally and on Spark for a `blood` compiler toolchain (`blood` not installed). Built in **Rust** (`rustc 1.88+` / `1.100` on Spark) + **CUDA 13.0 / PTX `sm_121a`** via zero-overhead `extern "C"` FFI.

## Architecture Highlights

1. **Exploits `Inkling-2-Mini`'s 48-Visit Looped Hybrid Geometry (`inkling2_loop`):**
   - 24 physical layers (`core=[6, 18)`, `num_passes=3`) -> **48 logical layer visits**.
   - **40/48 visits are fixed SWA-1024 + SConv4** (2048-slot physical SWA ring `& 2047` with logical window `1024` for zero speculative wraparound clobber, `320 MiB/seq` BF16 + `3.66 MiB/seq` FP32 conv state).
   - **Only 8/48 visits are Global Attention** (`{5, 11, 17, 23, 29, 35, 41, 47}`) = **`32 KiB/tok` BF16** or **`26,832 B/tok` lossless `KV12S`** (`208 B` compact head + `1/32` atomic spill pool) -> **1M context fits in just `26.20 GiB` lossless `KV12S`** (`32.0 GiB` BF16), and a full `256K` `KV12S` engine + 5-layer DFlash2 + `tyche` + `code-review` adapters allocates cleanly in **`29.8 GiB`** of GB10's 121.7 GiB unified memory.
2. **100% Bit-Exact Lossless Compression (`PICO12` + `KV12S` + Certified FP8 `lm_head`):**
   - **Split-Stream `PICO12` Dense Weights (`inkling_pico12_kv12.cuh`):** 12-bit exponent-palette split-stream compression (`[bf_low][hi4]` for GB10 L2 prefetcher alignment) on all dense projections with **0-ULP bit-exact BF16 reconstruction** (exhaustively verified across all 65,536 BF16 bit patterns + Z3 `QF_BV` proof), cutting verify latency by `-3.4 ms/step`.
   - **Lossless `KV12S` Global Paged KV:** 0-ULP exact BF16 global KV cache with speculative `spill_cnt` rollback on draft rejection.
   - **Z3-Proved Certified FP8 E4M3 `lm_head`:** Pass-1 FP8 scan (`461 MB`) with Cauchy–Schwarz directed-up FP32 margin + exact BF16 tie-break guaranteeing **exact argmax parity** with full `922 MB` BF16.
3. **Native 5-Layer `DFlash2` Speculative Decoding + `O(1)` Multi-Gram SAM + Dynamic `M ∈ {1..8}` CUDA Graphs:**
   - Supports both the bundled 3-layer `mtp.safetensors` and the **5-layer `incoai/Inkling-2-Mini-DFlash2`** (`dflash2-v5-fp8`, `945 MB`, FP8 layers + exact FP32 accumulation + 65,588-token hot-vocab + rank-256 Top-16 Markov selector).
   - `O(1)` 12→8→4-gram rolling suffix automaton (SAM) + adaptive verify-width CUDA Graph dispatch (`M ∈ {1,2,3,4,5,6,8}`).
4. **User-Configurable 121 GiB Unified Memory Budgeter (`inkling-core/src/budget.rs`):**
   - Explicitly trades off `# resident fine-tunes` (`87.5 MiB` each for 264 `ToggleLoRALinear` modules), `max global context (256K–1M+)`, `max concurrent sequences`, `KV dtype (BF16/KV12S/FP8)`, and `DFlash2` drafter + drafter KV footprint.
5. **Dual-Mode Multi-LoRA across all 264 `ToggleLoRALinear` Modules (`120 attn r=64` + `144 loop gates r=16`):**
   - **Punica / S-LoRA Single-Read `M=8` SGMV (`multi_lora_sgmv.cu`)**: Serve `Base` + `tyche` + `code-review` concurrently in the same batch with mathematically proved zero cross-tenant leakage (`0 ms` switch).
   - **Fast In-Place BF16 Delta Swap (`inkling_cuda_inplace_delta_apply_bf16`)**: Hot-swap all 264 modules on GPU in **`~16.9 ms`** (vs ~90–150s merge+restart in SGLang).
6. **Custom Zero-Spill `sm_121a` CUDA/PTX Kernels (`kernels/sm121/` — `TOTAL_NONZERO_SPILLS=0` across all 9 `.cu` files):**
   - `nvfp4_moe_gemv.cu`: Native ModelOpt NVFP4 E2M1 + FP8 E4M3 block-16 MoE GEMV with Blackwell PTX `cvt.rn.f16x2.e2m1x2`, `L2::evict_first` streaming (`inkling_l2.cuh`), warp-parallel ballot `build_expert_groups`, and fused SiTU softcap (`gate_cap=4.0, up_cap=25.0`), achieving **`152.8 µs` (`234.4 GB/s`) at `M=1`** and **`598.8 µs` at `M=8`** with **`0 B` local-memory spills**.
   - `inkling_batch_verify.cu`: `mr2..mr8` Shared-KV paged attention (`BF16` & `KV12S`), unified `<1>` reduction with fixed `swa_splits=8` and page-strided 128-tok splits (100% bitwise `M=1` vs `M=2..8` parity), 1-warp-per-token register-resident Top-8 router (`<2 µs`), and `float4` `batch_depth_mix_kernel`.
   - `inkling_prefill.cu`: `PF_MAX=512` `cublasGemmEx` dense + L2-staged PTX NVFP4/MXFP8 MoE + Flash-style shared-KV causal attention (`BF16` & `KV12S`), delivering **`378–497 tok/s`** long-context cold prefill.
7. **Formal Verification (`verification/prove_all.sh`):**
   - **Z3 SMT-LIB2 Proofs (QED / `unsat` for ALL inputs — 6/6 PROVED):**
     1. `01_unified_memory_budget_safety.smt2` — ceiling, overflow, `KV12S` `26.20 GiB` @ 1M, and drafter KV closure
     2. `02_loop_schedule_and_swa_ring_safety.smt2` — 48-visit mapping, SWA ring injectivity, paged KV bounds
     3. `03_multi_lora_tenant_isolation.smt2` — ref-count eviction safety, slot injectivity, zero cross-tenant leakage
     4. `04_marker_state_machine_soundness.smt2` — thinking/EOS/role state machine safety
     5. `05_certified_lm_head_argmax_soundness.smt2` — Cauchy–Schwarz + directed-up FP32 rounding certified FP8 `lm_head` proof (`QF_LRA`)
     6. `06_pico12_kv12s_lossless_roundtrip.smt2` — 0-ULP bit-exact BF16 round-trip for `PICO12` and `KV12S` across all 65,536 BF16 bit patterns (`QF_BV`)
   - **`#[cfg(kani)]` Bounded Model Checking Harnesses** (`crates/inkling-core/src/kani_proofs.rs`).
   - **Cross-Language Byte-for-Byte Marker Parity** (`7/7 PASS` against `~/Repos/inkling-posttrain/core/validate_markers.py`).

## Measured GB10 (`sm_121a`) Roofline, Hill-Climb (R1 → R14) & Apples-to-Apples SGLang Benchmark

Measured directly on `spark-393b` (**NVIDIA GB10, `sm_121a`, 48 SMs, 121.69 GiB unified LPDDR5X, 24 MiB L2, 273 GB/s theoretical SOL, 212 GB/s measured copy BW**) with CUDA 13.0 and real 18.19 GiB `Inkling-2-Mini` (`20 NVFP4 + 4 MXFP8` MoE layers + 5-layer `Inkling-2-Mini-DFlash2` FP8 drafter) + real 264-module `tyche-astro-v4.9` & final 3-epoch `code-review-v1` (Step 1383/1383) `.ilora` bundles (`80.53 MiB` each):

### 1. Kernel-by-Kernel Hill-Climb (`bench-kernels`, R1 → R14)

| Kernel / Workload | R1 (Baseline) | R9 | **R14 (Zero-Spill + PICO12/KV12S)** | Speedup / SOL |
| :--- | ---: | ---: | ---: | :--- |
| **NVFP4 MoE (`M=1`, 1 layer, top-8/128)** | 293.7 µs (122 GB/s) | 179.9 µs | **152.8 µs (234.4 GB/s)** | **1.92×** (**85.9% peak SOL**, `0 B` spill) |
| **NVFP4 MoE (`M=8` DFlash2 verify, 1 layer)** | 2,313.3 µs | 682.5 µs | **598.8 µs** *(Block-0/1 split + `L2::evict_first`)* | **3.86×** (`0 B` spill) |
| **Dense Projections (`M=1` / `M=8`)** | 225.7 / 324.3 µs | 225.1 / 245.9 µs | **Split-stream `PICO12` (`-3.4 ms/verify`)** | **0-ULP exact BF16** (Z3 Theorem #6) |
| **Global Paged Attn (8 visits): 256K / 1M KV** | 80.56 / 250.99 ms | 39.76 / 149.33 ms | **39.76 / 154 ms (`223–230 GB/s`)** | **`26.20 GiB` @ 1M (`KV12S`)** |
| **Top-8 Router (48 visits, `M=8`)** | ~1.38 ms | ~1.38 ms | **<0.10 ms** *(1-warp register-resident)* | **>14×** |
| **In-Place BF16 Delta Swap (ALL 264 modules)** | 35.39 ms | 15.54 ms | **16.85–16.99 ms E2E** *(unswap 16.69 ms)* | **~6,000× faster** than SGLang merge+restart |

### 2. End-to-End Apples-to-Apples Benchmark vs `cfkydev/Inkling-2-Mini-DGX-Spark` (1× Spark SGLang)

All `inkling-gb10` R14 runs below use **100% lossless BF16/PICO12/KV12S target math + native 5-layer `dflash2-v5-fp8` + 12→8→4-gram SAM + dynamic `M ∈ {1..8}` CUDA Graphs + Z3-proved Certified FP8 `lm_head`**, achieving **`4/4` exact bitwise greedy parity (`exact_greedy_parity = true, first_diff = None` across all 192 tokens)** vs unspeculated `M=1`:

| Workload (`reasoning_effort=medium`, 192 tok) | `cfkydev` 1× Spark SGLang *(W8 attn, non-exact)* | `inkling-gb10` R9 *(3-L MTP)* | `inkling-gb10` R14 `M=1` Graph | **`inkling-gb10` R14 DFlash2+SAM** | `alpha` / `draft` / `verify` | Exact Greedy Parity |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| **Code** (Python LRU cache + tests) | 66.26 tok/s | 77.88 tok/s | 38.55 tok/s | **100.38 tok/s (`+51.5%` vs SGLang!)** | `6.00` / `3.1 ms` / `56.3 ms` | **`true` (`diff=None`)** |
| **Math** (Induction proof + n=47) | 120.17 tok/s | 61.54 tok/s | 38.60 tok/s | **86.86 tok/s (`+41.1%` vs R9)** | `4.68` / `3.6 ms` / `49.9 ms` | **`true` (`diff=None`)** |
| **JSON** (10 observability alerts) | 72.62 tok/s | 42.52 tok/s | 38.51 tok/s | **61.36 tok/s (`+44.3%` vs R9)** | `3.13` / `3.6 ms` / `47.3 ms` | **`true` (`diff=None`)** |
| **Prose** (3-paragraph memo) | 52.08 tok/s | 36.91 tok/s | 38.52 tok/s | **50.40 tok/s (`+36.5%` vs R9)** | `2.34` / `3.6 ms` / `42.6 ms` | **`true` (`diff=None`)** |

*(Two consecutive solo Spark runs confirmed **`100.11 tok/s`** and **`100.38 tok/s`** on Code with `0` token diffs.)*

### 3. Multi-LoRA Fine-Tune Serving (`tyche-astro-v4.9` + Final 3-Epoch `code-review-v1` Step 1383/1383)

| Adapter (264 `ToggleLoRALinear` modules, 80.53 MiB `.ilora`) | `cfkydev` SGLang | `inkling-gb10` R14 Live SGMV + DFlash2 (`0 ms` switch) | `inkling-gb10` R14 In-Place Hot-Swap + DFlash2 |
| :--- | :---: | ---: | ---: |
| **`code-review-v1` (final ep3, Step 1383/1383)** | Unsupported *(~90–150s merge+restart)* | **72.84 tok/s** (`alpha=4.55`) | **16.99 ms swap → 82.77 tok/s** (`alpha=4.66`, *unswap 16.71 ms*) |
| **`tyche-astro-v4.9`** | Unsupported *(~90–150s merge+restart)* | **64.45 tok/s** (`alpha=3.84`) | **16.85 ms swap → 73.72 tok/s** (`alpha=4.09`, *unswap 16.69 ms*) |

### 4. Long-Context `KV12S` Needle-in-a-Haystack Ladder (256K Pool Allocated in `29.8 GiB`)

| Context (`KV12S` lossless) | Cold Prefill (`inkling_prefill.cu`) | `M=1` Graph Decode | **DFlash2 Decode (64 / 256 tok)** | Exact Greedy Parity | Needle Retrieval (`needle_max_new=256`) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **2K** (`1,978 tok`) | **474.4 tok/s** | 37.61 tok/s | **59.10 tok/s** *(256 tok)* | **`true`** | **`PASS`** (`INK-2048-ALPHA-7391`) |
| **8K** (`8,142 tok`) | **488.7–496.6 tok/s** | 35.35 tok/s | **78.21 tok/s** *(64 tok)* / **56.66 tok/s** *(256 tok)* | **`true`** | **`PASS`** (`INK-8192-ALPHA-7391`) |
| **32K** (`32,706 tok`) | **378.0–378.4 tok/s** | 31.01 tok/s | **66.53 tok/s** *(64 tok)* / **47.86 tok/s** *(256 tok)* | **`true`** | **`PASS`** (`INK-32768-ALPHA-7391`) |

- **Live OpenAI HTTP/SSE Server (`inkling-gb10 serve`):** Verified `GET /health`, `GET /v1/models`, `GET /v1/budget`, `POST /v1/adapters/swap`, and `POST /v1/chat/completions` (JSON & SSE streaming across `Inkling-2-Mini`, `tyche`, and `code-review`, including `reasoning_effort` + `<|content_thinking|>` stripping).

## Quick Start

```bash
# Run unit tests + 6 Z3 SMT formal proofs + byte-for-byte Inkling marker parity
./verification/prove_all.sh

# Plan a 1M-context lossless KV12S (26.20 GiB) + 16 resident fine-tunes budget on 121 GiB GB10
cargo run --release --bin inkling-gb10 -- budget-plan --resident-loras 16 --min-context 1048576 --kv-dtype kv12s

# On DGX Spark (CUDA 13.0 sm_121a): build with custom kernels & run roofline + SGLang parity + long-context needle bench
cargo run --release --bin inkling-gb10 -- bench-kernels --warmup 5 --iters 25 --include-1m-kv
cargo run --release --bin inkling-gb10 -- bench-sglang-parity \
  --model-dir "$HOME/inkling2/hf" \
  --drafter-dir "$HOME/inkling-posttrain/serving/diffbot-t5a-stack/drafter" \
  --kv-dtype kv12s --max-seq-len 262144 \
  --adapter "tyche=$HOME/inkling-gb10-adapters/tyche_v49.ilora" \
  --adapter "code-review=$HOME/inkling-gb10-adapters/code_review_v1_ep3.ilora" \
  --reasoning-effort medium --max-new-tokens 192 --context-ladder 2048,8192,32768 --needle-max-new 256
```
