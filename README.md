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
   - **Z3 SMT-LIB2 Proofs (QED / `unsat` for ALL inputs — 9/9 PROVED):**
     1. `01_unified_memory_budget_safety.smt2` — ceiling, overflow, `KV12S` `26.20 GiB` @ 1M, and drafter KV closure
     2. `02_loop_schedule_and_swa_ring_safety.smt2` — 48-visit mapping, SWA ring injectivity, paged KV bounds
     3. `03_multi_lora_tenant_isolation.smt2` — ref-count eviction safety, slot injectivity, zero cross-tenant leakage
     4. `04_marker_state_machine_soundness.smt2` — thinking/EOS/role state machine safety
     5. `05_certified_lm_head_argmax_soundness.smt2` — Cauchy–Schwarz + directed-up FP32 rounding certified FP8 `lm_head` proof (`QF_LRA`)
     6. `06_pico12_kv12s_lossless_roundtrip.smt2` — 0-ULP bit-exact BF16 round-trip for `PICO12` and `KV12S` across all 65,536 BF16 bit patterns (`QF_BV`)
     7. `07_scalepal4_lossless_roundtrip.smt2` — 0-ULP bit-exact `ScalePal4` NVFP4 `ue4m3` scale palette codec across all 256 scale bytes & palettes (`QF_BV`)
     8. `08_ddtree_sconv4_ancestor_soundness.smt2` — `B<=16` `DDTree` DAG acyclicity, zero cross-branch leakage, `SConv4` 3-ancestor recurrence, and KV staging isolation (`QF_BV`)
     9. `09_prefix_cache_salt_swa_safety.smt2` — `cache_salt`/adapter isolation, `SWA-2048` speculative-overhang non-aliasing (`PREFIX_CACHE_MAX_DELTA=1008`, `M<=16`), restore invalidation, and `KV12S` spill rollback (`QF_LIA`)
   - **`#[cfg(kani)]` Bounded Model Checking Harnesses** (`crates/inkling-core/src/kani_proofs.rs`).
   - **Cross-Language Byte-for-Byte Marker Parity** (`7/7 PASS` against `~/Repos/inkling-posttrain/core/validate_markers.py`).

## Measured GB10 (`sm_121a`) Roofline, Hill-Climb (R1 → R19.1) & Official SparkModelBench Protocol 5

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

| Adapter (264 `ToggleLoRALinear` modules, 80.53 MiB `.ilora`) | `cfkydev` SGLang | `inkling-gb10` R14 / R19 Live SGMV + DFlash2 (`0 ms` switch) | `inkling-gb10` R14 / R19 In-Place Hot-Swap + DFlash2 |
| :--- | :---: | ---: | ---: |
| **`code-review-v1` (final ep3, Step 1383/1383)** | Unsupported *(~90–150s merge+restart)* | 72.84 / **80.75 tok/s** (`alpha=4.78`) | **16.60 ms swap → 85.40 tok/s** (*unswap 15.91 ms*) |
| **`tyche-astro-v4.9`** | Unsupported *(~90–150s merge+restart)* | 64.45 / **73.39 tok/s** (`alpha=4.36`) | **16.68 ms swap → 91.28 tok/s** (`alpha=5.19`, *unswap 16.18 ms*) |

### 4. R14 → R19.1 Solo Spark Progression (`bench-sglang-parity`, `KV12S`, `reasoning_effort=medium`, 192 tok)

All runs below use **100% lossless `PICO12` + `KV12S` + `ScalePal4` (R17+) target math**, **`0 B` CUDA spills**, and pass **`4/4` exact greedy parity (`diff=None`)** against unspeculated `M=1`:

| Build / Config | Code (`tok/s`) | Math (`tok/s`) | JSON (`tok/s`) | Prose (`tok/s`) | `draft_ms` | `32K` Ladder (Prefill / Decode / Parity) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **R14** *(no ScalePal4, `M=8` prefill)* | 100.38 | 86.86 | 61.11 | 50.08 | 3.08 ms | 378.0 / 47.86 / `true` |
| **R17** *(`ScalePal4` + Tensor-Core prefill)* | 96.35 | 84.40 | 68.51 | 57.18 | 3.25 ms | 1,695.5 / 45.94 / `false` |
| **R18** *(`L2=0`, `M<=8`, `splits=48`)* | 101.29 | 89.40 | 70.97 | 56.60 | 3.1 ms | **1,703.5 / 49.83 / `true` (`diff=None`)** |
| **R19.1 Linear (`32K` hot-vocab)** | 102.19 | **90.08** | 71.90 | 56.07 | **2.8 ms** | *(R19 `spill=0/65536, ovf=0`)* |
| **R19.1 `--ddtree` `B<=8` (`32K` hot-vocab)** | **103.52** | 84.70 | **73.45** | **58.25** | **2.8 ms** | **3/3 needles PASS** |

*(R19's SMEM-tiled `DFlash2` draft regressed `draft_ms` from `3.1 ms → 4.7 ms` due to bank conflicts/tile barriers and was reverted in R19.1 while keeping the calibrated `B<=8` `DDTree` curve, `32K` hot-vocab toggle, and `InklingStreamParser` fix.)*

### 5. Official `SparkModelBench` Protocol 5 (`1× DGX Spark`, `1M KV12S`, `--effort low`, Trial `42bb0a40254b872cfc784b77`)

Unedited single-session `Enntity/sparkmodelbench` run (`lanes: decode prefill needles`, `0` errors, **`15/15` decode gates PASSED**):

| Engine (`1× DGX Spark`, TP=1) | Weights / KV | Code (`low`) | Prose (`low`) | Struct (`low`) | Cold Prefill (`8K / 32K / 128K / 256K`) | Warm Replay TTFT (`32K / 128K / 256K`) | 2-Hop Needles |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| **`inkling-gb10` R19.1 (`DDTree B<=8, 32K`)** | **Official + `PICO12/ScalePal4` / `KV12S` (0-ULP)** | **71.01** *(5/5)* | **53.87** *(5/5)* | **108.30** *(5/5)* | `1,831 / 1,713 / 1,253 / 922` | **`0.035s / 0.058s / 0.089s`** | **21/24 (87.5%)** |
| `SparkInkling 0.5.6 (Strict)` | Official / BF16 | 66.96 *(5/5)* | 41.29 *(5/5)* | 103.07 *(5/5)* | `6,599 / 5,938 / 4,210 / 3,033` | `0.125s / 0.171s / 0.248s` | 23/24 |
| `inkling-bare v0.4.0` | Official / BF16 | 71.67 *(5/5)* | 39.38 *(5/5)* | 116.60 *(5/5)* | — | — | 24/24 |
| `Ferguson` *(short-run community ref)* | Official / BF16 | 86.40 | — | — | — | — | — |
| `knapcio v2.9.8` (SGLang) | Official + `PICO12` / `KV12S` | 98.13 *(5/5)* | 60.35 *(5/5)* | 148.15 *(5/5)* | `5,771 / 5,440 / 3,936 / 2,795` | `1.685s / 2.877s / 4.640s` | 21/24 |
| `Vade v0.4.0` | Official / BF16 | 99.70 *(5/5)* | 57.35 *(5/5)* | 169.65 *(5/5)* | `4,840 / 4,244 / 3,140 / 2,407` | `0.050s / 0.180s / 0.353s` | 24/24 |
| `SparkInkling 0.5.6 (Spark)` *(lossy)* | NVFP4 overlay / BF16 | 90.43 *(5/5)* | 60.09 *(5/5)* | 133.54 *(5/5)* | `7,684 / 6,772 / 4,612 / 3,249` | `0.119s / 0.164s / 0.232s` | 23/24 |
| `Frankengine FP8` *(lossy)* | FP8 / FP8 | 107.66 *(5/5)* | 70.29 *(5/5)* | 156.19 *(4/5)* | — | — | 22/24 |

- **Highlights:** Beats `SparkInkling 0.5.6 (Strict)` across **all 3 decode lanes** (`+6.0%` Code, `+30.5%` Prose, `+5.1%` Structured), leads **every leaderboard entry on `32K–256K` warm replay TTFT** (**`0.035s / 0.058s / 0.089s`**, `2.6×–52×` faster), and matches `knapcio v2.9.8` on 2-hop needles (`21/24`).
- **Next bottleneck (R20):** `[CHAT]` telemetry shows `alpha = 3.85–4.25` on `3.4K–5.2K`-token `varied-v1` Code traces (vs `alpha = 4.83` at `584` tokens and `6.00` on the 192-tok suite) and cold prefill `1,831→922 tok/s`.

- **Live OpenAI HTTP/SSE Server (`inkling-gb10 serve`):** Verified `GET /health`, `GET /v1/models`, `GET /v1/budget`, `POST /v1/adapters/swap`, `POST /tokenize`, `POST /v1/completions` (token-ID arrays, `ignore_eos`, 0-ULP `cache_salt`-isolated prefix cache), and `POST /v1/chat/completions` (JSON & SSE streaming across `Inkling-2-Mini`, `tyche`, and `code-review`, including `reasoning_effort` and `<|content_thinking|>`/`<|end_message|>`/`<|content_text|>` splitting).

## Quick Start

```bash
# Run unit tests + 9 Z3 SMT formal proofs + byte-for-byte Inkling marker parity
./verification/prove_all.sh

# Plan a 1M-context lossless KV12S (26.20 GiB) + 16 resident fine-tunes budget on 121 GiB GB10
cargo run --release --bin inkling-gb10 -- budget-plan --resident-loras 16 --min-context 1048576 --kv-dtype kv12s

# On DGX Spark (CUDA 13.0 sm_121a): build with custom kernels & run roofline + SGLang parity + long-context needle bench
cargo run --release --bin inkling-gb10 -- bench-kernels --warmup 5 --iters 25 --include-1m-kv
INKLING_HOT_VOCAB_LIMIT=32768 cargo run --release --bin inkling-gb10 -- bench-sglang-parity \
  --model-dir "$HOME/inkling2/hf" \
  --drafter-dir "$HOME/inkling-posttrain/serving/diffbot-t5a-stack/drafter" \
  --kv-dtype kv12s --ddtree \
  --adapter "tyche=$HOME/inkling-gb10-adapters/tyche_v49.ilora" \
  --adapter "code-review=$HOME/inkling-gb10-adapters/code_review_v1_ep3.ilora" \
  --reasoning-effort medium --max-new-tokens 192 --context-ladder 2048,8192,32768
```
