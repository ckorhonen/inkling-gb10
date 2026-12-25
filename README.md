# inkling-gb10-engine

Custom **Rust + NVIDIA Blackwell `sm_121a` CUDA/PTX** inference engine tailored specifically to **Thinking Machines `Inkling-2-Mini` (`inkling2_loop`)** and **concurrent / hot-swappable Multi-LoRA fine-tunes** (`tyche`, `code-review`, etc.) on **NVIDIA DGX Spark (GB10, 121 GiB unified LPDDR5X, 273 GB/s)**.

> **Toolchain Note:** Checked locally and on Spark for a `blood` compiler toolchain (`blood` not installed). Built in **Rust** (`rustc 1.88+` / `1.100` on Spark) + **CUDA 13.0 / PTX `sm_121a`** via zero-overhead `extern "C"` FFI.

## Architecture Highlights

1. **Exploits `Inkling-2-Mini`'s 48-Visit Looped Hybrid Geometry (`inkling2_loop`):**
   - 24 physical layers (`core=[6, 18)`, `num_passes=3`) -> **48 logical layer visits**.
   - **40/48 visits are fixed SWA-1024 + SConv4** (`160 MiB/seq` BF16 + `3.66 MiB/seq` FP32 conv state).
   - **Only 8/48 visits are Global Attention** (`{5, 11, 17, 23, 29, 35, 41, 47}`) = **`32 KiB/tok` BF16** (`16 KiB/tok` FP8) -> **1M context fits in just 32 GiB BF16** (leaving ~77 GiB on GB10 for base weights, Multi-LoRA fine-tunes, and drafter!).
2. **User-Configurable 121 GiB Unified Memory Budgeter (`inkling-core/src/budget.rs`):**
   - Explicitly trades off `# resident fine-tunes` (`87.5 MiB` each for 264 `ToggleLoRALinear` modules), `max global context (256K–1M+)`, `max concurrent sequences`, `KV dtype (BF16/FP8)`, and `3-layer MTP/DFlash2 drafter`.
3. **Dual-Mode Multi-LoRA across all 264 `ToggleLoRALinear` Modules (`120 attn r=64` + `144 loop gates r=16`):**
   - **Punica / S-LoRA SGMV (`multi_lora_sgmv.cu`)**: Serve `Base` + `tyche` + `code-review` concurrently in the same batch with mathematically proved zero cross-tenant leakage.
   - **Fast In-Place BF16 Delta Swap (`inkling_cuda_inplace_delta_apply_bf16`)**: Hot-swap all 264 modules on GPU in milliseconds (vs ~90–150s merge+restart in SGLang).
4. **Custom `sm_121a` CUDA/PTX Kernels (`kernels/sm121/`):**
   - `nvfp4_moe_gemv.cu`: Native ModelOpt NVFP4 E2M1 + FP8 E4M3 block-16 MoE GEMV with Blackwell PTX `cvt.rn.f16x2.e2m1x2`, vectorized `uint4` loads, shared-memory activation broadcast, and fused SiTU softcap (`gate_cap=4.0, up_cap=25.0`).
   - `dense_proj_gemv.cu`: Vectorized BF16 fused QKV+Gate+RelProj + `M=8` DFlash2 verify batch reuse.
   - `attention_rel_swa.cu`: Split-KV FlashDecoding Paged Global Attention (256K–1M) with Inkling relative-position bias, per-query learned sink logits, log-scaling `tau`, SWA-1024 ring buffer, SConv4, and Attention Residuals `DepthMix`.
5. **Formal Verification (`verification/prove_all.sh`):**
   - **Z3 SMT-LIB2 Proofs (QED / `unsat` for ALL inputs — 5/5 PROVED):**
     1. `01_unified_memory_budget_safety.smt2` — ceiling & overflow safety
     2. `02_loop_schedule_and_swa_ring_safety.smt2` — 48-visit mapping, SWA-1024 injectivity, paged KV bounds
     3. `03_multi_lora_tenant_isolation.smt2` — ref-count eviction safety, slot injectivity, zero cross-tenant leakage
     4. `04_marker_state_machine_soundness.smt2` — thinking/EOS/role state machine safety
     5. `05_certified_lm_head_argmax_soundness.smt2` — Cauchy–Schwarz certified FP8 `lm_head` zero false-pruning proof (`QF_LRA`)
   - **`#[cfg(kani)]` Bounded Model Checking Harnesses** (`crates/inkling-core/src/kani_proofs.rs`).
   - **Cross-Language Byte-for-Byte Marker Parity** verified against `~/Repos/inkling-posttrain/core/validate_markers.py`.

## Measured GB10 (`sm_121a`) Roofline, Hill-Climb (R1 → R9) & Apples-to-Apples SGLang Benchmark

Measured directly on `spark-393b` (**NVIDIA GB10, `sm_121a`, 48 SMs, 121.69 GiB unified LPDDR5X, 24 MiB L2, 273 GB/s theoretical SOL, 212 GB/s measured copy BW**) with CUDA 13.0 and real 18.19 GiB `Inkling-2-Mini` (`20 NVFP4 + 4 MXFP8` MoE layers + native 3-layer `mtp.safetensors` DFlash2 drafter) + real 264-module `tyche-astro-v4.9` & final 3-epoch `code-review-v1` (Step 1383/1383) `.ilora` bundles (`80.53 MiB` each):

### 1. Kernel-by-Kernel Hill-Climb (`bench-kernels`, R1 → R9)

| Kernel / Workload | R1 (Baseline) | R4 + R5 | **R9 (Sub-Warp Zero-Waste)** | Speedup / SOL |
| :--- | ---: | ---: | ---: | :--- |
| **NVFP4 MoE (`M=1`, 1 layer, top-8/128)** | 293.7 µs (122 GB/s) | 180.6 µs | **179.9 µs (199.2 GB/s)** | **1.63×** (94.0% copy BW, `max_err=0.0`) |
| **NVFP4 MoE (`M=8` DFlash2 verify, 1 layer)** | 2,313.3 µs | 788.9 µs | **682.5 µs** *(16/8-thr sub-warp + deterministic)* | **3.39×** |
| **Dense BF16 QKV+Gate+Rel+Wo (`M=1` / `M=8`)** | 225.7 / 324.3 µs | 226.2 / 324.8 µs | **225.1 / 245.9 µs** | **238.4 GB/s** (`max_err=0.0`) |
| **Global Paged Attn (8 visits): 4K / 32K** | 1,587 / 10,425 µs | 753 / 5,945 µs | **557 / 6,117 µs** | **2.85× / 1.70×** |
| **Global Paged Attn (8 visits): 256K / 1M (32 GiB BF16 KV)** | 80.56 / 250.99 ms | 38.61 / 149.53 ms | **39.76 / 149.33 ms** | **2.03× / 1.68×** (**`230 GB/s`** at 1M!) |
| **SWA-1024 (40 local visits)** | 6,311 µs | 1,392 µs | **1,395 µs** | **4.52×** (GQA-3 Split-16) |
| **Multi-LoRA SGMV (ALL 264 modules, 48 visits)** | 4.15 / 4.25 ms | 3.46 / 3.97 ms | **2.95 ms (`M=1`) / 4.27 ms (`M=8`)** | **`base_leak=0.0`**, 0 ms switch |
| **In-Place BF16 Delta Swap (ALL 264 modules)** | 35.39 ms | 12.14 ms | **12.60 ms** *(kernel)* / **15.54 ms** *(E2E)* | **~7,700× faster** than SGLang merge+restart |
| **Projected 48-Visit Step (`M=1` / `M=8` verify)** | 33.18 / 136.87 ms | 22.25 / 56.90 ms | **21.93 ms (45.6 tok/s) / 47.71 ms** | **1.51× / 2.87×** |

### 2. End-to-End Apples-to-Apples Benchmark vs `cfkydev/Inkling-2-Mini-DGX-Spark` (1× Spark SGLang)

All `inkling-gb10` runs below use **100% native BF16 attention + native 3-layer `mtp.safetensors` DFlash2 + SAM 4-gram + CUDA Graphs + Z3-proved Cauchy–Schwarz Certified FP8 `lm_head` + deterministic non-atomic MoE**, achieving **`8/8` exact bitwise greedy parity (`exact_greedy_parity = true, diff = None` across all 192 tokens)** vs unspeculated `M=1` and **`10/10` top-10 logit parity vs HuggingFace PyTorch** (`200008 == 200008`):

| Workload (`reasoning_effort=medium`, 192 tok) | `cfkydev` 1× Spark SGLang *(5-L ext DFlash2 + W8 attn)* | `inkling-gb10` `M=1` CUDA Graph *(unspeculated)* | **`inkling-gb10` DFlash2+SAM (`M=8`)** | `alpha` / `draft` / `verify` | Exact Greedy Parity |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Code** (Python LRU cache + tests) | 66.26 tok/s (TTFT 187 ms) | 34.27 tok/s (TTFT 373 ms) | **77.88 tok/s (+17.5% vs SGLang!)** | `4.88` / `4.9 ms` / `56.3 ms` | **`true` (`diff=None`)** |
| **Math** (Induction proof + n=47) | 120.17 tok/s (TTFT 187 ms) | 34.39 tok/s (TTFT 295 ms) | **61.54 tok/s** *(54.61 @ `none`)* | `3.54` / `5.3 ms` / `52.1 ms` | **`true` (`diff=None`)** |
| **JSON** (10 observability alerts) | 72.62 tok/s (TTFT 205 ms) | 34.34 tok/s (TTFT 306 ms) | **42.52 tok/s** *(44.59 @ `none`)* | `2.70` / `5.5 ms` / `55.9 ms` | **`true` (`diff=None`)** |
| **Prose** (3-paragraph memo) | 52.08 tok/s (TTFT 191 ms) | 34.28 tok/s (TTFT 329 ms) | **36.91 tok/s** *(35.53 @ `none`)* | `2.20` / `5.4 ms` / `53.3 ms` | **`true` (`diff=None`)** |

> **Why Math differs from `cfkydev`:** `cfkydev` uses an external 5-layer, 32-head `DFlash2DraftModel` + derived mix weights + W8A16 quantized attention weights (non-exact BF16 target), whereas `inkling-gb10` uses only the checkpoint-bundled 3-layer `mtp.safetensors` with exact BF16 attention weights (`10/10` HF logit parity) and still **beats SGLang on Code by +17.5%** while running at **`~90%` of GB10's physical 51.9 ms LPDDR5X verify roofline** (`verify = 51.7–56.3 ms`)!

### 3. Multi-LoRA Fine-Tune Serving (`tyche-astro-v4.9` + Final 3-Epoch `code-review-v1` Step 1383/1383)

| Adapter (264 `ToggleLoRALinear` modules, 80.53 MiB `.ilora`) | `cfkydev` SGLang | `inkling-gb10` Live SGMV + DFlash2 (`0 ms` switch) | `inkling-gb10` In-Place Hot-Swap + DFlash2 |
| :--- | :---: | ---: | ---: |
| **`code-review-v1` (final ep3, Step 1383/1383)** | Unsupported *(~90–150s merge+restart)* | **57.64 tok/s** (`alpha=3.41`, `medium`) / **51.75 tok/s** (`none`) | **15.68 ms swap → 59.30 tok/s** *(unswap 15.68 ms)* |
| **`tyche-astro-v4.9`** | Unsupported *(~90–150s merge+restart)* | **45.68 tok/s** (`alpha=3.00`, `medium`) / **41.49 tok/s** (`none`) | **15.54 ms swap → 49.06 tok/s** (`none`, *unswap 15.63 ms*) |

- **Live OpenAI HTTP/SSE Server (`inkling-gb10 serve`):** Verified `GET /health`, `GET /v1/models`, `GET /v1/budget`, `POST /v1/adapters/swap`, and `POST /v1/chat/completions` (JSON & SSE streaming across `Inkling-2-Mini`, `tyche`, and `code-review`).

## Quick Start

```bash
# Run unit tests + 5 Z3 SMT formal proofs + byte-for-byte Inkling marker parity
./verification/prove_all.sh

# Plan a 1M-context BF16 + 16 resident fine-tunes budget on 121 GiB GB10
cargo run --release --bin inkling-gb10 -- budget-plan --resident-loras 16 --min-context 1048576

# On DGX Spark (CUDA 13.0 sm_121a): build with custom kernels & run roofline + SGLang parity bench
cargo run --release --bin inkling-gb10 -- bench-kernels --warmup 5 --iters 25 --include-1m-kv
cargo run --release --bin inkling-gb10 -- bench-sglang-parity \
  --model-dir "$HOME/inkling2/hf" \
  --adapter "tyche=$HOME/inkling-gb10-adapters/tyche_v49.ilora" \
  --adapter "code-review=$HOME/inkling-gb10-adapters/code_review_v1_ep3.ilora" \
  --reasoning-effort medium --max-new-tokens 192
```
