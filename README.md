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
   - **Z3 SMT-LIB2 Proofs (QED / `unsat` for ALL inputs):**
     1. `01_unified_memory_budget_safety.smt2` — ceiling & overflow safety
     2. `02_loop_schedule_and_swa_ring_safety.smt2` — 48-visit mapping, SWA-1024 injectivity, paged KV bounds
     3. `03_multi_lora_tenant_isolation.smt2` — ref-count eviction safety, slot injectivity, zero cross-tenant leakage
     4. `04_marker_state_machine_soundness.smt2` — thinking/EOS/role state machine safety
   - **`#[cfg(kani)]` Bounded Model Checking Harnesses** (`crates/inkling-core/src/kani_proofs.rs`).
   - **Cross-Language Byte-for-Byte Marker Parity** verified against `~/Repos/inkling-posttrain/core/validate_markers.py`.

## Measured GB10 (`sm_121a`) Kernel Roofline, Hill-Climb (R1 → R6) & Live End-to-End Results

Measured directly on `spark-393b` (**NVIDIA GB10, `sm_121a`, 48 SMs, 121.69 GiB unified LPDDR5X, 24 MiB L2, 273 GB/s theoretical SOL, 212 GB/s measured copy BW**) with CUDA 13.0 and real 18.19 GiB `Inkling-2-Mini` (`20 NVFP4 + 4 MXFP8` MoE layers) + real 264-module `tyche-astro-v4.9` & `code-review-v1` `.ilora` bundles (`80.53 MiB` each):

### 1. Kernel-by-Kernel Hill-Climb (`bench-kernels`, R1 → R5)

| Kernel / Workload | R1 (Baseline) | R3 | **R4 + R5 (Current)** | Speedup / SOL |
| :--- | ---: | ---: | ---: | :--- |
| **NVFP4 MoE (`M=1`, 1 layer, top-8/128)** | 293.7 µs (122 GB/s) | 184.6 µs | **180.6 µs (198.4 GB/s)** | **1.63×** (94.6% copy BW) |
| **NVFP4 MoE (`M=8` DFlash2 verify, 1 layer)** | 2,313.3 µs | 1,038.2 µs | **788.9 µs** *(zero-smem L2 + grouped)* | **2.93×** |
| **Dense BF16 QKV+Gate+Rel+Wo (`M=1` / `M=8`)** | 225.7 / 324.3 µs | 236.8 / 350.7 µs | **226.2 / 324.8 µs** | **237.3 GB/s** (`max_err=0.0`) |
| **Global Paged Attn (8 visits): 4K / 32K** | 1,587 / 10,425 µs | 815 / 5,985 µs | **753 / 5,945 µs** | **2.11× / 1.75×** |
| **Global Paged Attn (8 visits): 256K / 1M (32 GiB BF16 KV)** | 80.56 / 250.99 ms | 39.57 / 149.59 ms | **38.61 / 149.53 ms** | **2.09× / 1.68×** (**`230 GB/s`** at 1M!) |
| **SWA-1024 (40 local visits)** | 6,311 µs | 1,392 µs | **1,392 µs** | **4.53×** (GQA-3 Split-16) |
| **Multi-LoRA SGMV (ALL 264 modules, 48 visits)** | 4.15 / 4.25 ms | 4.16 / 4.25 ms | **3.46 ms (`M=1`) / 3.97 ms (`M=8`)** | **`base_leak=0.0`**, 0 ms switch |
| **In-Place BF16 Delta Swap (ALL 264 modules)** | 35.39 ms | 35.32 ms | **12.14 ms** *(kernel)* / **15.25 ms** *(E2E)* | **~7,800–10,000× faster** than SGLang merge+restart |
| **Projected 48-Visit Step (`M=1` / `M=8` verify)** | 33.18 / 136.87 ms | 22.94 / 70.08 ms | **22.25 ms (44.9 tok/s) / 56.90 ms** | **1.49× / 2.41×** (`89%` of M=1 SOL!) |

### 2. Real End-to-End 48-Visit Inference, HF Logit Parity & Live OpenAI Multi-LoRA Server (R6)

- **HuggingFace PyTorch Parity (`scripts/verify_logits_vs_hf.py`):**
  - Base `top1` match: **`True` (`200008 == 200008`)**, **`top10 overlap = 10/10`** across the 200,058-token vocabulary.
  - Exact `<|content_thinking|>...<|end_message|><|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>` generation verified across Base, `tyche-v4.9`, and `code-review-v1`.
- **Real Unspeculated `M=1` End-to-End Decode on 18.19 GiB Weights (R5 → R6):**
  - **Base (`Inkling-2-Mini`):** `25.05` → **`28.59 tok/s`** (`+14.1%` via fused 6-proj GEMV, multi-SM router, GPU argmax).
  - **Live Multi-LoRA SGMV (`tyche` & `code-review`, 264 modules):** `21.67` → **`24.78 tok/s`** (`+14.3%`, zero host-copy direct SGMV, `0 ms` adapter switching).
  - **Hot-Swap In-Place BF16 Delta (`POST /v1/adapters/swap`):** **`15.25–15.36 ms`** across ALL 264 modules → **`28.57 tok/s`** (0% overhead vs Base, `inplace_top1_exact_match = true`).
- **Live OpenAI HTTP/SSE Server (`inkling-gb10 serve`):** Verified `GET /health`, `GET /v1/models`, `GET /v1/budget`, `POST /v1/adapters/swap`, and `POST /v1/chat/completions` (both JSON & SSE streaming across `Inkling-2-Mini`, `tyche`, and `code-review`).

## Quick Start

```bash
# Run unit tests + Z3 SMT formal proofs + byte-for-byte Inkling marker parity
./verification/prove_all.sh

# Plan a 1M-context BF16 + 16 resident fine-tunes budget on 121 GiB GB10
cargo run --release --bin inkling-gb10 -- budget-plan --resident-loras 16 --min-context 1048576

# On DGX Spark (CUDA 13.0 sm_121a): build with custom kernels & run roofline + hill-climb bench
cargo run --release --bin inkling-gb10 -- bench-kernels --warmup 5 --iters 25 --include-1m-kv
```
