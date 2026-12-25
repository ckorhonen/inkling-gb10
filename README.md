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

## Quick Start

```bash
# Run unit tests + Z3 SMT formal proofs + byte-for-byte Inkling marker parity
./verification/prove_all.sh

# Plan a 1M-context BF16 + 16 resident fine-tunes budget on 121 GiB GB10
cargo run --release --bin inkling-gb10 -- budget-plan --resident-loras 16 --min-context 1048576

# On DGX Spark (CUDA 13.0 sm_121a): build with custom kernels & run roofline + hill-climb bench
cargo run --release --bin inkling-gb10 -- bench-kernels --warmup 5 --iters 25 --include-1m-kv
```
