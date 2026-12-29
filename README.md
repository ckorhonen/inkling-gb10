# inkling-gb10

Custom **Rust + NVIDIA Blackwell `sm_121a` CUDA/PTX** inference engine for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`inkling2_loop`) on a single **NVIDIA DGX Spark (GB10, 128 GB unified LPDDR5X)**, with concurrent/hot-swappable Multi-LoRA serving, 19 Z3 SMT formal invariants, and lossless `PICO12` / `KV12S` / `ScalePal4` storage.

Licensed under **Apache-2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).

## Architecture Highlights

- **48-Visit Looped Hybrid Geometry (`inkling2_loop`):** 24 physical layers (`core=[6, 18)`, `num_passes=3`) -> 48 logical layer visits. Only 8/48 visits are global attention (`{5, 11, 17, 23, 29, 35, 41, 47}`); the other 40 use fixed SWA-1024 + SConv4 over a 2048-slot physical ring.
- **Lossless Storage Codecs (`0-ULP` bit-exact BF16/UE4M3 round-trips, Z3 `QF_BV` proved):**
  - `PICO12` split-stream exponent-palette dense weights (`inkling_pico12_kv12.cuh`)
  - `KV12S` lossless 12-bit paged global KV cache with exact atomic spill pool
  - `ScalePal4` lossless NVFP4 `ue4m3` scale palette (`inkling_scalepal4.cuh`)
- **Native Blackwell `sm_121a` `m16n8k64` NVFP4 Block-Scaled Tensor-Core Prefill MoE:**
  - Uses official untouched `Inkling-2-Mini` NVFP4/MXFP8 weights with dynamic W4A4 activations (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`).
  - Toggle: `INKLING_PF_NVFP4_TC=0` reverts to the FP16-activation Tensor-Core path.
  - Identical prefill kernel is used for both serving and teacher-forced prompt logprobs (`/v1/completions` `echo` + `logprobs`).
- **Prefill & Continuous Batching Optimizations (`v0.226.0`):**
  - `PF_MAX=8192` subtiled prefill with bit-exact `KV12S` -> BF16 global gather
  - Fused prefill loop-control + RMSNorm (`apply_loop_control_fg_rmsnorm_bf16_kernel`)
  - Batched short-prompt prefill (`prefill_short_batch_ex`) with bounded `4 ms` burst coalescing
  - 16-lane subwarp `KV12S` decode staging (`kv12s_load8_subwarp16_stream`)
  - Active-decode prefill chunk cap default `5248` (`INKLING_PF_ACTIVE_CHUNK`)
- **Speculative Decoding & Multi-LoRA:**
  - Native 5-layer FP8 `DFlash2DraftModel` (`diffbot/Inkling-2-Mini-DFlash2-DGX-Spark`, optional `--hot-vocab`) + `O(1)` multi-gram suffix matcher (`SAM-256`) + adaptive verify-width CUDA Graphs.
  - Concurrent heterogeneous Multi-LoRA (`adapter-a` + `adapter-b` + `base`) via Punica/S-LoRA SGMV (`multi_lora_sgmv.cu`) and ~17 ms in-place BF16 delta swap.
- **Formal Verification (`verification/prove_all.sh`):**
  - 19 standalone Z3 SMT-LIB2 proofs (`unsat` QED) covering unified memory budgeting, loop/SWA ring non-aliasing (including strengthened Theorem 14), Multi-LoRA isolation, marker state machine, certified FP8 `lm_head`, `PICO12`/`KV12S`/`ScalePal4` lossless round-trips, `DDTree`/`SConv4` soundness, prefix-cache `cache_salt` isolation, ragged speculative packing, and batched `DFlash2` slot isolation.
  - Rust `#[cfg(kani)]` harnesses in `crates/inkling-core/src/kani_proofs.rs`.

## Build Requirements

- **OS / Arch:** Linux `aarch64` (DGX Spark GB10) with **CUDA 13.0+** targeting `sm_121a`
- **Rust:** `1.88+` (`cargo build --release --bin inkling-gb10`)
- **Optional (verification):** `z3`, `python3`

## Weights & Draft Checkpoint (Not Included)

Download separately under their respective licenses:

1. **Target model (untouched):** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0)
2. **Draft model (5-layer DFlash2):** [`diffbot/Inkling-2-Mini-DFlash2-DGX-Spark`](https://huggingface.co/diffbot/Inkling-2-Mini-DFlash2-DGX-Spark) (Apache-2.0, `model.safetensors` SHA-256 `a22381fd44acb5b2e0a583a20537641099dc16c59b6b7c7cab7e61faa0e9e43a`)
3. **Optional hot-vocab list:** `inkling2-mini-hot-r2.json` (SHA-256 `32bbb9a854451827e7633b19d0bb534e697fbd6c8ee6e76dae412d2dda464a4d`), passed via `--hot-vocab` or auto-discovered beside `--drafter-dir`.

## Quick Start

```bash
# Build release binary (CUDA 13.0 sm_121a)
cargo build --release --bin inkling-gb10

# Run unit tests, 19 Z3 SMT proofs, and chat-template/marker checks
./verification/prove_all.sh

# Serve Inkling-2-Mini (256K lossless KV12S, 8 concurrent sequences, OpenAI-compatible HTTP/SSE)
./target/release/inkling-gb10 serve \
  --model-dir /path/to/Inkling-2-Mini \
  --drafter-dir /path/to/Inkling-2-Mini-DFlash2-DGX-Spark/drafter \
  --hot-vocab /path/to/inkling2-mini-hot-r2.json \
  --host 127.0.0.1 --port 18086 \
  --max-seq-len 262144 --max-concurrent-seqs 8 --kv-dtype kv12s

# Verify multi-LoRA & speculative parity (0 diffs vs M=1 forward_batch, 0 KV12S overflows)
./target/release/inkling-gb10 bench-parallel-lora --spec \
  --model-dir /path/to/Inkling-2-Mini \
  --drafter-dir /path/to/Inkling-2-Mini-DFlash2-DGX-Spark/drafter \
  --max-seq-len 262144 --max-concurrent-seqs 8 --kv-dtype kv12s
```

## Disclosures & Limitations

- **Dynamic prefill activations:** Official `Inkling-2-Mini` NVFP4/MXFP8 weights are loaded untouched; prefill MoE defaults to native Blackwell `m16n8k64` NVFP4 Tensor Cores with dynamic W4A4 activations (`INKLING_PF_NVFP4_TC=0` restores FP16-activation Tensor Cores). Both serving and teacher-forced Fidelity NLL use this exact same kernel.
- **Context limit:** Configured default serving limit is `262,144` tokens on a single 128 GB GB10 (`1M` KV12S planning is supported by `budget-plan`).
- **Modalities:** Text-only serving endpoint (vision encoder not implemented in this runtime).
- **Concurrency:** Multi-sequence speculative decoding (`C=1..8`) runs cleanly under a single serialized scheduler; `K_C6=K_C8=0` by default routes `C>=5` directly to CUDA-graphed `forward_multi_seq`.

## Upstream Credits

See [`NOTICE`](NOTICE) for full attributions to Thinking Machines Lab, Diffbot, Inco AI, z-lab (`DFlash`), and Andy Shu (`dsgb10` / `PICO` coding concept).
