# Third-Party Notices

This repository contains code and CUDA kernel headers adapted from third-party
open-source projects under the Apache License, Version 2.0 and the MIT License.
Pursuant to Apache-2.0 Section 4(b) and MIT notice terms, modified files carry
inline notices identifying their origin and changes.

## `chafreaky/spark-plug` (`4d9ee1bf400dc39e862aa9e612fa20e869ac15f9`) & Upstream Frankengine (`21e4cc48`)

- **License:** Apache License, Version 2.0 (full text included in `LICENSE-APACHE-2.0`)
- **Sources:**
  - `https://github.com/chafreaky/spark-plug` (`4d9ee1bf400dc39e862aa9e612fa20e869ac15f9`)
  - Upstream Frankengine (`21e4cc48`, Copyright 2026 Alexintosh and contributors, fngine)
- **Adapted components & modifications:**
  - `kernels/sm121/pf_wgemm_w13.cuh` (from Frankengine / `spark-plug` grouped
    TM=128xTN=128 W13+SiTU prefill kernels):
    - Consumes `inkling-gb10`'s LPT flat worklist and official Inkling-2-Mini
      `w13_outer_denom` + exact FP32 `pf_situ_softcap`.
    - Enabled by default (`INKLING_PF_WGEMM_W13=0` kill-switch).
  - `kernels/sm121/inkling_pf_fused_nvfp4_quant.cuh` (from Frankengine /
    `spark-plug` `third_party/native/src/kernels/prefill/wgemm.cu:197-232,
    571-585, 1176-1187`):
    - Adapted `quantize_nvfp4_tile` and the `atom.acq_rel.gpu` last-CTA
      self-resetting barrier for `inkling-gb10`'s `__half PF_INTER=1152` W13
      output layout with 0-ULP parity across all three Four-Over-Six modes.
    - Enabled by default inside `pf_wgemm_nvfp4_w13_wl_kernel<true>` with
      `discard.global.L2` on dead `d_inter_sorted` lines
      (`INKLING_PF_WGEMM_FUSED_QUANT=0`, `INKLING_PF_WGEMM_FUSED_DISCARD=0`
      kill-switches).
  - `kernels/sm121/inkling_gate_fused_ctrl.cuh` (from
    `third_party/native/src/kernels/prefill/rows.cu:440-850` and `common.cuh`):
    - Adapted `h` / `msg` inputs to exact FP32 RMSNorm sum-of-squares, `gamma`
      to BF16, matched `(h - tanh(bf16(f)) * h) + tanh(bf16(g)) * msg`, unified
      `GateFusedRows` (`G=1` MLP / `G=3` Attn), and added graph-capture-safe
      `cudaFuncSetAttribute` helper.
    - Default OFF (`INKLING_PF_GATE_FUSED_CTRL=0`, opt-in `=1`) pending exact
      BF16 controller rounding-boundary parity (see audit finding P0-02).
  - `kernels/sm121/sector_moe_tr32.cuh`, `kernels/sm121/sector_moe_mxfp8_tr32.cuh`
    (from `kernels/sector_moe_tr32.cuh`, `kernels/sector_moe_mxfp8_tr32.cuh`):
    - Guarded `L2::evict_first` / `L2::cache_hint` PTX behind `INKLING_L2_HINTS`
      (`inkling_l2.cuh`) and `griddepcontrol` behind `__CUDA_ARCH__ >= 900`.
    - Renamed `DACTYL_SECTOR_PDL` to `INKLING_SECTOR_PDL`; added fail-closed
      Crimp raw-scale fallback bounds checks, eager `pack_bank`/`destroy_bank`
      and caller-owned `launch_*_bank` APIs, deterministic fixed-order top-8
      reduction (`INKLING_MOE_SECTOR_DETERMINISTIC`, default `1`), and prefill
      opt-in guard (`INKLING_MOE_SECTOR_PREFILL`, default `0`).
    - Strictly default OFF (`INKLING_MOE_SECTOR_TR32=0`).
  - `crates/inkling-engine/src/runtime.rs`
    (from `src/inkling_engine/wide_drafter.rs`):
    - `WideStructured` V2 anchor fallback (`max_back=10->48`, 1/2/3-gram
      structural anchors, period drift `<= 6`, record synthesis cap `step <= 80`),
      enabled by default (`INKLING_WIDE_STRUCT_V2=0` kill-switch).
  - `kernels/sm121/dflash2_drafter.cu`:
    - LiteTree V2 confidence-adaptive branching (`TREE_BRANCH_THR=0.93`,
      `CONF_POW=1.3`) and MoE saturation cost model (from
      `kernels/dactyl_dflash2_bridge.cu`) behind `INKLING_LITETREE_V2=0/1`
      (default `0`).
    - Batched drafter local KV window cap (`INKLING_D5_BATCH_WINDOW`, default
      `512`, `=0` kill-switch; from `third_party/native/src/model/batch_dflash2.cu`)
      and batched `recent-256` cold-vocab shortlist extension
      (`INKLING_D5_HOT_RECENT`, default `1`, `=0` kill-switch).
    - Looped DFlash2 (`DLOOP`) 2-pass refinement kernels
      (`k_loop_embed_gate_pre_norm`, `k_patch_loop_boundary_pred`,
      `k_blend_bf16`, `propose_dloop` from `third_party/native/src/model/dflash2.cu`)
      and 2-pass tree stitch (`d5_build_ddtree_dloop_kernel`, from
      `kernels/dactyl_dflash2_bridge.cu`), auto-detected for 86-tensor looped
      checkpoints with `INKLING_D5_DLOOP_PASSES=0/1/2`.
  - `kernels/sm121/inkling_batch_verify.cu`, `kernels/sm121/inkling_runtime.cu`
    (from `kernels/dactyl_spark_attn.cu`):
    - Varlen C4/SWA split-K overrides (`INKLING_VARLEN_C4_SPLITS`, default `6`;
      `INKLING_VARLEN_SWA_SPLITS`, default `3`; `=0` kill-switches).
  - `crates/inkling-engine/src/suffix_automaton.rs`,
    `crates/inkling-engine/src/server.rs`, `crates/inkling-engine/src/runtime.rs`
    (from `src/inkling_engine/runner.rs:14925-14995`):
    - Greedy-only `BatchSamMatcher` post-`batch_propose` refinement
      (`INKLING_BATCH_SAM`, default `1`, `=0` kill-switch).

## `cfkydev/Inkling-2-Mini-Looped-DFlash2`

- **License:** Apache License, Version 2.0 (full text included in `LICENSE-APACHE-2.0`)
- **Source:** `https://huggingface.co/cfkydev/Inkling-2-Mini-Looped-DFlash2`
- **Model configuration & checkpoint contract:** `block_size=16` (1 anchor + 15
  draft slots), 5 `sliding_attention` layers (`window=2048`, `rope_theta=10000`),
  and 5 `loop_controller.*` BF16 tensors (`gated_hidden_recurrence`, `rank=64`,
  `max_loops=3`, `h_blend=0.5`), totaling 86 BF16 tensors.

```text
Apache License
Version 2.0, January 2004
http://www.apache.org/licenses/

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## `knapcio/Inkling-2-Mini-1x-DGX-Spark`

- **License:** MIT License
- **Source:** `https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark`
  (via `chafreaky/spark-plug @ 4d9ee1bf400dc39e862aa9e612fa20e869ac15f9`,
  `kernels/inkling_prefill_attn.cuh`)
- **Copyright:** Copyright (c) 2026 Zbigniew Majewski
- **Adapted components & modifications:**
  - `kernels/sm121/inkling_pf_swa_direct.cuh`: direct coalesced `rel_proj_t`
    Tensor-Core SWA prefill attention with zero-sink softmax and BF16-boundary
    sigmoid gate epilogue, default OFF (`INKLING_PF_SWA_DIRECT=0`, opt-in `=1`
    `kW=4` / `=2` `kW=8`; preserves exact FP32 `rel_bias` by default).
  - `kernels/sm121/pf_swa_tc_bias.cuh`: optional Tensor-Core relative-bias SWA
    prefill attention (`INKLING_PF_SWA_TC_BIAS`, default `0` / OFF).

```text
MIT License

Copyright (c) 2026 Zbigniew Majewski

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
