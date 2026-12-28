# Beating 80.57 on one GB10

**Inkling-2-Mini · r222 · `aff4f623fc8a227b96e3f720cb679f8dcf2d2d34` · 28 December 2026**

[Score calculator](./gb10-aff4f62-score.html) · [Six engineering bets](#recommendations) · [Parity investigation](#3-why-the-t48-switch-can-change-tokens) · [Reproduction plan](#methodology-and-verification)

## Executive Summary

Start the **per-request verify budget** and the **arithmetic-preserving expert prefill pipeline** in parallel. Build a real batched DFlash2 proposal and context-append path next. Preserve the current fast path for structured output. Keep the opt-in ragged Tensor Core MoE disabled. Defer a universal CUDA graph, a persistent solo head and PaPaSpec. The immediate goal is shorter **verified** work per emitted token, including at C8 where the default steady batch generates no neural drafts.

The supplied 76.61 needs **more than 3.96 points**. A demanding but testable target is 3,700 / 3,400 / 2,900 / 2,250 cold tok/s, 35 seconds staggered, and 140 / 195 aggregate C4 / C8. At fixed references this adds **4.19** and reaches about **80.80**, holding all other lanes flat. Aim for 81.3 or higher to allow for variation. The 78.24 combination is useful for sensitivity analysis only. A fresh run must earn its quality points again. [1] [2] [3]

## Introduction

The review covers the pinned Rust and CUDA source, the supplied seven-lane result, the recorded r222 test outcomes, public benchmark receipts and relevant competitor implementations. I treat checkpoint bytes, reversible KV storage, equivalence of the target calculation, and equality of generated IDs as separate claims. The six proposals preserve target weights and KV and require differential validation against a frozen target. A faster path that changes target results remains experimental.

The comparison uses the SparkModelBench snapshot at `682a9f77f66be2c1c196ecc931e97914109294be`. Its builder and generated data matched the default branch files read for this review. All public speed comparisons below are TP=1 except where explicitly identified as scoring references. The inspected workstation had no CUDA compiler or NVIDIA runtime tools on PATH. No GB10 kernel was timed here. Source establishes implemented work and ordering. Attribution to elapsed time remains a hypothesis until measured. [1] [2]

## Main Analysis

### 1. What the scoreboard rewards

The executable [scorer](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/leaderboard/build.py#L201-L358) and published JSON agree on **25 quality + 20 fidelity + 20 staggered + 15 prefill + 12 decode + 8 concurrency**. Several labels in the brief use smaller caps. The supplied pillar *values* already fit the published formula. Placement is tier-specific, serving references pool the model family across tiers, and quality timing references use the model and tier. The 17.77 s wall and 282.67 weighted concurrency anchors come from cfkydev TP2. SparkInkling Spark owns the four cold anchors. The decode reference is Tessera TP2. [1] [2]

| Scored quantity | Formula at these references | Rebuilt r222 | Decision |
|---|---|---:|---|
| Cold + replay | 9 × mean of four capped ratios to 7,684.4 / 6,771.9 / 5,859.4 / 4,612.3, plus replay | 3.277 + 6 | Each 10% across all depths buys 0.328. Protect warm 32K. |
| Staggered | 14 × min(1, 17.77 / wall) + 3 × min(1, 2 / max gap) + 3 × visible fraction | 11.508 | 40 s buys 0.71, 35 s buys 1.60. Preserve all six ancillary points. |
| Concurrency | 8 × min(1, (0.4 × C4 + 0.6 × C8) / 282.67) | 3.452 | +10 aggregate tok/s buys 0.113 at C4 or 0.170 at C8. C1/C2 buy zero directly. |
| Decode | 12 × min(1, geometric mean / 135.20) | 10.037 | Code/prose at Tessera speed with our structured result adds 1.015. |
| Fidelity | 0.5 per needle at full coverage + separate short and long NLL buckets | 19.5 | The overall 0.70904 alone cannot prove both buckets. |
| Quality | 16/12 per correct task + up to 4/12 for its timed finish + 5 × gate fraction | supplied 22.8 | One additional timed pass can add up to 1.667. |

Four full depths are assumed. The 262K result is useful for diagnosis but does not enter cold points. Replay uses 32K first, then 8K if unavailable. Full replay credit here requires at least 30× speedup or TTFT of at most 250 ms. The gap is the worst measured visible gap over all three rounds. Missing gap earns zero. Short and long NLL references are 1.0932 and 0.4395 with 0.015 tolerance and a 0.12 linear falloff. Keep both within tolerance and require zero nonfinite values. [1] [2]

Reconstruction from the rounded inputs gives **53.774 non-Q**, about 0.026 below the supplied 53.80. The public Tessera total is **80.5636**. I retain 80.57 as the hurdle and apply changes to 76.61. The raw local bundle and original scoring cohort are needed to reconcile the residual. The difference matters when a forecast wins by hundredths.

| TP=1 build | Cold 8K / 32K / 65K / 131K | Aggregate C1 / C2 / C4 / C8 | Wall · visible fraction | Decode code / prose / structured | Needles · Q |
|---|---|---|---|---|---|
| r222, supplied | 2731 / 2514 / 2153 / 1671 | 63 / 79 / 105 / 133 | 45.17 · 100% | 84.5 / 58.6 / 292.1 | 23 · 11 |
| Tessera bit325 [7] | 4023 / 3988 / 3811 / 3430 | 71 / 111 / 159 / 234 | 30.77 · 100% | 103.0 / 64.2 / 165.7 | 21 · 10 |
| Vade [8] | 4840 / 4244 / 3727 / 3140 | 70 / 103 / 155 / 216 | 30.49 · 25% | 99.7 / 57.4 / 169.7 | 24 · 9 |
| SparkInkling Strict [9] | 6599 / 5938 / 5224 / 4210 | 47 / 67 / 89 / 155 | 30.69 · 0% | 67.0 / 41.3 / 103.1 | 23 · 9 |
| SparkInkling Spark [10] | 7684 / 6772 / 5859 / 4612 | 66 / 95 / 117 / 190 | 24.99 · 0% | 90.4 / 60.1 / 133.5 | 23 · 9 |
| knapcio [11] | 5771 / 5440 / 4843 / 3936 | 69 / 99 / 151 / 244 | 22.76 · 0% | 98.1 / 60.4 / 148.2 | 21 · 10 |
| Runtime Notes [12] | 3546 / 3309 / 2862 / 2375 | 67 / 100 / 145 / 225 | 30.26 · 33% | 93.1 / 57.1 / 142.5 | 22 · 10 |

Visibility is the builder's stream criterion, independent of answer quality. The fastest walls can lose the whole gap and completion allocation. Tessera is the relevant full-visibility comparator. Public receipts for Tessera, Vade and Runtime Notes use **Protocol 2**. Both SparkInkling modes and knapcio have **Protocol 1 serving** plus v2 backfills for quality, needles and fidelity. Older decode uses repeated tasks, with different opportunities for reuse. Protocol 5 varies the 15 interactive prompts. They are useful engineering references. A controlled comparison would rerun all builds under Protocol 5. [1] [2] [3] [4]

**Where the points are.** Substituting one competitor metric at a time gives the following differences against r222. The wall column deliberately holds our full gap and visibility points fixed. Cold holds our replay. Decode substitutes all three workloads. These counterfactuals isolate lever size. Actual scores include stream and cache penalties. [1] [2]

| Substitute TP=1 rates | Cold Δ | Wall-only Δ | Concurrency Δ | Entire decode Δ |
|---|---:|---:|---:|---:|
| Tessera | +2.36 | +2.58 | +2.32 | −0.89 |
| Vade | +2.51 | +2.65 | +1.97 | −1.25 |
| SparkInkling Strict | +4.69 | +2.60 | +0.18 | −4.20 |
| SparkInkling Spark | +5.72 | +4.45 | +1.09 | −2.06 |
| knapcio | +4.00 | +5.42 | +2.41 | −1.54 |
| Runtime Notes | +1.12 | +2.71 | +2.01 | −1.94 |

Matching just Vade's cold and concurrency rates would reach **81.09** holding everything else fixed. Matching Tessera's concurrency plus a 1.63 quality recovery would reach **80.56**. Even the best competitor's entire decode profile would lower the score. Protecting structured decode matters more than winning a single code race.

### 2. Two distinct cold prefill problems

Fit the four cold measurements as microseconds per token = intercept + slope × (length / 1024). This separates a mostly length-independent cost from work growing with the available prefix. It is a descriptive fit with four observations, including TTFT overhead. It gives no kernel times. [2]

| Engine | Intercept, µs/token | Slope, µs/token per Ki tokens | 131K, µs/token |
|---|---:|---:|---:|
| r222 | 342.1 | 1.976 | 598.4 |
| Vade | 204.0 | 0.918 | 318.5 |
| Tessera | 241.6 | 0.374 | 291.5 |
| SparkInkling Strict | 145.6 | 0.718 | 237.6 |
| SparkInkling Spark | 124.5 | 0.722 | 216.8 |
| knapcio | 164.5 | 0.688 | 254.0 |
| Runtime Notes | 269.9 | 1.186 | 421.1 |

At 8K the gap to Vade is 160 µs/token. At 131K it is 280. Closing only the intercept difference would still leave roughly 135 µs/token of slope disadvantage at 131K. Strict already gets **2.42×** our 8K and **2.52×** our 131K rates. The calibrated overlay adds only another 16% and 10% respectively over Strict. These ratios isolate the scale of what an official-weight engine achieves. The profiles differ in more than weight format. [8] [9] [10] [13]

**Trace the actual call chain.** [runtime.rs](../crates/inkling-engine/src/runtime.rs#L2638-L2756) splits cached solo prompts at n−128 and n−1, with a final single-row prediction. `prefill_range` uses CUDA prefill at 64 or more remaining rows and up to eight-row forwards below that. [inkling_prefill.cuh](../kernels/sm121/inkling_prefill.cuh#L13-L31) caps the logical slab at 2048. [prefill_chunk_impl](../kernels/sm121/inkling_runtime.cu#L4373-L4537) processes all 48 visits, optionally projects four DFlash taps, and has a separate full-logit scoring branch. The README's 512-row description is obsolete. A 2048-token slab spans 40 local and eight global visits, with 44 NVFP4 and four MXFP8 expert applications.

**Expert pipeline.** [pf_run_moe_layer_pal4](../kernels/sm121/inkling_prefill.cu#L1755-L1889) performs a BF16-input, FP32-output router GEMM, bias-adjusted sigmoid top-eight selection, counts, prefix sum, CSR scatter, and a longest-first worklist. The active `*_grouped_tc_wl_kernel` implementations already group by expert. They use **64 × 128 × 64**, 256 threads, 18 output tiles for each projection. W13 interleaves gate/up, fuses SiTU, then emits a sorted intermediate. W2 writes BF16 slots in original order. [pf_reduce_slots_to_bf16_kernel](../kernels/sm121/inkling_prefill.cu#L1317-L1354) applies ordered FP32 weighted FMAs before the final BF16 cast.

* [W13 and W2](../kernels/sm121/inkling_prefill.cu#L1426-L1754) stage one expanded X/W tile, synchronize, issue MMA and synchronize again. There are 36 and 18 K iterations respectively. The current worklist bodies lack the asynchronous pipeline implied by older comments. At 2048 there are 16,384 routed rows, mean 128 per expert, at most 384 worklist entries and 6,912 launched CTAs per projection. Unused entries return early. Track actual tile counts and half-tile skips. A tile with 32 or fewer live rows skips compute in some warps while still loading a whole weight tile.
* [The dequantizers and MMA](../kernels/sm121/inkling_prefill.cu#L685-L909) expand NVFP4 E2M1 × E4M3/16 to half, convert BF16 X to half, and apply the per-expert outer scale in the epilogue. MXFP8 uses E4M3 × UE8M0/32 expanded into BF16. Both issue **m16n8k16 with FP32 accumulation**. PICO12 accelerates small-row dense reads elsewhere. It does not make these prefill GEMMs native FP4.
* One intermediate and one slot buffer occupy 36 and 72 MiB at M=2048. A write and reread of both is 216 MiB per visit before other traffic. Each exceeds the 24 MiB L2. DRAM counters may differ from this logical traffic. Total useful expert arithmetic is 48 × 2 × 8 × 3 × 2304 × 1152 = **6.115 GF/token**. Uniform average expert rows rise from 128 to 256 to 512 for 2K/4K/8K, improving the opportunity to amortize routing, expert tails and streaming reads. Larger M alone does not remove repeated loads across BM tiles.

**Dense and state operations.** [pf_run_visit](../kernels/sm121/inkling_runtime.cu#L4153-L4368) issues six separate BF16 cuBLAS calls for Q/K/V/R/gate/sink plus Wo. They account for roughly 2.58 GF/token. Q/R/gate/sink share a source. K/V can join on the 20 first-pass local visits only. Global visits and later loops have distinct sources. [pf_run_loop_control](../kernels/sm121/inkling_runtime.cu#L4112-L4151) adds three GEMMs per controller, four controllers on 24 visits. That is **688 target GEMM calls per slab** before adapters or drafter, counting 336 main, 288 controller, 16 dynamic K/V and 48 router calls. Cost by count alone is unknown. Start with common-input projections and a joint forget/gain projection. Preserve LoRA epilogues and BF16 boundaries. The [SConv4 pair](../kernels/sm121/inkling_prefill.cu#L3232-L3367) already computes rows in parallel then updates three history values. Attention and MLP residuals are fused. K/V convolution, clip or normalization and stores remain separate.

**Attention.** [pf_causal_attn_bf16_tc_kernel and pf_causal_attn_kv12s_tc_kernel](../kernels/sm121/inkling_prefill.cu#L2976-L3231) process 64 queries × 32 keys, 12 warps across three query heads per KV head, 40 KiB shared payload. The next tile is loaded into alternating shared buffers, with no explicit async-copy pipeline. There is already online softmax and in-kernel relative bias. [pf_fa_compute_tile_tc](../kernels/sm121/inkling_prefill.cu#L2744-L2919) drops only the relative term for distant keys, keeping the sink contribution, QK, FP32 normalization and BF16 probability × V. Eight global visits repeatedly unpack KV12S and scan all prior keys, costing approximately **49,152 × L FLOP/token** averaged over a causal prompt, from 0.40 GF at 8K to 6.44 GF at 131K. The 40 SWA visits top out near 0.50 GF/token. Combining these counts with roughly 0.14 GF/token of controller and router work gives about 26.4–27.5 effective TF/s across all four supplied rates. This is a useful-work model that omits padding, transcendental operations and other overhead. Global attention rises from roughly 4% to 41% of this work. MoE-only work cannot close the long-context gap.

**The competitor mechanism.** [Atlas dispatch](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/crates/spark-model/src/layers/inkling2/moe_ops.rs#L188-L333) quantizes expert activation rows even on the original checkpoint. Its large NVFP4 kernel uses 128 × 256 × 128, two stages, packed async copies, 512 threads, nine output tiles and a fused quantizing gate/up epilogue. A fixed outer scale in that epilogue needs separate review against the official quantizer. Strict also reports 8192-row chunks and CUTLASS BF16 dense projections. Spark adds GPTQ attention, head and last-four-expert overlays and direct NVFP4 Wo, which are excluded here. [9] [10] [13] [14] [15]

The [official expert specification](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/hf_quant_config.json) requires NVFP4 per-token, E2M1 nearest with 16-value E4M3 scales selected by four-over-six MAE, and MXFP8 E4M3 nearest with 32-value UE8M0 scales. Native activation quantization can therefore be a **checkpoint-conformance** project without altering stored weights or KV. It still changes r222 arithmetic. Under the stricter parity target, do not count it as a drop-in win. On sm_121a, `kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` supports the NVFP4 scale geometry. `kind::mxf8f6f4` uses 1X UE8M0 on K32. Neither takes arbitrary full-precision activations directly. Swapping A and B changes tile orientation and scale layout. The constraints still apply. The MXFP8-only tail accounts for 4/48 of expert MACs. [14] [15] [16] [17]

### 3. Why the T=48 switch can change tokens

[The benchmark](../crates/inkling-engine/src/main.rs#L772-L837) increments `parity_diffs` once per generated **sequence** differing from its solo truth. Six means six failed sequence comparisons. The count says nothing about how many logits diverged or how many independent bugs exist. T=47 is eight anchors plus 39 draft rows. T=48 and 64 are eight anchors plus five or seven drafts each at full width. Short tails, SAM hits and forced rejection can change actual T. Log actual dispatch per step.

[The ragged dispatch](../kernels/sm121/inkling_runtime.cu#L5317-L5385) has a sharp transition at the default `tc_moe_min_m=48` only with `INKLING_MS_SPEC_TC_MOE=1`. The router executes before that choice. [The ragged dense path](../kernels/sm121/inkling_runtime.cu#L5175-L5191) still selects PICO12 or BF16. The separate solo `batch_run_visit` can select TC experts at 48 and cuBLAS dense at 64 even with the multi-sequence flag off. Do not conflate the two policies or the separate large-prefill W2 rounding. [Runtime defaults](../kernels/sm121/inkling_runtime.cu#L2064-L2084)

| Stage | Grouped GEMV reference | Small grouped TC alternative | Consequence |
|---|---|---|---|
| MXFP8 W13 → SiTU → W2 | Converts X to half, stores half SiTU | BF16 MMA, BF16 SiTU feeds BF16 W2 | A different rounding boundary before W2. A real value of 1.001 rounds to 1.0009765625 in half and 1.0 in BF16. |
| NVFP4 | Dot over unscaled 16-element blocks, FP32 scale FMA, subwarp sums, outer factor | Scales code values before MMA, different K grouping and FP32 reduction tree | Exactly representable dequantized weights do not ensure bit-identical sums. |
| Small verify output | Weighted FP32 per slot, ordered top-eight sum | Weighted FP32 per slot, ordered sum | Matching the last reduction cannot repair either earlier change. |

See [GEMV block dots](../kernels/sm121/nvfp4_moe_gemv.cu#L350-L416), [MXFP8 half activation](../kernels/sm121/nvfp4_moe_gemv.cu#L1332-L1376), [TC conversion and MMA](../kernels/sm121/inkling_prefill.cu#L1940-L2209), and [TC CSR dispatch](../kernels/sm121/inkling_prefill.cu#L2390-L2512). CSR atomics can permute expert rows but keep token and original slot together. I found no specific T=48 indexing fault. A changed hidden value can flip a later router's eighth versus ninth expert or a near-tied head. The first divergent layer in the six cases is **unknown**.

**Minimal isolator.** Run separate processes because flags and graphs cache decisions. First use default GEMV. Then enable ragged TC with `INKLING_TC_MOE_MXFP8=0` to isolate NVFP4. Finally enable both with that switch set to 1, keeping ExpPal3 off. Add a test-only MX-only dispatcher or call the layer helpers directly for the missing fourth cell. In each case replay identical BF16 X, expert IDs and weights, adapter slots, positions and proposals. Compare per-visit W13 partials, stored SiTU bits, FP32 W2 slots, reduced BF16, residual, router 8/9 margins, logits and accepted IDs. Use paired T=47/48/49/63/64 with the original requests unchanged and one unrelated row added. Verify every slot appears once for hot, uniform and skewed histograms. The [C8 fixture](../crates/inkling-engine/src/main.rs#L750-L807) cycles through a small prompt pool. Check failed sequences for repeated copies of the same request. Add eight distinct prompts, permute slots and move the same request between them. An NV-only pass on the old fixture is evidence to expand testing. It cannot certify MMA as generally identical.

### 4. Concurrency is limited by different work at each batch size

[engine_worker](../crates/inkling-engine/src/server.rs#L1209-L1523) owns a single execution stream. A lone request uses yieldable solo generation with optional DDTree, SAM and prefix restore. The first solo prefill finishes before decode yields. Multi-sequence verification already shares weights over ragged rows and stages private KV/SConv until accepted. [The K policy](../crates/inkling-engine/src/server.rs#L228-L273) is keyed to the **current ready count**, which can change within a run.

| Ready set | Normal neural policy | What actually costs time |
|---|---|---|
| Solo, no pending work | Adaptive, optional tree, suffix/record extensions | Different path from the C1 tail of a multi-sequence batch |
| B=2 | K=5, up to T=12 | Two independent eight-row proposals on neural misses |
| B=3–4 | K=2, up to T=12 at four | Four full proposals may produce 28 drafts for only eight candidate rows |
| B=5–8 | K=0, T=B | [forward_multi_seq](../crates/inkling-engine/src/server.rs#L1674-L1735) uses one greedy target row per request. It appends history and clears `dflash_valid`. |
| B≤4 with prefill pending | K=0 in the eligible speculative branch | Single-row segments still verify and commit target features. No neural draft at that step. |

For neural misses the loop calls [dflash_draft_block8_conf_seq](../kernels/sm121/dflash2_drafter.cu#L3324-L3454) with one mutable state, four position buckets, one graph, a 92-byte return and stream synchronization per sequence. The server discards the margin and slices the proposals. The [per-sequence global drafter capacity](../kernels/sm121/dflash2_drafter.cu#L2844-L2855) is integer division of context capacity by allocated sequence count, 32,896 in the recorded eight-slot setup. Check remaining capacity before reusing a promoted solo sequence. The target has its own capacity. [Commit](../kernels/sm121/inkling_runtime.cu#L5698-L5746) already combines SWA and convolution writes across visits, but loops over accepted segments to call [dflash_inject_context_seq_strided](../kernels/sm121/dflash2_drafter.cu#L3045-L3173). Small appends repeatedly read the feature projection and five K/V pairs. Large appends can dequantize K/V projection weights afresh for each internal chunk.

**Illustrative time budget.** Using [R212's 2.9 ms model](../crates/inkling-engine/src/runtime.rs#L42-L65) for an all-neural step gives 5.8 ms at C2 and 11.6 ms at C4. An ideal single-proposal-cost batch saves at most 2.9 and 8.7 ms under that model. With two accepted tokens per sequence, 105.17 aggregate implies a 76.1 ms equivalent round. Removing 8.7 ms gets about 119 tok/s, well below 159. This example folds prompt work into the round and ignores differing acceptance. It illustrates why batching alone is insufficient. At C8 current draft overhead is **zero** during the full greedy batch. At 133.16 the aggregate equivalent is 60.1 ms per eight emitted tokens, compared with Vade's 37.1 and Tessera's 34.2. For two accepted tokens per request, the total round must cost less than 120.2 ms to beat the baseline, 82.1 ms to reach 195 and 68.4 ms to reach 234, before reserving time for prefill and drain. Measure each term separately.

The [benchmark helper](../crates/inkling-engine/src/runtime.rs#L3770-L3785) has different K defaults and forced-width test cases. Use it for parity and internal timing. The scored concurrency lane releases 1/2/4/8 requests at a barrier for three rounds of 256 output tokens, with prompt and scheduling overhead included. The server must be measured through that client. [4] [30]

**Route pressure.** For independent uniform top-eight sets, expected distinct experts per visit are `128 × (1 − (120/128)^T)`. At T=8/12/16/24/32/48 that gives 51.6/69.0/82.4/100.8/111.8/122.2. With a single read per distinct expert, NVFP4 plus ScalePal4 at 0.53125 byte/weight ignoring escapes and MXFP8 at 1.03125, the implied expert streams at T=8/16/24/32 are 11.3/18.0/22.1/24.5 GB over 48 visits. At 273 GB/s those alone take 41/66/81/90 ms **under this model**. Real tokens correlate, expert sets differ by visit, caches may reuse data, and groups over eight can reread weights. Log real histograms before selecting K. A flat K=7 across eight unrelated requests is a poor first experiment.

[build_expert_groups_kernel](../kernels/sm121/nvfp4_moe_gemv.cu#L855-L968) switches from masks to per-expert scans above 128 assignments (T>16). [The dispatch](../kernels/sm121/nvfp4_moe_gemv.cu#L1029-L1069) chunks groups over eight. By contrast [PICO12 six-projection](../kernels/sm121/inkling_batch_verify.cu#L1631-L1661) and [Wo](../kernels/sm121/inkling_batch_verify.cu#L1942-L1964) have 8/16/32/64 specializations. [dense_proj_gemv.cu](../kernels/sm121/dense_proj_gemv.cu#L42-L122) slices generic M>8 into eight-row launches. Optimizing that helper alone misses the primary PICO12 path.

### 5. The staggered lane has a long drain after admission

[The field guide](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/field_guide.py) launches distinct prompts at 0/1/2/3 seconds. The context index differs in the first data line. A common system header offers little reusable KV. Four similar-looking 16K prompts cannot share their full prefix. TTFT is relative to each request's start and includes reasoning events, while the gap counts only visible output. [5]

Adding scheduled starts to the supplied TTFTs yields approximately **5.85 / 11.86 / 17.93 / 24.09** seconds on a common clock. Tessera's median round gives **4.47 / 9.35 / 13.92 / 18.80**. If ours are from the median round and starts are on schedule, the 14.40 s wall deficit splits into **5.29 s through the fourth first token and 9.11 s thereafter** (21.08 vs 11.97 s). This partitions elapsed time. It cannot assign causality. Streams have made different progress by then. Check the three raw rounds and actual starts. Vade's last three TTFTs imply near-simultaneous first events at about 15.36 s, with only 25% measured visibility. That pattern alone cannot establish Vade's batching algorithm. [2] [7] [8]

[Prefill service](../crates/inkling-engine/src/server.rs#L1770-L1973) gives ready streams one decode step, processes one chunk of the oldest prompt, and pushes unfinished work back to the **front**. Active and idle caps both default to 2048. An exact short tail can require sequential target calls. Preserve [the explicit thinking-disabled template gate](../crates/inkling-engine/src/server.rs#L171-L204), which requires disabled thinking, no explicit effort or tools and a final non-assistant turn. The full multi-sequence path does not share the solo prefix checkpoint cache. Once a greedy step clears `dflash_valid`, falling back to B≤4 will not automatically restore neural drafting. SAM and record matches remain possible. Conversely, [prompt handling](../crates/inkling-engine/src/server.rs#L1787-L1847) can pay for draft context for a queue that will later run greedy. Track both costs. For the field guide, first sweep the existing caps, step budget and K=0/1/2 with feedback from measured chunk and decode times. Keep a margin below the two-second scoring cliff. A conservative 1.5 s service budget is an experimental guard. Reducing 0.83 s gap alone earns nothing. Round-robin prefill can delay the first useful stream without reducing total work.

Pack independent short prompts or residual tails to share dense and expert reads where there are enough rows. Preserve segment-specific KV, convolution histories, relative positions, LoRA and causal boundaries. Atlas has [exactly this division of work](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/crates/spark-model/src/layers/inkling2/prefill_multi.rs), disclosed for C5+ in the receipt. For long staggered prompts, improve the actual 16K prefill cost and the four-stream drain first. [9] [18]

### 6. Single-stream decode and what competitors actually demonstrate

**r222 already has both proposed head optimizations in substantial form.** [Target upload](../kernels/sm121/inkling_runtime.cu#L2303-L2326) prepares an INT6 screening copy by default and optional INT4 via `INKLING_CERT_LM_INT4`. [launch_batch_certified_lm_head_argmax](../kernels/sm121/inkling_batch_verify.cu#L4289-L4334) screens 12,504 tiles of 16 IDs, collects candidates and re-evaluates original BF16 rows with FP32 accumulation. More than 2,048 survivors or an empty list triggers exhaustive evaluation. M>32 repeats screening in slices of 32. The INT6 payload plus scales, radii and norms is about 356 MB, roughly 1.30 ms for one full read at 273 GB/s before candidate traffic. The separate [teacher-forced path](../kernels/sm121/inkling_runtime.cu#L4472-L4515) uses BF16 unembed, FP32 logits and softcapped log-softmax. Leave it exhaustive.

[The five-layer proposal graph](../kernels/sm121/dflash2_drafter.cu#L3244-L3322) already fuses hot-vocabulary projection with local top-16, merges 96 CTA lists per position, projects hidden states, then walks a rank-256 sequential selector. Draft-only NVFP4 is on by default for the MLP and hot head, while all-NVFP4 is opt-in. [Draft switches](../kernels/sm121/dflash2_drafter.cu#L1327-L1347) A 65,536 × 2304 four-bit payload is about 75.5 MB before scales. A persistent merge cannot erase all draft-layer or verify reads.

Using the historical 2.9 ms proposal and 35.5–48 ms verification costs at M=4–8, eliminating **all** drafting at unchanged acceptance would improve throughput by about 6–8% before other costs. Tessera's code gap requires 22% more tok/s. The decoder needs a higher accepted count for each millisecond of verify, or materially cheaper verification. Our structured lead provides a buffer that a global width cap could destroy. [generate_speculative_core](../crates/inkling-engine/src/runtime.rs#L2896-L3340) already uses calibrated slot survival, SAM, repeating records, tree/path comparison and adaptive widths. Its historical time table is a prior to replace with current measurements.

**A separate head correctness test is warranted.** [The exact candidate pass](../kernels/sm121/inkling_batch_verify.cu#L3972-L4045) orders raw dots with lower-ID tie-breaking. [The scalar path](../kernels/sm121/inkling_runtime.cu#L1127-L1161) rounds 30 × tanh(dot/30) to FP32 and [reduces with strict greater-than](../kernels/sm121/inkling_runtime.cu#L953-L1002). With tied winning IDs 1 and 32768 at equal dot, scalar block zero's lane 0 sees 32768 on its second stride and beats lane 1 on a tie. The candidate rule prefers 1. Very large unequal raw dots can also round to equal capped values. Test both cases on device. This distinction is **not evidence** that the six failures came from the head. The benchmark's M=1 `forward_batch` uses the same certified head. Freeze one reference comparator, test against exhaustive scoring under that contract, and include ties at the pruning boundary. [Theorem 5](../verification/smt/05_certified_lm_head_argmax_soundness.smt2) assumes bounds and reasons about pruning. It does not verify compiled INT6/INT4 arithmetic or every tie convention under [fast math](../crates/inkling-cuda/build.rs#L61-L79).

## Synthesis and insights

### Transferable techniques by implementation

**Vade 0.4.0.** The TP=1 submission identifies build `58ac4d7`, original weights, BF16 KV, an automatic prefix cache and a first-party strict drafter with a canonical token-ID check. It establishes that competitive throughput and 24 needles coexist in this precision class. Its raw NLL is 0.7082. It is behind r222 on prose and structured. The receipt discloses no kernel-level arithmetic, tile geometry, proposal widths or batching internals. Neither its strict verification claim nor a digest proves equivalence to this engine's M=1 target. No source for that build was verified. The high-value comparison is BF16 global KV versus KV12S on our own prompts with identical arithmetic and page layout. [2] [8]

**Tessera.** The entry identifies a development build on `daa5bae94` plus three changes. EXLR8 mixed experts, repacked MXFP8 dense and FP8 KV sacrifice precision for lower traffic. Do not adopt those. Its eight slots, 2048 batch-row limit, adaptive bundled DFlash2 and suffix cap 15 show that large prompts alone do not explain performance. Its [base source](https://github.com/kindlingai/tessera/blob/daa5bae94/engine/speculate/core/src/spec_len/depth.rs#L647-L728) ranks per-slot prefix survival probabilities, then compares expected kept tokens with measured or predicted bucket costs. It supports warmup-filtered timing, cooldown and re-probing. A batched round collects target rows across active slots and queues future drafts. Use these principles. The recipe does not prove every generic controller was active, and the exact patched development tree was unavailable. [7] [19] [20]

**SparkInkling.** The strict implementation is the strongest source comparison for cold prefill. Its [attention implementation](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/kernels/gb10/inkling-2-mini/nvfp4/inkling2_flash_prefill.cu#L3-L30) uses one head per CTA, four warps, 64 queries and 64 newest-first keys, alternates async K/V loads, XOR-swizzled `ldmatrix`, diagonal relative bias via MMA, and fused gating. It reports 3.09→2.28 ms per SWA visit and 53.5→41.3 ms for a global visit after 24,576 keys at M=8192 against an older design resembling ours. It acknowledges rounding changes. Borrow layout and overlap first. Its DFlash implementation projects gathered accepted features once and scatters by sequence, and projects candidate hidden rows across B×γ before independent selector chains. Strict drafts seven alone and three in batches. Spark uses four at C5–128. Neither depth is a portable optimum. [9] [10] [21] [22] [23]

**knapcio 2.9.8.** The close comparison is original weights, PICO12, global KV12S and BF16 local KV. It achieves 244.05 at C8 and reports 5,439.5 cold at 32K. Its receipt lacks verification of zero prefix reuse on cold reads. It loses almost 3.6 replay points with 1.685 s replay TTFT. The release uses 8192-row prefill, draft MXFP8 linears, FP8 hot vocabulary, learned width caps and draft-tail snapshots. Its documented gains include pruning dead expert work, calibrated survival by position/context, wide certified scoring, fused sink gating, convolution prologues and packed KV gathered into BF16 prefill scratch. Its 9–128-row NVFP4 Swap-AB tactic uses N32/K256. That is a small-row choice. Its larger prefill uses quantized activations. The loop-bank hoist and wide dense alternatives change summation order. Do not transfer their parity claims across references. [11] [24] [25]

**Runtime Notes.** The measured setup uses untouched weights and **FP8 target KV**. It runs probabilistic DFlash2 with draft-only Q8, BF16 draft KV, a survival cut that skips expert work even in fixed graphs, PICO12 and a certified head on small greedy batches. A measured 4096-row Triton prefill change from 128×64×512 to 128×256×256 reduced gate/up from 9.16 to 4.39 ms and down from 4.85 to 2.59 ms. The author's paired 32K TTFT moved from 12.2 to 9.8 s. Their 44% expert profile and 53% decode share belong to that setup. A bit-identical retile in that backend does not imply bit-identical arithmetic in ours. [12] [26] [27]

### What to keep, defer and cut

* **Keep batched DFlash2. Split off PolyGraph.** The [existing ragged cache](../kernels/sm121/inkling_runtime.cu#L5555-L5617) keys on T, B, maximum segment above four, split bucket, LoRA and logits. First observation runs uncaptured, second captures, then replay. After 64 keys, new keys can keep taking the uncaptured path. Instrument hits, capture stalls and time beyond the cap. Prewarm frequent legal shapes, then try a compact device metadata record. Only test maximum grids if missed capture or CPU overhead is material. PolyGraph's H800 trace prototype primarily reduced graph count and matched warm latency. A 64-row grid can destroy small-row economics if any inactive row reads experts, touches KV or affects reductions. [28]
* **Cut a straight Swap-AB mxf8f6f4 port from the strict branch.** Preserve the first experiment's existing half/BF16 operands. As a separate, unscored investigation, reproduce official activation quantizers, evaluate native W4A4 and W8A8 with matching scales, and compare both to the official implementation and r222. Never promote a change just because the original files were left on disk. [14] [16] [17]
* **Defer PaPaSpec and the persistent solo head.** The drafter consumes taps at 5/23/41/48 including final normalized features. Next context depends on the accepted prefix. PaPaSpec uses prefix- and depth-causal latent conditioning on a differently designed drafter. Putting the current two graphs on separate streams would encounter missing taps, mutable scratch and LPDDR contention. Reconsider only with a compatible drafter and measured independent work. Merge projection across requests first. [29]

### Recovering the 24th needle and the 12th quality task

Treat both as correctness investigations before tuning. Budget **one to three engineer-days for isolation**. Forecast zero until a general fix exists.

1. **Freeze the actual failure.** Retain trial, binary and parameter hashes, loaded flags, tokenizer/template, per-turn IDs and finish reasons in private test artifacts. The needle generator builds two tables per depth, three questions each. Capture actual token counts. Vade and Tessera report **72,314 median prompt tokens** in the nominal 131K bucket. A synthetic 131,072-token replay can miss the triggering position. [7] [8] The grader uses the last standalone eight-digit number in visible text and rejects more than three. First distinguish wrong key→code, wrong code→value, response truncation and a correct result hidden by parsing. The repo's [synthetic ladder](../crates/inkling-engine/src/main.rs#L181-L201) exercises a different workload. [4] [6]
2. **Replay in pairs.** Run all six deepest queries cold and in original order with the shared table prefix. Compare fresh versus restored `n−128` and `n−1` checkpoints, then BF16 versus KV12S with identical IDs, positions and segment sizes. Check physical page maps, decoded K/V bits, spill high-water marks, restored SConv histories and SWA ring wrap. [PrefixCacheState](../crates/inkling-engine/src/runtime.rs#L1629-L1733) limits overhang to 768 with up to 256 speculative rows. Checkpoint save/restore copies SConv and counters and relies on live KV. Compare logical KV values even if spill allocation indices differ.
3. **Separate target from proposals.** Hold the prefilled state fixed, teacher-force identical continuations, and compare M=1, linear, tree and wide suffix paths at the first mismatch. For an unambiguous small-row control, raise both solo TC and cuBLAS thresholds above 256 in a separate run. Log logits/top-two gap and the first differing tap or router. Isolate the existing 32K token-index-124 divergence recorded in `aff4f62`. There is no evidence linking it to the missing needle. If the exact reference fails too, preserve the result. A perfect rerun adds 0.5 only if both NLL buckets and the other needles hold.
4. **Resolve the cap discrepancy.** Protocol 5 allows 16,384 tokens **per response** and 300 seconds per task including grading. The reported 16,715 is 331 above the response cap. It could be a multi-turn total. Inspect per-turn usage, reasoning/visible counts, tool-call boundaries, grading and any elapsed-time cutoff before diagnosing truncation. The varied trial controls the interactive lane. It does not by itself randomize the quality task. [3] [4]
5. **Compare r220 with r222.** The diff from `971cdf2` leaves the HTTP chat parser and renderer unchanged. The default solo slab changes from 1024 to 2048. Re-run r222 with `INKLING_PF_MAX_CHUNK=1024` versus 2048, matching cache history, draft settings and prompt tokens. Compare [render_chat_template](../crates/inkling-core/src/template.rs#L143), [request bounds](../crates/inkling-engine/src/server.rs#L2349-L2376), streamed and nonstreamed [tool/finish handling](../crates/inkling-engine/src/server.rs#L2480-L2569). Request structs do not implement general stochastic sampling. Verify the actual controls instead of attributing variation to sampling. If deterministic reference tokens exhaust the cap, increasing decode speed only helps a time limit. Never alter effort, force EOS, change caps or add task-specific routing. None of the 12 active TP=1 scoring-reference rows in this snapshot passed statement-redact. A valid timed first pass could earn the full 1.667. [1] [2]


## Limitations and caveats

The checkout contains source, prior observations and tests, without the private r222 per-request traces needed for root-cause attribution. Environment overrides, actual GPU clocks, thermals, memory contention, adapters, request ordering and bucket hit rates could change the order below. The 48 SMs, 24 MiB L2 and 273 GB/s nominal peak are the specified hardware assumptions. Traffic estimates assume decimal GB/s. Timings reported by competitors describe their own software. A direct swap can regress even if the source mechanism is clearly identified.

### Counterevidence Register

| Tempting inference | Evidence against it | Deciding test |
|---|---|---|
| Low-bit target KV is necessary to win | Vade's BF16 result and knapcio's reversible global cache [8] [11] | Compare decoded bits and time for identical BF16 and KV12S states |
| C8 is slow because of eight serialized drafts | Default full batch bypasses drafting, while prefills and tails can still involve the drafter | Record server B, T, proposed length, accepted length, context-valid flags and durations |
| The T=48 failures prove the MXFP8 bug | NVFP4 arithmetic also changes at the switch | Freeze inputs and isolate both formats before changing either |
| A bigger slab unconditionally wins | Tessera reports a 2048 batch-row limit, and larger cuBLAS shapes can change reductions [7] | First hold M fixed. Then sweep slab size with identical scratch capacity and explicit algorithms |
| The fastest C4 wall is the best scheduling target | Several very fast submissions lose all six ancillary points [2] | Replay full visible streams, including warmup controls and three measured rounds |
| Same checkpoint and good NLL ensure parity | r222 records a 32K divergence. Vade and Strict differ on recall [8] [9] | Freeze one reference, require first-difference traces and identical target IDs |

## Recommendations

**Order by conditional score gain per engineer-day.** Days are rough estimates for a CUDA/Rust engineer with a ready Spark and test fixtures, through a measured prototype. Shared instrumentation, long validation runs and any underlying parity fixes are additional. The ranges are the points earned **if** the two endpoint targets hold, with everything else fixed. They are engineering hurdles. They carry no statistical confidence level. Every change could earn zero or regress. The first two are effectively tied. Only one number per lane enters the combined score.

| Rank | Change | Days | Standalone targets, low → high | Δ points | Midpoint/day |
|---|---|---:|---|---:|---:|
| 1 | Joint verify budget and solo calibration | 3 | Code/prose 87/60 → 90/62, aggregate C4 110 → 115 | +0.23–0.52 | 0.125 |
| 2 | Pipeline existing expert MMA, then increase logical M | 9 | Cold +13% → +22% at all depths, wall 42 → 40.5 s | +0.84–1.36 | 0.122 |
| 3 | Batch DFlash2 and accepted features | 10 | C4/C8 120/155 → 128/175, wall 43.5 → 42 s | +0.75–1.38 | 0.107 |
| 4 | Fuse compatible projections and state operations | 5 | Cold +5% → +10%, wall 44.2 → 43 s | +0.28–0.61 | 0.089 |
| 5 | Preserve GEMV arithmetic while reusing verifier weights | 6 | C4/C8 110/143 → 115/153 | +0.22–0.45 | 0.056 |
| 6 | Amortize global KV12S unpack and overlap attention loads | 7 | Cold 2731/2600/2325/1950 → 2750/2650/2450/2100 | +0.23–0.37 | 0.043 |

The quality and needle investigations come first as release gates. A reproducible, general one-day fix for either immediately outranks these six. Nothing in the evidence guarantees a recoverable engine fault. For the performance work, reserve the first GPU day for profiling. Move rank 6 up if long-global loads dominate measured end-to-end time. Abandon rank 5 early if grouping and redundant weight reads are negligible.

### 1. Spend the verify budget on requests likely to keep tokens

In [server.rs](../crates/inkling-engine/src/server.rs#L1449-L1522) collect candidate lengths before flattening. Read each sequence's position probabilities and margins immediately, before the next proposal overwrites the single output in [dflash2_drafter.cu](../kernels/sm121/dflash2_drafter.cu#L3435-L3452). The [Rust confidence and margin accessors](../crates/inkling-cuda/src/lib.rs#L1303-L1350) already exist. Use [select_adaptive_verify_width_specdec_cal](../crates/inkling-engine/src/runtime.rs#L1435-L1534) as the solo starting point. Fit conditional keep probabilities on disjoint traces using prior acceptance, draft source, position, context and confidence. Avoid multiplying a second time if the estimator already outputs prefix survival.

For request i define S(i,j) as the probability its first j drafts survive. For each feasible total T and segment bucket, allocate prefixes maximizing `B + Σᵢ Σⱼ≤Kᵢ S(i,j)`. Compare that expectation divided by measured proposal + verify + commit time, including split, adapter and graph-bucket costs. Reserve one anchor per live stream, T≤64, each length≤8, respect remaining tokens, 1024/16384 boundaries and pages. Use a pre-draft decision from history for skipping expensive proposals. After drafting, treat its cost as sunk. Re-probe cooled streams to avoid starvation. Leave successful structured SAM/tree cases alone.

Sweep pending-prefill K=0/1/2 separately, varying `INKLING_PF_ACTIVE_CHUNK` at 512/1024/2048 and number of decode steps under a time budget. Stop if worst visible gap approaches 2 s, visibility falls, or wall does not improve. No wall improvement is priced into row 1. Verify identical IDs to M=1, actual emitted tokens per wall second on held-out prompts, both split boundaries, cold captures and output caps. A policy can raise acceptance by shrinking every step and still lose throughput.

### 2. Pipeline the packed weights before changing any arithmetic

Start with [pf_w13_situ_grouped_tc_wl_impl and pf_w2_grouped_tc_wl_impl](../kernels/sm121/inkling_prefill.cu#L1426-L1769) at M=2048. Stage packed bytes and scales for tile k+1 with aligned async copies while computing tile k. Decode palette escapes with the original expert ID. Keep K order, half/BF16 conversion, scale application, SiTU and W2 slot casts fixed. Sweep 64×128 first, then 64×256 and 128×128 with separate tail variants. Doubling expanded shared storage can lose occupancy. Compare PTXAS registers, spills, wait stalls, L2 hit rate, live tiles and speed over observed routes. If experts take 45% of wall time, making them 1.5× faster gives 1.176× overall by Amdahl's law. Replace 45% with the measured fraction.

Only then test idle M=4096 and 8192. [PF_MAX and scratch](../kernels/sm121/inkling_prefill.cuh#L13-L84), [C entry and SWA iteration](../kernels/sm121/inkling_runtime.cu#L4302-L4401), [Rust FFI counts](../crates/inkling-cuda/src/lib.rs#L563-L597) and [solo counts](../crates/inkling-cuda/src/lib.rs#L1169-L1216), [runtime cap](../crates/inkling-engine/src/runtime.rs#L26-L42) and [server caps](../crates/inkling-engine/src/server.rs#L206-L225) must agree. BM64 worklist bounds rise from 384 to 640 and 1152. Recompute for other BM. Audit scratch, logit tiling, draft injection and high-water memory alongside long KV. Preserve sequential physical SWA subtiles ≤1024 over 2048 slots. Generalize [theorems 12–14](../crates/inkling-core/src/smt_export.rs#L1036-L1224) beyond two subtiles, regenerate SMT and test partial ends, wrap, cold and prefix-restored states. Reject any faster shape changing the reference. Retain a pipeline-only option.

### 3. Share both proposal and append work across sequences

First gather the accepted feature rows across B, apply each common projection once and scatter K/V to private slot and absolute position. Preserve each layer's global and sliding context. Then add a list of valid neural misses to [d5_emit_draft_graph_body](../kernels/sm121/dflash2_drafter.cu#L3244-L3322) and [dflash_inject_context_seq_strided](../kernels/sm121/dflash2_drafter.cu#L3045-L3173). Share the B×8 linear layers, hot-head reads and one D2H completion. Keep independent attention masks, selector chains, tail indices, confidence vectors and recurrent state. Wire [inkling_sm121.h](../kernels/sm121/inkling_sm121.h), [runtime bridge](../kernels/sm121/inkling_runtime.cu#L4569-L4597), [commit loop](../kernels/sm121/inkling_runtime.cu#L5698-L5746), [Rust bindings](../crates/inkling-cuda/src/lib.rs) and the server together. Keep the current verified target and greedy bypass.

Sweep B=2/4/6/8 with K=0/1/2/3 plus the current defaults. For a greedy interval, explicitly keep taps current, invalidate and rebuild, or stay greedy. Never resume from stale draft KV. Test alternating B, cancellations, EOS mid-segment, reject-all, accept-all, hot slot reuse, unequal context lengths, mixed adapters and cached graphs. Canary rejected rows and compare every committed state to serial replay. Ship C8 speculation only if it beats the measured greedy control over the entire lane, including prompt and drain. Even an ideal draft batch cannot compensate for expensive low-survival rows.

### 4. Reduce repeated reads around dense projections and convolution

Start at [pf_run_loop_control and pf_run_visit](../kernels/sm121/inkling_runtime.cu#L4112-L4368). Pair forget/gain with identical inputs. Compare grouped calls against row-concatenated Q/R/gate/sink and fuse K/V only with identical inputs. Pin GEMM algorithm, accumulation and epilogue behavior. Revert any concatenation that changes the reference. In [pf_fa_store_out](../kernels/sm121/inkling_prefill.cu#L2920-L2975) perform gating after reproducing the existing BF16 boundary. In [pf_sconv4_parallel_kernel](../kernels/sm121/inkling_prefill.cu#L3232-L3367), consume the original three history values before the separate state write. Test tails of 1–4, nonzero positions, later passes, LoRA and graph recapture. Stop if extra packing, alignment padding or bandwidth outweigh launch savings. Profile separate kernel times to distinguish a slow dense GEMM from many inexpensive launches.

### 5. Optimize grouped GEMV at actual group sizes

In [nvfp4_moe_gemv.cu](../kernels/sm121/nvfp4_moe_gemv.cu#L855-L1069) record per-visit distinct experts, group sizes and split counts. First specialize g=1/2 and small common groups at T=8/12. For T>16 prototype a bounded count/scan/scatter list against the per-expert scan. Share a weight load among more rows of a hot group only where register use allows. Preserve the exact dot instruction sequence, scale FMA, lane mapping, subwarp reduction, half intermediate, FP32 weighted slots and top-eight order. Do not enable the current TC path. Check bit equality at each boundary and slot uniqueness for T=1/8/12/16/17/24/32/47/48/49/63/64. An optimization exclusively above T=16 has **no direct effect** on default steady C4 or C8. Cut that part unless rank 3 expands the measured width distribution.

### 6. Decode long global KV once per slab and visit

Time [pf_fa_load_kv_kv12s](../kernels/sm121/inkling_prefill.cu#L2593-L2714) and [both attention kernels](../kernels/sm121/inkling_prefill.cu#L2976-L3231) against the same BF16 reference. Gather a contiguous BF16 scratch view once per global visit for reuse across query CTAs. At 131,072 positions, two 1024-channel BF16 arrays cost **512 MiB** for one reusable visit. Start with a capped allocation and test page blocks if memory constrained. Use aligned async staging, transposed V and shared-memory swizzles. Keep 64×32, oldest-first iteration, BF16 probability rounding, relative distance, sink and FP32 scale/softmax order. Discard scratch between invalidations. Check partial pages, escapes, long prefix restores, nonzero offsets, causal boundaries and short-prompt regressions. A new BF16 write plus larger reads may cost more than repeated decoding. Choose the crossover by history and query length, or retain compressed loads.

### What would actually win

| Combined outcome | Cold tok/s, four depths | Wall | C4 / C8 | Estimated total at 11/12 and 23 needles |
|---|---|---:|---:|---:|
| Moderate progress | 3500 / 3200 / 2700 / 2150 | 38 s | 130 / 170 | 79.45 |
| Near miss | 3600 / 3300 / 2800 / 2200 | 36 s | 140 / 190 | 80.39 |
| Clears target | 3700 / 3400 / 2900 / 2250 | 35 s | 140 / 195 | **80.80** |
| More margin | 3900 / 3550 / 3000 / 2400 | 34 s | 145 / 200 | **81.37** |

The 80.80 case earns +1.15 prefill, +1.60 staggered and +1.44 concurrency. At its cold and concurrency rates the break-even wall is **36.18 s**. A 35 s wall leaves about 1.18 s of headroom. Even a single missed visible completion out of twelve costs 0.25 if the remainder is unchanged. It needs about +35% at every cold depth, −22.5% wall time, +33% aggregate C4 and +46% C8. These are stretch goals. At 35 s, a 19 s fourth first event leaves 16 s to drain versus about 21 s now. Improving admission alone is unlikely to suffice. Restoring the 24th needle puts the near miss at 80.89. Re-earning the supplied +1.63 quality difference in a single run puts moderate progress at 81.08. No row assumes either recovery or improved single-stream decode. Use the [calculator](./gb10-aff4f62-score.html) with measured combined inputs after every experiment.

## Bibliography

Sources inspected on 28 December 2026. Paths in the local checkout refer to `aff4f62`. Public code links are pinned where revision evidence was available. Main-branch and documentation links can change. Titles for code entries describe the cited file. [2] contains normalized serving data and backfills for the raw receipts.

[1] Enntity. "SparkIndex scoring and reference construction". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/leaderboard/build.py)

[2] Enntity. "SparkModelBench compiled results and reference metadata". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/site/data/leaderboard.json)

[3] Enntity. "Submission, receipt and Protocol 5 requirements". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/SUBMISSIONS.md)

[4] Enntity. "Protocol measurement controls". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/protocol.json)

[5] Enntity. "SparkModelBench staggered field guide workload, arrival offsets and visible stream measurement". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/field_guide.py)

[6] Enntity. "Needle construction and grading". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/needles.py)

[7] SparkModelBench. "Tessera 0.8.0 · EXLR8 bit325 TP=1 receipt". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/leaderboard/runs/inkling-kindlingai-tessera-v080-bit325-tp1/result.json)

[8] SparkModelBench. "Vade v0.4.0 TP=1 receipt". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/leaderboard/runs/inkling-vade-v040/result.json)

[9] SparkModelBench. "SparkInkling 0.5.6 (Strict) TP=1 receipt". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/leaderboard/runs/inkling-sparkinkling-056-strict/result.json)

[10] SparkModelBench. "SparkInkling 0.5.6 (Spark) TP=1 receipt". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/leaderboard/runs/inkling-sparkinkling-056-spark/result.json)

[11] SparkModelBench. "knapcio v2.9.8 (SGLang) TP=1 receipt". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/leaderboard/runs/inkling-knapcio-v298/result.json)

[12] SparkModelBench. "vLLM Inkling 2 Mini image + Runtime Notes overlays (DFlash2) TP=1 receipt". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/leaderboard/runs/inkling-2-mini-runtimenotes-vllm-dflash2/result.json)

[13] Enntity. "SparkInkling profiles and original-checkpoint support". [Source](https://github.com/Enntity/sparkinkling/blob/main/README.md)

[14] Enntity Atlas. "Inkling 2 MoE dispatch and activation quantization". [Source](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/crates/spark-model/src/layers/inkling2/moe_ops.rs)

[15] Enntity Atlas. "Large grouped NVFP4 MoE implementation". [Source](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/kernels/gb10/inkling-2-mini/nvfp4/inkling2_moe_bm256.cu) · [Companion source](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/kernels/gb10/inkling-2-mini/nvfp4/inkling2_moe_prefill.cu)

[16] Thinking Machines. "Inkling-2-Mini expert quantization specification". [Source](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/hf_quant_config.json)

[17] NVIDIA. "Parallel Thread Execution ISA, block scaling and MMA shapes". [Source](https://docs.nvidia.com/cuda/parallel-thread-execution/)

[18] Enntity Atlas. "Independent sequence packing during prefill". [Source](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/crates/spark-model/src/layers/inkling2/prefill_multi.rs)

[19] Kindling AI. "Tessera speculative depth allocation". [Source](https://github.com/kindlingai/tessera/blob/daa5bae94/engine/speculate/core/src/spec_len/depth.rs)

[20] Kindling AI. "Tessera length control and dual batch execution". [Source](https://github.com/kindlingai/tessera/blob/daa5bae94/engine/speculate/core/src/spec_len/length.rs) · [Companion source](https://github.com/kindlingai/tessera/blob/daa5bae94/engine/speculate/src/batch_dual/round.rs)

[21] Enntity Atlas. "Flash prefill attention and paired timings". [Source](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/kernels/gb10/inkling-2-mini/nvfp4/inkling2_flash_prefill.cu)

[22] Enntity Atlas. "Batched DFlash context projection". [Source](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/crates/spark-model/src/layers/dflash_head/batched_ctx.rs)

[23] Enntity Atlas. "DFlash2 batched tail selection". [Source](https://github.com/Enntity/atlas/blob/393c70853863e2d3c96aa96d78edb1d87c6ec3bf/crates/spark-model/src/layers/dflash_head/batch_tail_dflash2.rs)

[24] knapcio. "Inkling-2-Mini performance levers". [Source](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark/blob/426bc92/docs/levers.md)

[25] knapcio. "Prefill design and evaluation". [Source](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark/blob/426bc92/docs/prefill/PREFILL.md)

[26] Runtime Notes. "Getting 101 tok/s from Inkling-2-Mini in vLLM on one GB10". [Source](https://runtimenotes.com/blog/getting-101-tok-s-from-inkling-2-mini-in-vllm-on-one-gb10/)

[27] Runtime Notes. "Getting Inkling-2-Mini from 101 to 112 tok/s in vLLM". [Source](https://runtimenotes.com/blog/getting-inkling-2-mini-from-101-to-112-tok-s-in-vllm/) · [Companion source](https://github.com/runtimenoteslabs/home-ai-lab/blob/c14aa50/vllm/inkling-2-mini.sh)

[28] arXiv 2610.23861. "PolyGraph, Plan-Buffered CUDA Graphs for Adaptive Speculative Decoding". [Source](https://arxiv.org/abs/2610.23861)

[29] arXiv 2611.37439. "Parallel-Parallel Speculative Decoding". [Source](https://arxiv.org/abs/2611.37439)

[30] Enntity. "SparkModelBench workload and reproduction guide". [Source](https://github.com/Enntity/sparkmodelbench/blob/682a9f77f66be2c1c196ecc931e97914109294be/README.md)

## Methodology and verification

This is a static code review with score reconstruction, public receipt comparison and analytical bounds. The model compares pillar deltas with fixed published references. Hardware counters and binary parity are pending. No external service changes, GPU runs or submissions were made.

### Claims-Evidence Table

| Claim | Evidence and confidence | What would change the decision |
|---|---|---|
| Weighting and score sensitivities | High for this snapshot, executable scorer [1] and results [2] | New family references or raw r222 metrics that differ from the supplied values |
| Steady B=8 is greedy | High for default server source, unverified launch flags | A launch manifest with K overrides or traces with fewer ready sequences |
| Serial draft and context work remain | High from host loops, magnitude estimated | Actual missed-draft counts and timings, especially in the last half of C4 |
| MoE and full-history attention deserve separate experiments | High for work performed, medium for the time ranking | Low measured SM stalls, dominant dense/controller time or a different cold cache state |
| MXFP8 and NVFP4 TC can differ | High for arithmetic changes, unresolved incident cause | Captured first divergence with only one path changed |
| Vade wins through a specific kernel | Undetermined. Only setup and behavior are documented [8] | Auditable source, kernel traces or a controlled ablation of that build |
| Score above 80.57 | Conditional arithmetic only | One valid full fresh receipt scoring above the actual TP=1 leader |

### First experiments on the Spark

1. Record source SHA, build flags, model, tokenizer, adapter and drafter revisions, runtime overrides, clock policy, memory high-water mark, client placement and prompt identifiers. Keep raw output private. Baseline twice with separate processes and matched warmup. Compare M=1 after a frozen prefill, full greedy replay with identical prefill, then the whole request across prefill shapes. Resolve any reference mismatch before trusting new scores. Reprice the baseline if enforcing strict parity costs throughput.
2. Mark NVTX ranges for router, worklist, W13, W2, reduction, dense, controllers, SConv, local/global attention, draft append, proposal, verify, head, commit, capture, stream sync and output. Record CUDA-event timings by actual M/B/T, accepted lengths, depth, distinct experts, graph hit/miss, head survivors and fallback rate. Include client wall timestamps, per-request TTFT, first visible event, max gap and finish. Use Nsight Systems first, then Nsight Compute on representative shapes for DRAM bytes and throughput, L2 hits, register spills, occupancy, tensor utilization and barrier stalls. Compare untimed profiler samples with uninstrumented end-to-end repeats.
3. For each target-preserving kernel, compare dequantized bits, original top-eight order, intermediate casts, logical K/V, SConv and residual bits, then exact committed IDs and finish reasons. Exercise palette escapes, raw spill, overflow rejection, page boundaries, positions around 1024/16384, row counts 1/31/32/33/63/64/65, LoRA swaps and forced rollback. Include off-distribution inputs and mixed requests. Finite tests alone do not prove equivalence for all inputs. Require matching arithmetic and a bounded fallback for changes that depend on a certificate.
4. After candidate changes, run the local proof suite and command-line probes below. Pass repeated `--adapter ALIAS=PATH` for mixed-adapter coverage. Repeat the parity probe with `--ddtree` and BF16 controls. Run the TC matrix in separate processes. The parallel probe fails on mismatches or spill overflow. Check that all 11 speculative configurations ran. Its decode rate excludes prefill and the first output token. The external client measures aggregate throughput.

```sh
./verification/prove_all.sh
cargo run --release --bin inkling-gb10 -- bench-parallel-lora \
  --model-dir "$MODEL" --drafter-dir "$DRAFTER" --max-concurrent-seqs 8 \
  --kv-dtype kv12s --spec
cargo run --release --bin inkling-gb10 -- bench-sglang-parity \
  --model-dir "$MODEL" --drafter-dir "$DRAFTER" --kv-dtype kv12s \
  --reasoning-effort low --context-ladder 8192,32768,65536,131072 --max-new-tokens 256
```

5. From a pinned SparkModelBench checkout, run matched complete clients, alternating baseline and candidate order with a new trial per pair, a fresh output directory per run and identical service controls. Use at least three pairs for promising candidates and report the median difference and spread, including all failures. Retain zero-cache counters for cold reads, all required depths and first/immediate replay pairs. Keep a separate fresh final run, include all seven lanes with one configuration and score against a freshly built cohort. [1] [3] [4] [30]

```sh
python3 run.py --base-url "$BASE_URL" --model "$MODEL_ID" --metadata "$METADATA" \
  --out "$NEW_DIR" --trial "$FRESH_TRIAL" --effort low \
  --lanes decode prefill c4 quality needles fidelity concurrency
```

**Release criteria.** Preserve the exact target checkpoint, PICO12 and lossless KV semantics, zero unexpected target differences, zero nonfinite scores, both NLL buckets at full credit, at least 23/24 needles, complete visible C4 output, worst gap ≤2 s, all decode gates and full replay. Require the complete run to beat 80.57 and the then-current TP=1 winner. Treat 81.3 as a planning buffer.
