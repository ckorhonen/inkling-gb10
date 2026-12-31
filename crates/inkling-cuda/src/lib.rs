//! Rust FFI bindings and safe wrappers for the custom GB10 `sm_121a` CUDA/PTX kernel library.

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct InklingGpuInfo {
    pub device_id: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub total_global_mem: u64,
    pub free_global_mem: u64,
    pub l2_cache_bytes: i32,
    pub memory_clock_khz: i32,
    pub memory_bus_width_bits: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct InklingKernelBenchReport {
    pub measured_dram_bw_gbps: f64,
    pub moe_v0_scalar_us: f64,
    pub moe_v1_vec128_us: f64,
    pub moe_v2_fused_ptx_us: f64,
    pub moe_v2_effective_bw_gbps: f64,
    pub moe_m8_verify_us: f64,
    pub dense_m1_v0_us: f64,
    pub dense_m1_v1_vec128_us: f64,
    pub dense_m1_effective_bw_gbps: f64,
    pub dense_m8_verify_us: f64,
    pub multi_lora_sgmv_m1_total_us: f64,
    pub multi_lora_sgmv_m8_total_us: f64,
    pub inplace_delta_swap_ms: f64,
    pub global_attn_4k_8visits_us: f64,
    pub global_attn_32k_8visits_us: f64,
    pub global_attn_256k_8visits_us: f64,
    pub global_attn_1m_8visits_us: f64,
    pub swa_40visits_us: f64,
    pub sconv4_48visits_us: f64,
    pub depth_mix_48visits_us: f64,
    pub full_48visit_m1_ms: f64,
    pub full_48visit_m8_verify_ms: f64,
    pub max_abs_err_moe: f32,
    pub max_abs_err_dense: f32,
    pub max_abs_err_lora: f32,
    pub status_code: i32,
}

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("CUDA sm_121a backend not compiled on this host (no nvcc)")]
    NotAvailable,
    #[error("KV12S spill pool exhausted; failing closed to preserve losslessness")]
    Kv12sOverflow,
    #[error("invalid CUDA argument (position or count out of i32 range)")]
    InvalidArgument,
    #[error("CUDA error code {0}")]
    Runtime(i32),
}

#[cfg(has_cuda_sm121)]
#[inline]
fn map_cuda_rc(rc: i32) -> Result<(), CudaError> {
    match rc {
        0 => Ok(()),
        -20 => Err(CudaError::Kv12sOverflow),
        other => Err(CudaError::Runtime(other)),
    }
}

#[cfg(has_cuda_sm121)]
use std::ffi::c_void;

// One little-endian slab per projection: palettes, selectors, page bases, raw escapes.
pub mod mxscalepal2 {
    const EXPERTS: usize = 128;
    const ROWS: usize = 2304;
    const CODES: usize = 4 * EXPERTS;

    pub fn pack(src: &[u8], stride: usize) -> Option<Vec<u8>> {
        if !matches!(stride, 36 | 72) || src.len() != EXPERTS * ROWS * stride {
            return None;
        }
        let n = src.len();
        let dir = CODES + n / 4;
        let tail = dir + 4 * (n / 512);
        let cap = n / 16;
        let mut out = Vec::new();
        out.try_reserve_exact(tail + cap).ok()?;
        out.resize(tail, 0u8);
        let mut i = 0usize;
        for (e, raw) in src.chunks_exact(ROWS * stride).enumerate() {
            let mut hist = [0u32; 256];
            for &v in raw {
                hist[v as usize] += 1;
            }
            let mut keys: [u8; 256] = std::array::from_fn(|v| v as u8);
            keys.sort_unstable_by_key(|&v| (std::cmp::Reverse(hist[v as usize]), v));
            out[4 * e..4 * e + 3].copy_from_slice(&keys[..3]);
            let mut map = [3u8; 256];
            for c in 0..3 {
                map[keys[c] as usize] = c as u8;
            }

            // Nine iterations per warp. W13 emits gate then up, W2 emits one group.
            let width = stride / 9;
            let planes = stride / 36;
            for band in raw.chunks_exact(8 * stride) {
                for step in 0..9 {
                    for plane in 0..planes {
                        if i % 512 == 0 {
                            let p = dir + 4 * (i / 512);
                            let base = (out.len() - tail) as u32;
                            out[p..p + 4].copy_from_slice(&base.to_le_bytes());
                        }
                        for lane in 0..32 {
                            let row = (lane / width) * planes + plane;
                            let v = band[row * stride + step * width + lane % width];
                            let c = map[v as usize];
                            out[CODES + i / 4] |= c << (2 * (i % 4));
                            if c == 3 {
                                if out.len() == tail + cap {
                                    return None;
                                }
                                out.push(v);
                            }
                            i += 1;
                        }
                    }
                }
            }
        }
        verify(src, stride, &out).then_some(out)
    }

    // Walk the encoded stream independently, then check each original row/column.
    fn verify(src: &[u8], stride: usize, buf: &[u8]) -> bool {
        let n = src.len();
        if !matches!(stride, 36 | 72) || n != EXPERTS * ROWS * stride {
            return false;
        }
        let dir = CODES + n / 4;
        let tail = dir + n / 128;
        if buf.len() < tail || buf.len() - tail > n / 16 {
            return false;
        }
        let mut cursor = tail;
        let mut decoded = [0u8; 576];
        for (b, band) in src.chunks_exact(8 * stride).enumerate() {
            let pal = 4 * (b / (ROWS / 8));
            for (j, dst) in decoded[..band.len()].iter_mut().enumerate() {
                let i = b * band.len() + j;
                if i % 512 == 0 {
                    let p = dir + 4 * (i / 512);
                    if buf[p..p + 4] != ((cursor - tail) as u32).to_le_bytes() {
                        return false;
                    }
                }
                let c = (buf[CODES + i / 4] >> (2 * (i % 4))) & 3;
                *dst = if c == 3 {
                    let Some(&v) = buf.get(cursor) else { return false };
                    cursor += 1;
                    v
                } else {
                    buf[pal + c as usize]
                };
            }
            for (k, &v) in band.iter().enumerate() {
                let (r, c) = (k / stride, k % stride);
                let j = if stride == 72 {
                    64 * (c / 8) + 32 * (r % 2) + 8 * (r / 2) + c % 8
                } else {
                    32 * (c / 4) + 4 * r + c % 4
                };
                if decoded[j] != v {
                    return false;
                }
            }
        }
        cursor == buf.len()
    }

    #[test]
    fn mxscalepal2_roundtrip() {
        for stride in [36, 72] {
            let n = EXPERTS * ROWS * stride;
            let dir = CODES + n / 4;
            let tail = dir + n / 128;
            let mut src: Vec<u8> = (0..n).map(|i| (100 + i % 3) as u8).collect();
            assert_eq!(pack(&src, stride).unwrap().len(), tail);
            for i in 0..256 {
                src[i] = i as u8;
            }
            src[n - 16 * stride..].fill(0);
            src[n - 1] = 255;
            let mut buf = pack(&src, stride).unwrap();
            assert_eq!(buf.last(), Some(&255));
            assert!(!verify(&src, stride, &buf[..buf.len() - 1]));
            buf[dir + 4] ^= 1;
            assert!(!verify(&src, stride, &buf));
            buf[dir + 4] ^= 1;
            buf[CODES] ^= 1;
            assert!(!verify(&src, stride, &buf));
            for (i, v) in src.iter_mut().enumerate() {
                *v = i as u8;
            }
            assert!(pack(&src, stride).is_none());
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InklingLayerUpload {
    pub attn_norm: *const u8,
    pub q_input_norm: *const u8,
    pub k_input_norm: *const u8,
    pub v_input_norm: *const u8,
    pub mlp_norm: *const u8,
    pub wq: *const u8,
    pub wk: *const u8,
    pub wv: *const u8,
    pub wr: *const u8,
    pub gate_attn: *const u8,
    pub wo: *const u8,
    pub attn_sink_proj: *const u8,
    pub q_l2_clip: *const u8,
    pub rel_l2_clip: *const u8,
    pub rel_logits_proj: *const u8,
    pub k_sconv: *const u8,
    pub v_sconv: *const u8,
    pub k_sconv_proj: *const u8,
    pub v_sconv_proj: *const u8,
    pub attn_sconv: *const u8,
    pub mlp_sconv: *const u8,
    pub ctrl_down: [*const u8; 4],
    pub ctrl_forget: [*const u8; 4],
    pub ctrl_gain: [*const u8; 4],
    pub mlp_gate_w: *const u8,
    pub mlp_gate_bias: *const u8,
    pub is_mxfp8: i32,
    pub w13_fp4: *const u8,
    pub w13_scale: *const u8,
    pub w13_amax: *const u8,
    pub w13_outer_denom: f32,
    pub w2_fp4: *const u8,
    pub w2_scale: *const u8,
    pub w2_amax: *const u8,
    pub w2_outer_denom: f32,
    pub mxsp2_data: [*const u8; 2],
    pub mxsp2_bytes: [usize; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InklingDFlashLayerUpload {
    pub dflare_norm: *const u8,
    pub input_ln: *const u8,
    pub post_attn_ln: *const u8,
    pub q_proj: *const u8,
    pub k_proj: *const u8,
    pub v_proj: *const u8,
    pub o_proj: *const u8,
    pub k_proj_ctx: *const u8,
    pub v_proj_ctx: *const u8,
    pub q_norm: *const u8,
    pub k_norm: *const u8,
    pub k_norm_ctx: *const u8,
    pub gate_proj: *const u8,
    pub up_proj: *const u8,
    pub down_proj: *const u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InklingDFlashUpload {
    pub fuse_weight: *const u8,
    pub mask_embed: *const u8,
    pub final_norm: *const u8,
    pub layers: [InklingDFlashLayerUpload; 3],
    pub mkv_dflare_norm: *const u8,
    pub mkv_w1: *const u8,
    pub mkv_rnn_proj_w: *const u8,
    pub mkv_rnn_proj_b: *const u8,
    pub mkv_hidden_out_w: *const u8,
    pub mkv_hidden_out_b: *const u8,
    pub hot_vocab_ids: *const i32,
    pub hot_vocab_n: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InklingDFlash2V5LayerUpload {
    pub input_ln: *const u8,
    pub post_attn_ln: *const u8,
    pub q_proj: *const u8,
    pub k_proj: *const u8,
    pub v_proj: *const u8,
    pub o_proj: *const u8,
    pub q_norm: *const u8,
    pub k_norm: *const u8,
    pub attn_conv_base: *const u8,
    pub attn_conv_proj: *const u8,
    pub mlp_conv_base: *const u8,
    pub mlp_conv_proj: *const u8,
    pub gate_proj: *const u8,
    pub up_proj: *const u8,
    pub down_proj: *const u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InklingDFlash2V5Upload {
    pub fc_weight: *const u8,
    pub hidden_norm: *const u8,
    pub final_norm: *const u8,
    pub layers: [InklingDFlash2V5LayerUpload; 5],
    pub sel_hidden_proj: *const u8,
    pub sel_pred_cb: *const u8,
    pub sel_succ_cb: *const u8,
    pub final_logit_softcap: f32,
    pub mask_token_id: i32,
    pub hot_vocab_ids: *const i32,
    pub hot_vocab_n: i32,
    // Optional Looped-DFlash2 fields (zero/null => legacy v5/v7/v8 block_size=8 path).
    pub block_size: i32,
    pub all_swa: i32,
    pub swa_window: i32,
    pub has_loop_ctrl: i32,
    pub loop_rank: i32,
    pub loop_max_loops: i32,
    pub loop_h_blend: f32,
    pub dloop_passes: i32,
    pub loop_msg_norm: *const u8,
    pub loop_down: *const u8,
    pub loop_forget: *const u8,
    pub loop_gain: *const u8,
    pub loop_step_emb: *const u8,
}

/// R16: Dynamic best-first Markov draft tree (B <= 16, max depth <= 7).
#[derive(Debug, Clone)]
pub struct DFlashTreeDraft {
    pub tokens: [u32; 16],
    pub parent: [i8; 16],
    pub depth: [i8; 16],
    pub anc_mask: [u16; 16],
    pub probs: [f32; 16],
    pub node_count: usize,
    pub mean_margin: f32,
}

impl DFlashTreeDraft {
    /// Returns true when the drafted tree degenerates to a pure linear chain
    /// (`parent[m] == m - 1` for all `m` in `1..node_count`), enabling zero-overhead
    /// dispatch to the CUDA-graphed `forward_batch` path.
    pub fn is_linear(&self) -> bool {
        let n = self.node_count.min(16);
        for m in 1..n {
            if self.parent[m] != (m as i8 - 1) {
                return false;
            }
        }
        true
    }
}

#[cfg(has_cuda_sm121)]
extern "C" {
    fn inkling_cuda_get_gpu_info(out_info: *mut InklingGpuInfo) -> i32;
    fn inkling_cuda_run_kernel_bench(
        warmup_iters: i32,
        bench_iters: i32,
        include_1m_kv_test: i32,
        out_report: *mut InklingKernelBenchReport,
    ) -> i32;
    #[allow(dead_code)]
    fn inkling_runtime_create(max_global_pages: i32, max_lora_slots: i32) -> *mut c_void;
    #[allow(dead_code)]
    fn inkling_runtime_create_ex(
        max_global_pages: i32,
        max_lora_slots: i32,
        use_pico12: i32,
        use_kv12s: i32,
    ) -> *mut c_void;
    fn inkling_runtime_create_multi_ex(
        max_global_pages: i32,
        max_lora_slots: i32,
        max_seqs: i32,
        use_pico12: i32,
        use_kv12s: i32,
    ) -> *mut c_void;
    fn inkling_runtime_reset_kv(handle: *mut c_void) -> i32;
    fn inkling_runtime_reset_seq_state(handle: *mut c_void, seq_slot: i32) -> i32;
    fn inkling_runtime_set_seq_block_table(
        handle: *mut c_void,
        seq_slot: i32,
        pages_host: *const i32,
        num_pages: i32,
    ) -> i32;
    fn inkling_runtime_prefill_seq_chunk(
        handle: *mut c_void,
        seq_slot: i32,
        tokens_host: *const i32,
        count: i32,
        pos_base: i32,
        adapter_slot: i32,
    ) -> i32;
    fn inkling_runtime_prefill_seq_chunk_ex(
        handle: *mut c_void,
        seq_slot: i32,
        tokens_host: *const i32,
        count: i32,
        pos_base: i32,
        adapter_slot: i32,
        inject_dflash_ctx: i32,
    ) -> i32;
    fn inkling_runtime_prefill_short_batch(
        handle: *mut c_void,
        tokens_host: *const i32,
        seq_slots_host: *const i32,
        seg_starts_host: *const i32,
        seg_lens_host: *const i32,
        b: i32,
        t: i32,
        inject_dflash_ctx: i32,
    ) -> i32;
    fn inkling_runtime_forward_multi_seq(
        handle: *mut c_void,
        tokens_host: *const i32,
        seq_slots_host: *const i32,
        positions_host: *const i32,
        adapter_slots_host: *const i32,
        b: i32,
        compute_logits: i32,
        out_argmax_host: *mut i32,
    ) -> i32;
    fn inkling_runtime_dflash_ms_global_cap(handle: *mut c_void) -> i32;
    fn inkling_runtime_draft_block8_conf_seq(
        handle: *mut c_void,
        seq_slot: i32,
        ms_mode: i32,
        anchor_tok: i32,
        anchor_pos: i32,
        out_draft8_host: *mut i32,
        out_mean_margin_host: *mut f32,
    ) -> i32;
    fn inkling_runtime_draft_block8_batch_seq(
        handle: *mut c_void,
        b: i32,
        seq_slots_host: *const i32,
        anchor_toks_host: *const i32,
        anchor_pos_host: *const i32,
        out_drafts8_host: *mut i32,
        out_pos_probs_host: *mut f32,
        out_pos_margins_host: *mut f32,
        out_mean_margins_host: *mut f32,
    ) -> i32;
    fn inkling_runtime_forward_multi_seq_spec(
        handle: *mut c_void,
        tokens_host: *const i32,
        seq_slots_host: *const i32,
        seg_starts_host: *const i32,
        seg_lens_host: *const i32,
        pos_bases_host: *const i32,
        adapter_slots_host: *const i32,
        b: i32,
        t: i32,
        compute_logits: i32,
        out_argmax_host: *mut i32,
    ) -> i32;
    fn inkling_runtime_commit_multi_seq_spec(
        handle: *mut c_void,
        accepted_lens_host: *const i32,
        b: i32,
        inject_dflash_ctx: i32,
    ) -> i32;
    fn inkling_runtime_save_prefix_ckpt(handle: *mut c_void, ckpt_slot: i32) -> i32;
    fn inkling_runtime_restore_prefix_ckpt(handle: *mut c_void, ckpt_slot: i32) -> i32;
    fn inkling_runtime_kv12s_spill_stats(
        handle: *mut c_void,
        out_max_cnt: *mut i32,
        out_max_slots: *mut i32,
        out_ovf_sum: *mut i32,
    ) -> i32;
    fn inkling_runtime_check_kv12s_overflow(handle: *mut c_void) -> i32;
    fn inkling_runtime_upload_root(
        handle: *mut c_void,
        embed: *const u8,
        embed_bytes: usize,
        embed_norm: *const u8,
        final_norm: *const u8,
        unembed: *const u8,
        unembed_bytes: usize,
        output_q: *const u8,
        cross_pass_q: *const u8,
        cross_pass_kv_q: *const u8,
    ) -> i32;
    fn inkling_runtime_upload_attn_res_query(
        handle: *mut c_void,
        is_mlp: i32,
        idx: i32,
        data: *const u8,
        nbytes: usize,
    ) -> i32;
    fn inkling_runtime_upload_layer(
        handle: *mut c_void,
        phys: i32,
        is_global: i32,
        up: *const InklingLayerUpload,
    ) -> i32;
    fn inkling_runtime_upload_lora_module(
        handle: *mut c_void,
        slot: i32,
        is_ctrl: i32,
        phys_layer: i32,
        sub_idx: i32,
        rank: i32,
        scale: f32,
        a_bf16: *const u8,
        a_bytes: usize,
        b_bf16: *const u8,
        b_bytes: usize,
    ) -> i32;
    fn inkling_runtime_clear_lora_slot(handle: *mut c_void, slot: i32) -> i32;
    fn inkling_runtime_forward_token(
        handle: *mut c_void,
        token_id: i32,
        pos: i32,
        adapter_slot: i32,
        compute_logits: i32,
        out_argmax_token: *mut i32,
        out_logits_host: *mut f32,
    ) -> i32;
    fn inkling_runtime_upload_dflash(
        handle: *mut c_void,
        up: *const InklingDFlashUpload,
        ctx_cap: i32,
    ) -> i32;
    fn inkling_runtime_upload_dflash2_v5(
        handle: *mut c_void,
        up: *const InklingDFlash2V5Upload,
        ctx_cap: i32,
    ) -> i32;
    fn inkling_runtime_forward_batch(
        handle: *mut c_void,
        tokens_host: *const i32,
        m: i32,
        pos_base: i32,
        adapter_slot: i32,
        compute_logits: i32,
        capture_sconv_hist: i32,
        inject_dflash_ctx: i32,
        out_argmax_host: *mut i32,
    ) -> i32;
    fn inkling_runtime_commit_spec_state(
        handle: *mut c_void,
        accepted_count: i32,
        pos_base: i32,
    ) -> i32;
    #[allow(dead_code)]
    fn inkling_runtime_draft_block8(
        handle: *mut c_void,
        anchor_tok: i32,
        anchor_pos: i32,
        last_f_rnn_idx: i32,
        out_draft8_host: *mut i32,
    ) -> i32;
    fn inkling_runtime_draft_block8_conf(
        handle: *mut c_void,
        anchor_tok: i32,
        anchor_pos: i32,
        last_f_rnn_idx: i32,
        out_draft8_host: *mut i32,
        out_mean_margin_host: *mut f32,
    ) -> i32;
    fn inkling_runtime_dflash_block_size(handle: *mut c_void) -> i32;
    fn inkling_runtime_draft_block16_conf(
        handle: *mut c_void,
        anchor_tok: i32,
        anchor_pos: i32,
        last_f_rnn_idx: i32,
        out_draft16_host: *mut i32,
        out_probs15_host: *mut f32,
        out_margins15_host: *mut f32,
        out_mean_margin_host: *mut f32,
    ) -> i32;
    fn inkling_runtime_dflash_last_draft_confidences(
        handle: *mut c_void,
        out_probs: *mut f32,
        max_n: i32,
    ) -> i32;
    fn inkling_runtime_dflash_last_draft_margins(
        handle: *mut c_void,
        out_margins: *mut f32,
        max_n: i32,
    ) -> i32;
    fn inkling_runtime_dflash_set_recent_vocab(
        handle: *mut c_void,
        tokens_host: *const i32,
        count: i32,
    ) -> i32;
    fn inkling_runtime_dflash_set_recent_vocab_slot(
        handle: *mut c_void,
        seq_slot: i32,
        tokens_host: *const i32,
        count: i32,
    ) -> i32;
    fn inkling_runtime_dflash_draft_tree(
        handle: *mut c_void,
        anchor_tok: i32,
        anchor_pos: i32,
        max_nodes: i32,
        out_tokens16: *mut i32,
        out_parent16: *mut i8,
        out_depth16: *mut i8,
        out_anc_mask16: *mut u16,
        out_probs16: *mut f32,
        out_mean_margin: *mut f32,
    ) -> i32;
    fn inkling_runtime_forward_tree(
        handle: *mut c_void,
        tokens_host: *const i32,
        parent16_host: *const i8,
        depth16_host: *const i8,
        anc_mask16_host: *const u16,
        m: i32,
        pos_base: i32,
        adapter_slot: i32,
        compute_logits: i32,
        out_argmax_host: *mut i32,
    ) -> i32;
    fn inkling_runtime_commit_tree_state(
        handle: *mut c_void,
        win_path_host: *const i8,
        accepted_len: i32,
        pos_base: i32,
        inject_dflash_ctx: i32,
    ) -> i32;
    fn inkling_runtime_prefill_chunk(
        handle: *mut c_void,
        tokens_host: *const i32,
        count: i32,
        pos_base: i32,
        adapter_slot: i32,
        inject_dflash_ctx: i32,
    ) -> i32;
    fn inkling_runtime_prefill_chunk_ckpt(
        handle: *mut c_void,
        tokens_host: *const i32,
        count: i32,
        pos_base: i32,
        adapter_slot: i32,
        inject_dflash_ctx: i32,
        ckpt_slot: i32,
        ckpt_m: i32,
    ) -> i32;
    fn inkling_runtime_prefill_chunk_logprobs(
        handle: *mut c_void,
        tokens_host: *const i32,
        next_tokens_host: *const i32,
        count: i32,
        pos_base: i32,
        adapter_slot: i32,
        out_logprobs_host: *mut f32,
    ) -> i32;
    fn inkling_runtime_upload_vision(handle: *mut c_void, up: *const VisionUploadRaw) -> i32;
    fn inkling_runtime_has_vision(handle: *mut c_void) -> i32;
    fn inkling_runtime_set_vision_overrides_from_images(
        handle: *mut c_void,
        seq_slot: i32,
        num_images: i32,
        patches_host: *const *const f32,
        grid_h_tok_host: *const i32,
        grid_w_tok_host: *const i32,
        prompt_start_pos_host: *const i32,
    ) -> i32;
    fn inkling_runtime_clear_vision_overrides(handle: *mut c_void);
    fn inkling_runtime_encode_vision_debug(
        handle: *mut c_void,
        patches_host: *const f32,
        grid_h_tok: i32,
        grid_w_tok: i32,
        out_bf16_host: *mut u16,
    ) -> i32;
    fn inkling_runtime_destroy(handle: *mut c_void);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VisionLayerUploadRaw {
    pub ln1_w: *const std::ffi::c_void,
    pub ln1_b: *const std::ffi::c_void,
    pub q_w: *const std::ffi::c_void,
    pub q_b: *const std::ffi::c_void,
    pub k_w: *const std::ffi::c_void,
    pub k_b: *const std::ffi::c_void,
    pub v_w: *const std::ffi::c_void,
    pub v_b: *const std::ffi::c_void,
    pub o_w: *const std::ffi::c_void,
    pub o_b: *const std::ffi::c_void,
    pub ls1: *const std::ffi::c_void,
    pub ln2_w: *const std::ffi::c_void,
    pub ln2_b: *const std::ffi::c_void,
    pub fc1_w: *const std::ffi::c_void,
    pub fc1_b: *const std::ffi::c_void,
    pub fc2_w: *const std::ffi::c_void,
    pub fc2_b: *const std::ffi::c_void,
    pub ls2: *const std::ffi::c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VisionUploadRaw {
    pub patch_embed_w: *const std::ffi::c_void,
    pub pos_embed: *const std::ffi::c_void,
    pub class_embed: *const std::ffi::c_void,
    pub cls_pos_embed: *const std::ffi::c_void,
    pub ln_pre_w: *const std::ffi::c_void,
    pub ln_pre_b: *const std::ffi::c_void,
    pub layers: [VisionLayerUploadRaw; 23],
    pub proj_in_w: *const std::ffi::c_void,
    pub proj_out_w: *const std::ffi::c_void,
}

/// Safe Rust wrapper around the resident `sm_121a` 48-visit Inkling-2-Mini GPU runtime.
pub struct GpuRuntime {
    #[cfg(has_cuda_sm121)]
    handle: *mut c_void,
    #[cfg(not(has_cuda_sm121))]
    _marker: (),
}

unsafe impl Send for GpuRuntime {}

impl GpuRuntime {
    pub fn upload_vision(&mut self, up: &VisionUploadRaw) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_upload_vision(self.handle, up as *const _) };
            map_cuda_rc(rc)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = up;
            Err(CudaError::NotAvailable)
        }
    }

    pub fn has_vision(&self) -> bool {
        #[cfg(has_cuda_sm121)]
        {
            unsafe { inkling_runtime_has_vision(self.handle) != 0 }
        }
        #[cfg(not(has_cuda_sm121))]
        {
            false
        }
    }

    pub fn set_vision_overrides_from_images(
        &mut self,
        seq_slot: i32,
        patches: &[&[f32]],
        grid_h_tok: &[i32],
        grid_w_tok: &[i32],
        prompt_start_pos: &[i32],
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let n = patches.len();
            if n == 0 {
                unsafe { inkling_runtime_clear_vision_overrides(self.handle) };
                return Ok(());
            }
            if grid_h_tok.len() != n || grid_w_tok.len() != n || prompt_start_pos.len() != n {
                return Err(CudaError::InvalidArgument);
            }
            let ptrs: Vec<*const f32> = patches.iter().map(|s| s.as_ptr()).collect();
            let rc = unsafe {
                inkling_runtime_set_vision_overrides_from_images(
                    self.handle,
                    seq_slot,
                    n as i32,
                    ptrs.as_ptr(),
                    grid_h_tok.as_ptr(),
                    grid_w_tok.as_ptr(),
                    prompt_start_pos.as_ptr(),
                )
            };
            map_cuda_rc(rc)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (seq_slot, patches, grid_h_tok, grid_w_tok, prompt_start_pos);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn clear_vision_overrides(&mut self) {
        #[cfg(has_cuda_sm121)]
        unsafe {
            inkling_runtime_clear_vision_overrides(self.handle);
        }
    }

    pub fn encode_vision_debug(
        &mut self,
        patches: &[f32],
        grid_h_tok: i32,
        grid_w_tok: i32,
    ) -> Result<Vec<u16>, CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let nt = (grid_h_tok * grid_w_tok) as usize;
            let mut out = vec![0u16; nt * 2304];
            let rc = unsafe {
                inkling_runtime_encode_vision_debug(
                    self.handle,
                    patches.as_ptr(),
                    grid_h_tok,
                    grid_w_tok,
                    out.as_mut_ptr(),
                )
            };
            map_cuda_rc(rc)?;
            Ok(out)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (patches, grid_h_tok, grid_w_tok);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn create(max_global_pages: i32, max_lora_slots: i32) -> Result<Self, CudaError> {
        Self::create_ex(max_global_pages, max_lora_slots, true, false)
    }

    pub fn create_ex(
        max_global_pages: i32,
        max_lora_slots: i32,
        use_pico12: bool,
        use_kv12s: bool,
    ) -> Result<Self, CudaError> {
        Self::create_multi_ex(max_global_pages, max_lora_slots, 1, use_pico12, use_kv12s)
    }

    pub fn create_multi_ex(
        max_global_pages: i32,
        max_lora_slots: i32,
        max_seqs: i32,
        use_pico12: bool,
        use_kv12s: bool,
    ) -> Result<Self, CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let h = unsafe {
                inkling_runtime_create_multi_ex(
                    max_global_pages,
                    max_lora_slots,
                    max_seqs,
                    if use_pico12 { 1 } else { 0 },
                    if use_kv12s { 1 } else { 0 },
                )
            };
            if h.is_null() {
                return Err(CudaError::Runtime(-1));
            }
            Ok(Self { handle: h })
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (max_global_pages, max_lora_slots, max_seqs, use_pico12, use_kv12s);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn reset_seq_state(&mut self, seq_slot: i32) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_reset_seq_state(self.handle, seq_slot) };
            map_cuda_rc(rc)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = seq_slot;
            Err(CudaError::NotAvailable)
        }
    }

    pub fn set_seq_block_table(&mut self, seq_slot: i32, pages: &[u32]) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let pages_i32: Vec<i32> = pages.iter().map(|&p| p as i32).collect();
            let rc = unsafe {
                inkling_runtime_set_seq_block_table(
                    self.handle,
                    seq_slot,
                    pages_i32.as_ptr(),
                    pages_i32.len() as i32,
                )
            };
            map_cuda_rc(rc)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (seq_slot, pages);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn prefill_seq_chunk(
        &mut self,
        seq_slot: i32,
        tokens: &[u32],
        pos_base: usize,
        adapter_slot: i32,
    ) -> Result<(), CudaError> {
        self.prefill_seq_chunk_ex(seq_slot, tokens, pos_base, adapter_slot, false)
    }

    pub fn prefill_short_batch_ex(
        &mut self,
        tokens: &[u32],
        seq_slots: &[i32],
        seg_starts: &[usize],
        seg_lens: &[usize],
        inject_dflash_ctx: bool,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            const VOCAB: u32 = 200_058;
            let b = seq_slots.len();
            let t = tokens.len();
            if b < 2 || b > 8 || seg_starts.len() != b || seg_lens.len() != b || t < b || t > 8192 {
                return Err(CudaError::InvalidArgument);
            }
            if tokens.iter().any(|&x| x >= VOCAB) {
                return Err(CudaError::InvalidArgument);
            }
            let mut exp = 0usize;
            for i in 0..b {
                if seg_starts[i] != exp || !(17..=512).contains(&seg_lens[i]) {
                    return Err(CudaError::InvalidArgument);
                }
                exp = exp.checked_add(seg_lens[i]).ok_or(CudaError::InvalidArgument)?;
            }
            if exp != t {
                return Err(CudaError::InvalidArgument);
            }
            let toks_i32: Vec<i32> = tokens
                .iter()
                .map(|&x| i32::try_from(x).map_err(|_| CudaError::InvalidArgument))
                .collect::<Result<_, _>>()?;
            let starts_i32: Vec<i32> = seg_starts
                .iter()
                .map(|&x| i32::try_from(x).map_err(|_| CudaError::InvalidArgument))
                .collect::<Result<_, _>>()?;
            let lens_i32: Vec<i32> = seg_lens
                .iter()
                .map(|&x| i32::try_from(x).map_err(|_| CudaError::InvalidArgument))
                .collect::<Result<_, _>>()?;
            let b_i32 = i32::try_from(b).map_err(|_| CudaError::InvalidArgument)?;
            let t_i32 = i32::try_from(t).map_err(|_| CudaError::InvalidArgument)?;
            let rc = unsafe {
                inkling_runtime_prefill_short_batch(
                    self.handle,
                    toks_i32.as_ptr(),
                    seq_slots.as_ptr(),
                    starts_i32.as_ptr(),
                    lens_i32.as_ptr(),
                    b_i32,
                    t_i32,
                    if inject_dflash_ctx { 1 } else { 0 },
                )
            };
            map_cuda_rc(rc)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (tokens, seq_slots, seg_starts, seg_lens, inject_dflash_ctx);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn prefill_seq_chunk_ex(
        &mut self,
        seq_slot: i32,
        tokens: &[u32],
        pos_base: usize,
        adapter_slot: i32,
        inject_dflash_ctx: bool,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let count = tokens.len();
            if !(1..=8192).contains(&count) {
                return Err(CudaError::InvalidArgument);
            }
            const VOCAB: u32 = 200_058;
            if tokens.iter().any(|&t| t >= VOCAB) {
                return Err(CudaError::InvalidArgument);
            }
            let pos_i32 = i32::try_from(pos_base).map_err(|_| CudaError::InvalidArgument)?;
            let count_i32 = i32::try_from(count).map_err(|_| CudaError::InvalidArgument)?;
            let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let rc = unsafe {
                inkling_runtime_prefill_seq_chunk_ex(
                    self.handle,
                    seq_slot,
                    toks_i32.as_ptr(),
                    count_i32,
                    pos_i32,
                    adapter_slot,
                    if inject_dflash_ctx { 1 } else { 0 },
                )
            };
            map_cuda_rc(rc)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (seq_slot, tokens, pos_base, adapter_slot, inject_dflash_ctx);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn dflash_ms_global_cap(&self) -> usize {
        #[cfg(has_cuda_sm121)]
        {
            let v = unsafe { inkling_runtime_dflash_ms_global_cap(self.handle) };
            v.max(0) as usize
        }
        #[cfg(not(has_cuda_sm121))]
        {
            0
        }
    }

    pub fn draft_block8_conf_seq(
        &mut self,
        seq_slot: i32,
        ms_mode: bool,
        anchor_tok: u32,
        anchor_pos: usize,
    ) -> Result<([u32; 8], f32), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            const VOCAB: u32 = 200_058;
            if anchor_tok >= VOCAB || (!ms_mode && seq_slot != 0) {
                return Err(CudaError::InvalidArgument);
            }
            let pos_i32 = i32::try_from(anchor_pos).map_err(|_| CudaError::InvalidArgument)?;
            let tok_i32 = i32::try_from(anchor_tok).map_err(|_| CudaError::InvalidArgument)?;
            let mut out_i32 = [0i32; 8];
            let mut mean_margin = 0.0f32;
            let rc = unsafe {
                inkling_runtime_draft_block8_conf_seq(
                    self.handle,
                    seq_slot,
                    if ms_mode { 1 } else { 0 },
                    tok_i32,
                    pos_i32,
                    out_i32.as_mut_ptr(),
                    &mut mean_margin,
                )
            };
            map_cuda_rc(rc)?;
            let mut out = [0u32; 8];
            for i in 0..8 {
                out[i] = out_i32[i] as u32;
            }
            Ok((out, mean_margin))
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (seq_slot, ms_mode, anchor_tok, anchor_pos);
            Err(CudaError::NotAvailable)
        }
    }

    /// R225: Batched multi-sequence DFlash2 proposals (shared weight reads + single D2H/sync).
    #[allow(clippy::type_complexity)]
    pub fn draft_block8_batch_seq(
        &mut self,
        seq_slots: &[i32],
        anchor_toks: &[u32],
        anchor_pos: &[usize],
    ) -> Result<(Vec<[u32; 8]>, Vec<[f32; 7]>, Vec<[f32; 7]>, Vec<f32>), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            const VOCAB: u32 = 200_058;
            let b = seq_slots.len();
            if b == 0 || b > 8 || anchor_toks.len() != b || anchor_pos.len() != b {
                return Err(CudaError::InvalidArgument);
            }
            let mut toks_i32 = Vec::with_capacity(b);
            let mut pos_i32 = Vec::with_capacity(b);
            for i in 0..b {
                if seq_slots[i] < 0 || anchor_toks[i] >= VOCAB {
                    return Err(CudaError::InvalidArgument);
                }
                for j in (i + 1)..b {
                    if seq_slots[i] == seq_slots[j] {
                        return Err(CudaError::InvalidArgument);
                    }
                }
                toks_i32.push(i32::try_from(anchor_toks[i]).map_err(|_| CudaError::InvalidArgument)?);
                pos_i32.push(i32::try_from(anchor_pos[i]).map_err(|_| CudaError::InvalidArgument)?);
            }
            let mut out_drafts = vec![0i32; b * 8];
            let mut out_probs = vec![0.0f32; b * 7];
            let mut out_margins = vec![0.0f32; b * 7];
            let mut out_means = vec![0.0f32; b];
            let rc = unsafe {
                inkling_runtime_draft_block8_batch_seq(
                    self.handle,
                    b as i32,
                    seq_slots.as_ptr(),
                    toks_i32.as_ptr(),
                    pos_i32.as_ptr(),
                    out_drafts.as_mut_ptr(),
                    out_probs.as_mut_ptr(),
                    out_margins.as_mut_ptr(),
                    out_means.as_mut_ptr(),
                )
            };
            map_cuda_rc(rc)?;
            let mut drafts = Vec::with_capacity(b);
            let mut probs = Vec::with_capacity(b);
            let mut margins = Vec::with_capacity(b);
            for i in 0..b {
                let mut d8 = [0u32; 8];
                for j in 0..8 {
                    let v = out_drafts[i * 8 + j];
                    if v < 0 || (v as u32) >= VOCAB {
                        return Err(CudaError::InvalidArgument);
                    }
                    d8[j] = v as u32;
                }
                let mut p7 = [0.0f32; 7];
                let mut m7 = [0.0f32; 7];
                p7.copy_from_slice(&out_probs[i * 7..(i + 1) * 7]);
                m7.copy_from_slice(&out_margins[i * 7..(i + 1) * 7]);
                drafts.push(d8);
                probs.push(p7);
                margins.push(m7);
            }
            Ok((drafts, probs, margins, out_means))
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (seq_slots, anchor_toks, anchor_pos);
            Err(CudaError::NotAvailable)
        }
    }

    /// R222: Ragged multi-sequence linear speculative verify (`1 <= B <= 16`, `B <= T <= 64`,
    /// per-sequence `1 <= seg_len <= 8`). Never mutates live `KV12S`, `SWA`, or `sconv_state`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_multi_seq_spec(
        &mut self,
        tokens: &[u32],
        seq_slots: &[i32],
        seg_starts: &[usize],
        seg_lens: &[usize],
        pos_bases: &[usize],
        adapter_slots: &[i32],
        compute_logits: bool,
        out_argmax: Option<&mut [u32]>,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let b = seq_slots.len();
            let t = tokens.len();
            if !(1..=16).contains(&b) || t < b || t > 64 {
                return Err(CudaError::InvalidArgument);
            }
            const VOCAB: u32 = 200_058;
            if tokens.iter().any(|&tok| tok >= VOCAB) {
                return Err(CudaError::InvalidArgument);
            }
            if seg_starts.len() != b
                || seg_lens.len() != b
                || pos_bases.len() != b
                || adapter_slots.len() != b
            {
                return Err(CudaError::InvalidArgument);
            }
            let toks_i32: Vec<i32> = tokens.iter().map(|&tok| tok as i32).collect();
            let mut ss_i32 = [0i32; 16];
            let mut sl_i32 = [0i32; 16];
            let mut pb_i32 = [0i32; 16];
            for i in 0..b {
                ss_i32[i] = i32::try_from(seg_starts[i]).map_err(|_| CudaError::InvalidArgument)?;
                sl_i32[i] = i32::try_from(seg_lens[i]).map_err(|_| CudaError::InvalidArgument)?;
                pb_i32[i] = i32::try_from(pos_bases[i]).map_err(|_| CudaError::InvalidArgument)?;
            }
            let mut arg_i32 = [0i32; 64];
            let has_out = compute_logits && out_argmax.is_some();
            if let Some(ref dst) = out_argmax {
                if compute_logits && dst.len() < t {
                    return Err(CudaError::InvalidArgument);
                }
            }
            let arg_ptr = if has_out { arg_i32.as_mut_ptr() } else { std::ptr::null_mut() };
            let rc = unsafe {
                inkling_runtime_forward_multi_seq_spec(
                    self.handle,
                    toks_i32.as_ptr(),
                    seq_slots.as_ptr(),
                    ss_i32.as_ptr(),
                    sl_i32.as_ptr(),
                    pb_i32.as_ptr(),
                    adapter_slots.as_ptr(),
                    b as i32,
                    t as i32,
                    if compute_logits { 1 } else { 0 },
                    arg_ptr,
                )
            };
            map_cuda_rc(rc)?;
            if let Some(dst) = out_argmax {
                if compute_logits {
                    for i in 0..t {
                        dst[i] = arg_i32[i] as u32;
                    }
                }
            }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (tokens, seq_slots, seg_starts, seg_lens, pos_bases, adapter_slots, compute_logits, out_argmax);
            Err(CudaError::NotAvailable)
        }
    }

    /// R222: Commit strictly accepted tokens `[0..accepted_lens[b])` from private staging into
    /// live `KV12S`/`BF16`, `SWA-2048`, `sconv_state`, and optional per-seq drafter context.
    pub fn commit_multi_seq_spec(
        &mut self,
        accepted_lens: &[usize],
        inject_dflash_ctx: bool,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let b = accepted_lens.len();
            if !(1..=16).contains(&b) {
                return Err(CudaError::InvalidArgument);
            }
            let mut acc_i32 = [0i32; 16];
            for i in 0..b {
                acc_i32[i] = i32::try_from(accepted_lens[i]).map_err(|_| CudaError::InvalidArgument)?;
            }
            let rc = unsafe {
                inkling_runtime_commit_multi_seq_spec(
                    self.handle,
                    acc_i32.as_ptr(),
                    b as i32,
                    if inject_dflash_ctx { 1 } else { 0 },
                )
            };
            map_cuda_rc(rc)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (accepted_lens, inject_dflash_ctx);
            Err(CudaError::NotAvailable)
        }
    }

    /// Phase B: Execute ONE heterogeneous multi-sequence step (`1 <= B <= max_seqs`) sharing a
    /// single read of immutable base weights while routing each token to its own sequence KV/SWA/SConv
    /// state and per-token LoRA adapter slot (`-1` = base).
    pub fn forward_multi_seq(
        &mut self,
        tokens: &[u32],
        seq_slots: &[i32],
        positions: &[usize],
        adapter_slots: &[i32],
        compute_logits: bool,
        out_argmax: Option<&mut [u32]>,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let b = tokens.len();
            assert!((1..=16).contains(&b));
            assert_eq!(seq_slots.len(), b);
            assert_eq!(positions.len(), b);
            assert_eq!(adapter_slots.len(), b);
            let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let pos_i32: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
            let mut arg_i32 = [0i32; 16];
            let arg_ptr = if compute_logits && out_argmax.is_some() {
                arg_i32.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let rc = unsafe {
                inkling_runtime_forward_multi_seq(
                    self.handle,
                    toks_i32.as_ptr(),
                    seq_slots.as_ptr(),
                    pos_i32.as_ptr(),
                    adapter_slots.as_ptr(),
                    b as i32,
                    if compute_logits { 1 } else { 0 },
                    arg_ptr,
                )
            };
            map_cuda_rc(rc)?;
            if let Some(dst) = out_argmax {
                for i in 0..b {
                    dst[i] = arg_i32[i] as u32;
                }
            }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (tokens, seq_slots, positions, adapter_slots, compute_logits, out_argmax);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn reset_kv(&mut self) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_reset_kv(self.handle) };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        Err(CudaError::NotAvailable)
    }

    pub fn save_prefix_ckpt(&mut self, ckpt_slot: i32) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_save_prefix_ckpt(self.handle, ckpt_slot) };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = ckpt_slot;
            Err(CudaError::NotAvailable)
        }
    }

    pub fn restore_prefix_ckpt(&mut self, ckpt_slot: i32) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_restore_prefix_ckpt(self.handle, ckpt_slot) };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = ckpt_slot;
            Err(CudaError::NotAvailable)
        }
    }

    pub fn kv12s_spill_stats(&self) -> (i32, i32, i32) {
        #[cfg(has_cuda_sm121)]
        {
            let mut max_cnt = 0i32;
            let mut max_slots = 0i32;
            let mut ovf_sum = 0i32;
            let rc = unsafe {
                inkling_runtime_kv12s_spill_stats(
                    self.handle,
                    &mut max_cnt,
                    &mut max_slots,
                    &mut ovf_sum,
                )
            };
            if rc == 0 { (max_cnt, max_slots, ovf_sum) } else { (0, 0, 0) }
        }
        #[cfg(not(has_cuda_sm121))]
        {
            (0, 0, 0)
        }
    }

    /// Synchronize and fail closed (`Err(CudaError::Kv12sOverflow)`) if any KV12S spill pool overflowed.
    pub fn check_kv12s_overflow(&self) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_check_kv12s_overflow(self.handle) };
            map_cuda_rc(rc)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_root(
        &mut self,
        embed: &[u8],
        embed_norm: &[u8],
        final_norm: &[u8],
        unembed: &[u8],
        output_q: &[u8],
        cross_pass_q: &[u8],
        cross_pass_kv_q: &[u8],
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe {
                inkling_runtime_upload_root(
                    self.handle,
                    embed.as_ptr(),
                    embed.len(),
                    embed_norm.as_ptr(),
                    final_norm.as_ptr(),
                    unembed.as_ptr(),
                    unembed.len(),
                    output_q.as_ptr(),
                    cross_pass_q.as_ptr(),
                    cross_pass_kv_q.as_ptr(),
                )
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (embed, embed_norm, final_norm, unembed, output_q, cross_pass_q, cross_pass_kv_q);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn upload_attn_res_query(&mut self, is_mlp: bool, idx: i32, data: &[u8]) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe {
                inkling_runtime_upload_attn_res_query(
                    self.handle,
                    if is_mlp { 1 } else { 0 },
                    idx,
                    data.as_ptr(),
                    data.len(),
                )
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (is_mlp, idx, data);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn upload_layer(&mut self, phys: i32, is_global: bool, up: &InklingLayerUpload) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe {
                inkling_runtime_upload_layer(self.handle, phys, if is_global { 1 } else { 0 }, up)
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (phys, is_global, up);
            Err(CudaError::NotAvailable)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_lora_module(
        &mut self,
        slot: i32,
        is_ctrl: bool,
        phys_layer: i32,
        sub_idx: i32,
        rank: i32,
        scale: f32,
        a_bf16: &[u8],
        b_bf16: &[u8],
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe {
                inkling_runtime_upload_lora_module(
                    self.handle,
                    slot,
                    if is_ctrl { 1 } else { 0 },
                    phys_layer,
                    sub_idx,
                    rank,
                    scale,
                    a_bf16.as_ptr(),
                    a_bf16.len(),
                    b_bf16.as_ptr(),
                    b_bf16.len(),
                )
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (slot, is_ctrl, phys_layer, sub_idx, rank, scale, a_bf16, b_bf16);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn clear_lora_slot(&mut self, slot: i32) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_clear_lora_slot(self.handle, slot) };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = slot;
            Err(CudaError::NotAvailable)
        }
    }

    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        adapter_slot: i32,
        compute_logits: bool,
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let mut argmax: i32 = 0;
            let logits_ptr = match out_logits {
                Some(slice) => {
                    assert!(slice.len() >= 200_058);
                    slice.as_mut_ptr()
                }
                None => std::ptr::null_mut(),
            };
            let rc = unsafe {
                inkling_runtime_forward_token(
                    self.handle,
                    token_id as i32,
                    pos as i32,
                    adapter_slot,
                    if compute_logits { 1 } else { 0 },
                    &mut argmax,
                    logits_ptr,
                )
            };
            map_cuda_rc(rc)?;
            Ok(argmax as u32)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (token_id, pos, adapter_slot, compute_logits, out_logits);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn upload_dflash(&mut self, up: &InklingDFlashUpload, ctx_cap: i32) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_upload_dflash(self.handle, up, ctx_cap) };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (up, ctx_cap);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn upload_dflash2_v5(&mut self, up: &InklingDFlash2V5Upload, ctx_cap: i32) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_upload_dflash2_v5(self.handle, up, ctx_cap) };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (up, ctx_cap);
            Err(CudaError::NotAvailable)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch(
        &mut self,
        tokens: &[u32],
        pos_base: usize,
        adapter_slot: i32,
        compute_logits: bool,
        capture_sconv_hist: bool,
        inject_dflash_ctx: bool,
        out_argmax: Option<&mut [u32]>,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let m = tokens.len();
            assert!((1..=256).contains(&m));
            let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let mut arg_i32 = [0i32; 256];
            let arg_ptr = if compute_logits && out_argmax.is_some() {
                arg_i32.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let rc = unsafe {
                inkling_runtime_forward_batch(
                    self.handle,
                    toks_i32.as_ptr(),
                    m as i32,
                    pos_base as i32,
                    adapter_slot,
                    if compute_logits { 1 } else { 0 },
                    if capture_sconv_hist { 1 } else { 0 },
                    if inject_dflash_ctx { 1 } else { 0 },
                    arg_ptr,
                )
            };
            map_cuda_rc(rc)?;
            if let Some(dst) = out_argmax {
                for i in 0..m {
                    dst[i] = arg_i32[i] as u32;
                }
            }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (tokens, pos_base, adapter_slot, compute_logits, capture_sconv_hist, inject_dflash_ctx, out_argmax);
            Err(CudaError::NotAvailable)
        }
    }

    /// R13-B/R15/R221/R224/R226: Fast cuBLAS Tensor Core chunked prefill for `1..=8192` tokens (subtiled SWA-1024; keeps decode CUDA graphs untouched).
    pub fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        pos_base: usize,
        adapter_slot: i32,
        inject_dflash_ctx: bool,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            const VOCAB: u32 = 200_058;
            let count = tokens.len();
            if !(1..=8192).contains(&count) || tokens.iter().any(|&t| t >= VOCAB) {
                return Err(CudaError::InvalidArgument);
            }
            let pos_i32 = i32::try_from(pos_base).map_err(|_| CudaError::InvalidArgument)?;
            let count_i32 = i32::try_from(count).map_err(|_| CudaError::InvalidArgument)?;
            let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let rc = unsafe {
                inkling_runtime_prefill_chunk(
                    self.handle,
                    toks_i32.as_ptr(),
                    count_i32,
                    pos_i32,
                    adapter_slot,
                    if inject_dflash_ctx { 1 } else { 0 },
                )
            };
            map_cuda_rc(rc)?;
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (tokens, pos_base, adapter_slot, inject_dflash_ctx);
            Err(CudaError::NotAvailable)
        }
    }

    /// Chunked prefill (`1..=8192` tokens) with an optional inline prefix-cache checkpoint
    /// saved strictly after offset `ckpt_m - 1` (`1..=count`) without splitting the pass.
    pub fn prefill_chunk_ckpt(
        &mut self,
        tokens: &[u32],
        pos_base: usize,
        adapter_slot: i32,
        inject_dflash_ctx: bool,
        ckpt_slot: i32,
        ckpt_m: usize,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            const VOCAB: u32 = 200_058;
            let count = tokens.len();
            if !(1..=8192).contains(&count) || tokens.iter().any(|&t| t >= VOCAB) {
                return Err(CudaError::InvalidArgument);
            }
            if !(0..=1).contains(&ckpt_slot) || ckpt_m == 0 || ckpt_m > count {
                return Err(CudaError::InvalidArgument);
            }
            let pos_i32 = i32::try_from(pos_base).map_err(|_| CudaError::InvalidArgument)?;
            let count_i32 = i32::try_from(count).map_err(|_| CudaError::InvalidArgument)?;
            let ckpt_m_i32 = i32::try_from(ckpt_m).map_err(|_| CudaError::InvalidArgument)?;
            let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let rc = unsafe {
                inkling_runtime_prefill_chunk_ckpt(
                    self.handle,
                    toks_i32.as_ptr(),
                    count_i32,
                    pos_i32,
                    adapter_slot,
                    if inject_dflash_ctx { 1 } else { 0 },
                    ckpt_slot,
                    ckpt_m_i32,
                )
            };
            map_cuda_rc(rc)?;
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (tokens, pos_base, adapter_slot, inject_dflash_ctx, ckpt_slot, ckpt_m);
            Err(CudaError::NotAvailable)
        }
    }

    /// Exact BF16-unembed teacher-forced prompt logprobs (`ln P(next_tok | prefix)`) for fidelity verification.
    pub fn prefill_chunk_logprobs(
        &mut self,
        tokens: &[u32],
        next_tokens: &[i32],
        pos_base: usize,
        adapter_slot: i32,
        out_logprobs: &mut [f32],
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            const VOCAB: u32 = 200_058;
            let count = tokens.len();
            if !(1..=8192).contains(&count)
                || next_tokens.len() != count
                || out_logprobs.len() != count
                || tokens.iter().any(|&t| t >= VOCAB)
            {
                return Err(CudaError::InvalidArgument);
            }
            let pos_i32 = i32::try_from(pos_base).map_err(|_| CudaError::InvalidArgument)?;
            let count_i32 = i32::try_from(count).map_err(|_| CudaError::InvalidArgument)?;
            let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let rc = unsafe {
                inkling_runtime_prefill_chunk_logprobs(
                    self.handle,
                    toks_i32.as_ptr(),
                    next_tokens.as_ptr(),
                    count_i32,
                    pos_i32,
                    adapter_slot,
                    out_logprobs.as_mut_ptr(),
                )
            };
            map_cuda_rc(rc)?;
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (tokens, next_tokens, pos_base, adapter_slot, out_logprobs);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn commit_spec_state(&mut self, accepted_count: usize, pos_base: usize) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe {
                inkling_runtime_commit_spec_state(self.handle, accepted_count as i32, pos_base as i32)
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (accepted_count, pos_base);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn draft_block8(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        last_f_rnn_idx: usize,
    ) -> Result<[u32; 8], CudaError> {
        let (toks, _) = self.draft_block8_conf(anchor_tok, anchor_pos, last_f_rnn_idx)?;
        Ok(toks)
    }

    pub fn draft_block8_conf(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        last_f_rnn_idx: usize,
    ) -> Result<([u32; 8], f32), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let mut raw = [0i32; 8];
            let mut margin = 0.0f32;
            let rc = unsafe {
                inkling_runtime_draft_block8_conf(
                    self.handle,
                    anchor_tok as i32,
                    anchor_pos as i32,
                    last_f_rnn_idx as i32,
                    raw.as_mut_ptr(),
                    &mut margin,
                )
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            let mut out = [0u32; 8];
            for i in 0..8 { out[i] = raw[i] as u32; }
            Ok((out, margin))
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (anchor_tok, anchor_pos, last_f_rnn_idx);
            Err(CudaError::NotAvailable)
        }
    }

    /// Return the active DFlash2 draft block size (`8` for v5/v7/v8, `16` for Looped-DFlash2).
    pub fn dflash_block_size(&self) -> usize {
        #[cfg(has_cuda_sm121)]
        {
            let v = unsafe { inkling_runtime_dflash_block_size(self.handle) };
            if v == 16 { 16 } else { 8 }
        }
        #[cfg(not(has_cuda_sm121))]
        {
            8
        }
    }

    /// Draft all 16 tokens (`[anchor, d1..d15]`) + 15 per-position probs/margins for Looped-DFlash2.
    pub fn draft_block16_conf(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        last_f_rnn_idx: usize,
    ) -> Result<([u32; 16], [f32; 15], [f32; 15], f32), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let mut raw = [0i32; 16];
            let mut probs = [0.0f32; 15];
            let mut margins = [0.0f32; 15];
            let mut mean_margin = 0.0f32;
            let rc = unsafe {
                inkling_runtime_draft_block16_conf(
                    self.handle,
                    anchor_tok as i32,
                    anchor_pos as i32,
                    last_f_rnn_idx as i32,
                    raw.as_mut_ptr(),
                    probs.as_mut_ptr(),
                    margins.as_mut_ptr(),
                    &mut mean_margin,
                )
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            let mut out = [0u32; 16];
            for i in 0..16 { out[i] = raw[i] as u32; }
            Ok((out, probs, margins, mean_margin))
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (anchor_tok, anchor_pos, last_f_rnn_idx);
            Err(CudaError::NotAvailable)
        }
    }

    /// Copy per-position Top-16 softmax draft probabilities from the last v5 draft step (zero sync).
    /// Returns `Some([f32; 7])` when 7 confidences are available, or `None` on v3 / CPU stubs.
    pub fn dflash_last_draft_confidences(&self) -> Option<[f32; 7]> {
        #[cfg(has_cuda_sm121)]
        {
            let mut probs = [0.0f32; 7];
            let n = unsafe {
                inkling_runtime_dflash_last_draft_confidences(
                    self.handle,
                    probs.as_mut_ptr(),
                    probs.len() as i32,
                )
            };
            if n == 7 {
                Some(probs)
            } else {
                None
            }
        }
        #[cfg(not(has_cuda_sm121))]
        {
            None
        }
    }

    /// Copy per-position `(top1 - top2)` logit margins from the last v5 draft step (zero sync).
    /// Returns `Some([f32; 7])` when 7 margins are available, or `None` on v3 / CPU stubs.
    pub fn dflash_last_draft_margins(&self) -> Option<[f32; 7]> {
        #[cfg(has_cuda_sm121)]
        {
            let mut margins = [0.0f32; 7];
            let n = unsafe {
                inkling_runtime_dflash_last_draft_margins(
                    self.handle,
                    margins.as_mut_ptr(),
                    margins.len() as i32,
                )
            };
            if n == 7 {
                Some(margins)
            } else {
                None
            }
        }
        #[cfg(not(has_cuda_sm121))]
        {
            None
        }
    }

    /// Update the opt-in request-local recent-256 cold draft vocabulary from accepted/prompt tokens.
    pub fn dflash_set_recent_vocab(&self, tokens: &[u32]) -> i32 {
        #[cfg(has_cuda_sm121)]
        {
            unsafe {
                inkling_runtime_dflash_set_recent_vocab(
                    self.handle,
                    tokens.as_ptr() as *const i32,
                    tokens.len().min(i32::MAX as usize) as i32,
                )
            }
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = tokens;
            0
        }
    }

    /// r258: Update request-local recent-256 cold draft vocabulary for a batched sequence slot
    /// (opt-in behind `INKLING_D5_HOT_RECENT=1`).
    pub fn dflash_set_recent_vocab_slot(&self, seq_slot: i32, tokens: &[u32]) -> i32 {
        #[cfg(has_cuda_sm121)]
        {
            if self.handle.is_null() || seq_slot < 0 {
                return 0;
            }
            let ptr = if tokens.is_empty() {
                std::ptr::null()
            } else {
                tokens.as_ptr() as *const i32
            };
            unsafe {
                inkling_runtime_dflash_set_recent_vocab_slot(
                    self.handle,
                    seq_slot,
                    ptr,
                    tokens.len().min(i32::MAX as usize) as i32,
                )
            }
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (seq_slot, tokens);
            0
        }
    }

    /// R16: Draft a dynamic best-first Markov tree (B <= 16, max depth <= 7) using DFlash2 v5.
    pub fn dflash_draft_tree(
        &mut self,
        anchor_tok: u32,
        anchor_pos: usize,
        max_nodes: usize,
    ) -> Result<DFlashTreeDraft, CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let mut toks_i32 = [0i32; 16];
            let mut parent = [-1i8; 16];
            let mut depth = [0i8; 16];
            let mut anc_mask = [0u16; 16];
            let mut probs = [0.0f32; 16];
            let mut mean_margin = 0.0f32;
            let cap = max_nodes.clamp(1, 16) as i32;
            let n = unsafe {
                inkling_runtime_dflash_draft_tree(
                    self.handle,
                    anchor_tok as i32,
                    anchor_pos as i32,
                    cap,
                    toks_i32.as_mut_ptr(),
                    parent.as_mut_ptr(),
                    depth.as_mut_ptr(),
                    anc_mask.as_mut_ptr(),
                    probs.as_mut_ptr(),
                    &mut mean_margin,
                )
            };
            if n < 1 || n > cap {
                return Err(CudaError::Runtime(if n < 0 { n } else { -4 }));
            }
            if toks_i32[0] != anchor_tok as i32 || parent[0] != -1 || depth[0] != 0 || anc_mask[0] != 1 {
                return Err(CudaError::Runtime(-4));
            }
            let mut tokens = [0u32; 16];
            for i in 0..16 {
                tokens[i] = toks_i32[i] as u32;
            }
            Ok(DFlashTreeDraft {
                tokens,
                parent,
                depth,
                anc_mask,
                probs,
                node_count: n as usize,
                mean_margin,
            })
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (anchor_tok, anchor_pos, max_nodes);
            Err(CudaError::NotAvailable)
        }
    }

    /// R16: Verify a branching draft tree (M <= 16) with staging KV isolation and read-only SConv4 state.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tree(
        &mut self,
        tree: &DFlashTreeDraft,
        pos_base: usize,
        adapter_slot: i32,
        compute_logits: bool,
        out_argmax: Option<&mut [u32]>,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let m = tree.node_count;
            assert!((1..=16).contains(&m));
            let mut toks_i32 = [0i32; 16];
            for i in 0..m {
                toks_i32[i] = tree.tokens[i] as i32;
            }
            let mut arg_i32 = [0i32; 16];
            let arg_ptr = if compute_logits && out_argmax.is_some() {
                arg_i32.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let rc = unsafe {
                inkling_runtime_forward_tree(
                    self.handle,
                    toks_i32.as_ptr(),
                    tree.parent.as_ptr(),
                    tree.depth.as_ptr(),
                    tree.anc_mask.as_ptr(),
                    m as i32,
                    pos_base as i32,
                    adapter_slot,
                    if compute_logits { 1 } else { 0 },
                    arg_ptr,
                )
            };
            map_cuda_rc(rc)?;
            if let Some(dst) = out_argmax {
                for i in 0..m {
                    dst[i] = arg_i32[i] as u32;
                }
            }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (tree, pos_base, adapter_slot, compute_logits, out_argmax);
            Err(CudaError::NotAvailable)
        }
    }

    /// R16: Commit ONLY the winning root-to-node path `win_path[0..accepted_len-1]`
    /// (SConv4 state restore, staged KV -> live SWA/Global BF16 or KV12S commit, optional DFlash2 ctx inject).
    pub fn commit_tree_state(
        &mut self,
        win_path: &[i8],
        pos_base: usize,
        inject_dflash_ctx: bool,
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            assert!((1..=8).contains(&win_path.len()));
            let rc = unsafe {
                inkling_runtime_commit_tree_state(
                    self.handle,
                    win_path.as_ptr(),
                    win_path.len() as i32,
                    pos_base as i32,
                    if inject_dflash_ctx { 1 } else { 0 },
                )
            };
            if rc != 0 {
                return Err(CudaError::Runtime(rc));
            }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (win_path, pos_base, inject_dflash_ctx);
            Err(CudaError::NotAvailable)
        }
    }
}

impl Drop for GpuRuntime {
    fn drop(&mut self) {
        #[cfg(has_cuda_sm121)]
        unsafe {
            inkling_runtime_destroy(self.handle);
        }
    }
}

pub fn has_sm121_backend() -> bool {
    cfg!(has_cuda_sm121)
}

pub fn gpu_info() -> Result<InklingGpuInfo, CudaError> {
    #[cfg(has_cuda_sm121)]
    {
        let mut info = InklingGpuInfo::default();
        let rc = unsafe { inkling_cuda_get_gpu_info(&mut info) };
        if rc != 0 {
            return Err(CudaError::Runtime(rc));
        }
        Ok(info)
    }
    #[cfg(not(has_cuda_sm121))]
    {
        Err(CudaError::NotAvailable)
    }
}

pub fn run_kernel_bench(
    warmup_iters: i32,
    bench_iters: i32,
    include_1m_kv_test: bool,
) -> Result<InklingKernelBenchReport, CudaError> {
    #[cfg(has_cuda_sm121)]
    {
        let mut report = InklingKernelBenchReport::default();
        let rc = unsafe {
            inkling_cuda_run_kernel_bench(
                warmup_iters,
                bench_iters,
                if include_1m_kv_test { 1 } else { 0 },
                &mut report,
            )
        };
        if rc != 0 {
            return Err(CudaError::Runtime(rc));
        }
        Ok(report)
    }
    #[cfg(not(has_cuda_sm121))]
    {
        let _ = (warmup_iters, bench_iters, include_1m_kv_test);
        Err(CudaError::NotAvailable)
    }
}
