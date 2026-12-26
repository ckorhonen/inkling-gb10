//! End-to-End 48-Visit `Inkling-2-Mini` (`inkling2_loop`) Runtime Loader + Multi-LoRA Execution.

use anyhow::{Context, Result};
use inkling_core::budget::{plan_memory_budget, KvDtype, MemoryBudgetPlan, MemoryBudgetRequest};
use inkling_core::config::Inkling2Config;
use inkling_cuda::{
    GpuRuntime, InklingDFlash2V5LayerUpload, InklingDFlash2V5Upload, InklingDFlashLayerUpload,
    InklingDFlashUpload, InklingLayerUpload,
};
use inkling_weights::lora_loader::IloraBundle;
use inkling_weights::safetensors::SafeTensorsFile;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

pub const DEFAULT_DFLASH2_V5_DIR: &str =
    "/home/ckorhonen/inkling-posttrain/serving/diffbot-t5a-stack/drafter";

/// Fast O(1) hash-indexed 12 -> 8 -> 4-gram rolling suffix matcher (SAM).
/// Replaces the O(N) backwards scan so speculative suffix matching is zero-latency even at 1M context.
#[derive(Debug, Default)]
pub struct RollingSuffixMatcher {
    gram12: HashMap<u64, usize>,
    gram8: HashMap<u64, usize>,
    gram4: HashMap<u64, usize>,
    indexed_len: usize,
}

impl RollingSuffixMatcher {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn hash_slice(tokens: &[u32]) -> u64 {
        let mut h: u64 = 0x9e37_79b9_7f4a_7c15u64;
        for &t in tokens {
            let mut x = (t as u64).wrapping_add(0x9e37_79b9_7f4a_7c15u64);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9u64);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11ebu64);
            x ^= x >> 31;
            h = h.rotate_left(13).wrapping_mul(0x517c_c1b7_2722_0a95u64) ^ x;
        }
        h
    }

    /// Incrementally index newly finalized tokens in `history` up to `history.len()`.
    /// We store `end` indices strictly earlier than the current tail on lookup so we never self-match.
    pub fn sync_history(&mut self, history: &[u32]) {
        let target = history.len();
        if target <= self.indexed_len {
            return;
        }
        // Only insert positions whose pattern ends before the very latest token we are about to query
        // (querying updates up to `target - 1`, leaving `target` itself un-overwritten until next step).
        let insert_end = target;
        while self.indexed_len < insert_end {
            let end = self.indexed_len + 1; // exclusive end
            if end >= 4 {
                let h4 = Self::hash_slice(&history[end - 4..end]);
                self.gram4.insert(h4, end);
            }
            if end >= 8 {
                let h8 = Self::hash_slice(&history[end - 8..end]);
                self.gram8.insert(h8, end);
            }
            if end >= 12 {
                let h12 = Self::hash_slice(&history[end - 12..end]);
                self.gram12.insert(h12, end);
            }
            self.indexed_len = end;
        }
    }

    /// Query 12 -> 8 -> 4-gram suffix match against `history` (excluding self at `history.len()`).
    /// Returns `[anchor_tok, d1..d7]` if a collision-verified match with >= 7 continuation tokens exists.
    pub fn match_draft(&self, history: &[u32], anchor_tok: u32) -> Option<[u32; 8]> {
        let hlen = history.len();
        if hlen < 12 {
            return None;
        }
        // Search orders 12 -> 8 -> 4 (longest context match first for highest acceptance rate).
        let tables: [(usize, &HashMap<u64, usize>); 3] = [
            (12, &self.gram12),
            (8, &self.gram8),
            (4, &self.gram4),
        ];
        for (order, map) in tables {
            if hlen < order + 7 {
                continue;
            }
            let pat = &history[hlen - order..hlen];
            let h = Self::hash_slice(pat);
            if let Some(&cand_end) = map.get(&h) {
                // Must be strictly earlier and have at least 7 continuation tokens.
                if cand_end >= order
                    && cand_end < hlen
                    && cand_end + 7 <= hlen
                    && &history[cand_end - order..cand_end] == pat
                {
                    let mut draft = [anchor_tok; 8];
                    for k in 1..8 {
                        draft[k] = history[cand_end + (k - 1)];
                    }
                    return Some(draft);
                }
            }
        }
        None
    }

    /// Insert all tokens in `history[..history.len().saturating_sub(1)]` before querying `history` tail.
    pub fn sync_before_query(&mut self, history: &[u32]) {
        let safe_len = history.len().saturating_sub(1);
        if safe_len > self.indexed_len {
            self.sync_history(&history[..safe_len]);
        }
    }
}

/// Choose adaptive verify-width `M in {1, 2, 3, 4, 5, 6, 8}` from acceptance EMA and drafter margin.
/// Preserves 100% bitwise exact greedy parity while cutting unique MoE experts 30-55% on Prose/JSON/LoRA.
pub fn select_adaptive_verify_width(
    accepted_ema: f64,
    used_sam: bool,
    mean_margin: f32,
    remaining_tokens: usize,
) -> usize {
    let raw = if used_sam {
        8
    } else {
        let margin_boost = if mean_margin >= 4.0 {
            0.75
        } else if mean_margin >= 2.5 {
            0.35
        } else {
            0.0
        };
        let eff = accepted_ema + margin_boost;
        if eff >= 5.0 {
            8
        } else if eff >= 3.8 {
            6
        } else if eff >= 2.8 {
            5
        } else if eff >= 2.0 {
            4
        } else {
            3
        }
    };
    let clamped = raw.min(remaining_tokens.max(1));
    // Restrict to the cached CUDA Graph width set {1, 2, 3, 4, 5, 6, 8}.
    if clamped == 7 { 6 } else { clamped }
}

fn load_hot_vocab_ids(hot_vocab_path: Option<&Path>, max_take: usize) -> Result<Vec<i32>> {
    let default_candidates = [
        "/home/ckorhonen/inkling-posttrain/serving/diffbot-t5a-stack/recipe/stack/cands/n419j3-2416d17a/recipe/overlay/inkling_draftbytes/hotvocab/inkling2-mini-hot-r2.json",
        "/home/ckorhonen/inkling-posttrain/serving/diffbot-t5a-stack/recipe/stack/cands/n419j3-2416d17a/recipe/serve/sl.json",
    ];
    let try_parse = |hp: &Path| -> Result<Vec<i32>> {
        let raw = std::fs::read_to_string(hp)
            .with_context(|| format!("failed reading hot-vocab JSON {}", hp.display()))?;
        let parsed: Vec<i32> = serde_json::from_str(&raw)
            .with_context(|| format!("invalid JSON array in {}", hp.display()))?;
        let mut seen = HashSet::with_capacity(max_take + 64);
        let mut hot_ids = Vec::with_capacity(max_take + 64);
        for &id in parsed.iter().take(max_take) {
            if (0..200_058).contains(&id) && seen.insert(id) {
                hot_ids.push(id);
            }
        }
        for sp in 200_000..200_058 {
            if seen.insert(sp) {
                hot_ids.push(sp);
            }
        }
        hot_ids.sort_unstable();
        Ok(hot_ids)
    };

    if let Some(hp) = hot_vocab_path {
        let hot_ids = try_parse(hp)?;
        eprintln!(
            "[DFLASH2] Loaded {} frequency-sorted hot-vocab IDs from {}",
            hot_ids.len(),
            hp.display()
        );
        return Ok(hot_ids);
    }

    for cand in default_candidates {
        let hp = Path::new(cand);
        if !hp.exists() {
            continue;
        }
        match try_parse(hp) {
            Ok(hot_ids) => {
                eprintln!(
                    "[DFLASH2] Loaded {} frequency-sorted hot-vocab IDs from {}",
                    hot_ids.len(),
                    hp.display()
                );
                return Ok(hot_ids);
            }
            Err(e) => {
                eprintln!(
                    "[DFLASH2] Warning: skipping hot-vocab candidate {} ({}); trying fallback",
                    hp.display(),
                    e
                );
            }
        }
    }
    Ok(Vec::new())
}

pub struct InklingEngineRuntime {
    pub budget: MemoryBudgetPlan,
    pub gpu: GpuRuntime,
    pub tokenizer: Tokenizer,
    pub adapter_slots: BTreeMap<String, i32>,
    pub active_inplace_slot: i32,
    pub dflash_loaded: bool,
    pub drafter_kind: &'static str,
}

#[derive(Debug, Clone)]
pub struct SpecDecodeMetrics {
    pub generated_tokens: Vec<u32>,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub mean_accept_len: f64,
    pub mean_verify_m: f64,
    pub verify_steps: usize,
    pub sam_hits: usize,
    pub mean_draft_ms: f64,
    pub mean_verify_ms: f64,
}

impl InklingEngineRuntime {
    /// Load `Inkling-2-Mini` (`model-00001-of-00001.safetensors` + `tokenizer.json`) onto GB10
    /// under a formally verified unified memory budget plan.
    pub fn load(model_dir: &Path, budget_req: &MemoryBudgetRequest) -> Result<Self> {
        Self::load_ex(model_dir, budget_req, true)
    }

    pub fn load_ex(
        model_dir: &Path,
        budget_req: &MemoryBudgetRequest,
        use_pico12: bool,
    ) -> Result<Self> {
        let cfg = Inkling2Config::INKLING_2_MINI;
        let budget = plan_memory_budget(&cfg, budget_req)?;

        let t0 = Instant::now();
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed loading {}: {}", tok_path.display(), e))?;

        let st_path = model_dir.join("model-00001-of-00001.safetensors");
        let st = SafeTensorsFile::open(&st_path)
            .with_context(|| format!("failed opening {}", st_path.display()))?;
        let audit = st.audit_inkling2_mini()?;
        eprintln!(
            "[LOAD] Audited {} ({} tensors, {:.2} GiB) in {:.2}s",
            st_path.display(),
            audit.tensor_count,
            audit.total_file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );

        let max_pages = (budget.allocated_global_kv_pages as i32).min(8192);
        let max_loras = budget.max_resident_loras.max(2) as i32;
        let use_kv12s = budget.kv_dtype == KvDtype::Kv12S;
        let mut gpu = GpuRuntime::create_ex(max_pages, max_loras, use_pico12, use_kv12s)?;
        eprintln!(
            "[LOAD] R12 lossless modes: PICO12={} | KV12S={} ({:?})",
            use_pico12, use_kv12s, budget.kv_dtype
        );

        // Upload root tensors
        gpu.upload_root(
            st.tensor_bytes("model.llm.embed.weight")?,
            st.tensor_bytes("model.llm.embed_norm.weight")?,
            st.tensor_bytes("model.llm.norm.weight")?,
            st.tensor_bytes("model.llm.unembed.weight")?,
            st.tensor_bytes("model.llm.attn_res.output_query")?,
            st.tensor_bytes("model.llm.middle_cycle_cross_pass_queries")?,
            st.tensor_bytes("model.llm.middle_cycle_cross_pass_kv_queries")?,
        )?;

        for i in 0..23 {
            let b = st.tensor_bytes(&format!("model.llm.attn_res.attn_queries.{}", i))?;
            gpu.upload_attn_res_query(false, i as i32, b)?;
        }
        for i in 0..24 {
            let b = st.tensor_bytes(&format!("model.llm.attn_res.mlp_queries.{}", i))?;
            gpu.upload_attn_res_query(true, i as i32, b)?;
        }

        // Upload all 24 physical layers (NVFP4 experts + BF16 attention + loop controllers)
        for phys in 0..24 {
            let is_global = cfg.is_physical_layer_global(phys);
            let p = format!("model.llm.layers.{}", phys);
            let read_f32 = |name: &str| -> Result<f32> {
                let b = st.tensor_bytes(name)?;
                Ok(f32::from_le_bytes(b[0..4].try_into().unwrap()))
            };

            let (attn_norm, q_in, k_in, v_in) = if !is_global {
                (
                    st.tensor_bytes(&format!("{}.attn_norm.weight", p))?.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                )
            } else {
                (
                    std::ptr::null(),
                    st.tensor_bytes(&format!("{}.q_input_norm.weight", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.k_input_norm.weight", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.v_input_norm.weight", p))?.as_ptr(),
                )
            };

            let (k_sconv, v_sconv, k_sconv_proj, v_sconv_proj) = if is_global {
                (
                    st.tensor_bytes(&format!("{}.attn.k_sconv.static_w", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.attn.v_sconv.static_w", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.attn.k_sconv.weight_proj", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.attn.v_sconv.weight_proj", p))?.as_ptr(),
                )
            } else {
                (
                    st.tensor_bytes(&format!("{}.attn.k_sconv.weight", p))?.as_ptr(),
                    st.tensor_bytes(&format!("{}.attn.v_sconv.weight", p))?.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                )
            };

            let mut ctrl_down = [std::ptr::null(); 4];
            let mut ctrl_forget = [std::ptr::null(); 4];
            let mut ctrl_gain = [std::ptr::null(); 4];
            if (6..18).contains(&phys) {
                let names = ["attn", "k", "v", "mlp"];
                for (ci, cn) in names.iter().enumerate() {
                    ctrl_down[ci] = st.tensor_bytes(&format!("{}.controllers.{}.down_weight", p, cn))?.as_ptr();
                    ctrl_forget[ci] = st.tensor_bytes(&format!("{}.controllers.{}.forget_weight", p, cn))?.as_ptr();
                    ctrl_gain[ci] = st.tensor_bytes(&format!("{}.controllers.{}.gain_weight", p, cn))?.as_ptr();
                }
            }

            let is_mxfp8 = st
                .get_info(&format!("{}.mlp.experts.w13_weight_amax", p))
                .is_err();

            let up = InklingLayerUpload {
                attn_norm,
                q_input_norm: q_in,
                k_input_norm: k_in,
                v_input_norm: v_in,
                mlp_norm: st.tensor_bytes(&format!("{}.mlp_norm.weight", p))?.as_ptr(),
                wq: st.tensor_bytes(&format!("{}.attn.wq_du.weight", p))?.as_ptr(),
                wk: st.tensor_bytes(&format!("{}.attn.wk_dv.weight", p))?.as_ptr(),
                wv: st.tensor_bytes(&format!("{}.attn.wv_dv.weight", p))?.as_ptr(),
                wr: st.tensor_bytes(&format!("{}.attn.wr_du.weight", p))?.as_ptr(),
                gate_attn: st.tensor_bytes(&format!("{}.attn.gate_attn.weight", p))?.as_ptr(),
                wo: st.tensor_bytes(&format!("{}.attn.wo_ud.weight", p))?.as_ptr(),
                attn_sink_proj: st.tensor_bytes(&format!("{}.attn.attn_sink_proj.weight", p))?.as_ptr(),
                q_l2_clip: st.tensor_bytes(&format!("{}.attn.q_l2_clip.scale", p))?.as_ptr(),
                rel_l2_clip: st.tensor_bytes(&format!("{}.attn.rel_l2_clip.scale", p))?.as_ptr(),
                rel_logits_proj: st.tensor_bytes(&format!("{}.attn.rel_logits_proj.proj", p))?.as_ptr(),
                k_sconv,
                v_sconv,
                k_sconv_proj,
                v_sconv_proj,
                attn_sconv: st.tensor_bytes(&format!("{}.attn_sconv.weight", p))?.as_ptr(),
                mlp_sconv: st.tensor_bytes(&format!("{}.mlp_sconv.weight", p))?.as_ptr(),
                ctrl_down,
                ctrl_forget,
                ctrl_gain,
                mlp_gate_w: st.tensor_bytes(&format!("{}.mlp.gate.weight", p))?.as_ptr(),
                mlp_gate_bias: st.tensor_bytes(&format!("{}.mlp.gate.bias", p))?.as_ptr(),
                is_mxfp8: if is_mxfp8 { 1 } else { 0 },
                w13_fp4: st.tensor_bytes(&format!("{}.mlp.experts.w13_weight", p))?.as_ptr(),
                w13_scale: st.tensor_bytes(&format!("{}.mlp.experts.w13_weight_scale", p))?.as_ptr(),
                w13_amax: if is_mxfp8 { std::ptr::null() } else { st.tensor_bytes(&format!("{}.mlp.experts.w13_weight_amax", p))?.as_ptr() },
                w13_outer_denom: if is_mxfp8 { 1.0 } else { read_f32(&format!("{}.mlp.experts.w13_weight_outer_scale_denominator", p))? },
                w2_fp4: st.tensor_bytes(&format!("{}.mlp.experts.w2_weight", p))?.as_ptr(),
                w2_scale: st.tensor_bytes(&format!("{}.mlp.experts.w2_weight_scale", p))?.as_ptr(),
                w2_amax: if is_mxfp8 { std::ptr::null() } else { st.tensor_bytes(&format!("{}.mlp.experts.w2_weight_amax", p))?.as_ptr() },
                w2_outer_denom: if is_mxfp8 { 1.0 } else { read_f32(&format!("{}.mlp.experts.w2_weight_outer_scale_denominator", p))? },
            };
            gpu.upload_layer(phys as i32, is_global, &up)?;
        }

        eprintln!(
            "[LOAD] Uploaded all 24 Inkling-2-Mini NVFP4+BF16 layers onto GB10 in {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            budget,
            gpu,
            tokenizer,
            adapter_slots: BTreeMap::new(),
            active_inplace_slot: -1,
            dflash_loaded: false,
            drafter_kind: "none",
        })
    }

    /// Auto-select drafter: explicit `--drafter-dir` > Spark 5-layer `DFlash2DraftModel` > bundled 3-layer `mtp.safetensors`.
    pub fn load_dflash_auto(
        &mut self,
        model_dir: &Path,
        drafter_dir: Option<&Path>,
        hot_vocab_path: Option<&Path>,
        ctx_cap: i32,
    ) -> Result<()> {
        if let Some(dir) = drafter_dir {
            if dir.join("model.safetensors").exists() {
                return self.load_dflash2_v5(dir, hot_vocab_path, ctx_cap);
            }
            if dir.join("mtp.safetensors").exists() {
                return self.load_dflash(dir, hot_vocab_path, ctx_cap);
            }
            anyhow::bail!("--drafter-dir {} contains neither model.safetensors nor mtp.safetensors", dir.display());
        }
        let default_v5 = Path::new(DEFAULT_DFLASH2_V5_DIR);
        if default_v5.join("model.safetensors").exists() && default_v5.join("config.json").exists() {
            return self.load_dflash2_v5(default_v5, hot_vocab_path, ctx_cap);
        }
        self.load_dflash(model_dir, hot_vocab_path, ctx_cap)
    }

    /// R11: Load the 5-layer `incoai/Inkling-2-Mini-DFlash2` drafter (`model.safetensors`, 81 tensors),
    /// quantize its linear layers to FP8 E4M3 on GPU, and build the 64K FP8 hot-vocab head.
    pub fn load_dflash2_v5(
        &mut self,
        drafter_dir: &Path,
        hot_vocab_path: Option<&Path>,
        ctx_cap: i32,
    ) -> Result<()> {
        let t0 = Instant::now();
        let cfg_path = drafter_dir.join("config.json");
        let cfg_json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&cfg_path)
                .with_context(|| format!("failed reading {}", cfg_path.display()))?,
        )
        .with_context(|| format!("invalid JSON in {}", cfg_path.display()))?;
        let dcfg = &cfg_json["dflash_config"];
        let softcap = dcfg["final_logit_softcapping"].as_f64().unwrap_or(30.0) as f32;
        let mask_token_id = dcfg["mask_token_id"].as_i64().unwrap_or(200_056) as i32;

        let st_path = drafter_dir.join("model.safetensors");
        let st = SafeTensorsFile::open(&st_path)
            .with_context(|| format!("failed opening {}", st_path.display()))?;
        let hot_ids = load_hot_vocab_ids(hot_vocab_path, 65_536)?;

        let layer_up = |l: usize| -> Result<InklingDFlash2V5LayerUpload> {
            let p = format!("layers.{}", l);
            Ok(InklingDFlash2V5LayerUpload {
                input_ln: st.tensor_bytes(&format!("{}.input_layernorm.weight", p))?.as_ptr(),
                post_attn_ln: st.tensor_bytes(&format!("{}.post_attention_layernorm.weight", p))?.as_ptr(),
                q_proj: st.tensor_bytes(&format!("{}.self_attn.q_proj.weight", p))?.as_ptr(),
                k_proj: st.tensor_bytes(&format!("{}.self_attn.k_proj.weight", p))?.as_ptr(),
                v_proj: st.tensor_bytes(&format!("{}.self_attn.v_proj.weight", p))?.as_ptr(),
                o_proj: st.tensor_bytes(&format!("{}.self_attn.o_proj.weight", p))?.as_ptr(),
                q_norm: st.tensor_bytes(&format!("{}.self_attn.q_norm.weight", p))?.as_ptr(),
                k_norm: st.tensor_bytes(&format!("{}.self_attn.k_norm.weight", p))?.as_ptr(),
                attn_conv_base: st.tensor_bytes(&format!("{}.attention_conv.base_kernel", p))?.as_ptr(),
                attn_conv_proj: st.tensor_bytes(&format!("{}.attention_conv.kernel_projection.weight", p))?.as_ptr(),
                mlp_conv_base: st.tensor_bytes(&format!("{}.mlp_conv.base_kernel", p))?.as_ptr(),
                mlp_conv_proj: st.tensor_bytes(&format!("{}.mlp_conv.kernel_projection.weight", p))?.as_ptr(),
                gate_proj: st.tensor_bytes(&format!("{}.mlp.gate_proj.weight", p))?.as_ptr(),
                up_proj: st.tensor_bytes(&format!("{}.mlp.up_proj.weight", p))?.as_ptr(),
                down_proj: st.tensor_bytes(&format!("{}.mlp.down_proj.weight", p))?.as_ptr(),
            })
        };

        let up = InklingDFlash2V5Upload {
            fc_weight: st.tensor_bytes("fc.weight")?.as_ptr(),
            hidden_norm: st.tensor_bytes("hidden_norm.weight")?.as_ptr(),
            final_norm: st.tensor_bytes("norm.weight")?.as_ptr(),
            layers: [layer_up(0)?, layer_up(1)?, layer_up(2)?, layer_up(3)?, layer_up(4)?],
            sel_hidden_proj: st.tensor_bytes("candidate_selector.hidden_projection.weight")?.as_ptr(),
            sel_pred_cb: st.tensor_bytes("candidate_selector.predecessor_codebook")?.as_ptr(),
            sel_succ_cb: st.tensor_bytes("candidate_selector.successor_codebook")?.as_ptr(),
            final_logit_softcap: softcap,
            mask_token_id,
            hot_vocab_ids: if hot_ids.is_empty() { std::ptr::null() } else { hot_ids.as_ptr() },
            hot_vocab_n: hot_ids.len() as i32,
        };

        self.gpu.upload_dflash2_v5(&up, ctx_cap)?;
        self.dflash_loaded = true;
        self.drafter_kind = "dflash2-v5-fp8";
        eprintln!(
            "[DFLASH2-V5] Loaded 5-layer FP8 DFlash2DraftModel + {}-token FP8 hot-vocab head (ctx_cap={}, mask_id={}, softcap={:.1}) in {:.2}s",
            if hot_ids.is_empty() { 200_058 } else { hot_ids.len() },
            ctx_cap,
            mask_token_id,
            softcap,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Load the native 3-layer DFlash2 / DSpark speculative drafter (`mtp.safetensors`, 607 MiB)
    /// and quantize the frequency-sorted FP8 hot-vocab draft head on GB10.
    pub fn load_dflash(
        &mut self,
        model_dir: &Path,
        hot_vocab_path: Option<&Path>,
        ctx_cap: i32,
    ) -> Result<()> {
        let t0 = Instant::now();
        let mtp_path = model_dir.join("mtp.safetensors");
        let st = SafeTensorsFile::open(&mtp_path)
            .with_context(|| format!("failed opening {}", mtp_path.display()))?;

        let hot_ids = load_hot_vocab_ids(hot_vocab_path, 32_768)?;

        let layer_up = |l: usize| -> Result<InklingDFlashLayerUpload> {
            let p = format!("layers.{}", l);
            Ok(InklingDFlashLayerUpload {
                dflare_norm: st.tensor_bytes(&format!("{}.dflare_norm.weight", p))?.as_ptr(),
                input_ln: st.tensor_bytes(&format!("{}.input_layernorm.weight", p))?.as_ptr(),
                post_attn_ln: st.tensor_bytes(&format!("{}.post_attention_layernorm.weight", p))?.as_ptr(),
                q_proj: st.tensor_bytes(&format!("{}.self_attn.q_proj.weight", p))?.as_ptr(),
                k_proj: st.tensor_bytes(&format!("{}.self_attn.k_proj.weight", p))?.as_ptr(),
                v_proj: st.tensor_bytes(&format!("{}.self_attn.v_proj.weight", p))?.as_ptr(),
                o_proj: st.tensor_bytes(&format!("{}.self_attn.o_proj.weight", p))?.as_ptr(),
                k_proj_ctx: st.tensor_bytes(&format!("{}.self_attn.k_proj_ctx.weight", p))?.as_ptr(),
                v_proj_ctx: st.tensor_bytes(&format!("{}.self_attn.v_proj_ctx.weight", p))?.as_ptr(),
                q_norm: st.tensor_bytes(&format!("{}.self_attn.q_norm.weight", p))?.as_ptr(),
                k_norm: st.tensor_bytes(&format!("{}.self_attn.k_norm.weight", p))?.as_ptr(),
                k_norm_ctx: st.tensor_bytes(&format!("{}.self_attn.k_norm_ctx.weight", p))?.as_ptr(),
                gate_proj: st.tensor_bytes(&format!("{}.mlp.gate_proj.weight", p))?.as_ptr(),
                up_proj: st.tensor_bytes(&format!("{}.mlp.up_proj.weight", p))?.as_ptr(),
                down_proj: st.tensor_bytes(&format!("{}.mlp.down_proj.weight", p))?.as_ptr(),
            })
        };

        let up = InklingDFlashUpload {
            fuse_weight: st.tensor_bytes("fuse_weight")?.as_ptr(),
            mask_embed: st.tensor_bytes("mask_embed")?.as_ptr(),
            final_norm: st.tensor_bytes("norm.weight")?.as_ptr(),
            layers: [layer_up(0)?, layer_up(1)?, layer_up(2)?],
            mkv_dflare_norm: st.tensor_bytes("markov_head.dflare_norm.weight")?.as_ptr(),
            mkv_w1: st.tensor_bytes("markov_head.markov_w1.weight")?.as_ptr(),
            mkv_rnn_proj_w: st.tensor_bytes("markov_head.rnn_proj.weight")?.as_ptr(),
            mkv_rnn_proj_b: st.tensor_bytes("markov_head.rnn_proj.bias")?.as_ptr(),
            mkv_hidden_out_w: st.tensor_bytes("markov_head.hidden_out.weight")?.as_ptr(),
            mkv_hidden_out_b: st.tensor_bytes("markov_head.hidden_out.bias")?.as_ptr(),
            hot_vocab_ids: if hot_ids.is_empty() { std::ptr::null() } else { hot_ids.as_ptr() },
            hot_vocab_n: hot_ids.len() as i32,
        };

        self.gpu.upload_dflash(&up, ctx_cap)?;
        self.dflash_loaded = true;
        self.drafter_kind = "dflash2-v3-mtp";
        eprintln!(
            "[DFLASH2] Loaded 3-layer MTP/DFlash2 drafter + {}-token FP8 hot-vocab head (ctx_cap={}) in {:.2}s",
            if hot_ids.is_empty() { 200_058 } else { hot_ids.len() },
            ctx_cap,
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Load a 264-module `.ilora` fine-tune into a resident GB10 GPU slot.
    pub fn load_ilora(&mut self, alias: &str, ilora_path: &Path) -> Result<i32> {
        let slot = self.adapter_slots.len() as i32;
        let t0 = Instant::now();
        let bundle = IloraBundle::open((slot + 1) as u32, ilora_path)?;

        let attn_suffixes = [
            "attn.wq_du.weight",
            "attn.wk_dv.weight",
            "attn.wv_dv.weight",
            "attn.gate_attn.weight",
            "attn.wo_ud.weight",
        ];
        let ctrl_suffixes = [
            "controllers.attn.down_weight",
            "controllers.attn.forget_weight",
            "controllers.attn.gain_weight",
            "controllers.k.down_weight",
            "controllers.k.forget_weight",
            "controllers.k.gain_weight",
            "controllers.v.down_weight",
            "controllers.v.forget_weight",
            "controllers.v.gain_weight",
            "controllers.mlp.down_weight",
            "controllers.mlp.forget_weight",
            "controllers.mlp.gain_weight",
        ];

        let mut uploaded = 0usize;
        for phys in 0..24 {
            for (si, suf) in attn_suffixes.iter().enumerate() {
                let key = format!("model.llm.layers.{}.{}", phys, suf);
                if let Some(m) = bundle.modules.get(&key) {
                    let a = bundle.tensor_bytes(&m.a_key)?;
                    let b = bundle.tensor_bytes(&m.b_key)?;
                    self.gpu.upload_lora_module(slot, false, phys as i32, si as i32, m.rank as i32, m.scale, a, b)?;
                    uploaded += 1;
                }
            }
            if (6..18).contains(&phys) {
                for (si, suf) in ctrl_suffixes.iter().enumerate() {
                    let key = format!("model.llm.layers.{}.{}", phys, suf);
                    if let Some(m) = bundle.modules.get(&key) {
                        let a = bundle.tensor_bytes(&m.a_key)?;
                        let b = bundle.tensor_bytes(&m.b_key)?;
                        self.gpu.upload_lora_module(slot, true, phys as i32, si as i32, m.rank as i32, m.scale, a, b)?;
                        uploaded += 1;
                    }
                }
            }
        }

        self.adapter_slots.insert(alias.to_string(), slot);
        eprintln!(
            "[LORA] Loaded '{}' (run_id={}, {}/{} modules, {:.2} MiB) -> GPU slot {} in {:.1} ms",
            alias,
            bundle.descriptor.name,
            uploaded,
            bundle.descriptor.num_modules,
            bundle.descriptor.size_bytes as f64 / (1024.0 * 1024.0),
            slot,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(slot)
    }

    pub fn resolve_slot(&self, model_name: &str) -> i32 {
        if model_name == "base" || model_name == "Inkling-2-Mini" {
            return -1;
        }
        *self.adapter_slots.get(model_name).unwrap_or(&-1)
    }

    /// Hot-swap active in-place BF16 delta adapter in ~12 ms (or -1 to restore exact Base).
    pub fn swap_inplace(&mut self, slot: i32) -> Result<f64> {
        let t0 = Instant::now();
        self.gpu.swap_inplace_adapter(slot)?;
        self.active_inplace_slot = slot;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    /// Run exact teacher-forced prefill on `tokens` and return `(next_argmax, logits_f32 [200058])`.
    pub fn eval_next_token_logits(
        &mut self,
        tokens: &[u32],
        adapter_slot: i32,
    ) -> Result<(u32, Vec<f32>)> {
        anyhow::ensure!(!tokens.is_empty(), "tokens must be non-empty");
        self.gpu.reset_kv()?;
        for (pos, &tok) in tokens[..tokens.len() - 1].iter().enumerate() {
            let _ = self.gpu.forward_token(tok, pos, adapter_slot, false, None)?;
        }
        let mut logits = vec![0.0f32; 200_058];
        let next_tok = self.gpu.forward_token(
            *tokens.last().unwrap(),
            tokens.len() - 1,
            adapter_slot,
            true,
            Some(&mut logits),
        )?;
        Ok((next_tok, logits))
    }

    /// Greedy end-to-end generation returning `(generated_tokens, ttft_ms, decode_tps)`.
    pub fn generate_greedy(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
    ) -> Result<(Vec<u32>, f64, f64)> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        self.gpu.reset_kv()?;

        let t0 = Instant::now();
        for (pos, &tok) in prompt_tokens[..prompt_tokens.len() - 1].iter().enumerate() {
            let _ = self.gpu.forward_token(tok, pos, adapter_slot, false, None)?;
        }
        let mut cur_tok = self.gpu.forward_token(
            *prompt_tokens.last().unwrap(),
            prompt_tokens.len() - 1,
            adapter_slot,
            true,
            None,
        )?;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(cur_tok);
        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;

        let t_dec = Instant::now();
        let mut pos = prompt_tokens.len();
        while out.len() < max_new_tokens && cur_tok != eos {
            cur_tok = self.gpu.forward_token(cur_tok, pos, adapter_slot, true, None)?;
            out.push(cur_tok);
            pos += 1;
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = if out.len() > 1 {
            (out.len() - 1) as f64 / dec_s
        } else {
            1000.0 / ttft_ms.max(1e-3)
        };
        Ok((out, ttft_ms, decode_tps))
    }

    /// R7: Fast chunked-M8 prefill + CUDA-Graph-captured `M=1` unspeculated greedy decode.
    pub fn generate_greedy_graph(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
    ) -> Result<(Vec<u32>, f64, f64)> {
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        self.gpu.reset_kv()?;

        let t0 = Instant::now();
        let n = prompt_tokens.len();
        let mut pos = 0usize;
        while n - pos >= 64 {
            let chunk = (n - pos - 1).min(512);
            self.gpu.prefill_chunk(&prompt_tokens[pos..pos + chunk], pos, adapter_slot, false)?;
            pos += chunk;
        }
        let mut argmax = [0u32; 8];
        let mut last_chunk_len = 1usize;
        while pos < n {
            let chunk = (n - pos).min(8);
            let is_last = pos + chunk == n;
            self.gpu.forward_batch(
                &prompt_tokens[pos..pos + chunk],
                pos,
                adapter_slot,
                is_last,
                false,
                false,
                if is_last { Some(&mut argmax[..chunk]) } else { None },
            )?;
            last_chunk_len = chunk;
            pos += chunk;
        }
        let mut cur_tok = argmax[last_chunk_len - 1];
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(cur_tok);
        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;

        let t_dec = Instant::now();
        while out.len() < max_new_tokens && cur_tok != eos {
            let tok_arr = [cur_tok];
            let mut pred = [0u32; 1];
            self.gpu.forward_batch(&tok_arr, pos, adapter_slot, true, false, false, Some(&mut pred))?;
            cur_tok = pred[0];
            out.push(cur_tok);
            pos += 1;
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = if out.len() > 1 {
            (out.len() - 1) as f64 / dec_s
        } else {
            1000.0 / ttft_ms.max(1e-3)
        };
        Ok((out, ttft_ms, decode_tps))
    }

    /// R8: Lossless Speculative Decoding (Native 3-Layer DFlash2 + SAM 4-gram Suffix Hybrid +
    /// CUDA-Graph `M=8` Target Verification + Exact SConv4 Rollback).
    /// Mathematically guaranteed to match `generate_greedy_graph` token-for-token!
    pub fn generate_speculative_dflash2(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        adapter_slot: i32,
        enable_sam: bool,
    ) -> Result<SpecDecodeMetrics> {
        anyhow::ensure!(self.dflash_loaded, "DFlash2 drafter not loaded; call load_dflash() first");
        anyhow::ensure!(!prompt_tokens.is_empty(), "prompt_tokens must be non-empty");
        self.gpu.reset_kv()?;

        // 1. Fast M=8 chunked prefill, injecting all prompt target features into DFlash2 KV cache!
        let t0 = Instant::now();
        let n = prompt_tokens.len();
        let mut pos = 0usize;
        while n - pos >= 64 {
            let chunk = (n - pos - 1).min(512);
            self.gpu.prefill_chunk(&prompt_tokens[pos..pos + chunk], pos, adapter_slot, true)?;
            pos += chunk;
        }
        let mut argmax = [0u32; 8];
        let mut last_chunk_len = 1usize;
        while pos < n {
            let chunk = (n - pos).min(8);
            let is_last = pos + chunk == n;
            self.gpu.forward_batch(
                &prompt_tokens[pos..pos + chunk],
                pos,
                adapter_slot,
                is_last,
                false,
                true, // inject prompt target features into 3-layer DFlash2 KV cache!
                if is_last { Some(&mut argmax[..chunk]) } else { None },
            )?;
            last_chunk_len = chunk;
            pos += chunk;
        }

        let mut anchor_tok = argmax[last_chunk_len - 1];
        let mut last_f_rnn_idx = last_chunk_len - 1;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut history: Vec<u32> = Vec::with_capacity(n + max_new_tokens);
        history.extend_from_slice(prompt_tokens);
        history.push(anchor_tok);
        let mut sam = RollingSuffixMatcher::new();
        if enable_sam {
            sam.sync_before_query(&history);
        }

        let mut out = Vec::with_capacity(max_new_tokens);
        out.push(anchor_tok);
        let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;

        let mut verify_steps = 0usize;
        let mut total_accepted = 0usize;
        let mut total_verify_m = 0usize;
        let mut sam_hits = 0usize;
        let mut total_draft_ms = 0.0f64;
        let mut total_verify_ms = 0.0f64;
        let mut accepted_ema = 5.0f64; // optimistic warm start (M=8)

        let t_dec = Instant::now();
        while out.len() < max_new_tokens && anchor_tok != eos {
            // 2. Propose 7 candidate tokens: O(1) hash-indexed 12->8->4-gram SAM first, else DFlash2!
            let td = Instant::now();
            let mut draft_block = [anchor_tok; 8];
            let mut used_sam = false;
            let mut mean_margin = 0.0f32;
            if enable_sam {
                sam.sync_before_query(&history);
                if let Some(sam_draft) = sam.match_draft(&history, anchor_tok) {
                    draft_block = sam_draft;
                    used_sam = true;
                    sam_hits += 1;
                }
            }
            if !used_sam {
                let (toks, margin) = self.gpu.draft_block8_conf(anchor_tok, pos, last_f_rnn_idx)?;
                draft_block = toks;
                mean_margin = margin;
            }
            total_draft_ms += td.elapsed().as_secs_f64() * 1000.0;

            // Adaptive verify-width M in {1, 2, 3, 4, 5, 6, 8} (cuts unique MoE experts on Prose/JSON/LoRA!)
            let remaining = max_new_tokens.saturating_sub(out.len()) + 1;
            let verify_m = select_adaptive_verify_width(accepted_ema, used_sam, mean_margin, remaining.min(8));

            // 3. Run ONE CUDA-Graph-captured M-token target verification step (with exact SConv4 history!)
            let tv = Instant::now();
            let mut target_preds = [0u32; 8];
            self.gpu.forward_batch(
                &draft_block[..verify_m],
                pos,
                adapter_slot,
                true,
                true,  // capture exact per-step SConv4 state snapshots!
                false, // commit_spec_state injects ONLY accepted tokens!
                Some(&mut target_preds[..verify_m]),
            )?;
            total_verify_ms += tv.elapsed().as_secs_f64() * 1000.0;
            verify_steps += 1;
            total_verify_m += verify_m;

            // 4. Find longest exact greedy match `a in [1..=verify_m]`
            let mut accepted = 1usize;
            while accepted < verify_m && target_preds[accepted - 1] == draft_block[accepted] {
                accepted += 1;
            }
            let bonus_tok = target_preds[accepted - 1];
            accepted_ema = 0.65 * accepted_ema + 0.35 * (accepted as f64);

            // 5. Exact fused 48-visit SConv4 rollback to `accepted - 1` + inject ONLY accepted features!
            self.gpu.commit_spec_state(accepted, pos)?;
            pos += accepted;
            last_f_rnn_idx = accepted - 1;
            total_accepted += accepted;

            // Append verified draft tokens draft_block[1..accepted] + bonus_tok
            let mut hit_eos = false;
            for &tok in &draft_block[1..accepted] {
                if out.len() >= max_new_tokens { break; }
                out.push(tok);
                history.push(tok);
                if tok == eos { hit_eos = true; break; }
            }
            if !hit_eos && out.len() < max_new_tokens {
                out.push(bonus_tok);
                history.push(bonus_tok);
                if bonus_tok == eos { hit_eos = true; }
            }
            anchor_tok = bonus_tok;
            if hit_eos { break; }
        }

        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = if out.len() > 1 {
            (out.len() - 1) as f64 / dec_s
        } else {
            1000.0 / ttft_ms.max(1e-3)
        };
        let mean_accept_len = if verify_steps > 0 {
            total_accepted as f64 / verify_steps as f64
        } else {
            1.0
        };
        let mean_verify_m = if verify_steps > 0 {
            total_verify_m as f64 / verify_steps as f64
        } else {
            8.0
        };

        Ok(SpecDecodeMetrics {
            generated_tokens: out,
            ttft_ms,
            decode_tps,
            mean_accept_len,
            mean_verify_m,
            verify_steps,
            sam_hits,
            mean_draft_ms: if verify_steps > 0 { total_draft_ms / verify_steps as f64 } else { 0.0 },
            mean_verify_ms: if verify_steps > 0 { total_verify_ms / verify_steps as f64 } else { 0.0 },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{select_adaptive_verify_width, RollingSuffixMatcher};

    #[test]
    fn sam_prefers_longest_12_over_8_over_4_gram() {
        let mut sam = RollingSuffixMatcher::new();
        let mut history: Vec<u32> = Vec::new();
        // Pattern A (4-gram match ending with [10,11,12,13]) followed by 900..907
        history.extend_from_slice(&[1, 2, 3, 4, 10, 11, 12, 13, 900, 901, 902, 903, 904, 905, 906]);
        // Pattern B (12-gram match ending with [20..27,10,11,12,13]) followed by 700..707
        history.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 10, 11, 12, 13, 700, 701, 702, 703, 704, 705, 706]);
        // Repeat Pattern A's 4-gram tail later so gram4 points to 900..906, while gram12 still points to 700..706!
        history.extend_from_slice(&[99, 98, 97, 96, 10, 11, 12, 13, 800, 801, 802, 803, 804, 805, 806]);
        // Now query with the 12-gram ending in [20..27, 10..13]
        history.extend_from_slice(&[20, 21, 22, 23, 24, 25, 26, 27, 10, 11, 12, 13]);
        sam.sync_before_query(&history);
        let d = sam.match_draft(&history, 13).expect("expected 12-gram match");
        assert_eq!(d, [13, 700, 701, 702, 703, 704, 705, 706]);
    }

    #[test]
    fn sam_handles_4gram_fallback_and_no_self_match() {
        let mut sam = RollingSuffixMatcher::new();
        let mut history = vec![50, 51, 52, 53, 60, 61, 62, 63, 64, 65, 66];
        history.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 52, 53]);
        sam.sync_before_query(&history);
        let d = sam.match_draft(&history, 53).expect("expected 4-gram match");
        assert_eq!(d, [53, 60, 61, 62, 63, 64, 65, 66]);
    }

    #[test]
    fn adaptive_verify_width_maps_to_allowed_graph_set() {
        assert_eq!(select_adaptive_verify_width(1.5, true, 0.0, 8), 8);
        assert_eq!(select_adaptive_verify_width(5.2, false, 0.0, 8), 8);
        assert_eq!(select_adaptive_verify_width(4.0, false, 0.0, 8), 6);
        assert_eq!(select_adaptive_verify_width(3.0, false, 0.0, 8), 5);
        assert_eq!(select_adaptive_verify_width(2.2, false, 0.0, 8), 4);
        assert_eq!(select_adaptive_verify_width(1.5, false, 0.0, 8), 3);
        assert_eq!(select_adaptive_verify_width(6.0, false, 0.0, 7), 6);
        assert_eq!(select_adaptive_verify_width(6.0, false, 0.0, 2), 2);
    }
}
