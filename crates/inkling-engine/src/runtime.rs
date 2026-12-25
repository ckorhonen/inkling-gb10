//! End-to-End 48-Visit `Inkling-2-Mini` (`inkling2_loop`) Runtime Loader + Multi-LoRA Execution.

use anyhow::{Context, Result};
use inkling_core::budget::{plan_memory_budget, MemoryBudgetPlan, MemoryBudgetRequest};
use inkling_core::config::Inkling2Config;
use inkling_cuda::{GpuRuntime, InklingLayerUpload};
use inkling_weights::lora_loader::IloraBundle;
use inkling_weights::safetensors::SafeTensorsFile;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct InklingEngineRuntime {
    pub budget: MemoryBudgetPlan,
    pub gpu: GpuRuntime,
    pub tokenizer: Tokenizer,
    pub adapter_slots: BTreeMap<String, i32>,
    pub active_inplace_slot: i32,
}

impl InklingEngineRuntime {
    /// Load `Inkling-2-Mini` (`model-00001-of-00001.safetensors` + `tokenizer.json`) onto GB10
    /// under a formally verified unified memory budget plan.
    pub fn load(model_dir: &Path, budget_req: &MemoryBudgetRequest) -> Result<Self> {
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
        let mut gpu = GpuRuntime::create(max_pages, max_loras)?;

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
        })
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
}
