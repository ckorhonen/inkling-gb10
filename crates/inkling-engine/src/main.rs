//! CLI entrypoint for `inkling-gb10` (NVIDIA DGX Spark GB10 `sm_121a` Inkling-2-Mini Engine).

mod anthropic;
mod online_budget;
mod runtime;
mod scheduler;
mod server;
mod suffix_automaton;
mod vision;

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};
use inkling_core::budget::{plan_memory_budget, KvDtype, MemoryBudgetRequest};
use inkling_core::config::{HardwareSpec, Inkling2Config};
use inkling_core::smt_export::{all_theorems, export_all_theorems};
use inkling_core::template::{render_chat_template, ChatMessage, ReasoningEffort};
use inkling_weights::lora_loader::IloraBundle;
use inkling_weights::safetensors::SafeTensorsFile;
use runtime::InklingEngineRuntime;
use std::path::PathBuf;
use std::process::Command;

#[derive(Parser)]
#[command(
    name = "inkling-gb10",
    about = "Custom Rust + sm_121a CUDA Inference Engine for Inkling-2-Mini on NVIDIA DGX Spark (GB10)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliKvDtype {
    Bf16,
    Fp8,
    Kv12s,
}

#[derive(Subcommand)]
enum Commands {
    /// Plan & verify a custom GB10 121 GiB unified memory budget split.
    BudgetPlan {
        #[arg(long, default_value_t = 121)]
        total_gib: u64,
        #[arg(long, default_value_t = 12)]
        os_headroom_gib: u64,
        #[arg(long, default_value_t = 16)]
        resident_loras: u32,
        #[arg(long, default_value_t = 1_048_576)]
        min_context: u64,
        #[arg(long)]
        max_context: Option<u64>,
        #[arg(long, default_value_t = 32)]
        max_seqs: u32,
        #[arg(long, value_enum, default_value_t = CliKvDtype::Bf16)]
        kv_dtype: CliKvDtype,
        #[arg(long, default_value_t = true)]
        drafter: bool,
        #[arg(long, default_value_t = false)]
        vision: bool,
    },
    /// Export and formally verify all SMT-LIB2 engine safety theorems with Z3.
    VerifySmt {
        #[arg(long, default_value = "verification/smt")]
        out_dir: PathBuf,
        /// Only export the registry when an external runner handles Z3 and timeouts.
        #[arg(long)]
        export_only: bool,
    },
    /// Audit an Inkling-2-Mini base checkpoint (`model-00001-of-00001.safetensors`).
    AuditBase {
        #[arg(long)]
        safetensors: PathBuf,
    },
    /// Inspect and verify a zero-copy `.ilora` Multi-LoRA adapter bundle (264 ToggleLoRALinear modules).
    InspectLora {
        #[arg(long)]
        ilora: PathBuf,
    },
    /// Render a chat-template JSON payload (for byte-for-byte parity testing against validate_markers.py).
    RenderTemplate {
        #[arg(long)]
        input_json: PathBuf,
    },
    /// Run custom sm_121a CUDA kernel roofline & hill-climb microbenchmarks on GB10.
    BenchKernels {
        #[arg(long, default_value_t = 5)]
        warmup: i32,
        #[arg(long, default_value_t = 25)]
        iters: i32,
        #[arg(long, default_value_t = true)]
        include_1m_kv: bool,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
    /// Run real end-to-end 48-visit Inkling-2-Mini forward pass & dump logits for HF verification.
    VerifyLogits {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long = "adapter", value_name = "ALIAS=PATH")]
        adapters: Vec<String>,
        #[arg(long, default_value = "Compute 17 * 23 and return only the integer.")]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_new_tokens: usize,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
    /// Launch the SparkModelBench Protocol-5 / OpenAI-compatible Multi-LoRA HTTP/SSE server on DGX Spark GB10.
    Serve {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        drafter_dir: Option<PathBuf>,
        #[arg(long)]
        hot_vocab: Option<PathBuf>,
        #[arg(long = "adapter", value_name = "ALIAS=PATH")]
        adapters: Vec<String>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long = "max-seq-len", alias = "min-context", default_value_t = 262_144)]
        max_seq_len: u64,
        #[arg(long, default_value_t = 16)]
        resident_loras: u32,
        #[arg(long, default_value_t = 8)]
        max_concurrent_seqs: u32,
        #[arg(long, value_enum, default_value_t = CliKvDtype::Kv12s)]
        kv_dtype: CliKvDtype,
        #[arg(long, default_value_t = false)]
        ddtree: bool,
        #[arg(long, default_value_t = false)]
        no_pico12: bool,
    },
    /// Phase B: Verify exact token-for-token parity and benchmark true parallel heterogeneous Multi-LoRA
    /// batches (base + tyche + code-review simultaneously) at C=1,2,3,4,8 on GB10.
    BenchParallelLora {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long = "adapter", value_name = "ALIAS=PATH")]
        adapters: Vec<String>,
        #[arg(long, default_value_t = 64)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 8)]
        max_concurrent_seqs: u32,
        #[arg(long = "max-seq-len", default_value_t = 262_144)]
        max_seq_len: u64,
        #[arg(long, value_enum, default_value_t = CliKvDtype::Kv12s)]
        kv_dtype: CliKvDtype,
        #[arg(long, default_value_t = false)]
        no_pico12: bool,
        /// R222: Verify & benchmark ragged multi-seq linear speculative decoding (C=1..8, mixed LoRA & K_i, forced rollback)
        #[arg(long, default_value_t = false)]
        spec: bool,
        #[arg(long)]
        drafter_dir: Option<PathBuf>,
        #[arg(long)]
        hot_vocab: Option<PathBuf>,
    },
    /// Apples-to-apples R10+R11+R12 benchmark vs cfkydev SGLang (Code/Math/JSON/Prose, M=1 CUDA Graph vs
    /// adaptive DFlash2+SAM, strict greedy parity check, Base + tyche + code-review Multi-LoRA & swap).
    BenchSglangParity {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        drafter_dir: Option<PathBuf>,
        #[arg(long)]
        hot_vocab: Option<PathBuf>,
        #[arg(long = "adapter", value_name = "ALIAS=PATH")]
        adapters: Vec<String>,
        #[arg(long, default_value = "none")]
        reasoning_effort: String,
        #[arg(long, default_value_t = 192)]
        max_new_tokens: usize,
        #[arg(long, value_enum, default_value_t = CliKvDtype::Bf16)]
        kv_dtype: CliKvDtype,
        /// Disable lossless 12-bit PICO12 dense attention weight packing (for A/B parity & timing).
        #[arg(long, default_value_t = false)]
        no_pico12: bool,
        /// Enable R16 DDTree dynamic best-first draft tree verification (for A/B benchmarking).
        #[arg(long, default_value_t = false)]
        ddtree: bool,
        /// Optional comma-separated context lengths (e.g. "8192,32768,131072,262144") for
        /// long-context needle-in-haystack prefill/TTFT/decode/parity ladder benchmarking.
        #[arg(long)]
        context_ladder: Option<String>,
        #[arg(long)]
        json_out: Option<PathBuf>,
    },
}

fn find_first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    a.iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .or_else(|| if a.len() != b.len() { Some(a.len().min(b.len())) } else { None })
}

fn build_needle_haystack_prompt(target_tokens: usize, needle_code: &str, tok: &tokenizers::Tokenizer) -> String {
    let chunk = "2026-12-25T18:00:00Z INFO service=gateway worker=04 latency_ms=12.4 status=200 path=/v1/chat/completions cache_hit=true\n";
    let chunk_toks = tok
        .encode(chunk, false)
        .map(|e| e.get_ids().len())
        .unwrap_or(28)
        .max(1);
    let question = format!(
        "\nQuestion: What is the exact CRITICAL_NEEDLE_CODE embedded in the logs above? Reply with ONLY the code."
    );
    let reserve = tok
        .encode(question.as_str(), false)
        .map(|e| e.get_ids().len())
        .unwrap_or(24)
        + 48;
    let body_budget = target_tokens.saturating_sub(reserve);
    let n_chunks = (body_budget / chunk_toks).max(2);
    let needle_pos = n_chunks / 3;

    let mut s = String::with_capacity(n_chunks * chunk.len() + 256);
    s.push_str("Analyze the following observability log trace carefully:\n");
    for i in 0..n_chunks {
        if i == needle_pos {
            s.push_str(&format!(
                "2026-12-25T18:00:01Z WARN service=vault event=audit CRITICAL_NEEDLE_CODE={} verified=true\n",
                needle_code
            ));
        } else {
            s.push_str(chunk);
        }
    }
    s.push_str(&question);
    s
}

fn gib(b: u64) -> f64 {
    (b as f64) / (1024.0 * 1024.0 * 1024.0)
}

fn mib(b: u64) -> f64 {
    (b as f64) / (1024.0 * 1024.0)
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::BudgetPlan {
            total_gib,
            os_headroom_gib,
            resident_loras,
            min_context,
            max_context,
            max_seqs,
            kv_dtype,
            drafter,
            vision,
        } => {
            let req = MemoryBudgetRequest {
                total_unified_bytes: total_gib * 1024 * 1024 * 1024,
                os_headroom_bytes: os_headroom_gib * 1024 * 1024 * 1024,
                max_resident_loras: resident_loras,
                bytes_per_lora: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
                min_global_kv_tokens: min_context,
                max_global_kv_tokens: max_context,
                max_concurrent_seqs: max_seqs,
                kv_dtype: match kv_dtype {
                    CliKvDtype::Bf16 => KvDtype::Bf16,
                    CliKvDtype::Fp8 => KvDtype::Fp8E4M3,
                    CliKvDtype::Kv12s => KvDtype::Kv12S,
                },
                page_size: 128,
                enable_drafter: drafter,
                enable_vision: vision,
                workspace_bytes: 4 * 1024 * 1024 * 1024,
            };
            let plan = plan_memory_budget(&Inkling2Config::INKLING_2_MINI, &req)?;
            println!("=== GB10 Unified Memory Budget Plan (sm_121a, {} GiB) ===", total_gib);
            println!("  Usable ceiling   : {:7.2} GiB (OS headroom: {} GiB)", gib(plan.usable_ceiling_bytes), os_headroom_gib);
            println!("  Base LLM weights : {:7.2} GiB (NVFP4 MoE + BF16 Attn/Ctrl/Embed)", gib(plan.base_model_bytes));
            println!("  Vision weights   : {:7.2} GiB", gib(plan.vision_bytes));
            println!("  MTP/DFlash2 draft: {:7.2} GiB", gib(plan.drafter_bytes));
            println!("  Workspace/Graphs : {:7.2} GiB", gib(plan.workspace_bytes));
            println!("  Multi-LoRA pool  : {:7.2} GiB ({} resident fine-tunes x 87.5 MiB)", gib(plan.lora_pool_bytes), plan.max_resident_loras);
            println!("  SWA-1024 (40 vis): {:7.2} GiB ({} concurrent seqs)", gib(plan.swa_kv_bytes), plan.max_concurrent_seqs);
            println!("  SConv4 (48 vis)  : {:7.2} GiB", gib(plan.sconv_state_bytes));
            println!(
                "  Global KV (8 vis): {:7.2} GiB ({} tokens / {} pages @ {} KiB/tok, {:?})",
                gib(plan.global_kv_bytes),
                plan.allocated_global_kv_tokens,
                plan.allocated_global_kv_pages,
                plan.bytes_per_global_kv_token / 1024,
                plan.kv_dtype
            );
            println!("  TOTAL ALLOCATED  : {:7.2} GiB | Safety margin: {:.2} GiB", gib(plan.total_allocated_bytes), gib(plan.unallocated_margin_bytes));
            println!("{}", serde_json::to_string_pretty(&plan)?);
        }
        Commands::VerifySmt { out_dir, export_only } => {
            let paths = export_all_theorems(&out_dir)?;
            if export_only {
                println!("Exported {} SMT files without running Z3.", paths.len());
                return Ok(());
            }
            let theorems = all_theorems();
            println!("Running Z3 SMT formal verification over {} engine invariants:", theorems.len());
            for (th, path) in theorems.iter().zip(paths.iter()) {
                let out = Command::new("z3")
                    .arg(path)
                    .output()
                    .context("failed to run z3 — is z3 installed in PATH?")?;
                let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                let lines: Vec<&str> = stdout.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
                if !out.status.success()
                    || !stderr.is_empty()
                    || lines.len() != th.expected_queries
                    || !lines.iter().all(|&l| l == "unsat")
                {
                    anyhow::bail!(
                        "SMT proof FAILED for {}: expected {}x unsat, got {} (stdout={}, stderr={})",
                        th.name,
                        th.expected_queries,
                        lines.len(),
                        stdout,
                        stderr
                    );
                }
                println!("  [PROVED QED / {}x unsat] {} ({})", th.expected_queries, th.name, path.display());
            }
            println!("All {} formal invariants mathematically proved by Z3.", theorems.len());
        }
        Commands::AuditBase { safetensors } => {
            let st = SafeTensorsFile::open(&safetensors)?;
            let audit = st.audit_inkling2_mini()?;
            println!("=== Inkling-2-Mini Checkpoint Audit ({}) ===", safetensors.display());
            println!("  Tensors     : {}", audit.tensor_count);
            println!("  File size   : {:.2} GiB", gib(audit.total_file_bytes));
            println!("  MoE NVFP4   : {:.2} MiB", mib(audit.moe_bytes));
            println!("  Attention   : {:.2} MiB", mib(audit.attn_bytes));
            println!("  Loop Ctrl   : {:.2} MiB", mib(audit.ctrl_bytes));
            println!("  Vision      : {:.2} MiB", mib(audit.vision_bytes));
            println!("  Other LLM   : {:.2} MiB", mib(audit.other_bytes));
        }
        Commands::InspectLora { ilora } => {
            let bundle = IloraBundle::open(1, &ilora)?;
            println!("=== Multi-LoRA .ilora Bundle Audit ({}) ===", ilora.display());
            println!("  run_id      : {}", bundle.descriptor.name);
            println!("  modules     : {} (expected 264 = 120 attn + 144 loop gates)", bundle.descriptor.num_modules);
            println!("  attn_rank   : r={}", bundle.descriptor.attn_rank);
            println!("  ctrl_rank   : r={}", bundle.descriptor.ctrl_rank);
            println!("  payload     : {:.2} MiB ({} bytes)", mib(bundle.descriptor.size_bytes), bundle.descriptor.size_bytes);
        }
        Commands::RenderTemplate { input_json } => {
            let raw = std::fs::read_to_string(&input_json)?;
            let val: serde_json::Value = serde_json::from_str(&raw)?;
            let msgs: Vec<ChatMessage> = serde_json::from_value(val["messages"].clone())?;
            let tools: Option<Vec<serde_json::Value>> = val
                .get("tools")
                .and_then(|v| serde_json::from_value(v.clone()).ok());
            let effort = server::resolve_chat_reasoning_effort(
                val.get("reasoning_effort"),
                val.get("chat_template_kwargs"),
            );
            let add_gen = val
                .get("add_generation_prompt")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let force_text = server::should_force_no_think_prefix_from_parts(
                val.get("reasoning_effort"),
                val.get("chat_template_kwargs"),
                tools.as_deref(),
                &msgs,
            );
            let mut rendered = render_chat_template(
                &msgs,
                tools.as_deref(),
                effort,
                if force_text { false } else { add_gen },
            );
            if force_text {
                rendered.push_str("<|message_model|><|content_text|>");
            }
            print!("{}", rendered);
        }
        Commands::BenchKernels {
            warmup,
            iters,
            include_1m_kv,
            json_out,
        } => {
            if !inkling_cuda::has_sm121_backend() {
                anyhow::bail!("inkling-gb10 was built without sm_121a CUDA backend (run on DGX Spark with nvcc 13.0)");
            }
            let info = inkling_cuda::gpu_info()?;
            println!(
                "=== NVIDIA GB10 sm_{}{} ({} SMs, {:.2} GiB total, {:.2} GiB free, L2 {:.1} MiB) ===",
                info.sm_major,
                info.sm_minor,
                info.sm_count,
                gib(info.total_global_mem),
                gib(info.free_global_mem),
                (info.l2_cache_bytes as f64) / (1024.0 * 1024.0),
            );
            let r = inkling_cuda::run_kernel_bench(warmup, iters, include_1m_kv)?;
            println!("  Measured LPDDR5X BW      : {:6.1} GB/s (SOL = {} GB/s, {:.1}% SOL)",
                r.measured_dram_bw_gbps,
                HardwareSpec::DGX_SPARK_GB10.peak_bandwidth_gbps,
                100.0 * r.measured_dram_bw_gbps / (HardwareSpec::DGX_SPARK_GB10.peak_bandwidth_gbps as f64)
            );
            println!("  NVFP4 MoE (1 layer, M=1) : v0={:.1} us -> v1(vec128)={:.1} us -> v2(PTX FP4)={:.1} us ({:.1} GB/s eff, max_err={:.2e})",
                r.moe_v0_scalar_us, r.moe_v1_vec128_us, r.moe_v2_fused_ptx_us, r.moe_v2_effective_bw_gbps, r.max_abs_err_moe
            );
            println!("  NVFP4 MoE (1 layer, M=8) : {:.1} us (DFlash2 verify batch)", r.moe_m8_verify_us);
            println!("  Dense BF16 (1 layer, M=1): v0={:.1} us -> v1(vec128)={:.1} us ({:.1} GB/s eff, max_err={:.2e})",
                r.dense_m1_v0_us, r.dense_m1_v1_vec128_us, r.dense_m1_effective_bw_gbps, r.max_abs_err_dense
            );
            println!("  Dense BF16 (1 layer, M=8): {:.1} us (8x weight reuse!)", r.dense_m8_verify_us);
            println!("  Multi-LoRA SGMV (264 mod): M=1 {:.2} ms | M=8 {:.2} ms | base_leak={:.2e}",
                r.multi_lora_sgmv_m1_total_us / 1000.0,
                r.multi_lora_sgmv_m8_total_us / 1000.0,
                r.max_abs_err_lora
            );
            println!("  In-Place BF16 Delta Swap : {:.2} ms across ALL 264 modules (vs ~120,000 ms SGLang merge+restart!)",
                r.inplace_delta_swap_ms
            );
            println!("  Global Attn (8 visits)   : 4K={:.1} us | 32K={:.1} us | 256K={:.1} us | 1M={:.1} us",
                r.global_attn_4k_8visits_us, r.global_attn_32k_8visits_us, r.global_attn_256k_8visits_us, r.global_attn_1m_8visits_us
            );
            println!("  SWA-1024(40)/SConv4/DMix : {:.1} us / {:.1} us / {:.1} us",
                r.swa_40visits_us, r.sconv4_48visits_us, r.depth_mix_48visits_us
            );
            println!("  Projected 48-visit step  : M=1 {:.2} ms ({:.1} tok/s) | M=8 verify {:.2} ms (at alpha=4.5: {:.1} tok/s; alpha=6.0: {:.1} tok/s)",
                r.full_48visit_m1_ms,
                1000.0 / r.full_48visit_m1_ms,
                r.full_48visit_m8_verify_ms,
                4500.0 / r.full_48visit_m8_verify_ms,
                6000.0 / r.full_48visit_m8_verify_ms
            );

            if let Some(p) = json_out {
                let payload = serde_json::json!({
                    "gpu_info": info,
                    "kernel_bench": r,
                });
                std::fs::write(&p, serde_json::to_string_pretty(&payload)?)?;
                println!("Wrote kernel benchmark receipt -> {}", p.display());
            }
        }
        Commands::VerifyLogits {
            model_dir,
            adapters,
            prompt,
            max_new_tokens,
            json_out,
        } => {
            let mut req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
            req.min_global_kv_tokens = 262_144;
            req.max_global_kv_tokens = Some(262_144);
            let mut rt = InklingEngineRuntime::load(&model_dir, &req)?;
            for spec in &adapters {
                let (alias, path) = spec
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("--adapter must be ALIAS=PATH, got {}", spec))?;
                rt.load_ilora(alias, PathBuf::from(path).as_path())?;
            }

            let msgs = vec![ChatMessage {
                role: "user".into(),
                content: Some(serde_json::Value::String(prompt.clone())),
                name: None,
                tool_call_id: None,
                reasoning_content: None,
                tool_calls: None,
            }];
            let rendered = render_chat_template(&msgs, None, Some(ReasoningEffort::None), false);
            let enc = rt
                .tokenizer
                .encode(rendered.as_str(), false)
                .map_err(|e| anyhow::anyhow!("encode failed: {}", e))?;
            let prompt_ids: Vec<u32> = enc.get_ids().to_vec();
            println!("[VERIFY] Rendered prompt ({} tokens): {:?}", prompt_ids.len(), rendered);

            let mut results = serde_json::Map::new();
            let mut targets: Vec<(String, i32)> = vec![("base".to_string(), -1)];
            for (alias, &slot) in &rt.adapter_slots {
                targets.push((alias.clone(), slot));
            }

            for (name, slot) in targets {
                let (next_tok, logits) = rt.eval_next_token_logits(&prompt_ids, slot)?;
                let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
                indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top10: Vec<serde_json::Value> = indexed[..10]
                    .iter()
                    .map(|&(id, val)| {
                        let piece = rt.tokenizer.decode(&[id as u32], false).unwrap_or_default();
                        serde_json::json!({"id": id, "logit": val, "text": piece})
                    })
                    .collect();

                let (gen_ids, ttft_ms, decode_tps) = rt.generate_greedy(&prompt_ids, max_new_tokens, slot)?;
                let gen_text = rt.tokenizer.decode(&gen_ids, false).unwrap_or_default();

                // In-place BF16 delta mutation is disabled for base immutability; report clean SGMV only.
                println!(
                    "  [{}] top1={} ({:?}, logit={:.3}) | SGMV ttft={:.1}ms decode={:.2} tok/s | gen={:?}",
                    name,
                    next_tok,
                    rt.tokenizer.decode(&[next_tok], false).unwrap_or_default(),
                    logits[next_tok as usize],
                    ttft_ms,
                    decode_tps,
                    gen_text
                );

                results.insert(
                    name,
                    serde_json::json!({
                        "adapter_slot": slot,
                        "top1_id": next_tok,
                        "top10": top10,
                        "sgmv_ttft_ms": ttft_ms,
                        "sgmv_decode_tps": decode_tps,
                        "inplace_swap_disabled": true,
                        "generated_ids": gen_ids,
                        "generated_text": gen_text,
                    }),
                );
            }

            if let Some(p) = json_out {
                let payload = serde_json::json!({
                    "prompt": prompt,
                    "rendered": rendered,
                    "prompt_ids": prompt_ids,
                    "results": results,
                });
                std::fs::write(&p, serde_json::to_string_pretty(&payload)?)?;
                println!("Wrote end-to-end logit verification receipt -> {}", p.display());
            }
        }
        Commands::Serve {
            model_dir,
            drafter_dir,
            hot_vocab,
            adapters,
            host,
            port,
            max_seq_len,
            resident_loras,
            max_concurrent_seqs,
            kv_dtype,
            ddtree,
            no_pico12,
        } => {
            let mut req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
            req.min_global_kv_tokens = max_seq_len;
            req.max_global_kv_tokens = Some(max_seq_len);
            req.max_resident_loras = resident_loras;
            req.max_concurrent_seqs = max_concurrent_seqs.clamp(1, 16);
            req.kv_dtype = match kv_dtype {
                CliKvDtype::Bf16 => KvDtype::Bf16,
                CliKvDtype::Fp8 => anyhow::bail!(
                    "--kv-dtype fp8 is not implemented in the sm_121a runtime yet; use --kv-dtype kv12s (lossless) or --kv-dtype bf16"
                ),
                CliKvDtype::Kv12s => KvDtype::Kv12S,
            };
            let mut rt = InklingEngineRuntime::load_multi_ex(&model_dir, &req, !no_pico12)?;
            rt.ddtree = ddtree || runtime::ddtree_env_enabled();
            let drafter_ctx_cap = (max_seq_len.min(262_144) as i32 + 1024).max(8192);
            if let Err(e) = rt.load_dflash_auto(&model_dir, drafter_dir.as_deref(), hot_vocab.as_deref(), drafter_ctx_cap) {
                eprintln!("[SERVE] Warning: failed to load DFlash2 drafter ({e:#}), falling back to M=1 CUDA Graph");
            }
            for spec in &adapters {
                let (alias, path) = spec
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("--adapter must be ALIAS=PATH, got {}", spec))?;
                rt.load_ilora(alias, PathBuf::from(path).as_path())?;
            }
            server::serve_http(rt, &host, port)?;
        }
        Commands::BenchParallelLora {
            model_dir,
            adapters,
            max_new_tokens,
            max_concurrent_seqs,
            max_seq_len,
            kv_dtype,
            no_pico12,
            spec,
            drafter_dir,
            hot_vocab,
        } => {
            use inkling_core::template::{render_chat_template, ChatMessage, ReasoningEffort};
            use runtime::ParallelLoraRequest;
            let mut req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
            req.min_global_kv_tokens = max_seq_len;
            req.max_global_kv_tokens = Some(max_seq_len);
            req.max_concurrent_seqs = max_concurrent_seqs.clamp(1, 16);
            req.max_resident_loras = 16;
            req.kv_dtype = match kv_dtype {
                CliKvDtype::Bf16 => KvDtype::Bf16,
                CliKvDtype::Fp8 => anyhow::bail!("--kv-dtype fp8 is not implemented; use kv12s or bf16"),
                CliKvDtype::Kv12s => KvDtype::Kv12S,
            };
            let mut rt = InklingEngineRuntime::load_multi_ex(&model_dir, &req, !no_pico12)?;
            if spec {
                let ddir = drafter_dir.unwrap_or_else(|| PathBuf::from(runtime::DEFAULT_DFLASH2_V5_DIR));
                let drafter_ctx_cap = (max_seq_len.min(262_144) as i32 + 1024).max(8192);
                rt.load_dflash_auto(&model_dir, Some(ddir.as_path()), hot_vocab.as_deref(), drafter_ctx_cap)?;
            }
            for spec in &adapters {
                let (alias, path) = spec
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("--adapter must be ALIAS=PATH, got {}", spec))?;
                rt.load_ilora(alias, PathBuf::from(path).as_path())?;
            }
            let aliases: Vec<(String, i32)> = rt.adapter_slots.iter().map(|(k, &v)| (k.clone(), v)).collect();
            let prompts = [
                "Write a concise Rust function that checks whether a string is a palindrome.",
                "Explain why binary search runs in O(log n) time in two sentences.",
                "Review this diff for bugs: if (ptr != NULL) { free(ptr); } use(ptr);",
                "Given a KBO parallax fit with RMS 0.12 arcsec, summarize the next check.",
            ];
            let encode = |rt: &InklingEngineRuntime, user_text: &str| -> anyhow::Result<Vec<u32>> {
                let rendered = render_chat_template(
                    &[ChatMessage {
                        role: "user".to_string(),
                        content: Some(serde_json::Value::String(user_text.to_string())),
                        name: None,
                        tool_call_id: None,
                        reasoning_content: None,
                        tool_calls: None,
                    }],
                    None,
                    Some(ReasoningEffort::None),
                    false,
                );
                let enc = rt
                    .tokenizer
                    .encode(rendered.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("tokenize failed: {}", e))?;
                Ok(enc.get_ids().to_vec())
            };

            let mut specs: Vec<ParallelLoraRequest> = Vec::new();
            specs.push(ParallelLoraRequest {
                label: "base-0".to_string(),
                prompt_tokens: encode(&rt, prompts[0])?,
                adapter_slot: -1,
                max_new_tokens,
                ignore_eos: true,
            });
            for (i, (alias, slot)) in aliases.iter().enumerate() {
                specs.push(ParallelLoraRequest {
                    label: format!("{}-{}", alias, i),
                    prompt_tokens: encode(&rt, prompts[(i + 1) % prompts.len()])?,
                    adapter_slot: *slot,
                    max_new_tokens,
                    ignore_eos: true,
                });
            }

            println!("=== PHASE B: PARALLEL HETEROGENEOUS MULTI-LORA PARITY & THROUGHPUT (CUDA-GRAPHED) ===");
            let mut solo_truth: std::collections::BTreeMap<(i32, Vec<u32>), Vec<u32>> = std::collections::BTreeMap::new();
            let mut m1_ref_tps_sum = 0.0f64;
            let mut all_ok = true;
            for sp in &specs {
                // Warm up + capture M=1 forward_batch CUDA Graph, then record true M=1 reference output!
                let _ = rt.generate_greedy_graph_stream(&sp.prompt_tokens, 4, sp.adapter_slot, true, None, &mut |_| true)?;
                let m1_ref = rt.generate_greedy_graph_stream(&sp.prompt_tokens, sp.max_new_tokens, sp.adapter_slot, true, None, &mut |_| true)?;
                m1_ref_tps_sum += m1_ref.decode_tps;
                println!("  [M=1 REF  {:18}] slot={:2} {:6.2} tok/s (ttft={:.1}ms, toks={})",
                    sp.label, sp.adapter_slot, m1_ref.decode_tps, m1_ref.ttft_ms, m1_ref.generated_tokens.len());
                solo_truth.insert((sp.adapter_slot, sp.prompt_tokens.clone()), m1_ref.generated_tokens);
            }
            let m1_avg_tps = m1_ref_tps_sum / specs.len() as f64;

            let mut solo_tps_sum = 0.0f64;
            for sp in &specs {
                // Warm up (2 calls: eager + CUDA Graph capture) before timed C=1 multi-seq run.
                let mut w = sp.clone();
                w.max_new_tokens = 4;
                let _ = rt.generate_parallel_multi_lora_batch(std::slice::from_ref(&w))?;
                let _ = rt.generate_parallel_multi_lora_batch(std::slice::from_ref(&w))?;
                let res = rt.generate_parallel_multi_lora_batch(std::slice::from_ref(sp))?;
                solo_tps_sum += res[0].per_seq_tps;
                let truth = &solo_truth[&(sp.adapter_slot, sp.prompt_tokens.clone())];
                let ok = res[0].generated_tokens == *truth;
                if !ok {
                    all_ok = false;
                    let first_diff = find_first_diff(truth, &res[0].generated_tokens);
                    println!("    [DIFF] C=1 multiseq {} vs M=1 forward_batch: first_diff={:?}", sp.label, first_diff);
                }
                println!("  [C=1 MS   {:18}] slot={:2} {:6.2} tok/s (wall={:.1}ms, toks={}, eos={}, parity_vs_m1={})",
                    sp.label, res[0].adapter_slot, res[0].per_seq_tps, res[0].wall_ms,
                    res[0].generated_tokens.len(), res[0].hit_eos, ok);
            }
            let solo_avg_tps = solo_tps_sum / specs.len() as f64;

            let mut configs: Vec<(&str, Vec<ParallelLoraRequest>)> = Vec::new();
            if specs.len() >= 3 {
                configs.push(("C=2 (loraA+loraB)", vec![specs[1].clone(), specs[2].clone()]));
                configs.push(("C=3 (base+loraA+loraB)", vec![specs[0].clone(), specs[1].clone(), specs[2].clone()]));
            } else if specs.len() == 2 {
                configs.push(("C=2 (base+loraA)", vec![specs[0].clone(), specs[1].clone()]));
            }
            if max_concurrent_seqs >= 4 && specs.len() >= 2 {
                let mut v4 = Vec::new();
                for k in 0..4 {
                    let mut r = specs[k % specs.len()].clone();
                    r.label = format!("c4-{}-{}", k, r.label);
                    v4.push(r);
                }
                configs.push(("C=4 (mixed)", v4));
            }
            if max_concurrent_seqs >= 8 && specs.len() >= 2 {
                let mut v8 = Vec::new();
                for k in 0..8 {
                    let mut r = specs[k % specs.len()].clone();
                    r.label = format!("c8-{}-{}", k, r.label);
                    v8.push(r);
                }
                configs.push(("C=8 (mixed)", v8));
            }

            for (cname, batch) in configs {
                // Warm up (2 calls: eager + CUDA Graph capture) before steady-state timing.
                let warm_batch: Vec<ParallelLoraRequest> = batch
                    .iter()
                    .map(|r| {
                        let mut w = r.clone();
                        w.max_new_tokens = 4;
                        w
                    })
                    .collect();
                let _ = rt.generate_parallel_multi_lora_batch(&warm_batch)?;
                let _ = rt.generate_parallel_multi_lora_batch(&warm_batch)?;

                let t0 = std::time::Instant::now();
                let outs = rt.generate_parallel_multi_lora_batch(&batch)?;
                let wall_s = t0.elapsed().as_secs_f64().max(1e-6);
                let total_e2e_toks: usize = outs.iter().map(|o| o.generated_tokens.len()).sum();
                let total_dec_toks: usize = outs.iter().map(|o| o.generated_tokens.len().saturating_sub(1)).sum();
                let max_dec_s = outs.iter().map(|o| o.decode_ms).fold(0.0f64, f64::max) / 1000.0;
                let e2e_agg_tps = total_e2e_toks as f64 / wall_s;
                let dec_agg_tps = total_dec_toks as f64 / max_dec_s.max(1e-6);
                let mut diffs = 0usize;
                for (req_i, out_i) in batch.iter().zip(outs.iter()) {
                    let truth = &solo_truth[&(req_i.adapter_slot, req_i.prompt_tokens.clone())];
                    if out_i.generated_tokens != *truth {
                        diffs += 1;
                        let first_diff = find_first_diff(truth, &out_i.generated_tokens);
                        println!("    [DIFF] {} vs M=1 forward_batch: first_diff={:?}", out_i.label, first_diff);
                    }
                }
                if diffs > 0 { all_ok = false; }
                let (max_cnt, max_slots, ovf_sum) = rt.gpu.kv12s_spill_stats();
                println!(
                    "  [BATCH {:22}] B={} e2e_agg={:6.2} | dec_agg={:6.2} tok/s ({:.2}x vs C=1 MS {:.2} | {:.2}x vs M=1 ref {:.2}) | per_seq={:5.2} tok/s | parity_diffs={} | kv12s_spill={}/{}(ovf={})",
                    cname, batch.len(), e2e_agg_tps, dec_agg_tps,
                    dec_agg_tps / solo_avg_tps.max(1e-6), solo_avg_tps,
                    dec_agg_tps / m1_avg_tps.max(1e-6), m1_avg_tps,
                    dec_agg_tps / batch.len() as f64, diffs, max_cnt, max_slots, ovf_sum
                );
                if ovf_sum != 0 { all_ok = false; }
            }

            // Same-prompt cross-adapter isolation test: base + every loaded adapter on the EXACT same prompt!
            if specs.len() >= 2 {
                let shared_prompt = specs[0].prompt_tokens.clone();
                let mut same_batch: Vec<ParallelLoraRequest> = Vec::with_capacity(specs.len());
                let mut same_truth: Vec<Vec<u32>> = Vec::with_capacity(specs.len());
                for sp in &specs {
                    let mut r = sp.clone();
                    r.label = format!("same-prompt-{}", sp.label);
                    r.prompt_tokens = shared_prompt.clone();
                    let ref_out = rt.generate_greedy_graph_stream(&r.prompt_tokens, r.max_new_tokens, r.adapter_slot, true, None, &mut |_| true)?;
                    same_truth.push(ref_out.generated_tokens);
                    same_batch.push(r);
                }
                let outs = rt.generate_parallel_multi_lora_batch(&same_batch)?;
                let mut same_diffs = 0usize;
                for (i, out_i) in outs.iter().enumerate() {
                    if out_i.generated_tokens != same_truth[i] {
                        same_diffs += 1;
                        println!("    [SAME-PROMPT DIFF] {} vs M=1 ref", out_i.label);
                    }
                }
                let distinct_outputs = {
                    let s: std::collections::BTreeSet<&[u32]> = outs.iter().map(|o| o.generated_tokens.as_slice()).collect();
                    s.len()
                };
                println!(
                    "  [ISOLATION same-prompt  ] B={} same_prompt_diffs={} distinct_outputs={}/{}",
                    outs.len(), same_diffs, distinct_outputs, outs.len()
                );
                if same_diffs > 0 || distinct_outputs < 2 {
                    all_ok = false;
                }
            }
            if spec {
                println!("=== R222: MULTI-SEQ SPECULATIVE PARITY (MIXED K_i + FORCED ROLLBACK + T=47/48/64) & THROUGHPUT ===");
                // Ensure independent base-model requests are tested even when no adapters are loaded.
                let mut pool: Vec<ParallelLoraRequest> = specs.clone();
                for (pi, ptxt) in prompts.iter().enumerate() {
                    if pool.len() >= 4 {
                        break;
                    }
                    let pt = encode(&rt, ptxt)?;
                    if !pool.iter().any(|r| r.adapter_slot == -1 && r.prompt_tokens == pt) {
                        let r = ParallelLoraRequest {
                            label: format!("base-p{}", pi),
                            prompt_tokens: pt,
                            adapter_slot: -1,
                            max_new_tokens,
                            ignore_eos: true,
                        };
                        let m1_ref = rt.generate_greedy_graph_stream(&r.prompt_tokens, r.max_new_tokens, -1, true, None, &mut |_| true)?;
                        solo_truth.insert((-1, r.prompt_tokens.clone()), m1_ref.generated_tokens);
                        pool.push(r);
                    }
                }
                let mut spec_cfgs: Vec<(&str, Vec<ParallelLoraRequest>, Option<Vec<usize>>, Option<usize>)> = Vec::new();
                spec_cfgs.push(("C=1 spec (K=5)", vec![pool[0].clone()], Some(vec![5]), None));
                if max_concurrent_seqs >= 2 && pool.len() >= 2 {
                    spec_cfgs.push(("C=2 spec mixed-K [0,5]", vec![pool[0].clone(), pool[1].clone()], Some(vec![0, 5]), None));
                    spec_cfgs.push(("C=2 spec rollback [3,5]", vec![pool[0].clone(), pool[1].clone()], Some(vec![3, 5]), Some(2)));
                }
                if max_concurrent_seqs >= 4 && pool.len() >= 2 {
                    let mut v4 = Vec::new();
                    for k in 0..4 {
                        let mut r = pool[k % pool.len()].clone();
                        r.label = format!("sc4-{}-{}", k, r.label);
                        v4.push(r);
                    }
                    spec_cfgs.push(("C=4 spec mixed-K [0,2,3,5]", v4.clone(), Some(vec![0, 2, 3, 5]), None));
                    spec_cfgs.push(("C=4 spec rollback [3,3,3,3]", v4.clone(), Some(vec![3, 3, 3, 3]), Some(2)));
                    spec_cfgs.push(("C=4 spec auto", v4, None, None));
                }
                if max_concurrent_seqs >= 8 && pool.len() >= 2 {
                    let mut v8 = Vec::new();
                    for k in 0..8 {
                        let mut r = pool[k % pool.len()].clone();
                        r.label = format!("sc8-{}-{}", k, r.label);
                        v8.push(r);
                    }
                    spec_cfgs.push(("C=8 spec mixed-K", v8.clone(), Some(vec![0, 2, 3, 5, 1, 4, 2, 5]), None));
                    spec_cfgs.push(("C=8 spec K=3 (T=32)", v8.clone(), Some(vec![3; 8]), None));
                    spec_cfgs.push(("C=8 spec T=47", v8.clone(), Some(vec![5, 5, 5, 5, 5, 5, 5, 4]), None));
                    spec_cfgs.push(("C=8 spec K=5 (T=48)", v8.clone(), Some(vec![5; 8]), None));
                    spec_cfgs.push(("C=8 spec K=7 (T=64)", v8, Some(vec![7; 8]), None));
                }
                for (cname, batch, klens, forced_rb) in spec_cfgs {
                    let warm: Vec<ParallelLoraRequest> = batch
                        .iter()
                        .map(|r| {
                            let mut w = r.clone();
                            w.max_new_tokens = 12;
                            w
                        })
                        .collect();
                    let _ = rt.generate_parallel_multi_lora_spec_batch(&warm, klens.as_deref(), forced_rb)?;
                    let _ = rt.generate_parallel_multi_lora_spec_batch(&warm, klens.as_deref(), forced_rb)?;
                    let t0 = std::time::Instant::now();
                    let outs = rt.generate_parallel_multi_lora_spec_batch(&batch, klens.as_deref(), forced_rb)?;
                    let wall_s = t0.elapsed().as_secs_f64().max(1e-6);
                    let total_dec_toks: usize = outs.iter().map(|o| o.generated_tokens.len().saturating_sub(1)).sum();
                    let max_dec_s = outs.iter().map(|o| o.decode_ms).fold(0.0f64, f64::max) / 1000.0;
                    let dec_agg_tps = total_dec_toks as f64 / max_dec_s.max(1e-6);
                    let mut diffs = 0usize;
                    for (req_i, out_i) in batch.iter().zip(outs.iter()) {
                        let truth = &solo_truth[&(req_i.adapter_slot, req_i.prompt_tokens.clone())];
                        if out_i.generated_tokens != *truth {
                            diffs += 1;
                            let first_diff = find_first_diff(truth, &out_i.generated_tokens);
                            println!("    [SPEC DIFF] {} vs M=1 forward_batch: first_diff={:?}", out_i.label, first_diff);
                        }
                    }
                    if diffs > 0 { all_ok = false; }
                    let (max_cnt, max_slots, ovf_sum) = rt.gpu.kv12s_spill_stats();
                    if ovf_sum != 0 { all_ok = false; }
                    println!(
                        "  [SPEC  {:26}] B={} dec_agg={:6.2} tok/s (wall={:.1}ms, per_seq={:5.2}) | parity_diffs={} | kv12s_spill={}/{}(ovf={})",
                        cname, batch.len(), dec_agg_tps, wall_s * 1000.0,
                        dec_agg_tps / batch.len() as f64, diffs, max_cnt, max_slots, ovf_sum
                    );
                }
            }
            if !all_ok {
                anyhow::bail!("Parallel Multi-LoRA parity (vs M=1 forward_batch) or KV12S overflow check FAILED");
            }
            println!("=== ALL PARALLEL MULTI-LORA PARITY & KV12S CHECKS PASSED (0 diffs vs M=1 forward_batch, 0 overflows) ===");
        }
        Commands::BenchSglangParity {
            model_dir,
            drafter_dir,
            hot_vocab,
            adapters,
            reasoning_effort,
            max_new_tokens,
            kv_dtype,
            no_pico12,
            ddtree,
            context_ladder,
            json_out,
        } => {
            let ladder_lens: Vec<usize> = match context_ladder.as_deref() {
                Some(spec) if !spec.trim().is_empty() => spec
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<usize>()
                            .with_context(|| format!("invalid context length in --context-ladder: '{}'", s))
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?,
                _ => Vec::new(),
            };
            let max_ladder = ladder_lens.iter().copied().max().unwrap_or(0);
            let ladder_max_new = max_new_tokens.max(64);
            let target_kv_ctx = 262_144u64.max((max_ladder + ladder_max_new + 1024) as u64);
            let drafter_ctx_cap = 8192i32.max((max_ladder + ladder_max_new + 512) as i32);

            let effort = ReasoningEffort::from_str_level(&reasoning_effort);
            let mut req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
            req.min_global_kv_tokens = target_kv_ctx;
            req.max_global_kv_tokens = Some(target_kv_ctx);
            req.kv_dtype = match kv_dtype {
                CliKvDtype::Bf16 => KvDtype::Bf16,
                CliKvDtype::Fp8 => anyhow::bail!(
                    "--kv-dtype fp8 is not implemented in the sm_121a runtime yet; use --kv-dtype kv12s (lossless) or --kv-dtype bf16"
                ),
                CliKvDtype::Kv12s => KvDtype::Kv12S,
            };
            let mut rt = InklingEngineRuntime::load_ex(&model_dir, &req, !no_pico12)?;
            rt.ddtree = ddtree || runtime::ddtree_env_enabled();
            rt.load_dflash_auto(&model_dir, drafter_dir.as_deref(), hot_vocab.as_deref(), drafter_ctx_cap)?;
            for spec in &adapters {
                let (alias, path) = spec
                    .split_once('=')
                    .ok_or_else(|| anyhow::anyhow!("--adapter must be ALIAS=PATH, got {}", spec))?;
                rt.load_ilora(alias, PathBuf::from(path).as_path())?;
            }

            let encode_prompt_with_effort =
                |rt: &InklingEngineRuntime, prompt: &str, eff: ReasoningEffort| -> anyhow::Result<Vec<u32>> {
                    let msgs = vec![ChatMessage {
                        role: "user".into(),
                        content: Some(serde_json::Value::String(prompt.to_string())),
                        name: None,
                        tool_call_id: None,
                        reasoning_content: None,
                        tool_calls: None,
                    }];
                    let rendered = render_chat_template(&msgs, None, Some(eff), false);
                    let enc = rt
                        .tokenizer
                        .encode(rendered.as_str(), false)
                        .map_err(|e| anyhow::anyhow!("encode failed: {}", e))?;
                    Ok(enc.get_ids().to_vec())
                };
            let encode_prompt = |rt: &InklingEngineRuntime, prompt: &str| -> anyhow::Result<Vec<u32>> {
                encode_prompt_with_effort(rt, prompt, effort)
            };

            // Warmup CUDA graphs for ALL M in {1, 2, 3, 4, 5, 6, 8} so capture cost isn't inside timed runs!
            let warm_ids = encode_prompt(&rt, "Compute 17 * 23 and return only the integer.")?;
            let warm_toks: Vec<u32> = warm_ids.iter().copied().cycle().take(8).collect();
            let mut warm_out = [0u32; 8];
            for &m in &[1usize, 2, 3, 4, 5, 6, 8] {
                for _ in 0..2 {
                    rt.gpu.forward_batch(
                        &warm_toks[..m],
                        0,
                        -1,
                        true,
                        true,
                        false,
                        Some(&mut warm_out[..m]),
                    )?;
                }
            }
            let _ = rt.generate_greedy_graph(&warm_ids, 16, -1)?;
            let _ = rt.generate_speculative_dflash2(&warm_ids, 24, -1, true)?;

            // Exact 4 workloads from ~/Repos/inkling-posttrain/scripts/bench_inference.py!
            let workloads = [
                ("code", "Write a clean, well-typed Python implementation of an LRU cache with TTL expiration using collections.OrderedDict and include 3 unit tests."),
                ("math", "Prove step by step that the sum of the first n odd positive integers equals n^2, then compute the sum for n=47."),
                ("json", "Return a valid JSON array of 10 synthetic observability alerts with fields: id, service, severity, metric, threshold, current_value, summary."),
                ("prose", "Write a concise 3-paragraph architectural memo explaining why speculative decoding with a small draft head accelerates memory-bandwidth-bound MoE decode."),
            ];

            let mut wl_results = serde_json::Map::new();
            println!(
                "=== APPLES-TO-APPLES BENCHMARK VS CFKYDEV SGLANG 1x SPARK (BASE, drafter={}, ddtree={}) ===",
                rt.drafter_kind, rt.ddtree
            );
            for (name, prompt) in workloads {
                let pids = encode_prompt(&rt, prompt)?;
                let (m1_toks, m1_ttft, m1_tps) = rt.generate_greedy_graph(&pids, max_new_tokens, -1)?;
                let spec = rt.generate_speculative_dflash2(&pids, max_new_tokens, -1, true)?;
                let exact_parity = m1_toks == spec.generated_tokens;
                let first_diff = find_first_diff(&m1_toks, &spec.generated_tokens);

                println!(
                    "  [{:5}] M=1 Graph: {:6.2} tok/s (TTFT {:5.1}ms) | DFlash2+SAM: {:6.2} tok/s (alpha={:.2}, M_avg={:.2}, draft={:.1}ms, verify={:.1}ms, TTFT {:5.1}ms, sam={}) | parity={} (diff={:?})",
                    name,
                    m1_tps,
                    m1_ttft,
                    spec.decode_tps,
                    spec.mean_accept_len,
                    spec.mean_verify_m,
                    spec.mean_draft_ms,
                    spec.mean_verify_ms,
                    spec.ttft_ms,
                    spec.sam_hits,
                    exact_parity,
                    first_diff
                );
                wl_results.insert(
                    name.to_string(),
                    serde_json::json!({
                        "prompt_tokens": pids.len(),
                        "completion_tokens": spec.generated_tokens.len(),
                        "m1_graph_ttft_ms": m1_ttft,
                        "m1_graph_decode_tps": m1_tps,
                        "dflash2_ttft_ms": spec.ttft_ms,
                        "dflash2_decode_tps": spec.decode_tps,
                        "mean_accept_len": spec.mean_accept_len,
                        "mean_verify_m": spec.mean_verify_m,
                        "mean_draft_ms": spec.mean_draft_ms,
                        "mean_verify_ms": spec.mean_verify_ms,
                        "verify_steps": spec.verify_steps,
                        "sam_hits": spec.sam_hits,
                        "exact_greedy_parity": exact_parity,
                        "first_diff": first_diff,
                    }),
                );
            }

            // Optional Long-Context Needle-in-Haystack Ladder (opt-in via --context-ladder)
            let mut ladder_results = serde_json::Map::new();
            if !ladder_lens.is_empty() {
                println!("=== LONG-CONTEXT NEEDLE-IN-HAYSTACK LADDER ({:?}) ===", ladder_lens);
                for (rung_idx, &ctx_len) in ladder_lens.iter().enumerate() {
                    let needle = format!("INK-{}-ALPHA-7391", ctx_len);
                    let prompt = build_needle_haystack_prompt(ctx_len, &needle, &rt.tokenizer);
                    let pids = encode_prompt_with_effort(&rt, &prompt, ReasoningEffort::None)?;
                    let needle_max_new = 256usize;
                    // Cold prefill measured on the speculative pass first.
                    let spec = rt.generate_speculative_dflash2(&pids, needle_max_new, -1, true)?;
                    let (spec_spill_max, spec_spill_cap, spec_spill_ovf) = rt.gpu.kv12s_spill_stats();
                    let cold_prefill_tps = (pids.len() as f64) / (spec.ttft_ms / 1000.0).max(1e-6);
                    let (m1_toks, _m1_ttft, m1_tps) = rt.generate_greedy_graph(&pids, needle_max_new, -1)?;
                    let (m1_spill_max, m1_spill_cap, m1_spill_ovf) = rt.gpu.kv12s_spill_stats();
                    let kv12s_spill_max = spec_spill_max.max(m1_spill_max);
                    let kv12s_spill_cap = spec_spill_cap.max(m1_spill_cap);
                    let kv12s_spill_ovf = spec_spill_ovf + m1_spill_ovf;
                    let exact_parity = m1_toks == spec.generated_tokens;
                    let first_diff = m1_toks
                        .iter()
                        .zip(spec.generated_tokens.iter())
                        .position(|(a, b)| a != b)
                        .or_else(|| {
                            if m1_toks.len() != spec.generated_tokens.len() {
                                Some(m1_toks.len().min(spec.generated_tokens.len()))
                            } else {
                                None
                            }
                        });
                    // On compact rungs past pos=1024 SWA ring wrap, also cross-check M=1 unbatched forward_token path!
                    let m1_seq_parity = if rung_idx == 0 && ctx_len <= 2048 {
                        let (seq_toks, _, _) = rt.generate_greedy(&pids, needle_max_new.min(16), -1)?;
                        let n_cmp = seq_toks.len().min(spec.generated_tokens.len());
                        Some(seq_toks[..n_cmp] == spec.generated_tokens[..n_cmp])
                    } else {
                        None
                    };
                    let gen_text = rt.tokenizer.decode(&spec.generated_tokens, false).unwrap_or_default();
                    let needle_pass = gen_text.contains(&needle);
                    let fail_preview = if needle_pass {
                        String::new()
                    } else {
                        let s: String = gen_text.chars().take(80).collect();
                        format!(" | gen={:?}", s)
                    };
                    println!(
                        "  [ctx={:6} / {:6} tok] prefill={:7.1} tok/s (TTFT {:7.1}ms) | decode={:6.2} tok/s (M=1 {:6.2}, alpha={:.2}, M_avg={:.2}) | parity={} (diff={:?}, seq_m1={:?}) | spill={}/{} (ovf={}) | needle={} ({:?}){}",
                        ctx_len,
                        pids.len(),
                        cold_prefill_tps,
                        spec.ttft_ms,
                        spec.decode_tps,
                        m1_tps,
                        spec.mean_accept_len,
                        spec.mean_verify_m,
                        exact_parity,
                        first_diff,
                        m1_seq_parity,
                        kv12s_spill_max,
                        kv12s_spill_cap,
                        kv12s_spill_ovf,
                        if needle_pass { "PASS" } else { "FAIL" },
                        needle,
                        fail_preview
                    );
                    ladder_results.insert(
                        ctx_len.to_string(),
                        serde_json::json!({
                            "target_context": ctx_len,
                            "prompt_tokens": pids.len(),
                            "cold_prefill_tps": cold_prefill_tps,
                            "ttft_ms": spec.ttft_ms,
                            "decode_tps": spec.decode_tps,
                            "first_diff": first_diff,
                            "m1_graph_decode_tps": m1_tps,
                            "mean_accept_len": spec.mean_accept_len,
                            "mean_verify_m": spec.mean_verify_m,
                            "exact_greedy_parity": exact_parity,
                            "m1_seq_parity": m1_seq_parity,
                            "kv12s_spill_max": kv12s_spill_max,
                            "kv12s_spill_cap": kv12s_spill_cap,
                            "kv12s_spill_ovf": kv12s_spill_ovf,
                            "needle_code": needle,
                            "needle_pass": needle_pass,
                            "generated_text": gen_text,
                        }),
                    );
                }
            }

            // Multi-LoRA SGMV + DFlash2 benchmark on resident adapters (in-place BF16 mutation disabled for immutability).
            println!("=== MULTI-LORA SGMV + DFLASH2 BENCHMARK (IMMUTABLE BASE) ===");
            let mut lora_results = serde_json::Map::new();
            let math_pids = encode_prompt(&rt, workloads[1].1)?;
            let aliases: Vec<(String, i32)> = rt.adapter_slots.iter().map(|(k, &v)| (k.clone(), v)).collect();
            for (alias, slot) in aliases {
                let _ = rt.generate_speculative_dflash2(&warm_ids, 24, slot, true)?;
                let sgmv_spec = rt.generate_speculative_dflash2(&math_pids, max_new_tokens, slot, true)?;

                println!(
                    "  [{:12}] Live SGMV+DFlash2: {:6.2} tok/s (alpha={:.2}, M_avg={:.2})",
                    alias,
                    sgmv_spec.decode_tps,
                    sgmv_spec.mean_accept_len,
                    sgmv_spec.mean_verify_m
                );
                lora_results.insert(
                    alias,
                    serde_json::json!({
                        "sgmv_dflash2_tps": sgmv_spec.decode_tps,
                        "sgmv_accept_len": sgmv_spec.mean_accept_len,
                        "sgmv_mean_verify_m": sgmv_spec.mean_verify_m,
                        "inplace_swap_disabled": true,
                    }),
                );
            }

            if let Some(p) = json_out {
                let payload = serde_json::json!({
                    "drafter_kind": rt.drafter_kind,
                    "ddtree": rt.ddtree,
                    "workloads": wl_results,
                    "context_ladder": ladder_results,
                    "multi_lora": lora_results,
                });
                std::fs::write(&p, serde_json::to_string_pretty(&payload)?)?;
                println!("Wrote SGLang parity benchmark receipt -> {}", p.display());
            }
        }
    }
    Ok(())
}
