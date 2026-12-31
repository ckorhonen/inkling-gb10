//! SparkModelBench Protocol-5 & OpenAI-Compatible Multi-LoRA HTTP/SSE Server for `Inkling-2-Mini` on GB10.
//!
//! Endpoints:
//!   - `GET  /health`
//!   - `GET  /v1/models` (lists Base + all resident fine-tune adapters)
//!   - `GET  /v1/budget` (formally verified 121 GiB GB10 unified memory allocation plan)
//!   - `POST /v1/adapters/swap` (12ms in-place BF16 delta hot-swap)
//!   - `POST /tokenize` (exact tokenizer IDs for RigMark prefill)
//!   - `POST /v1/completions` (exact String / `Vec<u32>` prompt, true token-streaming SSE, `ignore_eos`, `cache_salt`)
//!   - `POST /v1/chat/completions` (per-request adapter routing, Inkling chat template, true token-streaming SSE, `ignore_eos`, `cache_salt`)

use crate::runtime::{InklingEngineRuntime, RollingSuffixMatcher, StreamGenResult};
use crate::scheduler::MultiLoraScheduler;
use crate::vision::{self, PreprocessedImage};
use anyhow::Result;
use inkling_core::budget::{MemoryBudgetPlan, MemoryBudgetRequest};
use inkling_core::config::Inkling2Config;
use inkling_core::lora_pool::AdapterDescriptor;
use inkling_core::template::{
    render_chat_template, validate_assistant_tool_call_arguments, ChatMessage, ReasoningEffort,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum PromptInput {
    Text(String),
    Tokens(Vec<u32>),
    BatchTokens(Vec<Vec<u32>>),
    BatchText(Vec<String>),
}

#[derive(Deserialize)]
struct TokenizeRequest {
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    add_special_tokens: bool,
}

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default = "default_model")]
    model: String,
    prompt: PromptInput,
    #[serde(default = "default_completion_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<Value>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    add_special_tokens: bool,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    logprobs: Option<Value>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
}

#[derive(Deserialize)]
struct ChatCompletionRequest {
    #[serde(default = "default_model")]
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<Value>,
    #[serde(default)]
    cache_salt: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<usize>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
}

#[allow(dead_code)]
#[derive(Deserialize)]
struct SwapRequest {
    adapter: String,
}

fn default_model() -> String {
    "Inkling-2-Mini".to_string()
}

fn default_completion_max_tokens() -> usize {
    16
}

const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
const ENGINE_QUEUE_CAPACITY: usize = 64;
const MAX_OUTPUT_VEC_PREALLOC: usize = 65_536;
const PAGE_SIZE: usize = 128;

fn pages_for_tokens(tokens: usize) -> usize {
    if tokens == 0 {
        0
    } else {
        (tokens - 1) / PAGE_SIZE + 1
    }
}

pub(crate) fn validate_generation_bounds(
    prompt_tokens: usize,
    max_tokens: usize,
    max_context_tokens: usize,
) -> Result<(), String> {
    if prompt_tokens == 0 {
        return Err("prompt must be non-empty".to_string());
    }
    let total = prompt_tokens
        .checked_add(max_tokens)
        .ok_or_else(|| "prompt_tokens + max_tokens overflow".to_string())?;
    if total > max_context_tokens {
        return Err(format!(
            "requested prompt_tokens ({}) + max_tokens ({}) = {} exceeds physical KV capacity ({})",
            prompt_tokens, max_tokens, total, max_context_tokens
        ));
    }
    Ok(())
}

fn parse_reasoning_effort_value(v: &Value) -> Option<ReasoningEffort> {
    match v {
        Value::String(s) => Some(ReasoningEffort::from_str_level(s)),
        Value::Number(n) => n
            .as_f64()
            .filter(|x| x.is_finite())
            .map(ReasoningEffort::Numeric),
        _ => None,
    }
}

/// Resolve Inkling-2-Mini reasoning effort with OpenAI/SparkModelBench compatibility:
/// 1. Explicit top-level `reasoning_effort` (string or finite number)
/// 2. Nested `chat_template_kwargs.reasoning_effort` (string or finite number)
/// 3. `chat_template_kwargs.enable_thinking == false` -> `ReasoningEffort::None`
/// 4. Otherwise `None` (renders official HF default `High` = 0.9)
pub(crate) fn resolve_chat_reasoning_effort(
    reasoning_effort: Option<&Value>,
    chat_template_kwargs: Option<&Value>,
) -> Option<ReasoningEffort> {
    if let Some(effort) = reasoning_effort
        .and_then(parse_reasoning_effort_value)
        .or_else(|| {
            chat_template_kwargs
                .and_then(|v| v.get("reasoning_effort"))
                .and_then(parse_reasoning_effort_value)
        })
    {
        return Some(effort);
    }
    if chat_template_kwargs
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        == Some(false)
    {
        return Some(ReasoningEffort::None);
    }
    None
}

/// Shared no-thinking text-prefix policy for both server & CLI `render-template`.
pub(crate) fn should_force_no_think_prefix_from_parts(
    reasoning_effort: Option<&Value>,
    chat_template_kwargs: Option<&Value>,
    tools: Option<&[Value]>,
    messages: &[ChatMessage],
) -> bool {
    let disabled = std::env::var("INKLING_DISABLE_NO_THINK_PREFIX").ok().as_deref() == Some("1");
    if disabled {
        return false;
    }
    let enable_thinking_false = chat_template_kwargs
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        == Some(false);
    let has_explicit_effort = reasoning_effort
        .and_then(parse_reasoning_effort_value)
        .is_some()
        || chat_template_kwargs
            .and_then(|v| v.get("reasoning_effort"))
            .and_then(parse_reasoning_effort_value)
            .is_some();
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    let last_not_assistant = messages.last().is_some_and(|m| m.role != "assistant");
    enable_thinking_false && !has_explicit_effort && !has_tools && last_not_assistant
}

/// Compliant explicit C4 thinking-disabled prefix selector:
/// Returns `true` only when `chat_template_kwargs.enable_thinking == false`,
/// no explicit `reasoning_effort` was requested, no `tools` are attached, and the
/// conversation does not end with an assistant turn.
/// Can be disabled via `INKLING_DISABLE_NO_THINK_PREFIX=1`.
fn should_force_no_think_text_prefix_with_disable(
    req: &ChatCompletionRequest,
    disabled_by_env: bool,
) -> bool {
    if disabled_by_env {
        return false;
    }
    let enable_thinking_false = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        == Some(false);
    let has_explicit_effort = req
        .reasoning_effort
        .as_ref()
        .and_then(parse_reasoning_effort_value)
        .is_some()
        || req
            .chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("reasoning_effort"))
            .and_then(parse_reasoning_effort_value)
            .is_some();
    let has_tools = req.tools.as_deref().is_some_and(|t| !t.is_empty());
    let last_not_assistant = req.messages.last().is_some_and(|m| m.role != "assistant");
    enable_thinking_false && !has_explicit_effort && !has_tools && last_not_assistant
}

fn should_force_no_think_text_prefix(req: &ChatCompletionRequest) -> bool {
    let disabled = std::env::var("INKLING_DISABLE_NO_THINK_PREFIX").ok().as_deref() == Some("1");
    should_force_no_think_text_prefix_with_disable(req, disabled)
}

fn clamp_pf_chunk(raw: Option<&str>, default_val: usize) -> usize {
    raw.and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default_val)
        .clamp(256, 8192)
}

fn pf_active_chunk_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let env = std::env::var("INKLING_PF_ACTIVE_CHUNK").ok();
        clamp_pf_chunk(env.as_deref(), 7808)
    })
}

fn pf_idle_chunk_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let env = std::env::var("INKLING_PF_IDLE_CHUNK").ok();
        clamp_pf_chunk(env.as_deref(), 8192)
    })
}

fn pf_balanced_chunks_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("INKLING_PF_BALANCED_CHUNKS").ok().as_deref() != Some("0")
    })
}

/// Strictly lossless, length-general balanced prefill chunker:
/// Splits `rem` tokens into `k = ceil(rem / cap)` roughly equal 128-aligned chunks
/// (each <= `cap`, final chunk holds the exact remainder), preventing skewed tails.
fn choose_pf_chunk(rem: usize, cap: usize, balanced: bool) -> usize {
    if rem == 0 || cap == 0 {
        return 0;
    }
    if !balanced || rem <= cap {
        return rem.min(cap);
    }
    let k = (rem + cap - 1) / cap;
    let even = (rem + k - 1) / k;
    let aligned = ((even + 127) / 128) * 128;
    aligned.max(256).min(cap).min(rem)
}

fn ms_spec_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("INKLING_DISABLE_MS_SPEC")
            .ok()
            .as_deref()
            != Some("1")
    })
}

fn ms_spec_batch_draft_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("INKLING_MS_SPEC_BATCH_DRAFT")
            .ok()
            .as_deref()
            != Some("0")
    })
}

fn ms_spec_shared16_mode() -> usize {
    static MODE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("INKLING_MS_SHARED16")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
            .min(2)
    })
}

fn ms_spec_budget_c68() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        let raw = std::env::var("INKLING_MS_BUDGET_C68")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        if raw == 0 {
            return 0;
        }
        if ms_spec_shared16_mode() > 0 {
            eprintln!("[WARN] INKLING_MS_BUDGET_C68={} ignored because INKLING_MS_SHARED16>0", raw);
            return 0;
        }
        match raw {
            24 | 28 | 32 | 36 | 40 | 48 | 56 | 64 => raw,
            _ => {
                eprintln!("[WARN] INKLING_MS_BUDGET_C68={} unsupported (expected 24|28|32|36|40|48|56|64); disabling", raw);
                0
            }
        }
    })
}

fn ms_spec_budget_c68_mode() -> usize {
    static MODE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("INKLING_MS_BUDGET_C68_MODE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
        {
            2 => 2,
            3 => 3,
            _ => 1,
        }
    })
}

/// Optional flexible per-seq max `L` (default 4, range 4..=8) inside `INKLING_MS_BUDGET_C68`.
/// Enables PR #299-style `K=0..7` allocation within shared `T<=32` budget (pair with `TRIM_K=0`).
fn ms_spec_budget_c68_max_l() -> usize {
    static MAX_L: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_L.get_or_init(|| {
        std::env::var("INKLING_MS_BUDGET_C68_MAX_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|k| k.min(7) + 1)
            .unwrap_or(4)
    })
}

fn ms_spec_draft_k_info_with(
    batch_size: usize,
    raw_overrides: [Option<usize>; 4],
    shared16: usize,
    budget_c68: usize,
    adaptive: bool,
) -> (usize, bool) {
    let bucket = if batch_size <= 2 {
        0
    } else if batch_size <= 4 {
        1
    } else if batch_size <= 6 {
        2
    } else {
        3
    };
    if let Some(v) = raw_overrides[bucket] {
        return (v.min(7), true);
    }
    let def = if batch_size <= 2 {
        5usize
    } else if batch_size <= 4 {
        3usize
    } else if batch_size > 8 {
        if shared16 > 0 && adaptive { 7usize } else { 0usize }
    } else if batch_size == 5 {
        if shared16 > 0 && adaptive {
            7usize
        } else if budget_c68 == 0 && adaptive {
            7usize
        } else {
            0usize
        }
    } else if budget_c68 > 0 && adaptive {
        3usize
    } else if adaptive {
        7usize
    } else {
        0usize
    };
    (def, false)
}

fn ms_spec_draft_k_info(batch_size: usize) -> (usize, bool) {
    static K_C2: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static K_C4: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static K_C6: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static K_C8: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let parse_raw = |name: &str| {
        std::env::var(name).ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v.min(7))
    };
    // R226e: Empirical win from Arm A (with short_pf_streak batch admission):
    // C>=6 routes directly to CUDA-graphed forward_multi_seq (BATCH C=8 199.1 tok/s),
    // lifting HTTP Conc C=8 from 136.6 -> 148.4 tok/s (+8.7%) with 0-ULP parity.
    // R243: INKLING_MS_SHARED16=1/2 enables bounded T=16 unequal-width spec through C8 (adaptive only).
    // R251: Cache raw overrides ONLY so B=5, B=6..=8, and B>8 never pollute each other's defaults.
    let overrides = [
        *K_C2.get_or_init(|| parse_raw("INKLING_MS_SPEC_K_C2")),
        *K_C4.get_or_init(|| parse_raw("INKLING_MS_SPEC_K_C4")),
        *K_C6.get_or_init(|| parse_raw("INKLING_MS_SPEC_K_C6")),
        *K_C8.get_or_init(|| parse_raw("INKLING_MS_SPEC_K_C8")),
    ];
    ms_spec_draft_k_info_with(
        batch_size,
        overrides,
        ms_spec_shared16_mode(),
        ms_spec_budget_c68(),
        ms_spec_adaptive_enabled(),
    )
}

fn ms_spec_adaptive_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("INKLING_MS_SPEC_ADAPTIVE")
            .ok()
            .as_deref()
            != Some("0")
    })
}

fn ms_spec_prefill_k() -> usize {
    static K_PF: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K_PF.get_or_init(|| parse_ms_spec_prefill_k(std::env::var("INKLING_MS_SPEC_PREFILL_K").ok().as_deref()))
}

fn parse_ms_spec_prefill_k(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2)
        .min(7)
}

const MS_DP_R253D: usize = 4;

fn ms_r257_curve_mode() -> usize {
    static MODE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("INKLING_MS_VERIFY_CURVE").ok().as_deref() {
        Some("r257g8") => 2,
        Some("legacy" | "r253" | "r253d" | "0" | "off") => 0,
        _ => 1,
    })
}

fn ms_r257_curve_enabled() -> bool {
    ms_r257_curve_mode() > 0
}

fn ms_r253d_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("INKLING_MS_VERIFY_CURVE").ok().as_deref(),
            Some("legacy" | "r253" | "0" | "off")
        )
    })
}

fn ms_r253d_floor() -> usize {
    static FLOOR: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("INKLING_MS_TOTAL_FLOOR")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
            .min(64)
    })
}

/// R255/R257: Zero-allocation cooldown policy for short C6-C8 (default: `off` per bellatrix R257; overrides: `4_1`/`1`, `legacy`/`2_3`/`0`).
fn ms_zero_alloc_cd_mode() -> usize {
    static MODE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("INKLING_MS_ZERO_ALLOC_CD").ok().as_deref() {
        Some("legacy" | "2_3" | "0") => 0,
        Some("4_1" | "1" | "on") => 1,
        _ => 2,
    })
}

/// R255/R257: Short-context C6-C8 verify+commit curve (r257 adds exact Astra gt4=1 MR_SUB=2->4 surcharge).
#[inline]
fn ms_r253d_verify_commit_ms(t: usize, gt4: bool) -> f64 {
    let x = t.clamp(1, 64) as f64;
    let cm = ms_r257_curve_mode();
    if cm == 2 {
        // Fitted on 539 live bellatrix g8_g8 B=8 MSPROF observations (slope -30..38% vs g4_g4!).
        let base = match t {
            0..=8 => ms_spec_est_verify_ms(t, false) + 0.50 + 0.042 * x,
            9..=13 => 48.5 + (x - 8.0) * 2.2 + 0.50 + 0.042 * x,
            14..=24 => 68.459 + 1.754 * (x - 16.0),
            _ => 82.491 + 1.339 * (x - 24.0),
        };
        return base + if gt4 { 6.215 } else { 0.0 };
    }
    if cm == 1 {
        let base = match t {
            0..=8 => ms_spec_est_verify_ms(t, false) + 0.50 + 0.042 * x,
            9..=13 => 48.5 + (x - 8.0) * 2.5 + 0.50 + 0.042 * x,
            14..=24 => 70.25065 + 2.84452 * (x - 16.0),
            25..=42 => 93.00681 + 1.87934 * (x - 24.0),
            _ => 126.83493 + (30.5 / 14.0 + 0.042) * (x - 42.0),
        };
        return base + if gt4 { 4.77122 } else { 0.0 };
    }
    let verify = match t {
        0..=8 => ms_spec_est_verify_ms(t, false),
        9..=15 => 48.5 + (x - 8.0) * 2.5,
        16..=28 => 68.5 + (x - 16.0) * (27.9 / 12.0),
        29..=42 => 96.4 + (x - 28.0) * (25.0 / 14.0),
        _ => 121.4 + (x - 42.0) * (30.5 / 14.0),
    };
    let commit = 0.50 + 0.042 * x;
    verify + commit
}

/// Estimated GB10 multi-seq speculative verify + commit wall time (ms) for total ragged rows `t_total`.
/// Controlled by `INKLING_MS_VERIFY_CURVE=legacy|r253` (default: `r253`, measured on `MB2+G4` Spark HTTP logs).
fn ms_spec_est_verify_ms(t_total: usize, max_l_gt4: bool) -> f64 {
    static USE_LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let legacy = *USE_LEGACY.get_or_init(|| {
        std::env::var("INKLING_MS_VERIFY_CURVE")
            .ok()
            .as_deref()
            == Some("legacy")
    });
    let base = if legacy {
        if t_total <= 1 {
            23.0
        } else if t_total <= 8 {
            23.0 + (t_total - 1) as f64 * 2.5
        } else if t_total <= 16 {
            40.5 + (t_total - 8) as f64 * 1.75
        } else if t_total <= 32 {
            54.5 + (t_total - 16) as f64 * 1.15
        } else {
            72.9 + (t_total - 32) as f64 * 1.03
        }
    } else {
        // Measured GB10 MB2+G4 median curve (task-13431, B=1..8, pos<4096, gt4=0), incl. T=22->23 jump.
        match t_total {
            0..=1 => 23.2,
            2 => 29.6,
            3 => 34.6,
            4 => 38.0,
            5..=8 => 38.0 + (t_total - 4) as f64 * 2.63,
            9..=16 => 48.5 + (t_total - 8) as f64 * 2.41,
            17..=22 => 67.8 + (t_total - 16) as f64 * 2.73,
            23..=24 => 89.0 + (t_total - 23) as f64 * 0.1,
            25..=28 => 89.1 + (t_total - 24) as f64 * 1.63,
            29..=31 => 95.6 + (t_total - 28) as f64 * 2.3,
            32 => 107.6,
            _ => 107.6 + (t_total - 32) as f64 * 2.4,
        }
    };
    let attn_pen = if max_l_gt4 { 1.5 } else { 0.0 };
    base + attn_pen
}

/// R223/Astra P2#4: Exact bounded DP per-request verify-budget allocator across `B` concurrent sequences.
/// `surv[i]` holds monotonic prefix survival probabilities `S(i, 1..=k)` for candidate drafts after anchor.
/// Optimizes `sum(E[accepted_i]) / (draft_cost_ms + ms_spec_est_verify_ms(sum(l_i), any(l_i > 4)))`
/// globally across `(total_rows in B..=64, max_l_gt4 in {false, true})` subject to `1 <= l[i] <= max_l[i]`.
#[cfg_attr(not(test), allow(dead_code))]
fn allocate_ms_spec_lengths(
    max_l: &[usize],
    surv: &[&[f64]],
    draft_cost_ms: f64,
) -> Vec<usize> {
    allocate_ms_spec_lengths_online(max_l, surv, draft_cost_ms, None)
}

fn allocate_ms_spec_lengths_online(
    max_l: &[usize],
    surv: &[&[f64]],
    draft_cost_ms: f64,
    lat_tracker: Option<&crate::online_budget::MultiSeqLatencyTracker>,
) -> Vec<usize> {
    let b = max_l.len();
    if b == 0 {
        return Vec::new();
    }
    const MAX_T: usize = 64;
    let caps: Vec<usize> = max_l.iter().map(|&m| m.clamp(1, 8)).collect();
    if b > MAX_T {
        return vec![1usize; b];
    }

    // dp[t][gt4] = max expected accepted tokens using processed requests summing to t rows with any(l > 4) == gt4.
    let mut dp = [[f64::NEG_INFINITY; 2]; MAX_T + 1];
    dp[0][0] = 0.0;
    let mut choice = vec![[[0u8; 2]; MAX_T + 1]; b];
    let mut prev_gt4 = vec![[[0u8; 2]; MAX_T + 1]; b];

    for i in 0..b {
        let mut next = [[f64::NEG_INFINITY; 2]; MAX_T + 1];
        let cap_i = caps[i];
        // Precompute incremental expected accepted tokens for l = 1..=cap_i
        let mut gain = [0.0f64; 9];
        gain[1] = 1.0;
        for l in 2..=cap_i {
            let s = surv.get(i).and_then(|v| v.get(l - 2)).copied().unwrap_or(0.0);
            let sv = if s.is_finite() && s > 0.0 { s } else { 0.0 };
            gain[l] = gain[l - 1] + sv;
        }
        let rem_min = b - 1 - i;
        for t in i..=(MAX_T - rem_min) {
            for gt4 in 0..2usize {
                let cur = dp[t][gt4];
                if !cur.is_finite() {
                    continue;
                }
                let max_here = cap_i.min(MAX_T - rem_min - t);
                for l in 1..=max_here {
                    let nt = t + l;
                    let ng = if gt4 != 0 || l > 4 { 1 } else { 0 };
                    let nv = cur + gain[l];
                    if nv > next[nt][ng] {
                        next[nt][ng] = nv;
                        choice[i][nt][ng] = l as u8;
                        prev_gt4[i][nt][ng] = gt4 as u8;
                    }
                }
            }
        }
        dp = next;
    }

    let mut best_tps = f64::NEG_INFINITY;
    let mut best_t = b;
    let mut best_g = 0usize;
    for t in b..=MAX_T {
        for gt4 in 0..2usize {
            let exp_acc = dp[t][gt4];
            if !exp_acc.is_finite() {
                continue;
            }
            let prior_v = ms_spec_est_verify_ms(t, gt4 != 0);
            let est_v = lat_tracker
                .map(|lt| lt.estimate(t, gt4 != 0, prior_v))
                .unwrap_or(prior_v);
            let tps = exp_acc / (draft_cost_ms + est_v);
            if tps > best_tps {
                best_tps = tps;
                best_t = t;
                best_g = gt4;
            }
        }
    }

    let mut lens = vec![1usize; b];
    let mut t = best_t;
    let mut g = best_g;
    for i in (0..b).rev() {
        let l = choice[i][t][g] as usize;
        if l == 0 {
            return vec![1usize; b];
        }
        lens[i] = l;
        let pg = prev_gt4[i][t][g] as usize;
        t -= l;
        g = pg;
    }
    lens
}

/// R243/R251: Parameterized bounded shared-budget unequal-width verifier allocator.
/// Mode 1: frontier max-heap greedy fill up to `max_t` (with per-owner `min_floor` & `max_per_seq`).
/// Mode 2: exact DP constrained to `total <= max_t` and same per-owner bounds.
fn allocate_ms_spec_lengths_bounded(
    max_l: &[usize],
    surv: &[&[f64]],
    draft_cost_ms: f64,
    lat_tracker: Option<&crate::online_budget::MultiSeqLatencyTracker>,
    mode: usize,
    max_t: usize,
    max_per_seq: usize,
    min_floor: usize,
    floor_only_on_invalid: bool,
) -> Vec<usize> {
    let b = max_l.len();
    if b == 0 {
        return Vec::new();
    }
    let max_t = max_t.min(64);
    if b > max_t {
        return vec![1usize; b];
    }
    let max_per_seq = max_per_seq.clamp(1, 8);
    let min_floor = min_floor.clamp(1, max_per_seq);
    let caps: Vec<usize> = max_l.iter().map(|&m| m.clamp(1, max_per_seq)).collect();

    if mode == 1 {
        let mut lens: Vec<usize> = caps.iter().map(|&c| c.min(min_floor)).collect();
        let mut used: usize = lens.iter().sum();
        if used > max_t {
            for l in lens.iter_mut().rev() {
                while used > max_t && *l > 1 {
                    *l -= 1;
                    used -= 1;
                }
            }
            return lens;
        }
        // R244 (Track C1 P2-2): Frontier max-heap avoids skipping higher non-monotone steps.
        let mut any_valid = false;
        let mut heap: std::collections::BinaryHeap<(u64, std::cmp::Reverse<usize>)> =
            std::collections::BinaryHeap::with_capacity(b);
        for i in 0..b {
            if lens[i] < caps[i] {
                let s = surv.get(i).and_then(|v| v.get(lens[i] - 1)).copied().unwrap_or(0.0);
                if s.is_finite() && s > 0.0 {
                    any_valid = true;
                    heap.push((s.to_bits(), std::cmp::Reverse(i)));
                }
            }
        }
        if !any_valid {
            if floor_only_on_invalid {
                return lens;
            }
            let mut rem = max_t - used;
            while rem > 0 {
                let mut progressed = false;
                for i in 0..b {
                    if rem == 0 { break; }
                    if lens[i] < caps[i] {
                        lens[i] += 1;
                        rem -= 1;
                        progressed = true;
                    }
                }
                if !progressed { break; }
            }
            return lens;
        }
        while used < max_t {
            let Some((_, std::cmp::Reverse(i))) = heap.pop() else {
                break;
            };
            if lens[i] < caps[i] {
                lens[i] += 1;
                used += 1;
                if lens[i] < caps[i] {
                    let s = surv.get(i).and_then(|v| v.get(lens[i] - 1)).copied().unwrap_or(0.0);
                    if s.is_finite() && s > 0.0 {
                        heap.push((s.to_bits(), std::cmp::Reverse(i)));
                    }
                }
            }
        }
        return lens;
    }

    let mins: Vec<usize> = caps.iter().map(|&c| c.min(min_floor)).collect();
    let min_sum: usize = mins.iter().sum();
    if min_sum > max_t {
        return mins;
    }
    let mut dp = vec![[f64::NEG_INFINITY; 2]; max_t + 1];
    dp[0][0] = 0.0;
    let mut choice = vec![vec![[0u8; 2]; max_t + 1]; b];
    let mut prev_gt4 = vec![vec![[0u8; 2]; max_t + 1]; b];
    let mut rem_mins = vec![0usize; b];
    for i in (0..b).rev() {
        rem_mins[i] = if i + 1 < b { rem_mins[i + 1] + mins[i + 1] } else { 0 };
    }

    for i in 0..b {
        let mut next = vec![[f64::NEG_INFINITY; 2]; max_t + 1];
        let cap_i = caps[i];
        let lo_i = mins[i];
        let mut gain = [0.0f64; 9];
        gain[1] = 1.0;
        for l in 2..=cap_i {
            let s = surv.get(i).and_then(|v| v.get(l - 2)).copied().unwrap_or(0.0);
            let sv = if s.is_finite() && s > 0.0 { s } else { 0.0 };
            gain[l] = gain[l - 1] + sv;
        }
        let rem_min = rem_mins[i];
        for t in 0..=(max_t - rem_min) {
            for gt4 in 0..2usize {
                let cur = dp[t][gt4];
                if !cur.is_finite() {
                    continue;
                }
                let hi = cap_i.min(max_t - rem_min - t);
                for l in lo_i..=hi {
                    let nt = t + l;
                    let ng = if gt4 != 0 || l > 4 { 1 } else { 0 };
                    let nv = cur + gain[l];
                    if nv > next[nt][ng] {
                        next[nt][ng] = nv;
                        choice[i][nt][ng] = l as u8;
                        prev_gt4[i][nt][ng] = gt4 as u8;
                    }
                }
            }
        }
        dp = next;
    }

    let first_t = if mode == MS_DP_R253D {
        let feasible = caps.iter().sum::<usize>().min(max_t);
        ms_r253d_floor().max(min_sum).min(feasible)
    } else {
        min_sum
    };
    let mut best_tps = f64::NEG_INFINITY;
    let mut best_t = first_t;
    let mut best_g = 0usize;
    for t in first_t..=max_t {
        for gt4 in 0..2usize {
            let exp_acc = dp[t][gt4];
            if !exp_acc.is_finite() {
                continue;
            }
            let prior_v = if mode == MS_DP_R253D {
                ms_r253d_verify_commit_ms(t, gt4 != 0)
            } else {
                ms_spec_est_verify_ms(t, gt4 != 0)
            };
            let est_v = lat_tracker
                .map(|lt| lt.estimate(t, gt4 != 0, prior_v))
                .unwrap_or(prior_v);
            let tps = exp_acc / (draft_cost_ms + est_v);
            if tps > best_tps {
                best_tps = tps;
                best_t = t;
                best_g = gt4;
            }
        }
    }

    let mut lens = mins.clone();
    let mut t = best_t;
    let mut g = best_g;
    for i in (0..b).rev() {
        let l = choice[i][t][g] as usize;
        if l == 0 {
            return mins;
        }
        lens[i] = l;
        let pg = prev_gt4[i][t][g] as usize;
        t -= l;
        g = pg;
    }
    lens
}

/// R243: Bounded T=16 shared-budget unequal-width verifier allocator for C2..=C8.
fn allocate_ms_spec_lengths_shared16(
    max_l: &[usize],
    surv: &[&[f64]],
    draft_cost_ms: f64,
    lat_tracker: Option<&crate::online_budget::MultiSeqLatencyTracker>,
    mode: usize,
) -> Vec<usize> {
    let min_floor = if max_l.len() <= 4 { 2usize } else { 1usize };
    allocate_ms_spec_lengths_bounded(max_l, surv, draft_cost_ms, lat_tracker, mode, 16, 8, min_floor, false)
}

/// Return the valid prefix width `1..=max_l` before any zero-padded trimmed draft slot `(prob=0, margin=0)`.
/// Guards against `INKLING_D5_HEAD_TRIM_K=3` advertising synthetic anchor rows when `C68=0` (Astra C2 P1-4).
fn valid_draft_len_from_conf(max_l: usize, probs: &[f32; 7], margins: &[f32; 7]) -> usize {
    let limit = max_l.clamp(1, 8);
    let mut valid = 1usize;
    for k in 0..(limit - 1) {
        if !probs[k].is_finite() || !margins[k].is_finite() || (probs[k] == 0.0 && margins[k] == 0.0) {
            break;
        }
        valid += 1;
    }
    valid
}

/// Convert raw DFlash2 per-position probs/margins into calibrated prefix survival probabilities `S(1..=k)`.
/// R223/Astra P2#6: Reject absent / all-zero or non-finite confidence vectors instead of mapping 0 -> 0.2209.
fn calibrated_prefix_survival(probs: &[f32; 7], margins: &[f32; 7]) -> [f64; 7] {
    let mut out = [0.0f64; 7];
    if probs.iter().any(|p| !p.is_finite())
        || margins.iter().any(|m| !m.is_finite())
        || probs.iter().all(|&p| p == 0.0)
    {
        return out;
    }
    let mut cum = 1.0f64;
    for k in 0..7 {
        // R252/Astra T3: Do not turn zero-padded trimmed slots (e.g. INKLING_D5_HEAD_TRIM_K=3) into positive survivals.
        if probs[k] == 0.0 && margins[k] == 0.0 {
            break;
        }
        let p = crate::runtime::calibrate_draft_slot_prob(k, probs[k], margins[k]).clamp(0.0, 1.0);
        cum *= p;
        out[k] = cum;
    }
    out
}

fn ms_spec_max_l_for_pos(pos: usize, desired_l: usize, max_kv_toks: usize) -> usize {
    if pos >= max_kv_toks {
        return 1;
    }
    let mut limit = desired_l.clamp(1, 8).min(max_kv_toks - pos);
    for boundary in [1024usize, 16384usize] {
        if pos < boundary && pos + limit > boundary {
            limit = boundary - pos;
        }
    }
    limit.max(1)
}

pub(crate) fn validate_prompt_token_ids(ids: &[u32]) -> Result<(), String> {
    let vocab_size = inkling_core::config::Inkling2Config::INKLING_2_MINI.vocab_size_unpadded as u32;
    if let Some(&bad) = ids.iter().find(|&&id| id >= vocab_size) {
        return Err(format!(
            "token id {} out of range (must be < {})",
            bad, vocab_size
        ));
    }
    Ok(())
}

fn resolve_prompt_ids(
    input: &PromptInput,
    tokenizer: &Tokenizer,
    add_special_tokens: bool,
) -> Result<Vec<u32>, String> {
    let ids = match input {
        PromptInput::Tokens(ids) => ids.clone(),
        PromptInput::BatchTokens(batches) => {
            if batches.len() > 1 {
                return Err(format!(
                    "batched prompts (len={}) are not supported on this endpoint yet",
                    batches.len()
                ));
            }
            batches.first().cloned().unwrap_or_default()
        }
        PromptInput::Text(s) => tokenizer
            .encode(s.as_str(), add_special_tokens)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| format!("tokenization failed: {}", e))?,
        PromptInput::BatchText(batches) => {
            if batches.len() > 1 {
                return Err(format!(
                    "batched prompts (len={}) are not supported on this endpoint yet",
                    batches.len()
                ));
            }
            match batches.first() {
                Some(s) => tokenizer
                    .encode(s.as_str(), add_special_tokens)
                    .map(|e| e.get_ids().to_vec())
                    .map_err(|e| format!("tokenization failed: {}", e))?,
                None => Vec::new(),
            }
        }
    };
    validate_prompt_token_ids(&ids)?;
    Ok(ids)
}

/// O(1) rolling-window UTF-8 safe incremental decoder.
/// Keeps only the last `CTX_WINDOW` tokens before `new_ids` to preserve BPE leading-space
/// context without O(N^2) full-prefix re-decoding on 4K+ token generations.
pub(crate) struct IncrementalUtf8Decoder {
    ctx_window: Vec<u32>,
    pending_ids: Vec<u32>,
}

impl IncrementalUtf8Decoder {
    const CTX_WINDOW: usize = 8;

    pub(crate) fn new(_capacity: usize) -> Self {
        Self {
            ctx_window: Vec::with_capacity(Self::CTX_WINDOW),
            pending_ids: Vec::with_capacity(16),
        }
    }

    fn decode_window(tokenizer: &Tokenizer, ctx: &[u32], tail: &[u32]) -> String {
        if tail.is_empty() {
            return String::new();
        }
        if ctx.is_empty() {
            return tokenizer.decode(tail, false).unwrap_or_default();
        }
        let ctx_str = tokenizer.decode(ctx, false).unwrap_or_default();
        let mut combined = Vec::with_capacity(ctx.len() + tail.len());
        combined.extend_from_slice(ctx);
        combined.extend_from_slice(tail);
        let full = tokenizer.decode(&combined, false).unwrap_or_default();
        if let Some(rest) = full.strip_prefix(&ctx_str) {
            return rest.to_string();
        }
        let mut start = ctx_str.len().min(full.len());
        while start > 0 && !full.is_char_boundary(start) {
            start -= 1;
        }
        full[start..].to_string()
    }

    pub(crate) fn push(&mut self, tokenizer: &Tokenizer, new_ids: &[u32]) -> String {
        if new_ids.is_empty() {
            return String::new();
        }
        self.pending_ids.extend_from_slice(new_ids);
        let delta = Self::decode_window(tokenizer, &self.ctx_window, &self.pending_ids);
        if delta.is_empty() {
            return String::new();
        }
        if !delta.ends_with('\u{FFFD}') {
            self.ctx_window.extend_from_slice(&self.pending_ids);
            if self.ctx_window.len() > Self::CTX_WINDOW {
                let drop_n = self.ctx_window.len() - Self::CTX_WINDOW;
                self.ctx_window.drain(0..drop_n);
            }
            self.pending_ids.clear();
            return delta;
        }
        // Trailing incomplete UTF-8 sequence: emit the longest valid prefix immediately so
        // complete characters never stall behind a trailing partial byte token.
        let mut best_k = 0usize;
        let mut best_delta = String::new();
        let search_lo = 1usize;
        let search_hi = self.pending_ids.len().saturating_sub(1);
        for k in (search_lo..=search_hi).rev() {
            let cand = Self::decode_window(tokenizer, &self.ctx_window, &self.pending_ids[..k]);
            if !cand.is_empty() && !cand.ends_with('\u{FFFD}') {
                best_k = k;
                best_delta = cand;
                break;
            }
        }
        if best_k > 0 {
            self.ctx_window.extend_from_slice(&self.pending_ids[..best_k]);
            if self.ctx_window.len() > Self::CTX_WINDOW {
                let drop_n = self.ctx_window.len() - Self::CTX_WINDOW;
                self.ctx_window.drain(0..drop_n);
            }
            self.pending_ids.drain(0..best_k);
            return best_delta;
        }
        String::new()
    }

    pub(crate) fn finish(&mut self, tokenizer: &Tokenizer) -> String {
        if self.pending_ids.is_empty() {
            return String::new();
        }
        let delta = Self::decode_window(tokenizer, &self.ctx_window, &self.pending_ids);
        self.ctx_window.extend_from_slice(&self.pending_ids);
        if self.ctx_window.len() > Self::CTX_WINDOW {
            let drop_n = self.ctx_window.len() - Self::CTX_WINDOW;
            self.ctx_window.drain(0..drop_n);
        }
        self.pending_ids.clear();
        delta
    }
}

static NEXT_TOOL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamChunkOut {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamPhase {
    Initial,
    Between,
    Thinking,
    Text,
    ToolJson,
    Finished,
}

/// Stateful streaming decoder for Inkling-2-Mini markers:
/// `<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`,
/// `<|content_invoke_tool_json|>`, `<|end_message|>`, and `<|content_model_end_sampling|>`.
/// Buffers partial marker prefixes split across chunks so markers never leak into output.
/// - `<|end_message|>` closes the current block (thinking, text, or tool call) and returns to `Between`.
/// - `<|content_model_end_sampling|>` (EOS 200006) stops output when `ignore_eos == false`, or
///   transitions to `Between` when `ignore_eos == true` so continued tokens still stream intact.
/// - `<|content_invoke_tool_json|>` is entered only from `Between`, parses JSON string-escape state
///   so embedded markers inside JSON strings never leak into `content`, requires `<|end_message|>`
///   to finalize, and fails closed on conflicting/invalid names, invalid args, oversized hints, or truncation.
pub struct InklingStreamParser {
    phase: StreamPhase,
    pending: String,
    hit_stop_marker: bool,
    ignore_eos: bool,
    tool_name_hint: String,
    tool_name_overflow: bool,
    tool_json_buf: String,
    json_in_str: bool,
    json_escaped: bool,
    next_tool_idx: usize,
    call_prefix: String,
    malformed_tool_calls: usize,
}

const STREAM_MARKERS: [&str; 6] = [
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|content_model_end_sampling|>",
    "<|end_message|>",
];

const TOOL_CLOSE_MARKERS: [&str; 2] = [
    "<|end_message|>",
    "<|content_model_end_sampling|>",
];

struct StrictJsonValue(Value);

impl<'de> serde::Deserialize<'de> for StrictJsonValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct StrictVisitor;

        impl<'de> serde::de::Visitor<'de> for StrictVisitor {
            type Value = StrictJsonValue;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any valid JSON value without duplicate object keys")
            }

            fn visit_bool<E>(self, v: bool) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Bool(v)))
            }

            fn visit_i64<E>(self, v: i64) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Number(v.into())))
            }

            fn visit_u64<E>(self, v: u64) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Number(v.into())))
            }

            fn visit_f64<E>(self, v: f64) -> std::result::Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                serde_json::Number::from_f64(v)
                    .map(|n| StrictJsonValue(Value::Number(n)))
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }

            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::String(v.to_string())))
            }

            fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::String(v)))
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E> {
                Ok(StrictJsonValue(Value::Null))
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let mut vec = Vec::new();
                while let Some(elem) = seq.next_element::<StrictJsonValue>()? {
                    vec.push(elem.0);
                }
                Ok(StrictJsonValue(Value::Array(vec)))
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut out = Map::new();
                while let Some((k, v)) = map.next_entry::<String, StrictJsonValue>()? {
                    if out.contains_key(&k) {
                        return Err(serde::de::Error::custom(format!("duplicate JSON key: {k}")));
                    }
                    out.insert(k, v.0);
                }
                Ok(StrictJsonValue(Value::Object(out)))
            }
        }

        deserializer.deserialize_any(StrictVisitor)
    }
}

fn parse_inkling_tool_json(
    raw_json: &str,
    name_hint: &str,
    name_overflow: bool,
) -> Option<(String, String)> {
    if name_overflow {
        return None;
    }
    let trimmed = raw_json.trim();
    if trimmed.is_empty() {
        return None;
    }
    let val: Value = serde_json::from_str::<StrictJsonValue>(trimmed).ok()?.0;
    let obj = val.as_object()?;
    let hint_clean = name_hint.trim();

    let name = match obj.get("name") {
        Some(Value::String(s)) => {
            let jn = s.trim();
            if jn.is_empty() {
                return None;
            }
            if !hint_clean.is_empty() && hint_clean != jn {
                return None;
            }
            jn.to_string()
        }
        Some(_) => return None, // explicit non-string "name" is invalid
        None => {
            if hint_clean.is_empty() {
                return None;
            }
            hint_clean.to_string()
        }
    };

    let args_val = match (obj.get("args"), obj.get("arguments")) {
        (Some(a), None) => Some(a),
        (None, Some(a)) => Some(a),
        (None, None) => None,
        (Some(_), Some(_)) => return None, // contradictory args keys
    };
    let arguments = match args_val {
        None => "{}".to_string(),
        Some(Value::Object(_)) => serde_json::to_string(args_val.unwrap()).ok()?,
        Some(Value::String(s)) => {
            let inner: Value = serde_json::from_str::<StrictJsonValue>(s.trim()).ok()?.0;
            if !inner.is_object() {
                return None;
            }
            serde_json::to_string(&inner).ok()?
        }
        Some(_) => return None, // null/array/bool/number args rejected
    };
    Some((name, arguments))
}

impl Default for InklingStreamParser {
    fn default() -> Self {
        Self::new(false)
    }
}

impl InklingStreamParser {
    pub fn new(ignore_eos: bool) -> Self {
        Self::new_with_phase(ignore_eos, StreamPhase::Initial)
    }

    pub fn new_in_text(ignore_eos: bool) -> Self {
        Self::new_with_phase(ignore_eos, StreamPhase::Text)
    }

    fn new_with_phase(ignore_eos: bool, phase: StreamPhase) -> Self {
        let seq = NEXT_TOOL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
        Self {
            phase,
            pending: String::new(),
            hit_stop_marker: false,
            ignore_eos,
            tool_name_hint: String::new(),
            tool_name_overflow: false,
            tool_json_buf: String::new(),
            json_in_str: false,
            json_escaped: false,
            next_tool_idx: 0,
            call_prefix: format!("call_inkling_{seq}"),
            malformed_tool_calls: 0,
        }
    }

    pub fn hit_stop_marker(&self) -> bool {
        self.hit_stop_marker
    }

    pub fn malformed_tool_calls(&self) -> usize {
        self.malformed_tool_calls
    }

    #[allow(dead_code)]
    pub fn emitted_tool_calls(&self) -> usize {
        self.next_tool_idx
    }

    fn reset_tool_state(&mut self) {
        self.tool_json_buf.clear();
        self.tool_name_hint.clear();
        self.tool_name_overflow = false;
        self.json_in_str = false;
        self.json_escaped = false;
    }

    fn discard_tool_block(&mut self) {
        self.malformed_tool_calls += 1;
        self.reset_tool_state();
    }

    fn push_segment(&mut self, seg: &str, reasoning: &mut String, content: &mut String) {
        if seg.is_empty() {
            return;
        }
        match self.phase {
            StreamPhase::Thinking => reasoning.push_str(seg),
            StreamPhase::Initial | StreamPhase::Text => content.push_str(seg),
            StreamPhase::Between => {
                if !self.tool_name_overflow {
                    if self.tool_name_hint.len() + seg.len() > 128 {
                        self.tool_name_overflow = true;
                        self.tool_name_hint.clear();
                    } else {
                        self.tool_name_hint.push_str(seg);
                    }
                }
            }
            StreamPhase::ToolJson => {
                self.tool_json_buf.push_str(seg);
            }
            StreamPhase::Finished => {}
        }
    }

    fn finalize_tool_block(&mut self, tool_calls: &mut Vec<ParsedToolCall>) {
        if self.tool_json_buf.trim().is_empty() {
            self.discard_tool_block();
            return;
        }
        match parse_inkling_tool_json(
            &self.tool_json_buf,
            &self.tool_name_hint,
            self.tool_name_overflow,
        ) {
            Some((name, arguments)) => {
                let idx = self.next_tool_idx;
                self.next_tool_idx += 1;
                tool_calls.push(ParsedToolCall {
                    index: idx,
                    id: format!("{}_{}", self.call_prefix, idx),
                    name,
                    arguments,
                });
            }
            None => {
                self.malformed_tool_calls += 1;
            }
        }
        self.reset_tool_state();
    }

    fn longest_marker_prefix_suffix(s: &str, markers: &[&str]) -> usize {
        let max_check = markers
            .iter()
            .map(|m| m.len().saturating_sub(1))
            .max()
            .unwrap_or(0)
            .min(s.len());
        for len in (1..=max_check).rev() {
            let start = s.len() - len;
            if !s.is_char_boundary(start) {
                continue;
            }
            let suffix = &s[start..];
            if markers.iter().any(|m| m.starts_with(suffix)) {
                return len;
            }
        }
        0
    }

    pub fn push(&mut self, delta: &str) -> StreamChunkOut {
        if self.phase == StreamPhase::Finished || delta.is_empty() {
            return StreamChunkOut::default();
        }
        self.pending.push_str(delta);

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();

        loop {
            if self.phase == StreamPhase::Finished || self.pending.is_empty() {
                break;
            }
            if self.phase == StreamPhase::ToolJson {
                if self.json_in_str {
                    // Consume JSON string literal verbatim; embedded marker-like text never leaks or terminates.
                    let mut consumed = 0usize;
                    for (idx, ch) in self.pending.char_indices() {
                        self.tool_json_buf.push(ch);
                        consumed = idx + ch.len_utf8();
                        if self.json_escaped {
                            self.json_escaped = false;
                        } else if ch == '\\' {
                            self.json_escaped = true;
                        } else if ch == '"' {
                            self.json_in_str = false;
                            break;
                        }
                    }
                    self.pending.drain(..consumed);
                    continue;
                }
                // Outside JSON string: stop at either quote start `"` or earliest close/EOS marker.
                let quote_pos = self.pending.find('"');
                let mut earliest_marker: Option<(usize, &str)> = None;
                for &marker in &TOOL_CLOSE_MARKERS {
                    if let Some(pos) = self.pending.find(marker) {
                        if earliest_marker.is_none_or(|(best_pos, _)| pos < best_pos) {
                            earliest_marker = Some((pos, marker));
                        }
                    }
                }
                match (quote_pos, earliest_marker) {
                    (Some(qp), Some((mp, _))) if qp < mp => {
                        let head = self.pending[..=qp].to_string();
                        self.tool_json_buf.push_str(&head);
                        self.pending.drain(..=qp);
                        self.json_in_str = true;
                        self.json_escaped = false;
                        continue;
                    }
                    (Some(qp), None) => {
                        let head = self.pending[..=qp].to_string();
                        self.tool_json_buf.push_str(&head);
                        self.pending.drain(..=qp);
                        self.json_in_str = true;
                        self.json_escaped = false;
                        continue;
                    }
                    (_, Some((mp, marker))) => {
                        let head = self.pending[..mp].to_string();
                        self.tool_json_buf.push_str(&head);
                        let after = mp + marker.len();
                        let rest = self.pending[after..].to_string();
                        self.pending = rest;
                        if marker == "<|end_message|>" {
                            self.finalize_tool_block(&mut tool_calls);
                            self.phase = StreamPhase::Between;
                        } else {
                            // Unterminated tool block hit EOS directly -> fail-closed discard.
                            self.discard_tool_block();
                            self.hit_stop_marker = true;
                            if self.ignore_eos {
                                self.phase = StreamPhase::Between;
                            } else {
                                self.phase = StreamPhase::Finished;
                                self.pending.clear();
                                break;
                            }
                        }
                        continue;
                    }
                    (None, None) => {
                        let keep = Self::longest_marker_prefix_suffix(&self.pending, &TOOL_CLOSE_MARKERS);
                        let flush_end = self.pending.len() - keep;
                        if flush_end > 0 {
                            let head = self.pending[..flush_end].to_string();
                            self.tool_json_buf.push_str(&head);
                            self.pending.drain(..flush_end);
                        }
                        break;
                    }
                }
            }

            let mut earliest: Option<(usize, &str)> = None;
            for &marker in &STREAM_MARKERS {
                if let Some(pos) = self.pending.find(marker) {
                    if earliest.is_none_or(|(best_pos, _)| pos < best_pos) {
                        earliest = Some((pos, marker));
                    }
                }
            }
            if let Some((pos, marker)) = earliest {
                let head = self.pending[..pos].to_string();
                self.push_segment(&head, &mut reasoning, &mut content);
                let after = pos + marker.len();
                let rest = self.pending[after..].to_string();
                self.pending = rest;
                match marker {
                    "<|message_model|>" => {
                        self.reset_tool_state();
                        if self.phase != StreamPhase::Finished {
                            self.phase = StreamPhase::Between;
                        }
                    }
                    "<|content_thinking|>" => {
                        self.reset_tool_state();
                        self.phase = StreamPhase::Thinking;
                    }
                    "<|content_text|>" => {
                        self.reset_tool_state();
                        self.phase = StreamPhase::Text;
                    }
                    "<|content_invoke_tool_json|>" => {
                        if self.phase == StreamPhase::Between {
                            self.tool_json_buf.clear();
                            self.json_in_str = false;
                            self.json_escaped = false;
                            self.phase = StreamPhase::ToolJson;
                        }
                        // Inside Thinking/Text/Initial: ignore marker so embedded invocations never emit tool calls.
                    }
                    "<|end_message|>" => {
                        self.reset_tool_state();
                        self.phase = StreamPhase::Between;
                    }
                    "<|content_model_end_sampling|>" => {
                        self.reset_tool_state();
                        self.hit_stop_marker = true;
                        if self.ignore_eos {
                            self.phase = StreamPhase::Between;
                        } else {
                            self.phase = StreamPhase::Finished;
                            self.pending.clear();
                            break;
                        }
                    }
                    _ => {}
                }
            } else {
                let keep = Self::longest_marker_prefix_suffix(&self.pending, &STREAM_MARKERS);
                let flush_end = self.pending.len() - keep;
                if flush_end > 0 {
                    let head = self.pending[..flush_end].to_string();
                    self.push_segment(&head, &mut reasoning, &mut content);
                    self.pending.drain(..flush_end);
                }
                break;
            }
        }

        StreamChunkOut {
            reasoning: if reasoning.is_empty() { None } else { Some(reasoning) },
            content: if content.is_empty() { None } else { Some(content) },
            tool_calls,
        }
    }

    pub fn finish(&mut self) -> StreamChunkOut {
        if self.phase == StreamPhase::Finished {
            self.pending.clear();
            return StreamChunkOut::default();
        }
        let mut reasoning = String::new();
        let mut content = String::new();
        let tail = std::mem::take(&mut self.pending);
        if self.phase == StreamPhase::ToolJson {
            // Unterminated tool block at EOF -> fail-closed discard (never emit without <|end_message|>).
            self.discard_tool_block();
            self.phase = StreamPhase::Between;
        } else if !tail.is_empty() {
            self.push_segment(&tail, &mut reasoning, &mut content);
        }
        StreamChunkOut {
            reasoning: if reasoning.is_empty() { None } else { Some(reasoning) },
            content: if content.is_empty() { None } else { Some(content) },
            tool_calls: Vec::new(),
        }
    }
}

/// Split raw Inkling-2-Mini decoded output into `(reasoning_content, clean_content, tool_calls)`
/// using the exact same `InklingStreamParser` state machine as SSE streaming so streaming and
/// non-streaming outputs match identically.
#[cfg(test)]
fn split_inkling_output(raw: &str, ignore_eos: bool) -> (Option<String>, String, Vec<ParsedToolCall>) {
    split_inkling_output_with_phase(raw, ignore_eos, false)
}

pub(crate) fn split_inkling_output_with_phase(
    raw: &str,
    ignore_eos: bool,
    start_in_text: bool,
) -> (Option<String>, String, Vec<ParsedToolCall>) {
    let mut p = if start_in_text {
        InklingStreamParser::new_in_text(ignore_eos)
    } else {
        InklingStreamParser::new(ignore_eos)
    };
    let mut r = String::new();
    let mut c = String::new();
    let mut tcs = Vec::new();
    let o1 = p.push(raw);
    if let Some(rs) = o1.reasoning {
        r.push_str(&rs);
    }
    if let Some(cs) = o1.content {
        c.push_str(&cs);
    }
    tcs.extend(o1.tool_calls);
    let o2 = p.finish();
    if let Some(rs) = o2.reasoning {
        r.push_str(&rs);
    }
    if let Some(cs) = o2.content {
        c.push_str(&cs);
    }
    tcs.extend(o2.tool_calls);
    let r_trim = r.trim().to_string();
    let c_out = if start_in_text {
        c
    } else {
        c.trim().to_string()
    };
    (if r_trim.is_empty() { None } else { Some(r_trim) }, c_out, tcs)
}

fn usage_json(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens
        }
    })
}

pub(crate) struct ServerMeta {
    pub(crate) budget: MemoryBudgetPlan,
    pub(crate) adapter_slots: BTreeMap<String, i32>,
    pub(crate) max_concurrent_seqs: usize,
    pub(crate) max_context_tokens: usize,
    pub(crate) worker_alive: Arc<AtomicBool>,
    pub(crate) tokenizer: Arc<Tokenizer>,
}

impl ServerMeta {
    pub(crate) fn resolve_slot(&self, model_name: &str) -> Result<i32> {
        if model_name == "base" || model_name == "Inkling-2-Mini" {
            return Ok(-1);
        }
        self.adapter_slots
            .get(model_name)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("unknown model or adapter '{}'", model_name))
    }
}

pub(crate) enum GenEvent {
    Tokens(Vec<u32>),
    Done(StreamGenResult),
    Error(String),
}

pub(crate) struct GenJob {
    prompt_ids: Vec<u32>,
    vision: Option<Vec<(PreprocessedImage, usize)>>,
    max_tokens: usize,
    adapter_slot: i32,
    ignore_eos: bool,
    cache_salt: Option<String>,
    arrival_at: Instant,
    event_tx: mpsc::Sender<GenEvent>,
    client_closed: Arc<AtomicBool>,
}

struct ClientClosedGuard(Arc<AtomicBool>);
impl Drop for ClientClosedGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

pub(crate) enum EngineMsg {
    Generate(GenJob),
    ScoreLogprobs {
        prompt_ids: Vec<u32>,
        adapter_slot: i32,
        reply_tx: mpsc::Sender<Result<Vec<Option<f32>>>>,
    },
    GenerateChatLogprobs {
        prompt_ids: Vec<u32>,
        max_tokens: usize,
        adapter_slot: i32,
        ignore_eos: bool,
        top_k: usize,
        reply_tx: mpsc::Sender<Result<crate::runtime::GreedyLogprobsResult>>,
    },
}

fn make_adapter_desc(slot: i32) -> Option<AdapterDescriptor> {
    if slot < 0 {
        return None;
    }
    Some(AdapterDescriptor {
        id: (slot + 1) as u32,
        name: format!("slot-{}", slot),
        num_modules: 264,
        attn_rank: 64,
        ctrl_rank: 16,
        size_bytes: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
    })
}

fn make_scheduler_for(rt: &InklingEngineRuntime) -> Result<MultiLoraScheduler> {
    let mut req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
    req.min_global_kv_tokens = (rt.budget.allocated_global_kv_pages as usize * 128) as u64;
    req.max_global_kv_tokens = Some(req.min_global_kv_tokens);
    req.max_concurrent_seqs = rt.max_concurrent_seqs as u32;
    req.max_resident_loras = rt.max_lora_slots as u32;
    req.kv_dtype = rt.budget.kv_dtype;
    MultiLoraScheduler::new(&req)
}

fn engine_worker(
    mut rt: InklingEngineRuntime,
    rx: mpsc::Receiver<EngineMsg>,
    worker_alive: Arc<AtomicBool>,
) {
    struct WorkerAliveGuard(Arc<AtomicBool>);
    impl Drop for WorkerAliveGuard {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }
    let _alive_guard = WorkerAliveGuard(worker_alive);

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    if !std::env::var("INKLING_PIN_X925").is_ok_and(|v| v == "0") {
        // DGX Spark GB10 Grace topology: Cortex-X925 P-cores = 5-9, 15-19 (3.9 GHz)
        // Cortex-A725 E-cores = 0-4, 10-14 (2.8 GHz). Pin GPU worker to X925 via raw syscall.
        #[repr(C)]
        struct CpuSet {
            bits: [u64; 16],
        }
        let mut cs = CpuSet { bits: [0u64; 16] };
        for cpu in [5usize, 6, 7, 8, 9, 15, 16, 17, 18, 19] {
            cs.bits[cpu / 64] |= 1u64 << (cpu % 64);
        }
        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
        }
        let rc = unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &cs) };
        eprintln!("[WORKER] sched_setaffinity(X925 5-9,15-19) rc={}", rc);
    }

    let mut sched = match make_scheduler_for(&rt) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[WORKER] FATAL: failed to create MultiLoraScheduler: {}", e);
            return;
        }
    };

    struct PrefillingSeq {
        seq_id: u64,
        seq_slot: i32,
        adapter_slot: i32,
        adapter_id: Option<u32>,
        prompt_ids: Vec<u32>,
        vision: Option<Vec<(PreprocessedImage, usize)>>,
        prefill_pos: usize,
        max_tokens: usize,
        ignore_eos: bool,
        arrival_at: Instant,
        event_tx: mpsc::Sender<GenEvent>,
        client_closed: Arc<AtomicBool>,
    }

    struct ActiveSeq {
        seq_id: u64,
        seq_slot: i32,
        adapter_slot: i32,
        adapter_id: Option<u32>,
        pos: usize,
        next_tok: u32,
        max_tokens: usize,
        ignore_eos: bool,
        out: Vec<u32>,
        hit_eos: bool,
        ttft_ms: f64,
        t_dec: Instant,
        first_emitted: usize,
        cached_prompt_tokens: usize,
        dflash_valid: bool,
        spec_ema_accept: f32,
        dflash_cooldown: u8,
        dflash_zero_alloc_streak: u8,
        history: Vec<u32>,
        sam: RollingSuffixMatcher,
        event_tx: mpsc::Sender<GenEvent>,
        client_closed: Arc<AtomicBool>,
    }

    let eos = Inkling2Config::INKLING_2_MINI.eos_token_id;
    let ms_global_cap = rt.gpu.dflash_ms_global_cap();
    let max_kv_toks = (rt.budget.allocated_global_kv_pages as usize) * PAGE_SIZE;
    let use_ms_spec = ms_spec_enabled() && rt.dflash_loaded && ms_global_cap > 0;
    let mut pending_gen: VecDeque<GenJob> = VecDeque::new();
    let mut pending_lp: VecDeque<(Vec<u32>, i32, mpsc::Sender<Result<Vec<Option<f32>>>>)> = VecDeque::new();
    let mut pending_chat_lp: VecDeque<(Vec<u32>, usize, i32, bool, usize, mpsc::Sender<Result<crate::runtime::GreedyLogprobsResult>>)> = VecDeque::new();
    let mut prefilling: VecDeque<PrefillingSeq> = VecDeque::new();
    let mut active: Vec<ActiveSeq> = Vec::new();
    let mut ran_multiseq = false;
    let mut clean_after_reset = [false; 16];
    let mut short_pf_streak: usize = 0;
    let mut coalesce_deadline: Option<Instant> = None;
    let first_arrival_probe_us: u64 = std::env::var("INKLING_FIRST_ARRIVAL_PROBE_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(1200)
        .min(10_000);
    let long_dp_fix: bool = std::env::var("INKLING_MS_LONG_DP_FIX")
        .ok()
        .as_deref()
        != Some("0");
    let use_online_budget = crate::online_budget::online_budget_enabled();
    let mut ms_lat_tracker = if use_online_budget {
        Some(crate::online_budget::MultiSeqLatencyTracker::new())
    } else {
        None
    };

    let drain_incoming = |rx: &mpsc::Receiver<EngineMsg>,
                          pg: &mut VecDeque<GenJob>,
                          pl: &mut VecDeque<(Vec<u32>, i32, mpsc::Sender<Result<Vec<Option<f32>>>>)>,
                          pcl: &mut VecDeque<(Vec<u32>, usize, i32, bool, usize, mpsc::Sender<Result<crate::runtime::GreedyLogprobsResult>>)>| {
        while let Ok(msg) = rx.try_recv() {
            match msg {
                EngineMsg::Generate(j) => pg.push_back(j),
                EngineMsg::ScoreLogprobs { prompt_ids, adapter_slot, reply_tx } => {
                    pl.push_back((prompt_ids, adapter_slot, reply_tx));
                }
                EngineMsg::GenerateChatLogprobs { prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx } => {
                    pcl.push_back((prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx));
                }
            }
        }
    };

    let abort_all = |sched: &mut MultiLoraScheduler,
                     prefilling: &mut VecDeque<PrefillingSeq>,
                     active: &mut Vec<ActiveSeq>,
                     msg: &str| {
        for pf in prefilling.drain(..) {
            let _ = sched.finish_sequence(pf.seq_id);
            let _ = pf.event_tx.send(GenEvent::Error(msg.to_string()));
        }
        for item in active.drain(..) {
            let _ = sched.finish_sequence(item.seq_id);
            let _ = item.event_tx.send(GenEvent::Error(msg.to_string()));
        }
    };

    loop {
        if active.is_empty() && prefilling.is_empty() && pending_gen.is_empty() && pending_lp.is_empty() && pending_chat_lp.is_empty() {
            match rx.recv() {
                Ok(EngineMsg::Generate(j)) => pending_gen.push_back(j),
                Ok(EngineMsg::ScoreLogprobs { prompt_ids, adapter_slot, reply_tx }) => {
                    pending_lp.push_back((prompt_ids, adapter_slot, reply_tx));
                }
                Ok(EngineMsg::GenerateChatLogprobs { prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx }) => {
                    pending_chat_lp.push_back((prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx));
                }
                Err(_) => break,
            }
        }
        drain_incoming(&rx, &mut pending_gen, &mut pending_lp, &mut pending_chat_lp);

        // Drop already-disconnected jobs before admission or solo execution.
        pending_gen.retain(|j| !j.client_closed.load(Ordering::Acquire));

        // Handle logprobs strictly when no multi-seq batch is active (keeps KV pool clean).
        if active.is_empty() && prefilling.is_empty() {
            if ran_multiseq {
                if let Err(e) = rt.gpu.reset_kv() {
                    eprintln!("[WORKER] FATAL: reset_kv failed: {}", e);
                    return;
                }
                clean_after_reset = [false; 16];
                sched.reset_if_empty();
                ran_multiseq = false;
            }
            if !coalesce_deadline.is_some_and(|d| !pending_gen.is_empty() && Instant::now() >= d) {
                if let Some((pids, slot, reply_tx)) = pending_lp.pop_front() {
                    clean_after_reset[0] = false;
                    let res = rt.score_prompt_logprobs(&pids, slot);
                    let _ = reply_tx.send(res);
                    continue;
                }
                if let Some((pids, max_toks, slot, ignore_eos, top_k, reply_tx)) = pending_chat_lp.pop_front() {
                    clean_after_reset[0] = false;
                    let res = rt.generate_chat_greedy_with_logprobs(&pids, max_toks, slot, ignore_eos, top_k);
                    let _ = reply_tx.send(res);
                    continue;
                }
            }
        }

        // R239 (spark.cu #4): optional short first-arrival burst probe before solo fast path.
        if first_arrival_probe_us > 0
            && active.is_empty()
            && prefilling.is_empty()
            && pending_gen.len() == 1
            && pending_lp.is_empty()
            && pending_chat_lp.is_empty()
            && rt.max_concurrent_seqs >= 2
            && pending_gen.front().is_some_and(|j| {
                j.vision.is_none()
                    && j.adapter_slot < 0
                    && (18..=513).contains(&j.prompt_ids.len())
            })
        {
            match rx.recv_timeout(std::time::Duration::from_micros(first_arrival_probe_us)) {
                Ok(EngineMsg::Generate(j)) => {
                    if !j.client_closed.load(Ordering::Acquire) {
                        pending_gen.push_back(j);
                    }
                }
                Ok(EngineMsg::ScoreLogprobs { prompt_ids, adapter_slot, reply_tx }) => {
                    pending_lp.push_back((prompt_ids, adapter_slot, reply_tx));
                }
                Ok(EngineMsg::GenerateChatLogprobs { prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx }) => {
                    pending_chat_lp.push_back((prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx));
                }
                Err(mpsc::RecvTimeoutError::Timeout)
                | Err(mpsc::RecvTimeoutError::Disconnected) => {}
            }
            drain_incoming(&rx, &mut pending_gen, &mut pending_lp, &mut pending_chat_lp);
            pending_gen.retain(|j| !j.client_closed.load(Ordering::Acquire));
        }

        // Zero-regression C=1 fast path: when only ONE request is active/queued, run
        // yieldable DDTree + SAM-256 + prefix-cache! Never yield when max_concurrent_seqs < 2.
        // Vision requests bypass the solo prefix-cache fast path so they always go through prefill overrides.
        if active.is_empty()
            && prefilling.is_empty()
            && pending_gen.len() == 1
            && pending_lp.is_empty()
            && pending_chat_lp.is_empty()
            && pending_gen.front().is_some_and(|j| j.vision.is_none())
        {
            let job = pending_gen.pop_front().unwrap();
            // Solo path owns slot 0 directly; invalidate its clean bit so promotion/reuse resets cleanly.
            clean_after_reset[0] = false;
            let event_tx = job.event_tx.clone();
            let closed_tok = Arc::clone(&job.client_closed);
            let mut client_ok = true;
            let mut on_tokens = |ids: &[u32]| -> bool {
                if closed_tok.load(Ordering::Acquire) || event_tx.send(GenEvent::Tokens(ids.to_vec())).is_err() {
                    client_ok = false;
                    return false;
                }
                client_ok
            };
            let can_yield = rt.max_concurrent_seqs >= 2;
            let mut new_msgs: Vec<EngineMsg> = Vec::new();
            let mut should_yield = || -> bool {
                if !can_yield {
                    return false;
                }
                while let Ok(msg) = rx.try_recv() {
                    new_msgs.push(msg);
                }
                new_msgs.iter().any(|m| match m {
                    EngineMsg::Generate(j) => !j.client_closed.load(Ordering::Acquire),
                    EngineMsg::ScoreLogprobs { .. } | EngineMsg::GenerateChatLogprobs { .. } => false,
                })
            };
            let gen_res = if rt.dflash_loaded {
                rt.generate_speculative_stream_yieldable(
                    &job.prompt_ids,
                    job.max_tokens,
                    job.adapter_slot,
                    job.ignore_eos,
                    job.cache_salt.as_deref(),
                    &mut on_tokens,
                    &mut should_yield,
                )
            } else {
                rt.generate_greedy_graph_stream(
                    &job.prompt_ids,
                    job.max_tokens,
                    job.adapter_slot,
                    job.ignore_eos,
                    job.cache_salt.as_deref(),
                    &mut on_tokens,
                )
                .map(|r| (r, None))
            };
            for msg in new_msgs {
                match msg {
                    EngineMsg::Generate(j) => {
                        if !j.client_closed.load(Ordering::Acquire) {
                            pending_gen.push_back(j);
                        }
                    }
                    EngineMsg::ScoreLogprobs { prompt_ids, adapter_slot, reply_tx } => {
                        pending_lp.push_back((prompt_ids, adapter_slot, reply_tx));
                    }
                    EngineMsg::GenerateChatLogprobs { prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx } => {
                        pending_chat_lp.push_back((prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx));
                    }
                }
            }
            match gen_res {
                Ok((res, Some((yield_pos, next_tok)))) if client_ok && can_yield => {
                    // Promote C=1 request seamlessly on slot 0 into continuous batching!
                    sched.reset_if_empty();
                    let desc = make_adapter_desc(job.adapter_slot);
                    let adapter_id = desc.as_ref().map(|d| d.id);
                    match sched.admit_sequence(desc, yield_pos) {
                        Ok(seq_id) => {
                            let (seq_slot, pages) = {
                                let st = sched.kv.get_sequence(seq_id).unwrap();
                                (st.swa_slot as i32, st.global_blocks.clone())
                            };
                            let identity_ok = seq_slot == 0
                                && pages.iter().enumerate().all(|(idx, &p)| p as usize == idx);
                            if !identity_ok {
                                let _ = sched.finish_sequence(seq_id);
                                let _ = job.event_tx.send(GenEvent::Error(
                                    "internal error: C=1 promotion lost slot-0 identity page mapping".to_string(),
                                ));
                                if let Err(e) = rt.gpu.reset_kv() {
                                    eprintln!("[WORKER] FATAL: reset_kv failed after promotion error: {}", e);
                                    return;
                                }
                                sched.reset_if_empty();
                            } else if let Err(e) = rt.gpu.set_seq_block_table(seq_slot, &pages) {
                                let _ = sched.finish_sequence(seq_id);
                                let _ = job.event_tx.send(GenEvent::Error(e.to_string()));
                                if let Err(re) = rt.gpu.reset_kv() {
                                    eprintln!("[WORKER] FATAL: reset_kv failed after block-table upload error: {}", re);
                                    return;
                                }
                                sched.reset_if_empty();
                            } else {
                                let emitted = res.generated_tokens.len();
                                let mut history = Vec::with_capacity(job.prompt_ids.len() + emitted);
                                history.extend_from_slice(&job.prompt_ids);
                                history.extend_from_slice(&res.generated_tokens);
                                let mut sam = RollingSuffixMatcher::new();
                                if use_ms_spec {
                                    sam.sync_before_query_with_digits(&history, &rt.digit_codec);
                                }
                                active.push(ActiveSeq {
                                    seq_id,
                                    seq_slot,
                                    adapter_slot: job.adapter_slot,
                                    adapter_id,
                                    pos: yield_pos,
                                    next_tok,
                                    max_tokens: job.max_tokens,
                                    ignore_eos: job.ignore_eos,
                                    out: res.generated_tokens,
                                    hit_eos: res.hit_eos,
                                    ttft_ms: res.ttft_ms,
                                    t_dec: Instant::now(),
                                    first_emitted: emitted,
                                    cached_prompt_tokens: res.cached_prompt_tokens,
                                    dflash_valid: use_ms_spec && yield_pos <= ms_global_cap,
                                    spec_ema_accept: 2.5,
                                    dflash_cooldown: 0,
                                    dflash_zero_alloc_streak: 0,
                                    history,
                                    sam,
                                    event_tx: job.event_tx,
                                    client_closed: job.client_closed,
                                });
                                ran_multiseq = true;
                            }
                        }
                        Err(e) => {
                            let _ = job.event_tx.send(GenEvent::Error(e.to_string()));
                        }
                    }
                }
                Ok((_res, Some(_))) if client_ok => {
                    // Should be unreachable because can_yield is false when max_concurrent_seqs < 2.
                    let _ = job.event_tx.send(GenEvent::Error(
                        "internal error: solo fast path yielded without concurrency".to_string(),
                    ));
                }
                Ok((res, _)) => {
                    let _ = job.event_tx.send(GenEvent::Done(res));
                }
                Err(e) => {
                    let _ = job.event_tx.send(GenEvent::Error(e.to_string()));
                }
            }
            continue;
        }

        if pending_gen.is_empty() {
            coalesce_deadline = None;
        }

        // Bounded 4ms burst-coalesce for concurrent short base prompts (no effect on C=1 or long >513-tok prompts).
        let mut force_admit_cohort = false;
        if active.is_empty()
            && prefilling.is_empty()
            && pending_gen.len() >= 2
            && pending_gen.len() < rt.max_concurrent_seqs
            && pending_lp.is_empty()
            && pending_gen
                .iter()
                .all(|j| j.adapter_slot == -1 && (18..=513).contains(&j.prompt_ids.len()))
        {
            let deadline = *coalesce_deadline
                .get_or_insert_with(|| Instant::now() + std::time::Duration::from_millis(4));
            while pending_gen.len() < rt.max_concurrent_seqs && pending_lp.is_empty() {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                if rem.is_zero() {
                    break;
                }
                match rx.recv_timeout(rem) {
                    Ok(EngineMsg::Generate(j)) => {
                        if !j.client_closed.load(Ordering::Acquire) {
                            pending_gen.push_back(j);
                        }
                    }
                    Ok(EngineMsg::ScoreLogprobs { prompt_ids, adapter_slot, reply_tx }) => {
                        pending_lp.push_back((prompt_ids, adapter_slot, reply_tx));
                        break;
                    }
                    Ok(EngineMsg::GenerateChatLogprobs { prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx }) => {
                        pending_chat_lp.push_back((prompt_ids, max_tokens, adapter_slot, ignore_eos, top_k, reply_tx));
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout)
                    | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
            drain_incoming(&rx, &mut pending_gen, &mut pending_lp, &mut pending_chat_lp);
            pending_gen.retain(|j| !j.client_closed.load(Ordering::Acquire));
            if pending_gen.is_empty() {
                coalesce_deadline = None;
            } else if !pending_lp.is_empty() {
                if Instant::now() < deadline {
                    continue;
                }
                force_admit_cohort = true;
            }
        } else if coalesce_deadline.is_some_and(|d| Instant::now() >= d) && !pending_gen.is_empty() {
            force_admit_cohort = true;
        }

        // Admit pending jobs into `prefilling` (stop admitting when ScoreLogprobs waits unless cohort deadline expired).
        if active.is_empty() && prefilling.is_empty() && !pending_gen.is_empty() {
            coalesce_deadline = None;
            if let Err(e) = rt.gpu.reset_kv() {
                eprintln!("[WORKER] FATAL: reset_kv failed: {}", e);
                return;
            }
            clean_after_reset = [true; 16];
            sched.reset_if_empty();
            rt.prefix_cache.invalidate_all();
            ran_multiseq = true;
        }
        while active.len() + prefilling.len() < rt.max_concurrent_seqs
            && !pending_gen.is_empty()
            && (pending_lp.is_empty() || force_admit_cohort)
        {
            let job = pending_gen.pop_front().unwrap();
            if job.client_closed.load(Ordering::Acquire) {
                continue;
            }
            if job.prompt_ids.is_empty() {
                let _ = job.event_tx.send(GenEvent::Error("prompt must be non-empty".to_string()));
                continue;
            }
            // Reserve full prompt + completion pages so in-flight streams cannot OOM mid-decode.
            let reserved_extra: usize = active
                .iter()
                .map(|a| pages_for_tokens(a.pos + a.max_tokens.saturating_sub(a.out.len())).saturating_sub(pages_for_tokens(a.pos)))
                .chain(prefilling.iter().map(|p| {
                    pages_for_tokens(p.prompt_ids.len() + p.max_tokens).saturating_sub(pages_for_tokens(p.prompt_ids.len()))
                }))
                .sum();
            let job_total_pages = pages_for_tokens(job.prompt_ids.len().saturating_add(job.max_tokens));
            let available_pages = sched.kv.free_global_pages().saturating_sub(reserved_extra);
            if job_total_pages > available_pages {
                if !active.is_empty() || !prefilling.is_empty() {
                    pending_gen.push_front(job);
                    break;
                }
                let _ = job.event_tx.send(GenEvent::Error(format!(
                    "insufficient KV pages for prompt+max_tokens (need {}, free {})",
                    job_total_pages, available_pages
                )));
                continue;
            }

            let desc = make_adapter_desc(job.adapter_slot);
            let adapter_id = desc.as_ref().map(|d| d.id);
            let seq_id = match sched.admit_sequence(desc, job.prompt_ids.len()) {
                Ok(id) => id,
                Err(e) => {
                    if !active.is_empty() || !prefilling.is_empty() {
                        pending_gen.push_front(job);
                        break;
                    }
                    let _ = job.event_tx.send(GenEvent::Error(e.to_string()));
                    continue;
                }
            };
            let (seq_slot, pages) = {
                let st = sched.kv.get_sequence(seq_id).unwrap();
                (st.swa_slot as i32, st.global_blocks.clone())
            };
            let need_reset_seq = seq_slot < 0
                || (seq_slot as usize) >= clean_after_reset.len()
                || !clean_after_reset[seq_slot as usize];
            if seq_slot >= 0 && (seq_slot as usize) < clean_after_reset.len() {
                clean_after_reset[seq_slot as usize] = false;
            }
            let prep_res = if need_reset_seq {
                rt.gpu
                    .reset_seq_state(seq_slot)
                    .and_then(|_| rt.gpu.set_seq_block_table(seq_slot, &pages))
            } else {
                rt.gpu.set_seq_block_table(seq_slot, &pages)
            };
            if let Err(e) = prep_res {
                let _ = sched.finish_sequence(seq_id);
                let _ = job.event_tx.send(GenEvent::Error(e.to_string()));
                continue;
            }
            prefilling.push_back(PrefillingSeq {
                seq_id,
                seq_slot,
                adapter_slot: job.adapter_slot,
                adapter_id,
                prompt_ids: job.prompt_ids,
                vision: job.vision,
                prefill_pos: 0,
                max_tokens: job.max_tokens,
                ignore_eos: job.ignore_eos,
                arrival_at: job.arrival_at,
                event_tx: job.event_tx,
                client_closed: job.client_closed,
            });
        }

        if active.is_empty() && prefilling.is_empty() {
            continue;
        }

        // R226c: Drain queued short prompts (remaining <= 512 tokens) before stepping decode
        // so barrier-released C4/C8 requests admit together without paying ~300ms decode-interleave
        // per request. Long staggered prompts (> 512 remaining) interleave normally to preserve
        // sub-second visible gaps.
        let defer_decode_for_short_pf = !active.is_empty()
            && active.len() < rt.max_concurrent_seqs
            && short_pf_streak < 8
            && prefilling
                .front()
                .map(|pf| pf.prompt_ids.len().saturating_sub(pf.prefill_pos) <= 512)
                .unwrap_or(false);
        if defer_decode_for_short_pf {
            short_pf_streak += 1;
        } else {
            short_pf_streak = 0;
        }

        // 1. Decode step across all currently ready sequences (keeps TTFT/ITL crisp during prefill!).
        // R222: Batched Linear Speculative Decoding (C >= 1) via ragged shared-KV verify + accepted-only commit!
        // Bypass to un-speculated forward_multi_seq when ms_spec_draft_k(B) == 0 (empirically faster at C >= 6
        // until batched multi-seq drafting removes sequential drafter overhead).
        // R251: Drain closed clients BEFORE computing active.len(), eff_base_k, and use_budget_c68.
        if !defer_decode_for_short_pf && !active.is_empty() {
            let mut kept: Vec<ActiveSeq> = Vec::with_capacity(active.len());
            for item in active.drain(..) {
                if item.client_closed.load(Ordering::Acquire) {
                    let _ = sched.finish_sequence(item.seq_id);
                    continue;
                }
                kept.push(item);
            }
            active = kept;
        }
        // R223/Astra P2#7: Compute effective speculative cap BEFORE dispatch so explicit
        // INKLING_MS_SPEC_PREFILL_K and INKLING_MS_SPEC_K_C* overrides are always honored.
        let adaptive_spec = ms_spec_adaptive_enabled();
        let budget_c68 = ms_spec_budget_c68();
        let (raw_base_k, eff_k_explicit) = if prefilling.is_empty() {
            ms_spec_draft_k_info(active.len())
        } else {
            (ms_spec_prefill_k(), true)
        };
        let use_budget_c68 = budget_c68 > 0
            && adaptive_spec
            && prefilling.is_empty()
            && !eff_k_explicit
            && (6..=8).contains(&active.len())
            && active.iter().all(|it| it.pos < 4096)
            && active.iter().any(|it| it.dflash_valid);
        let eff_base_k = if budget_c68 > 0
            && prefilling.is_empty()
            && !eff_k_explicit
            && (6..=8).contains(&active.len())
            && !use_budget_c68
        {
            0usize
        } else {
            raw_base_k
        };
        if !defer_decode_for_short_pf && !active.is_empty() && use_ms_spec && eff_base_k > 0 {
            let mut step_items: Vec<ActiveSeq> = active.drain(..).collect();
            if !step_items.is_empty() {
                let b = step_items.len();
                let (base_k, k_is_explicit) = (eff_base_k, eff_k_explicit);
                // R223: Two-phase collect-then-allocate across all B sequences.
                struct CandDraft {
                    tokens: [u32; 8],
                    avail_l: usize,
                    surv: [f64; 7],
                    used_neural: bool,
                    used_sam: bool,
                }
                let mut cands: Vec<CandDraft> = Vec::with_capacity(b);
                let mut max_ls: Vec<usize> = Vec::with_capacity(b);
                let mut draft_err: Option<String> = None;
                let mut neural_misses: Vec<(usize, i32, u32, usize, usize)> = Vec::new();
                let batch_draft = ms_spec_batch_draft_enabled();

                let c68_max_l = ms_spec_budget_c68_max_l();
                for (i, item) in step_items.iter_mut().enumerate() {
                    let tokens_left = item.max_tokens.saturating_sub(item.out.len()).max(1);
                    let max_per_seq = if use_budget_c68 { c68_max_l } else { 8usize };
                    let max_k_cap = if use_budget_c68 {
                        c68_max_l - 1
                    } else if adaptive_spec && prefilling.is_empty() && !k_is_explicit {
                        base_k.max(if b <= 4 || ms_spec_shared16_mode() > 0 { 7 } else { base_k })
                    } else {
                        base_k
                    };
                    let desired_l = (1 + max_k_cap).min(tokens_left).min(max_per_seq);
                    let max_l = ms_spec_max_l_for_pos(item.pos, desired_l, max_kv_toks);

                    let mut cand = CandDraft {
                        tokens: [item.next_tok; 8],
                        avail_l: 1,
                        surv: [0.0f64; 7],
                        used_neural: false,
                        used_sam: false,
                    };

                    if max_l > 1 {
                        item.sam.sync_before_query_with_digits(&item.history, &rt.digit_codec);
                        if let Some((sam_draft, slen)) = item.sam.match_draft_16(&item.history, item.next_tok, max_l) {
                            let eff = slen.min(max_l).max(1);
                            cand.tokens[..eff].copy_from_slice(&sam_draft[..eff]);
                            cand.avail_l = eff;
                            cand.used_sam = true;
                            for j in 0..eff.saturating_sub(1).min(7) {
                                cand.surv[j] = 0.92f64.powi((j + 1) as i32);
                            }
                        } else if let Some((rec_draft, slen)) = item.sam.match_repeating_record_16(
                            &item.history,
                            item.next_tok,
                            &rt.digit_codec,
                            max_l,
                        ) {
                            let eff = slen.min(max_l).max(1);
                            cand.tokens[..eff].copy_from_slice(&rec_draft[..eff]);
                            cand.avail_l = eff;
                            cand.used_sam = true;
                            for j in 0..eff.saturating_sub(1).min(7) {
                                cand.surv[j] = 0.90f64.powi((j + 1) as i32);
                            }
                        } else if item.dflash_valid && item.pos + max_l <= ms_global_cap {
                            if adaptive_spec && item.dflash_cooldown > 0 {
                                item.dflash_cooldown -= 1;
                            } else {
                                neural_misses.push((i, item.seq_slot, item.next_tok, item.pos, max_l));
                            }
                        }
                    }
                    max_ls.push(cand.avail_l);
                    cands.push(cand);
                }

                // R225/Astra P1#2: Chunk neural misses in batches of <= 8 so >8 concurrent misses never abort.
                let neural_calls = neural_misses.len();
                let mut draft_cost_ms = 0.0f64;
                let t_ms_draft = Instant::now();
                'draft_chunks: for chunk in neural_misses.chunks(8) {
                    if batch_draft && chunk.len() >= 2 {
                        draft_cost_ms += 2.6 + (chunk.len() - 1) as f64 * 0.45;
                        // r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): opt-in batched recent-256 cold vocab.
                        static D5_HOT_RECENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        if *D5_HOT_RECENT.get_or_init(|| {
                            std::env::var("INKLING_D5_HOT_RECENT").ok().as_deref() != Some("0")
                        }) {
                            for &(idx, slot, _anchor, _pos, _max_l) in chunk {
                                let hist = &step_items[idx].history;
                                let tail_start = hist.len().saturating_sub(2048);
                                if rt.gpu.dflash_set_recent_vocab_slot(slot, &hist[tail_start..]) < 0 {
                                eprintln!("[WARN] dflash_set_recent_vocab_slot(slot={slot}) failed; shortlist suppressed");
                            }
                            }
                        }
                        let b_slots: Vec<i32> = chunk.iter().map(|x| x.1).collect();
                        let b_toks: Vec<u32> = chunk.iter().map(|x| x.2).collect();
                        let b_pos: Vec<usize> = chunk.iter().map(|x| x.3).collect();
                        match rt.gpu.draft_block8_batch_seq(&b_slots, &b_toks, &b_pos) {
                            Ok((drafts, probs, margins, _means)) => {
                                for (k, &(idx, _slot, anchor, _pos, max_l)) in chunk.iter().enumerate() {
                                    if drafts[k][0] != anchor {
                                        draft_err = Some(format!(
                                            "batched drafter anchor mismatch (got {}, expected {})",
                                            drafts[k][0], anchor
                                        ));
                                        break 'draft_chunks;
                                    }
                                    let valid_l = valid_draft_len_from_conf(max_l, &probs[k], &margins[k]);
                                    cands[idx].tokens[..valid_l].copy_from_slice(&drafts[k][..valid_l]);
                                    cands[idx].avail_l = valid_l;
                                    cands[idx].surv = calibrated_prefix_survival(&probs[k], &margins[k]);
                                    cands[idx].used_neural = true;
                                    max_ls[idx] = valid_l;
                                }
                                // r258 (Apache-2.0, chafreaky/spark-plug@4d9ee1bf): opt-in greedy-only BatchSamMatcher.
                                let bsam = crate::suffix_automaton::batch_sam_config();
                                if bsam.enabled && b <= 8 {
                                    let max_total = if b <= 4 { 32usize } else { 64usize };
                                    let mut cur_total: usize = cands.iter().map(|c| c.avail_l).sum();
                                    for &(idx, _slot, anchor, _pos, max_l) in chunk {
                                        let cur_l = cands[idx].avail_l;
                                        if let Some(merged) = crate::suffix_automaton::batch_sam_match_draft(
                                            &step_items[idx].history,
                                            anchor,
                                            &cands[idx].tokens[..cur_l],
                                            max_l,
                                            bsam.min_match,
                                            bsam.max_k,
                                            bsam.max_pos,
                                        ) {
                                            let want_l = merged.len();
                                            let room = max_total.saturating_sub(cur_total);
                                            let new_l = (cur_l + room).min(want_l);
                                            if new_l > cur_l {
                                                cands[idx].tokens[..new_l].copy_from_slice(&merged[..new_l]);
                                                cands[idx].avail_l = new_l;
                                                cands[idx].used_sam = true;
                                                cands[idx].used_neural = false;
                                                cands[idx].surv = [0.0f64; 7];
                                                for j in 0..new_l.saturating_sub(1).min(7) {
                                                    cands[idx].surv[j] = 0.92f64.powi((j + 1) as i32);
                                                }
                                                max_ls[idx] = new_l;
                                                cur_total += new_l - cur_l;
                                            }
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                draft_err = Some(e.to_string());
                                break 'draft_chunks;
                            }
                        }
                    } else {
                        for &(idx, slot, anchor, pos, max_l) in chunk {
                            draft_cost_ms += 2.6;
                            match rt.gpu.draft_block8_conf_seq(slot, true, anchor, pos) {
                                Ok((draft8, margin)) => {
                                    if draft8[0] != anchor {
                                        draft_err = Some(format!(
                                            "drafter anchor mismatch (got {}, expected {})",
                                            draft8[0], anchor
                                        ));
                                        break 'draft_chunks;
                                    }
                                    let probs = rt.gpu.dflash_last_draft_confidences().unwrap_or([0.0; 7]);
                                    let margins = rt.gpu.dflash_last_draft_margins().unwrap_or([margin; 7]);
                                    let valid_l = valid_draft_len_from_conf(max_l, &probs, &margins);
                                    cands[idx].tokens[..valid_l].copy_from_slice(&draft8[..valid_l]);
                                    cands[idx].avail_l = valid_l;
                                    cands[idx].surv = calibrated_prefix_survival(&probs, &margins);
                                    cands[idx].used_neural = true;
                                    max_ls[idx] = valid_l;
                                }
                                Err(e) => {
                                    draft_err = Some(e.to_string());
                                    break 'draft_chunks;
                                }
                            }
                        }
                    }
                }
                let ms_prof_draft_ms = t_ms_draft.elapsed().as_secs_f64() * 1000.0;

                if let Some(msg) = draft_err {
                    for item in step_items {
                        let _ = sched.finish_sequence(item.seq_id);
                        let _ = item.event_tx.send(GenEvent::Error(msg.clone()));
                    }
                    abort_all(&mut sched, &mut prefilling, &mut active, &msg);
                    if let Err(re) = rt.gpu.reset_kv() {
                        eprintln!("[WORKER] FATAL: reset_kv failed after draft error: {}", re);
                        return;
                    }
                    sched.reset_if_empty();
                    continue;
                }

                let shared16 = ms_spec_shared16_mode();
                let short_fit = ms_r253d_enabled()
                    && adaptive_spec
                    && prefilling.is_empty()
                    && shared16 == 0
                    && (6..=8).contains(&b)
                    && step_items.iter().all(|it| it.pos < 4096)
                    && (budget_c68 == 0 || (use_budget_c68 && ms_spec_budget_c68_mode() == 2));
                let measured_draft_cost = if neural_calls == 0 {
                    0.0
                } else if batch_draft && (4..=8).contains(&neural_calls) {
                    let w4a4_on = !matches!(std::env::var("INKLING_D5_W4A4_MLP").ok().as_deref(), Some("0"));
                    let head_a4 = !matches!(std::env::var("INKLING_D5_HEAD_W4A4").ok().as_deref(), Some("0" | "2"));
                    let attn_a4 = !matches!(std::env::var("INKLING_D5_W4A4_ATTN").ok().as_deref(), Some("0" | "off" | "wo" | "qkv"));
                    let p8 = if w4a4_on && head_a4 && attn_a4 { 5.24 } else if w4a4_on && head_a4 { 6.80 } else if w4a4_on { 7.94 } else if ms_r257_curve_enabled() { 10.02 } else { 8.60 };
                    let prior = [0.0, 2.6, 3.9, 4.8, 5.74, 6.79, 7.52, 8.31, p8][neural_calls];
                    if ms_prof_draft_ms.is_finite() && ms_prof_draft_ms > 0.0 {
                        ms_prof_draft_ms.clamp(prior * 0.75, prior * 1.35)
                    } else {
                        prior
                    }
                } else {
                    draft_cost_ms
                };
                let chosen_ls = if short_fit {
                    let surv_refs: Vec<&[f64]> = cands.iter().map(|c| &c.surv[..]).collect();
                    let caps: Vec<usize> = cands
                        .iter()
                        .map(|c| {
                            let n = c.surv.iter().take_while(|p| p.is_finite() && **p > 0.0).count();
                            c.avail_l.min(n + 1)
                        })
                        .collect();
                    allocate_ms_spec_lengths_bounded(
                        &caps,
                        &surv_refs,
                        measured_draft_cost,
                        ms_lat_tracker.as_ref(),
                        MS_DP_R253D,
                        if use_budget_c68 { budget_c68 } else { 64 },
                        if use_budget_c68 { c68_max_l } else { 8 },
                        1,
                        false,
                    )
                } else if use_budget_c68 {
                    let surv_refs: Vec<&[f64]> = cands.iter().map(|c| &c.surv[..]).collect();
                    let c68_mode = ms_spec_budget_c68_mode();
                    allocate_ms_spec_lengths_bounded(
                        &max_ls,
                        &surv_refs,
                        draft_cost_ms,
                        ms_lat_tracker.as_ref(),
                        if c68_mode == 2 { 2 } else { 1 },
                        budget_c68,
                        c68_max_l,
                        1,
                        c68_mode == 3,
                    )
                } else if adaptive_spec && prefilling.is_empty() && b >= 1 {
                    let surv_refs: Vec<&[f64]> = cands.iter().map(|c| &c.surv[..]).collect();
                    static LONG_DP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let long_dp = *LONG_DP.get_or_init(|| std::env::var("INKLING_MS_LONG_DP").ok().as_deref() != Some("0"));
                    if shared16 > 0 && b >= 2 {
                        allocate_ms_spec_lengths_shared16(
                            &max_ls,
                            &surv_refs,
                            draft_cost_ms,
                            ms_lat_tracker.as_ref(),
                            shared16,
                        )
                    } else if long_dp && step_items.iter().map(|it| it.pos).sum::<usize>() / b >= 4096 {
                        // R235a: Empirical 2-state (t, gt4) B=4 ~15.5K curve from r234b [MSKPROF]:
                        // verify(T, gt4) ≈ 35.5 + 4.25 * T + 8.5 * gt4 ms; draft ≈ 12.75 ms.
                        // R239 (INKLING_MS_LONG_DP_FIX=1): do not charge 12.75 ms when no neural draft ran.
                        let d_eff = if long_dp_fix && neural_calls == 0 {
                            0.0
                        } else {
                            12.75f64.max(draft_cost_ms)
                        };
                        let max_t = max_ls.iter().sum::<usize>().min(32);
                        let mut dp = vec![[f64::NEG_INFINITY; 2]; max_t + 1];
                        let mut back = vec![vec![[0u8; 2]; max_t + 1]; b];
                        let mut prev_g = vec![vec![[0u8; 2]; max_t + 1]; b];
                        dp[0][0] = 0.0;
                        for i in 0..b {
                            let mut ndp = vec![[f64::NEG_INFINITY; 2]; max_t + 1];
                            let hi = max_ls[i].min(8);
                            for t_prev in 0..=max_t {
                                for gt4 in 0..2usize {
                                    let cur = dp[t_prev][gt4];
                                    if !cur.is_finite() { continue; }
                                    for l in 1..=hi {
                                        let nt = t_prev + l;
                                        if nt > max_t { break; }
                                        let ng = if gt4 != 0 || l > 4 { 1 } else { 0 };
                                        let e_acc = 1.0 + surv_refs[i].iter().take(l - 1).sum::<f64>();
                                        let cand_v = cur + e_acc;
                                        if cand_v > ndp[nt][ng] {
                                            ndp[nt][ng] = cand_v;
                                            back[i][nt][ng] = l as u8;
                                            prev_g[i][nt][ng] = gt4 as u8;
                                        }
                                    }
                                }
                            }
                            dp = ndp;
                        }
                        let mut best_rate = 0.0f64;
                        let mut best_t = b;
                        let mut best_g = 0usize;
                        for t_tot in b..=max_t {
                            for gt4 in 0..2usize {
                                if !dp[t_tot][gt4].is_finite() { continue; }
                                let pen = if gt4 != 0 { 8.5 } else { 0.0 };
                                let step_ms = d_eff + 35.5 + 4.25 * (t_tot as f64) + pen;
                                let rate = dp[t_tot][gt4] / step_ms;
                                if rate > best_rate {
                                    best_rate = rate;
                                    best_t = t_tot;
                                    best_g = gt4;
                                }
                            }
                        }
                        let mut best_ls = vec![1usize; b];
                        let mut rem = best_t;
                        let mut g = best_g;
                        for i in (0..b).rev() {
                            let l = (back[i][rem][g] as usize).max(1);
                            let pg = prev_g[i][rem][g] as usize;
                            best_ls[i] = l;
                            rem = rem.saturating_sub(l);
                            g = pg;
                        }
                        best_ls
                    } else {
                        allocate_ms_spec_lengths_online(&max_ls, &surv_refs, draft_cost_ms, ms_lat_tracker.as_ref())
                    }
                } else {
                    max_ls.clone()
                };

                // R251: Pre-copy & pre-FFI invariant checks with verified direct fallback before mutation.
                let step_max_t = if use_budget_c68 {
                    budget_c68
                } else if shared16 > 0 && adaptive_spec && prefilling.is_empty() && b >= 2 {
                    16usize
                } else {
                    64usize
                };
                let step_max_per_seq = if use_budget_c68 { c68_max_l } else { 8usize };
                let pre_copy_ok = chosen_ls.len() == b
                    && chosen_ls.iter().zip(cands.iter()).all(|(&l, c)| l >= 1 && l <= c.avail_l && l <= step_max_per_seq)
                    && chosen_ls.iter().sum::<usize>() <= step_max_t;

                let mut toks: Vec<u32> = Vec::with_capacity(step_max_t);
                let mut sslots: Vec<i32> = Vec::with_capacity(b);
                let mut seg_starts: Vec<usize> = Vec::with_capacity(b);
                let mut seg_lens: Vec<usize> = Vec::with_capacity(b);
                let mut pos_bases: Vec<usize> = Vec::with_capacity(b);
                let mut aslots: Vec<i32> = Vec::with_capacity(b);
                let mut attempted_neural_vec: Vec<bool> = Vec::with_capacity(b);
                let mut verified_neural_vec: Vec<bool> = Vec::with_capacity(b);
                let mut pre_ffi_ok = pre_copy_ok;
                if pre_copy_ok {
                    let mut expected_off = 0usize;
                    for (i, item) in step_items.iter().enumerate() {
                        let seg_start = toks.len();
                        let seg_len = chosen_ls[i];
                        if seg_start != expected_off || seg_start + seg_len > step_max_t {
                            pre_ffi_ok = false;
                            break;
                        }
                        toks.extend_from_slice(&cands[i].tokens[..seg_len]);
                        sslots.push(item.seq_slot);
                        seg_starts.push(seg_start);
                        seg_lens.push(seg_len);
                        pos_bases.push(item.pos);
                        aslots.push(item.adapter_slot);
                        attempted_neural_vec.push(cands[i].used_neural);
                        verified_neural_vec.push(cands[i].used_neural && seg_len > 1);
                        expected_off += seg_len;
                    }
                    if toks.len() > step_max_t || toks.len() != seg_lens.iter().sum::<usize>() {
                        pre_ffi_ok = false;
                    }
                }
                if !pre_ffi_ok {
                    eprintln!(
                        "[WARN] ms_spec plan invariant failed (B={} max_t={} chosen={:?}); falling back to direct forward_multi_seq",
                        b, step_max_t, chosen_ls
                    );
                    let mut d_toks = Vec::with_capacity(b);
                    let mut d_sslots = Vec::with_capacity(b);
                    let mut d_pos = Vec::with_capacity(b);
                    let mut d_aslots = Vec::with_capacity(b);
                    let mut d_items = Vec::with_capacity(b);
                    for item in step_items {
                        let old_pages = sched.kv.get_sequence(item.seq_id).unwrap().global_blocks.len();
                        match sched.append_tokens(item.seq_id, item.adapter_id, 1) {
                            Ok(updated) => {
                                if updated.len() > old_pages {
                                    let pvec = updated.to_vec();
                                    if let Err(e) = rt.gpu.set_seq_block_table(item.seq_slot, &pvec) {
                                        let _ = sched.finish_sequence(item.seq_id);
                                        let _ = item.event_tx.send(GenEvent::Error(e.to_string()));
                                        continue;
                                    }
                                }
                                d_toks.push(item.next_tok);
                                d_sslots.push(item.seq_slot);
                                d_pos.push(item.pos);
                                d_aslots.push(item.adapter_slot);
                                d_items.push(item);
                            }
                            Err(e) => {
                                let _ = sched.finish_sequence(item.seq_id);
                                let _ = item.event_tx.send(GenEvent::Error(e.to_string()));
                            }
                        }
                    }
                    if !d_items.is_empty() {
                        let mut d_argmax = vec![0u32; d_items.len()];
                        if let Err(e) = rt.gpu.forward_multi_seq(&d_toks, &d_sslots, &d_pos, &d_aslots, true, Some(&mut d_argmax)) {
                            let msg = e.to_string();
                            for item in d_items {
                                let _ = sched.finish_sequence(item.seq_id);
                                let _ = item.event_tx.send(GenEvent::Error(msg.clone()));
                            }
                            abort_all(&mut sched, &mut prefilling, &mut active, &msg);
                            if let Err(re) = rt.gpu.reset_kv() {
                                eprintln!("[WORKER] FATAL: reset_kv failed after fallback decode error: {}", re);
                                return;
                            }
                            sched.reset_if_empty();
                            continue;
                        }
                        for (i, mut item) in d_items.into_iter().enumerate() {
                            let tok = d_argmax[i];
                            item.out.push(tok);
                            item.history.push(tok);
                            item.dflash_valid = false;
                            item.pos += 1;
                            item.next_tok = tok;
                            if !item.ignore_eos && tok == eos {
                                item.hit_eos = true;
                            }
                            let send_ok = !item.client_closed.load(Ordering::Acquire)
                                && item.event_tx.send(GenEvent::Tokens(vec![tok])).is_ok();
                            if !send_ok {
                                let _ = sched.finish_sequence(item.seq_id);
                                continue;
                            }
                            if item.out.len() >= item.max_tokens || item.hit_eos {
                                let dec_s = item.t_dec.elapsed().as_secs_f64().max(1e-6);
                                let post_toks = item.out.len().saturating_sub(item.first_emitted);
                                let decode_tps = post_toks as f64 / dec_s;
                                let _ = sched.finish_sequence(item.seq_id);
                                let _ = item.event_tx.send(GenEvent::Done(StreamGenResult {
                                    generated_tokens: item.out,
                                    ttft_ms: item.ttft_ms,
                                    decode_tps,
                                    mean_accept_len: None,
                                    mean_verify_m: None,
                                    sam_hits: 0,
                                    ext_hits: 0,
                                    mean_draft_ms: 0.0,
                                    mean_verify_ms: 0.0,
                                    cached_prompt_tokens: item.cached_prompt_tokens,
                                    hit_eos: item.hit_eos,
                                }));
                            } else {
                                active.push(item);
                            }
                        }
                    }
                    continue;
                }

                let t_total = toks.len();
                let max_l_gt4 = seg_lens.iter().any(|&l| l > 4);
                let mut argmax = vec![0u32; t_total];
                let t_ms_verify = Instant::now();
                if let Err(e) = rt.gpu.forward_multi_seq_spec(
                    &toks,
                    &sslots,
                    &seg_starts,
                    &seg_lens,
                    &pos_bases,
                    &aslots,
                    true,
                    Some(&mut argmax),
                ) {
                    let msg = e.to_string();
                    for item in step_items {
                        let _ = sched.finish_sequence(item.seq_id);
                        let _ = item.event_tx.send(GenEvent::Error(msg.clone()));
                    }
                    abort_all(&mut sched, &mut prefilling, &mut active, &msg);
                    if let Err(re) = rt.gpu.reset_kv() {
                        eprintln!("[WORKER] FATAL: reset_kv failed after ms spec verify error: {}", re);
                        return;
                    }
                    sched.reset_if_empty();
                    continue;
                }
                let ms_prof_verify_ms = t_ms_verify.elapsed().as_secs_f64() * 1000.0;

                let mut commit_lens = vec![0usize; b];
                let mut post_items: Vec<(ActiveSeq, Vec<u32>, usize, u32, bool)> = Vec::with_capacity(b);
                for (i, mut item) in step_items.into_iter().enumerate() {
                    let ss = seg_starts[i];
                    let sl = seg_lens[i];
                    let mut emitted = Vec::with_capacity(sl);
                    let mut finished = false;
                    let mut next_tok = item.next_tok;
                    for j in 0..sl {
                        let pred = argmax[ss + j];
                        emitted.push(pred);
                        next_tok = pred;
                        if !item.ignore_eos && pred == eos {
                            item.hit_eos = true;
                            finished = true;
                            break;
                        }
                        if item.out.len() + emitted.len() >= item.max_tokens {
                            finished = true;
                            break;
                        }
                        if j + 1 < sl && pred == toks[ss + j + 1] {
                            continue;
                        }
                        break;
                    }
                    let accepted = emitted.len().max(1);
                    if verified_neural_vec[i] {
                        item.dflash_zero_alloc_streak = 0;
                        item.spec_ema_accept = 0.75 * item.spec_ema_accept + 0.25 * (accepted as f32);
                        if accepted <= 1 && item.spec_ema_accept < 1.25 {
                            item.dflash_cooldown = 3;
                        } else {
                            item.dflash_cooldown = 0;
                        }
                    } else if attempted_neural_vec[i] {
                        // R223/Astra P2#5 + R255: Opt-in short C6-C8 zero-alloc cooldown control.
                        let short_c68 = (6..=8).contains(&b) && prefilling.is_empty() && item.pos < 4096;
                        let cd_mode = if short_c68 { ms_zero_alloc_cd_mode() } else { 0 };
                        if cd_mode == 2 {
                            item.dflash_zero_alloc_streak = 0;
                            item.dflash_cooldown = 0;
                        } else {
                            item.dflash_zero_alloc_streak = item.dflash_zero_alloc_streak.saturating_add(1);
                            let (trigger, cd_steps) = if cd_mode == 1 { (4u8, 1u8) } else { (2u8, 3u8) };
                            if item.dflash_zero_alloc_streak >= trigger {
                                item.dflash_cooldown = cd_steps;
                                item.dflash_zero_alloc_streak = 0;
                            }
                        }
                    }
                    let commit_n = if finished || item.client_closed.load(Ordering::Acquire) {
                        0
                    } else {
                        accepted
                    };
                    if commit_n > 0 {
                        let old_pages = sched.kv.get_sequence(item.seq_id).unwrap().global_blocks.len();
                        match sched.append_tokens(item.seq_id, item.adapter_id, commit_n) {
                            Ok(updated) => {
                                if updated.len() > old_pages {
                                    let pvec = updated.to_vec();
                                    if let Err(e) = rt.gpu.set_seq_block_table(item.seq_slot, &pvec) {
                                        let _ = sched.finish_sequence(item.seq_id);
                                        let _ = item.event_tx.send(GenEvent::Error(e.to_string()));
                                        commit_lens[i] = 0;
                                        continue;
                                    }
                                }
                            }
                            Err(e) => {
                                let _ = sched.finish_sequence(item.seq_id);
                                let _ = item.event_tx.send(GenEvent::Error(e.to_string()));
                                commit_lens[i] = 0;
                                continue;
                            }
                        }
                    }
                    commit_lens[i] = commit_n;
                    post_items.push((item, emitted, accepted, next_tok, finished));
                }

                let t_ms_commit = Instant::now();
                if let Err(e) = rt.gpu.commit_multi_seq_spec(&commit_lens, true) {
                    let msg = e.to_string();
                    for (item, _, _, _, _) in post_items {
                        let _ = sched.finish_sequence(item.seq_id);
                        let _ = item.event_tx.send(GenEvent::Error(msg.clone()));
                    }
                    abort_all(&mut sched, &mut prefilling, &mut active, &msg);
                    if let Err(re) = rt.gpu.reset_kv() {
                        eprintln!("[WORKER] FATAL: reset_kv failed after ms spec commit error: {}", re);
                        return;
                    }
                    sched.reset_if_empty();
                    continue;
                }

                let ms_prof_commit_ms = t_ms_commit.elapsed().as_secs_f64() * 1000.0;
                if let Some(lt) = ms_lat_tracker.as_mut() {
                    let prior_ms = if short_fit {
                        ms_r253d_verify_commit_ms(t_total, max_l_gt4)
                    } else {
                        ms_spec_est_verify_ms(t_total, max_l_gt4)
                    };
                    lt.observe(t_total, max_l_gt4, ms_prof_verify_ms + ms_prof_commit_ms, prior_ms);
                }
                {
                    static MS_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if *MS_PROF.get_or_init(|| std::env::var("INKLING_MS_PROF").ok().as_deref() == Some("1")) {
                        let tot_acc: usize = post_items.iter().map(|x| x.2).sum();
                        let pos_avg: usize = post_items.iter().map(|x| x.0.pos).sum::<usize>() / post_items.len().max(1);
                        let lens_str: Vec<usize> = seg_lens.clone();
                        eprintln!(
                            "[MSPROF] B={} T={} gt4={} pos={} draft={:.2}ms verify={:.2}ms commit={:.2}ms acc={} lens={:?} nc={} pf={}",
                            b, t_total, max_l_gt4 as u8, pos_avg, ms_prof_draft_ms, ms_prof_verify_ms, ms_prof_commit_ms,
                            tot_acc, lens_str, neural_misses.len(), prefilling.len()
                        );
                    }
                }
                for (mut item, emitted, accepted, next_tok, finished) in post_items {
                    if item.client_closed.load(Ordering::Acquire) {
                        let _ = sched.finish_sequence(item.seq_id);
                        continue;
                    }
                    item.out.extend_from_slice(&emitted);
                    item.history.extend_from_slice(&emitted);
                    item.pos += accepted;
                    item.next_tok = next_tok;
                    item.dflash_valid &= item.pos <= ms_global_cap;
                    if item.event_tx.send(GenEvent::Tokens(emitted)).is_err() {
                        let _ = sched.finish_sequence(item.seq_id);
                        continue;
                    }
                    if finished || item.out.len() >= item.max_tokens || item.hit_eos {
                        let dec_s = item.t_dec.elapsed().as_secs_f64().max(1e-6);
                        let post_toks = item.out.len().saturating_sub(item.first_emitted);
                        let decode_tps = post_toks as f64 / dec_s;
                        let _ = sched.finish_sequence(item.seq_id);
                        let _ = item.event_tx.send(GenEvent::Done(StreamGenResult {
                            generated_tokens: item.out,
                            ttft_ms: item.ttft_ms,
                            decode_tps,
                            mean_accept_len: None,
                            mean_verify_m: None,
                            sam_hits: 0,
                            ext_hits: 0,
                            mean_draft_ms: 0.0,
                            mean_verify_ms: 0.0,
                            cached_prompt_tokens: item.cached_prompt_tokens,
                            hit_eos: item.hit_eos,
                        }));
                    } else {
                        active.push(item);
                    }
                }
            }
        } else if !defer_decode_for_short_pf && !active.is_empty() {
            let mut toks = Vec::with_capacity(active.len());
            let mut sslots = Vec::with_capacity(active.len());
            let mut positions = Vec::with_capacity(active.len());
            let mut aslots = Vec::with_capacity(active.len());
            let mut argmax = vec![0u32; active.len()];
            let mut step_items = Vec::with_capacity(active.len());
            for item in active.drain(..) {
                if item.client_closed.load(Ordering::Acquire) {
                    let _ = sched.finish_sequence(item.seq_id);
                    continue;
                }
                let old_pages = sched.kv.get_sequence(item.seq_id).unwrap().global_blocks.len();
                match sched.append_tokens(item.seq_id, item.adapter_id, 1) {
                    Ok(updated) => {
                        if updated.len() > old_pages {
                            let pvec = updated.to_vec();
                            if let Err(e) = rt.gpu.set_seq_block_table(item.seq_slot, &pvec) {
                                let _ = sched.finish_sequence(item.seq_id);
                                let _ = item.event_tx.send(GenEvent::Error(e.to_string()));
                                continue;
                            }
                        }
                        toks.push(item.next_tok);
                        sslots.push(item.seq_slot);
                        positions.push(item.pos);
                        aslots.push(item.adapter_slot);
                        step_items.push(item);
                    }
                    Err(e) => {
                        let _ = sched.finish_sequence(item.seq_id);
                        let _ = item.event_tx.send(GenEvent::Error(e.to_string()));
                    }
                }
            }
            if !step_items.is_empty() {
                let b = step_items.len();
                if let Err(e) = rt.gpu.forward_multi_seq(&toks, &sslots, &positions, &aslots, true, Some(&mut argmax[..b])) {
                    let msg = e.to_string();
                    for item in step_items {
                        let _ = sched.finish_sequence(item.seq_id);
                        let _ = item.event_tx.send(GenEvent::Error(msg.clone()));
                    }
                    abort_all(&mut sched, &mut prefilling, &mut active, &msg);
                    if let Err(re) = rt.gpu.reset_kv() {
                        eprintln!("[WORKER] FATAL: reset_kv failed after decode error: {}", re);
                        return;
                    }
                    sched.reset_if_empty();
                    continue;
                }

                for (i, mut item) in step_items.into_iter().enumerate() {
                    let tok = argmax[i];
                    item.out.push(tok);
                    item.history.push(tok);
                    item.dflash_valid = false;
                    item.pos += 1;
                    item.next_tok = tok;
                    if !item.ignore_eos && tok == eos {
                        item.hit_eos = true;
                    }
                    let send_ok = !item.client_closed.load(Ordering::Acquire)
                        && item.event_tx.send(GenEvent::Tokens(vec![tok])).is_ok();
                    if !send_ok {
                        let _ = sched.finish_sequence(item.seq_id);
                        continue;
                    }
                    if item.out.len() >= item.max_tokens || item.hit_eos {
                        let dec_s = item.t_dec.elapsed().as_secs_f64().max(1e-6);
                        let post_toks = item.out.len().saturating_sub(item.first_emitted);
                        let decode_tps = post_toks as f64 / dec_s;
                        let _ = sched.finish_sequence(item.seq_id);
                        let _ = item.event_tx.send(GenEvent::Done(StreamGenResult {
                            generated_tokens: item.out,
                            ttft_ms: item.ttft_ms,
                            decode_tps,
                            mean_accept_len: None,
                            mean_verify_m: None,
                            sam_hits: 0,
                            ext_hits: 0,
                            mean_draft_ms: 0.0,
                            mean_verify_ms: 0.0,
                            cached_prompt_tokens: item.cached_prompt_tokens,
                            hit_eos: item.hit_eos,
                        }));
                    } else {
                        active.push(item);
                    }
                }
            }
        }

        // 2. Bounded interleaved chunked prefill on waiting sequences!
        // R226f: When idle, pack 2..=8 queued base short prompts (17..=512 toks, total<=8192)
        // into ONE base-weight sweep via prefill_short_batch_ex (eliminates 7/8 redundant 18.2 GB reads!).
        while let Some(pf) = prefilling.front() {
            if pf.client_closed.load(Ordering::Acquire) {
                let pf = prefilling.pop_front().unwrap();
                let _ = sched.finish_sequence(pf.seq_id);
                continue;
            }
            break;
        }
        // Safe even when `active` is non-empty: waiting sequences own disjoint seq_slots,
        // `prefill_short_batch_ex` only touches `pf->d_*`, and `sl <= 512` keeps inter-token gaps ~0.25s.
        if prefilling.len() >= 2 {
            let mut batch_cnt = 0usize;
            let mut total_toks = 0usize;
            for pf in prefilling.iter() {
                if batch_cnt >= 8 {
                    break;
                }
                if pf.client_closed.load(Ordering::Acquire) {
                    break;
                }
                let n = pf.prompt_ids.len();
                if pf.adapter_slot != -1
                    || pf.vision.is_some()
                    || pf.prefill_pos != 0
                    || pf.max_tokens == 0
                    || n < 18
                    || n > 513
                {
                    break;
                }
                let sl = n - 1;
                if total_toks + sl > 8192 {
                    break;
                }
                total_toks += sl;
                batch_cnt += 1;
            }
            if batch_cnt >= 2 {
                let mut batch_pfs: Vec<PrefillingSeq> = Vec::with_capacity(batch_cnt);
                let mut toks: Vec<u32> = Vec::with_capacity(total_toks);
                let mut sslots: Vec<i32> = Vec::with_capacity(batch_cnt);
                let mut seg_starts: Vec<usize> = Vec::with_capacity(batch_cnt);
                let mut seg_lens: Vec<usize> = Vec::with_capacity(batch_cnt);
                for _ in 0..batch_cnt {
                    let pf = prefilling.pop_front().unwrap();
                    let sl = pf.prompt_ids.len() - 1;
                    seg_starts.push(toks.len());
                    seg_lens.push(sl);
                    sslots.push(pf.seq_slot);
                    toks.extend_from_slice(&pf.prompt_ids[..sl]);
                    batch_pfs.push(pf);
                }
                let post_b = active.len() + batch_cnt;
                let want_short_dflash = use_ms_spec
                    && (batch_cnt <= 4
                        || ms_spec_draft_k_info(batch_cnt).0 > 0
                        || ms_spec_draft_k_info(post_b).0 > 0);
                let pf_res = rt.gpu.prefill_short_batch_ex(
                    &toks,
                    &sslots,
                    &seg_starts,
                    &seg_lens,
                    want_short_dflash,
                );
                if let Err(e) = pf_res {
                    let msg = e.to_string();
                    for pf in batch_pfs {
                        let _ = sched.finish_sequence(pf.seq_id);
                        let _ = pf.event_tx.send(GenEvent::Error(msg.clone()));
                    }
                    abort_all(&mut sched, &mut prefilling, &mut active, &msg);
                    if let Err(re) = rt.gpu.reset_kv() {
                        eprintln!("[WORKER] FATAL: reset_kv failed after short-batch prefill error: {}", re);
                        return;
                    }
                    sched.reset_if_empty();
                    continue;
                }
                // Immediately evaluate final prompt token for all B sequences in ONE batched step!
                let last_toks: Vec<u32> = batch_pfs.iter().map(|pf| pf.prompt_ids[pf.prompt_ids.len() - 1]).collect();
                let last_pos: Vec<usize> = batch_pfs.iter().map(|pf| pf.prompt_ids.len() - 1).collect();
                let last_aslots: Vec<i32> = vec![-1; batch_cnt];
                let mut first_argmax = vec![0u32; batch_cnt];
                let final_res = if use_ms_spec {
                    let s0: Vec<usize> = (0..batch_cnt).collect();
                    let l1: Vec<usize> = vec![1; batch_cnt];
                    rt.gpu
                        .forward_multi_seq_spec(&last_toks, &sslots, &s0, &l1, &last_pos, &last_aslots, true, Some(&mut first_argmax))
                        .and_then(|_| rt.gpu.commit_multi_seq_spec(&l1, want_short_dflash))
                } else {
                    rt.gpu.forward_multi_seq(&last_toks, &sslots, &last_pos, &last_aslots, true, Some(&mut first_argmax))
                };
                if let Err(e) = final_res {
                    let msg = e.to_string();
                    for pf in batch_pfs {
                        let _ = sched.finish_sequence(pf.seq_id);
                        let _ = pf.event_tx.send(GenEvent::Error(msg.clone()));
                    }
                    abort_all(&mut sched, &mut prefilling, &mut active, &msg);
                    if let Err(re) = rt.gpu.reset_kv() {
                        eprintln!("[WORKER] FATAL: reset_kv failed after short-batch final token error: {}", re);
                        return;
                    }
                    sched.reset_if_empty();
                    continue;
                }
                for (i, pf) in batch_pfs.into_iter().enumerate() {
                    if pf.client_closed.load(Ordering::Acquire) {
                        let _ = sched.finish_sequence(pf.seq_id);
                        continue;
                    }
                    let first = first_argmax[i];
                    let n = pf.prompt_ids.len();
                    let ttft_ms = pf.arrival_at.elapsed().as_secs_f64() * 1000.0;
                    let hit_eos = !pf.ignore_eos && first == eos;
                    let out = vec![first];
                    let mut history = Vec::with_capacity(n + pf.max_tokens);
                    history.extend_from_slice(&pf.prompt_ids);
                    history.push(first);
                    let mut sam = RollingSuffixMatcher::new();
                    if use_ms_spec {
                        sam.sync_before_query_with_digits(&history, &rt.digit_codec);
                    }
                    if pf.event_tx.send(GenEvent::Tokens(vec![first])).is_err() {
                        let _ = sched.finish_sequence(pf.seq_id);
                        continue;
                    }
                    if hit_eos || out.len() >= pf.max_tokens {
                        let _ = sched.finish_sequence(pf.seq_id);
                        let _ = pf.event_tx.send(GenEvent::Done(StreamGenResult {
                            generated_tokens: out,
                            ttft_ms,
                            decode_tps: 0.0,
                            mean_accept_len: None,
                            mean_verify_m: None,
                            sam_hits: 0,
                            ext_hits: 0,
                            mean_draft_ms: 0.0,
                            mean_verify_ms: 0.0,
                            cached_prompt_tokens: 0,
                            hit_eos,
                        }));
                    } else {
                        active.push(ActiveSeq {
                            seq_id: pf.seq_id,
                            seq_slot: pf.seq_slot,
                            adapter_slot: pf.adapter_slot,
                            adapter_id: pf.adapter_id,
                            pos: n,
                            next_tok: first,
                            max_tokens: pf.max_tokens,
                            ignore_eos: pf.ignore_eos,
                            out,
                            hit_eos: false,
                            ttft_ms,
                            t_dec: Instant::now(),
                            first_emitted: 1,
                            cached_prompt_tokens: 0,
                            dflash_valid: want_short_dflash && n <= ms_global_cap,
                            spec_ema_accept: 2.5,
                            dflash_cooldown: 0,
                            dflash_zero_alloc_streak: 0,
                            history,
                            sam,
                            event_tx: pf.event_tx,
                            client_closed: pf.client_closed,
                        });
                    }
                }
                continue;
            }
        }
        if let Some(mut pf) = prefilling.pop_front() {
            let n = pf.prompt_ids.len();
            let has_active = !active.is_empty();
            let chunk_cap = if has_active { pf_active_chunk_cap() } else { pf_idle_chunk_cap() };
            let tail_cap = if has_active { 16 } else { 64 };
            let mut pf_err: Option<String> = None;
            let mut ready_first: Option<u32> = None;

            let has_vision = pf.vision.is_some();
            if let Some(ref imgs) = pf.vision {
                let patch_refs: Vec<&[f32]> = imgs.iter().map(|(im, _)| im.patches.as_slice()).collect();
                let gh: Vec<i32> = imgs.iter().map(|(im, _)| im.grid_h_tok as i32).collect();
                let gw: Vec<i32> = imgs.iter().map(|(im, _)| im.grid_w_tok as i32).collect();
                let sp: Vec<i32> = imgs.iter().map(|(_, p)| *p as i32).collect();
                if let Err(e) = rt.gpu.set_vision_overrides_from_images(pf.seq_slot, &patch_refs, &gh, &gw, &sp) {
                    pf_err = Some(format!("vision encode failed: {}", e));
                }
            }

            if pf_err.is_none() && use_ms_spec {
                // Preserve exact sequential decode arithmetic for short prompt tails (<= 16 tokens)
                // while still injecting 4-tap drafter context for every prompt token within drafter_ctx_cap.
                // Vision prompts always prefill ALL 0..n-1 tokens via prefill_seq_chunk_ex so every image token
                // receives its post-RMSNorm embedding override!
                if has_vision && pf.prefill_pos < n - 1 {
                    let chunk = choose_pf_chunk(n - 1 - pf.prefill_pos, chunk_cap, pf_balanced_chunks_enabled());
                    let end = pf.prefill_pos + chunk;
                    let inj = end <= rt.drafter_ctx_cap;
                    if let Err(e) = rt.gpu.prefill_seq_chunk_ex(
                        pf.seq_slot,
                        &pf.prompt_ids[pf.prefill_pos..end],
                        pf.prefill_pos,
                        pf.adapter_slot,
                        inj,
                    ) {
                        pf_err = Some(e.to_string());
                    } else {
                        pf.prefill_pos = end;
                    }
                } else if n.saturating_sub(pf.prefill_pos) >= 17 {
                    let chunk = choose_pf_chunk(n - 1 - pf.prefill_pos, chunk_cap, pf_balanced_chunks_enabled());
                    let end = pf.prefill_pos + chunk;
                    let inj = end <= rt.drafter_ctx_cap;
                    if let Err(e) = rt.gpu.prefill_seq_chunk_ex(
                        pf.seq_slot,
                        &pf.prompt_ids[pf.prefill_pos..end],
                        pf.prefill_pos,
                        pf.adapter_slot,
                        inj,
                    ) {
                        pf_err = Some(e.to_string());
                    } else {
                        pf.prefill_pos = end;
                    }
                } else {
                    let mut steps = 0usize;
                    while pf.prefill_pos < n - 1 && steps < tail_cap {
                        if pf.client_closed.load(Ordering::Acquire) {
                            break;
                        }
                        let inj_tok = pf.prefill_pos + 1 <= rt.drafter_ctx_cap;
                        if let Err(e) = rt.gpu.forward_multi_seq_spec(
                            &[pf.prompt_ids[pf.prefill_pos]],
                            &[pf.seq_slot],
                            &[0],
                            &[1],
                            &[pf.prefill_pos],
                            &[pf.adapter_slot],
                            false,
                            None,
                        ) {
                            pf_err = Some(e.to_string());
                            break;
                        }
                        if let Err(e) = rt.gpu.commit_multi_seq_spec(&[1], inj_tok) {
                            pf_err = Some(e.to_string());
                            break;
                        }
                        pf.prefill_pos += 1;
                        steps += 1;
                    }
                }
                // R226: Finish final prompt token immediately when chunked/tail prefill reaches n - 1
                // so short concurrent prompts (C4/C8 barriers) do not pay an extra decode-interleave round!
                if pf_err.is_none() && !pf.client_closed.load(Ordering::Acquire) && pf.prefill_pos == n - 1 {
                    let mut first = [0u32; 1];
                    let inj_last = n <= rt.drafter_ctx_cap;
                    if let Err(e) = rt.gpu.forward_multi_seq_spec(
                        &[pf.prompt_ids[n - 1]],
                        &[pf.seq_slot],
                        &[0],
                        &[1],
                        &[n - 1],
                        &[pf.adapter_slot],
                        true,
                        Some(&mut first),
                    ) {
                        pf_err = Some(e.to_string());
                    } else if let Err(e) = rt.gpu.commit_multi_seq_spec(&[1], inj_last) {
                        pf_err = Some(e.to_string());
                    } else {
                        ready_first = Some(first[0]);
                    }
                }
            } else if pf_err.is_none() && (has_vision || n.saturating_sub(pf.prefill_pos) >= 17) {
                let chunk = choose_pf_chunk(n - 1 - pf.prefill_pos, chunk_cap, pf_balanced_chunks_enabled());
                let end = pf.prefill_pos + chunk;
                if let Err(e) = rt.gpu.prefill_seq_chunk(
                    pf.seq_slot,
                    &pf.prompt_ids[pf.prefill_pos..end],
                    pf.prefill_pos,
                    pf.adapter_slot,
                ) {
                    pf_err = Some(e.to_string());
                } else {
                    pf.prefill_pos = end;
                    if !pf.client_closed.load(Ordering::Acquire) && pf.prefill_pos == n - 1 {
                        let mut first = [0u32; 1];
                        if let Err(e) = rt.gpu.forward_multi_seq(
                            &[pf.prompt_ids[n - 1]],
                            &[pf.seq_slot],
                            &[n - 1],
                            &[pf.adapter_slot],
                            true,
                            Some(&mut first),
                        ) {
                            pf_err = Some(e.to_string());
                        } else {
                            ready_first = Some(first[0]);
                        }
                    }
                }
            } else if pf_err.is_none() {
                let mut steps = 0usize;
                while pf.prefill_pos < n - 1 && steps < tail_cap {
                    if pf.client_closed.load(Ordering::Acquire) {
                        break;
                    }
                    if let Err(e) = rt.gpu.forward_multi_seq(
                        &[pf.prompt_ids[pf.prefill_pos]],
                        &[pf.seq_slot],
                        &[pf.prefill_pos],
                        &[pf.adapter_slot],
                        false,
                        None,
                    ) {
                        pf_err = Some(e.to_string());
                        break;
                    }
                    pf.prefill_pos += 1;
                    steps += 1;
                }
                if pf_err.is_none() && !pf.client_closed.load(Ordering::Acquire) && pf.prefill_pos == n - 1 {
                    let mut first = [0u32; 1];
                    if let Err(e) = rt.gpu.forward_multi_seq(
                        &[pf.prompt_ids[n - 1]],
                        &[pf.seq_slot],
                        &[n - 1],
                        &[pf.adapter_slot],
                        true,
                        Some(&mut first),
                    ) {
                        pf_err = Some(e.to_string());
                    } else {
                        ready_first = Some(first[0]);
                    }
                }
            }

            if has_vision {
                rt.gpu.clear_vision_overrides();
            }
            if let Some(msg) = pf_err {
                let _ = sched.finish_sequence(pf.seq_id);
                let _ = pf.event_tx.send(GenEvent::Error(msg.clone()));
                if msg.contains("overflow") || msg.contains("Kv12s") || msg.contains("-20") {
                    abort_all(&mut sched, &mut prefilling, &mut active, &msg);
                    if let Err(re) = rt.gpu.reset_kv() {
                        eprintln!("[WORKER] FATAL: reset_kv failed after prefill overflow: {}", re);
                        return;
                    }
                    sched.reset_if_empty();
                }
            } else if pf.client_closed.load(Ordering::Acquire) {
                let _ = sched.finish_sequence(pf.seq_id);
            } else if let Some(first_tok) = ready_first {
                let ttft_ms = pf.arrival_at.elapsed().as_secs_f64() * 1000.0;
                let mut out = Vec::with_capacity(pf.max_tokens.min(MAX_OUTPUT_VEC_PREALLOC));
                let mut hit_eos = false;
                if pf.max_tokens > 0 {
                    out.push(first_tok);
                    hit_eos = !pf.ignore_eos && first_tok == eos;
                    if pf.event_tx.send(GenEvent::Tokens(vec![first_tok])).is_err() {
                        let _ = sched.finish_sequence(pf.seq_id);
                        continue;
                    }
                }
                if out.len() >= pf.max_tokens || hit_eos {
                    let _ = sched.finish_sequence(pf.seq_id);
                    let _ = pf.event_tx.send(GenEvent::Done(StreamGenResult {
                        generated_tokens: out,
                        ttft_ms,
                        decode_tps: 0.0,
                        mean_accept_len: None,
                        mean_verify_m: None,
                        sam_hits: 0,
                        ext_hits: 0,
                        mean_draft_ms: 0.0,
                        mean_verify_ms: 0.0,
                        cached_prompt_tokens: 0,
                        hit_eos,
                    }));
                } else {
                    let mut history = Vec::with_capacity(pf.prompt_ids.len() + 1);
                    history.extend_from_slice(&pf.prompt_ids);
                    history.push(first_tok);
                    let mut sam = RollingSuffixMatcher::new();
                    if use_ms_spec {
                        sam.sync_before_query_with_digits(&history, &rt.digit_codec);
                    }
                    active.push(ActiveSeq {
                        seq_id: pf.seq_id,
                        seq_slot: pf.seq_slot,
                        adapter_slot: pf.adapter_slot,
                        adapter_id: pf.adapter_id,
                        pos: n,
                        next_tok: first_tok,
                        max_tokens: pf.max_tokens,
                        ignore_eos: pf.ignore_eos,
                        out,
                        hit_eos,
                        ttft_ms,
                        t_dec: Instant::now(),
                        first_emitted: 1,
                        cached_prompt_tokens: 0,
                        dflash_valid: use_ms_spec && n <= ms_global_cap,
                        spec_ema_accept: 2.5,
                        dflash_cooldown: 0,
                        dflash_zero_alloc_streak: 0,
                        history,
                        sam,
                        event_tx: pf.event_tx,
                        client_closed: pf.client_closed,
                    });
                }
            } else {
                prefilling.push_front(pf);
            }
        }
    }
}

#[derive(Debug)]
pub(crate) enum DispatchErr {
    Busy,
    Disconnected,
    Failed(String),
}

impl std::fmt::Display for DispatchErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DispatchErr::Busy => write!(f, "server busy"),
            DispatchErr::Disconnected => write!(f, "engine worker disconnected"),
            DispatchErr::Failed(s) => write!(f, "{}", s),
        }
    }
}

pub(crate) fn dispatch_generation(
    tx: &mpsc::SyncSender<EngineMsg>,
    prompt_ids: &[u32],
    vision: Option<Vec<(PreprocessedImage, usize)>>,
    max_tokens: usize,
    slot: i32,
    ignore_eos: bool,
    cache_salt: Option<&str>,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> std::result::Result<StreamGenResult, DispatchErr> {
    let (ev_tx, ev_rx) = mpsc::channel();
    let client_closed = Arc::new(AtomicBool::new(false));
    let _closed_guard = ClientClosedGuard(Arc::clone(&client_closed));
    match tx.try_send(EngineMsg::Generate(GenJob {
        prompt_ids: prompt_ids.to_vec(),
        vision,
        max_tokens,
        adapter_slot: slot,
        ignore_eos,
        cache_salt: cache_salt.map(|s| s.to_string()),
        arrival_at: Instant::now(),
        event_tx: ev_tx,
        client_closed,
    })) {
        Ok(()) => {}
        Err(mpsc::TrySendError::Full(_)) => return Err(DispatchErr::Busy),
        Err(mpsc::TrySendError::Disconnected(_)) => return Err(DispatchErr::Disconnected),
    }

    while let Ok(ev) = ev_rx.recv() {
        match ev {
            GenEvent::Tokens(ids) => {
                if !on_tokens(&ids) {
                    return Err(DispatchErr::Failed("client disconnected".to_string()));
                }
            }
            GenEvent::Done(res) => return Ok(res),
            GenEvent::Error(e) => return Err(DispatchErr::Failed(e)),
        }
    }
    Err(DispatchErr::Disconnected)
}

// --- Phase A OpenAI & Anthropic shared HTTP compatibility helpers (zero GPU hot-path overhead) ---

static NEXT_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn server_boot_unix_secs() -> u64 {
    static BOOT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BOOT.get_or_init(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    })
}

fn current_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_else(|_| server_boot_unix_secs())
}

pub(crate) fn next_request_id(prefix: &str) -> String {
    let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{seq}", server_boot_unix_secs())
}

fn sanitize_incoming_request_id(raw: Option<&str>) -> String {
    if let Some(s) = raw {
        let t = s.trim();
        if !t.is_empty()
            && t.len() <= 128
            && t.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
        {
            return t.to_string();
        }
    }
    next_request_id("req")
}

fn configured_cors_origin() -> String {
    std::env::var("INKLING_CORS_ORIGIN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "*".to_string())
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_api_auth(authorization: Option<&str>, x_api_key: Option<&str>) -> bool {
    let Ok(expected) = std::env::var("INKLING_API_KEY") else {
        return true;
    };
    let expected = expected.trim();
    if expected.is_empty() {
        return true;
    }
    let expected_bytes = expected.as_bytes();
    if let Some(key) = x_api_key.map(|s| s.trim()) {
        if constant_time_eq(key.as_bytes(), expected_bytes) {
            return true;
        }
    }
    if let Some(auth) = authorization.map(|s| s.trim()) {
        if let Some(tok) = auth
            .strip_prefix("Bearer ")
            .or_else(|| auth.strip_prefix("bearer "))
        {
            if constant_time_eq(tok.trim().as_bytes(), expected_bytes) {
                return true;
            }
        }
    }
    false
}

pub(crate) fn strict_sampling_enabled() -> bool {
    std::env::var("INKLING_STRICT_SAMPLING").ok().as_deref() == Some("1")
}

fn validate_openai_sampling(
    temperature: Option<f64>,
    top_p: Option<f64>,
) -> Result<(), (String, &'static str, &'static str)> {
    if let Some(t) = temperature {
        if !t.is_finite() || !(0.0..=2.0).contains(&t) {
            return Err((
                "temperature must be a finite number in [0.0, 2.0]".to_string(),
                "temperature",
                "invalid_value",
            ));
        }
        if t != 0.0 {
            if strict_sampling_enabled() {
                return Err((
                    "greedy-only backend: nonzero temperature is unsupported (unset INKLING_STRICT_SAMPLING to allow fallback)".to_string(),
                    "temperature",
                    "unsupported_value",
                ));
            }
            eprintln!("[API] warning: nonzero temperature={t} requested on greedy-only backend");
        }
    }
    if let Some(p) = top_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err((
                "top_p must be a finite number in (0.0, 1.0]".to_string(),
                "top_p",
                "invalid_value",
            ));
        }
        if p != 1.0 {
            if strict_sampling_enabled() {
                return Err((
                    "greedy-only backend: top_p != 1.0 is unsupported (unset INKLING_STRICT_SAMPLING to allow fallback)".to_string(),
                    "top_p",
                    "unsupported_value",
                ));
            }
            eprintln!("[API] warning: top_p={p} requested on greedy-only backend");
        }
    }
    Ok(())
}

pub(crate) fn openai_error_json(
    message: &str,
    err_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> Value {
    json!({
        "error": {
            "message": message,
            "type": err_type,
            "param": param,
            "code": code
        }
    })
}

pub(crate) fn send_json_with_headers(
    stream: &mut TcpStream,
    status: &str,
    body: &Value,
    req_id: &str,
    cors_origin: &str,
    sampling_disclosed: bool,
) -> std::io::Result<()> {
    let payload = serde_json::to_string(body).unwrap();
    let extra = if sampling_disclosed {
        "X-Inkling-Sampling: greedy-only\r\n"
    } else {
        ""
    };
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Request-Id: {req_id}\r\nRequest-Id: {req_id}\r\nAccess-Control-Allow-Origin: {cors_origin}\r\nAccess-Control-Expose-Headers: X-Request-Id, Request-Id, X-Inkling-Sampling\r\n{extra}Connection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(payload.as_bytes())?;
    stream.flush()
}

fn send_openai_error(
    stream: &mut TcpStream,
    status: &str,
    req_id: &str,
    cors_origin: &str,
    message: &str,
    err_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) {
    let body = openai_error_json(message, err_type, param, code);
    let _ = send_json_with_headers(stream, status, &body, req_id, cors_origin, true);
}

fn send_cors_preflight(stream: &mut TcpStream, req_id: &str, cors_origin: &str) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 204 No Content\r\nX-Request-Id: {req_id}\r\nAccess-Control-Allow-Origin: {cors_origin}\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta, X-Request-Id\r\nAccess-Control-Expose-Headers: X-Request-Id, Request-Id, X-Inkling-Sampling\r\nAccess-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_headers_with_meta(
    stream: &mut TcpStream,
    req_id: &str,
    cors_origin: &str,
) -> std::io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nX-Request-Id: {req_id}\r\nRequest-Id: {req_id}\r\nAccess-Control-Allow-Origin: {cors_origin}\r\nAccess-Control-Expose-Headers: X-Request-Id, Request-Id, X-Inkling-Sampling\r\nX-Inkling-Sampling: greedy-only\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_event(stream: &mut TcpStream, payload: &Value) -> std::io::Result<()> {
    write!(stream, "data: {}\n\n", payload)?;
    stream.flush()
}

pub(crate) fn write_sse_named_event(
    stream: &mut TcpStream,
    event_name: &str,
    payload: &Value,
) -> std::io::Result<()> {
    write!(stream, "event: {event_name}\ndata: {payload}\n\n")?;
    stream.flush()
}

fn write_sse_done(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}

fn parse_stream_include_usage(val: Option<&Value>) -> Result<bool, String> {
    let Some(v) = val else {
        return Ok(false);
    };
    if v.is_null() {
        return Ok(false);
    }
    let obj = v
        .as_object()
        .ok_or_else(|| "stream_options must be an object".to_string())?;
    match obj.get("include_usage") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err("stream_options.include_usage must be a boolean".to_string()),
    }
}

pub(crate) fn parse_stop_sequences(val: Option<&Value>, max_count: usize) -> Result<Vec<String>, String> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    match v {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => {
            if s.is_empty() {
                return Err("stop string must be non-empty".to_string());
            }
            Ok(vec![s.clone()])
        }
        Value::Array(arr) => {
            if arr.len() > max_count {
                return Err(format!("stop array exceeds maximum of {max_count} sequences"));
            }
            let mut out = Vec::with_capacity(arr.len());
            for (i, item) in arr.iter().enumerate() {
                let Some(s) = item.as_str() else {
                    return Err(format!("stop[{i}] must be a string"));
                };
                if s.is_empty() {
                    return Err(format!("stop[{i}] must be non-empty"));
                }
                if !out.contains(&s.to_string()) {
                    out.push(s.to_string());
                }
            }
            Ok(out)
        }
        _ => Err("stop must be a string or an array of strings".to_string()),
    }
}

/// Rolling suffix-buffered stop-sequence matcher (only allocated when `stop` is non-empty).
pub(crate) struct StopMatcher {
    stops: Vec<String>,
    max_len: usize,
    pending: String,
}

impl StopMatcher {
    pub(crate) fn new(stops: Vec<String>) -> Self {
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            pending: String::new(),
        }
    }

    /// Push a text chunk; returns `(safe_prefix_to_emit, matched_stop_if_any)`.
    pub(crate) fn push(&mut self, chunk: &str) -> (String, Option<String>) {
        self.pending.push_str(chunk);
        // Find earliest stop match in pending buffer.
        let mut best: Option<(usize, &str)> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s.as_str()) {
                if best.is_none_or(|(bp, bl)| pos < bp || (pos == bp && s.len() > bl.len())) {
                    best = Some((pos, s.as_str()));
                }
            }
        }
        if let Some((pos, matched)) = best {
            let prefix = self.pending[..pos].to_string();
            let hit = matched.to_string();
            self.pending.clear();
            return (prefix, Some(hit));
        }
        // Keep up to `max_len - 1` trailing bytes that might start a stop string across chunk boundary.
        let keep_target = self.max_len.saturating_sub(1);
        if self.pending.len() <= keep_target {
            return (String::new(), None);
        }
        let mut split_idx = self.pending.len() - keep_target;
        while split_idx < self.pending.len() && !self.pending.is_char_boundary(split_idx) {
            split_idx += 1;
        }
        let emit = self.pending[..split_idx].to_string();
        self.pending.drain(..split_idx);
        (emit, None)
    }

    pub(crate) fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ParsedResponseFormat {
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        strict: bool,
        schema: Value,
    },
}

fn parse_response_format(val: Option<&Value>) -> Result<ParsedResponseFormat, String> {
    let Some(v) = val else {
        return Ok(ParsedResponseFormat::Text);
    };
    if v.is_null() {
        return Ok(ParsedResponseFormat::Text);
    }
    let obj = v
        .as_object()
        .ok_or_else(|| "response_format must be an object".to_string())?;
    let rtype = obj
        .get("type")
        .and_then(|s| s.as_str())
        .ok_or_else(|| "response_format.type is required".to_string())?;
    match rtype {
        "text" => Ok(ParsedResponseFormat::Text),
        "json_object" => Ok(ParsedResponseFormat::JsonObject),
        "json_schema" => {
            let js = obj
                .get("json_schema")
                .and_then(|x| x.as_object())
                .ok_or_else(|| "response_format.json_schema must be an object".to_string())?;
            let name = js
                .get("name")
                .and_then(|s| s.as_str())
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "response_format.json_schema.name must be a non-empty string".to_string())?;
            let strict = js.get("strict").and_then(|b| b.as_bool()).unwrap_or(false);
            let schema = js
                .get("schema")
                .filter(|s| s.is_object())
                .cloned()
                .ok_or_else(|| "response_format.json_schema.schema must be a JSON object".to_string())?;
            if strict {
                validate_strict_schema_keywords(&schema, "$")?;
            }
            Ok(ParsedResponseFormat::JsonSchema {
                name: name.to_string(),
                strict,
                schema,
            })
        }
        other => Err(format!("unsupported response_format.type '{other}'")),
    }
}

fn json_type_matches(val: &Value, expected: &str) -> bool {
    match expected {
        "object" => val.is_object(),
        "array" => val.is_array(),
        "string" => val.is_string(),
        "boolean" => val.is_boolean(),
        "null" => val.is_null(),
        "integer" => val
            .as_i64()
            .is_some()
            || val.as_u64().is_some()
            || val
                .as_f64()
                .is_some_and(|f| f.is_finite() && f.fract() == 0.0),
        "number" => val.is_number(),
        _ => true,
    }
}

fn validate_strict_schema_keywords(schema: &Value, path: &str) -> Result<(), String> {
    let Some(sobj) = schema.as_object() else {
        return Err(format!("{path}: strict json_schema requires object schemas (boolean schemas rejected)"));
    };
    for k in sobj.keys() {
        match k.as_str() {
            "type" | "properties" | "required" | "additionalProperties" | "items"
            | "minItems" | "maxItems" | "minLength" | "maxLength" | "minimum"
            | "maximum" | "enum" | "const" | "allOf" | "anyOf" | "oneOf"
            | "description" | "title" | "default" | "$schema" => {}
            other => {
                return Err(format!(
                    "{path}: unsupported keyword '{other}' in strict json_schema"
                ));
            }
        }
    }
    if let Some(props) = sobj.get("properties").and_then(|v| v.as_object()) {
        for (pk, pv) in props {
            validate_strict_schema_keywords(pv, &format!("{path}.{pk}"))?;
        }
    }
    if let Some(items) = sobj.get("items") {
        validate_strict_schema_keywords(items, &format!("{path}.items"))?;
    }
    if let Some(addl) = sobj.get("additionalProperties") {
        if !addl.is_boolean() {
            validate_strict_schema_keywords(addl, &format!("{path}.additionalProperties"))?;
        }
    }
    for comb in ["allOf", "anyOf", "oneOf"] {
        if let Some(Value::Array(arr)) = sobj.get(comb) {
            for (i, sub) in arr.iter().enumerate() {
                validate_strict_schema_keywords(sub, &format!("{path}.{comb}[{i}]"))?;
            }
        }
    }
    Ok(())
}

fn validate_json_schema(val: &Value, schema: &Value, path: &str) -> Result<(), String> {
    if let Some(b) = schema.as_bool() {
        return if b {
            Ok(())
        } else {
            Err(format!("{path}: boolean false schema rejects all values"))
        };
    }
    let Some(sobj) = schema.as_object() else {
        return Err(format!("{path}: invalid non-object JSON schema"));
    };
    if let Some(const_val) = sobj.get("const") {
        if val != const_val {
            return Err(format!("{path}: value does not match const {const_val}"));
        }
    }
    if let Some(Value::Array(variants)) = sobj.get("enum") {
        if !variants.iter().any(|v| v == val) {
            return Err(format!("{path}: value is not one of the allowed enum values"));
        }
    }
    if let Some(tval) = sobj.get("type") {
        let matched = match tval {
            Value::String(s) => json_type_matches(val, s),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|x| x.as_str())
                .any(|t| json_type_matches(val, t)),
            _ => true,
        };
        if !matched {
            return Err(format!("{path}: JSON value does not match expected type {tval}"));
        }
    }
    if let Some(Value::Array(all_of)) = sobj.get("allOf") {
        for sub in all_of {
            validate_json_schema(val, sub, path)?;
        }
    }
    if let Some(Value::Array(any_of)) = sobj.get("anyOf") {
        if !any_of.iter().any(|sub| validate_json_schema(val, sub, path).is_ok()) {
            return Err(format!("{path}: value did not satisfy any anyOf schema"));
        }
    }
    if let Some(Value::Array(one_of)) = sobj.get("oneOf") {
        let ok_count = one_of
            .iter()
            .filter(|sub| validate_json_schema(val, sub, path).is_ok())
            .count();
        if ok_count != 1 {
            return Err(format!("{path}: value matched {ok_count} oneOf schemas (expected 1)"));
        }
    }
    match val {
        Value::String(s) => {
            let len = s.chars().count();
            if let Some(min_l) = sobj.get("minLength").and_then(|v| v.as_u64()) {
                if (len as u64) < min_l {
                    return Err(format!("{path}: string length {len} < minLength {min_l}"));
                }
            }
            if let Some(max_l) = sobj.get("maxLength").and_then(|v| v.as_u64()) {
                if (len as u64) > max_l {
                    return Err(format!("{path}: string length {len} > maxLength {max_l}"));
                }
            }
        }
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if let Some(min_v) = sobj.get("minimum").and_then(|v| v.as_f64()) {
                    if f < min_v {
                        return Err(format!("{path}: number {f} < minimum {min_v}"));
                    }
                }
                if let Some(max_v) = sobj.get("maximum").and_then(|v| v.as_f64()) {
                    if f > max_v {
                        return Err(format!("{path}: number {f} > maximum {max_v}"));
                    }
                }
            }
        }
        Value::Array(arr) => {
            if let Some(min_i) = sobj.get("minItems").and_then(|v| v.as_u64()) {
                if (arr.len() as u64) < min_i {
                    return Err(format!("{path}: array length {} < minItems {min_i}", arr.len()));
                }
            }
            if let Some(max_i) = sobj.get("maxItems").and_then(|v| v.as_u64()) {
                if (arr.len() as u64) > max_i {
                    return Err(format!("{path}: array length {} > maxItems {max_i}", arr.len()));
                }
            }
            if let Some(item_schema) = sobj.get("items") {
                for (i, elem) in arr.iter().enumerate() {
                    validate_json_schema(elem, item_schema, &format!("{path}[{i}]"))?;
                }
            }
        }
        Value::Object(map) => {
            if let Some(Value::Array(req_keys)) = sobj.get("required") {
                for rk in req_keys {
                    if let Some(k) = rk.as_str() {
                        if !map.contains_key(k) {
                            return Err(format!("{path}: missing required key '{k}'"));
                        }
                    }
                }
            }
            let props = sobj.get("properties").and_then(|v| v.as_object());
            let addl = sobj.get("additionalProperties");
            for (k, v) in map {
                if let Some(p_schema) = props.and_then(|p| p.get(k)) {
                    validate_json_schema(v, p_schema, &format!("{path}.{k}"))?;
                } else if let Some(addl_rule) = addl {
                    if addl_rule == &Value::Bool(false) {
                        return Err(format!("{path}: unexpected additional property '{k}'"));
                    } else if addl_rule.is_object() {
                        validate_json_schema(v, addl_rule, &format!("{path}.{k}"))?;
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_structured_content(content: &str, fmt: &ParsedResponseFormat) -> Result<(), String> {
    match fmt {
        ParsedResponseFormat::Text => Ok(()),
        ParsedResponseFormat::JsonObject => {
            let trimmed = content.trim();
            let parsed = serde_json::from_str::<StrictJsonValue>(trimmed)
                .map_err(|e| format!("output is not valid strict JSON: {e}"))?
                .0;
            if !parsed.is_object() {
                return Err("json_object response_format requires a JSON object output".to_string());
            }
            Ok(())
        }
        ParsedResponseFormat::JsonSchema { schema, .. } => {
            let trimmed = content.trim();
            let parsed = serde_json::from_str::<StrictJsonValue>(trimmed)
                .map_err(|e| format!("output is not valid strict JSON: {e}"))?
                .0;
            validate_json_schema(&parsed, schema, "$")
        }
    }
}

fn structured_format_hint(fmt: &ParsedResponseFormat) -> Option<String> {
    match fmt {
        ParsedResponseFormat::Text => None,
        ParsedResponseFormat::JsonObject => Some(
            "Respond with a single valid JSON object only. Do not include markdown fences or extra prose.".to_string(),
        ),
        ParsedResponseFormat::JsonSchema { name, schema, .. } => Some(format!(
            "Respond with a single valid JSON value conforming strictly to schema `{name}`: {}. Do not include markdown fences, duplicate keys, or extra prose.",
            serde_json::to_string(schema).unwrap_or_else(|_| "{}".to_string())
        )),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolChoicePolicy {
    Auto,
    None,
    Required,
    Named(String),
}

fn parse_tool_choice(
    val: Option<&Value>,
    tools: Option<&[Value]>,
) -> Result<ToolChoicePolicy, String> {
    let Some(v) = val else {
        return Ok(ToolChoicePolicy::Auto);
    };
    if v.is_null() {
        return Ok(ToolChoicePolicy::Auto);
    }
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    match v {
        Value::String(s) => match s.as_str() {
            "auto" => Ok(ToolChoicePolicy::Auto),
            "none" => Ok(ToolChoicePolicy::None),
            "required" => {
                if !has_tools {
                    return Err("tool_choice='required' requires non-empty tools".to_string());
                }
                Ok(ToolChoicePolicy::Required)
            }
            other => Err(format!("unsupported tool_choice '{other}'")),
        },
        Value::Object(obj) => {
            if obj.get("type").and_then(|x| x.as_str()) != Some("function") {
                return Err("tool_choice object must have type='function'".to_string());
            }
            let name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "tool_choice.function.name must be a non-empty string".to_string())?;
            let found = tools.is_some_and(|list| {
                list.iter().any(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .or_else(|| t.get("name"))
                        .and_then(|n| n.as_str())
                        == Some(name)
                })
            });
            if !found {
                return Err(format!("tool_choice function '{name}' is not declared in tools"));
            }
            Ok(ToolChoicePolicy::Named(name.to_string()))
        }
        _ => Err("tool_choice must be a string or function object".to_string()),
    }
}

fn tool_is_declared(name: &str, tools: Option<&[Value]>) -> bool {
    let Some(list) = tools else { return false };
    list.iter().any(|t| {
        t.get("function")
            .and_then(|f| f.get("name"))
            .or_else(|| t.get("name"))
            .and_then(|n| n.as_str())
            == Some(name)
    })
}

fn tool_choice_allows_declared(policy: &ToolChoicePolicy, name: &str, tools: Option<&[Value]>) -> bool {
    match policy {
        ToolChoicePolicy::None => false,
        ToolChoicePolicy::Named(target) => name == target && tool_is_declared(name, tools),
        ToolChoicePolicy::Auto | ToolChoicePolicy::Required => tool_is_declared(name, tools),
    }
}

fn tool_choice_satisfied(policy: &ToolChoicePolicy, emitted_count: usize) -> bool {
    match policy {
        ToolChoicePolicy::Required | ToolChoicePolicy::Named(_) => emitted_count > 0,
        ToolChoicePolicy::Auto | ToolChoicePolicy::None => true,
    }
}

fn soft_tool_choice_enabled() -> bool {
    std::env::var("INKLING_SOFT_TOOL_CHOICE").ok().as_deref() == Some("1")
}

fn tool_choice_hint(policy: &ToolChoicePolicy) -> Option<String> {
    match policy {
        ToolChoicePolicy::Auto | ToolChoicePolicy::None => None,
        ToolChoicePolicy::Required => {
            Some("You must respond by calling one of the declared tools.".to_string())
        }
        ToolChoicePolicy::Named(name) => {
            Some(format!("You must respond by calling the tool named `{name}`."))
        }
    }
}

fn percent_decode_path_segment(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn byte_level_inverse_map() -> &'static std::collections::HashMap<char, u8> {
    static MAP: std::sync::OnceLock<std::collections::HashMap<char, u8>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        // Standard GPT-2 ByteLevel bijection (matches Inkling-2-Mini tokenizer.json decoder).
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1u8..=0xACu8)
            .chain(0xAEu8..=0xFFu8)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut m = std::collections::HashMap::with_capacity(256);
        for (b, c) in bs.into_iter().zip(cs.into_iter()) {
            if let Some(ch) = char::from_u32(c) {
                m.insert(ch, b);
            }
        }
        m
    })
}

fn byte_level_token_raw_bytes(tok_str: &str) -> Vec<u8> {
    let inv = byte_level_inverse_map();
    let mut out = Vec::with_capacity(tok_str.len());
    for ch in tok_str.chars() {
        if let Some(&b) = inv.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

fn top_token_entry_bytes(tokenizer: &Tokenizer, tid: u32) -> (String, Vec<u8>) {
    if let Some(raw_tok) = tokenizer.id_to_token(tid) {
        if raw_tok.starts_with("<|") && raw_tok.ends_with("|>") {
            let b = raw_tok.as_bytes().to_vec();
            return (raw_tok, b);
        }
        let raw_bytes = byte_level_token_raw_bytes(&raw_tok);
        let disp = String::from_utf8_lossy(&raw_bytes).into_owned();
        return (disp, raw_bytes);
    }
    let s = tokenizer.decode(&[tid], false).unwrap_or_default();
    let b = s.as_bytes().to_vec();
    (s, b)
}

/// Phase-aware nonstreaming parser with stop matching applied ONLY to visible content (P1-R07).
/// Delegates directly to `split_inkling_output_with_phase` when `stop_seqs` is empty so
/// zero-stop responses remain byte-identical to prior releases (preserving `.trim()`).
pub(crate) fn split_inkling_output_with_stop(
    raw_text: &str,
    ignore_eos: bool,
    start_in_text: bool,
    stop_seqs: &[String],
) -> (Option<String>, String, Vec<ParsedToolCall>, Option<String>, bool) {
    if stop_seqs.is_empty() {
        let (rc, c, tcs) = split_inkling_output_with_phase(raw_text, ignore_eos, start_in_text);
        let hit_marker = !ignore_eos && raw_text.contains("<|content_model_end_sampling|>");
        return (rc, c, tcs, None, hit_marker);
    }
    let mut parser = if start_in_text {
        InklingStreamParser::new_in_text(ignore_eos)
    } else {
        InklingStreamParser::new(ignore_eos)
    };
    let mut sm = Some(StopMatcher::new(stop_seqs.to_vec()));
    let mut rc_acc = String::new();
    let mut vis_acc = String::new();
    let mut tcs_acc: Vec<ParsedToolCall> = Vec::new();
    let mut matched_stop: Option<String> = None;

    let mut consume = |out: StreamChunkOut| {
        if matched_stop.is_some() {
            return;
        }
        if let Some(rs) = out.reasoning {
            rc_acc.push_str(&rs);
        }
        if let Some(cs) = out.content {
            if let Some(m) = sm.as_mut() {
                let (prefix, hit) = m.push(&cs);
                vis_acc.push_str(&prefix);
                if let Some(s) = hit {
                    matched_stop = Some(s);
                    return;
                }
            } else {
                vis_acc.push_str(&cs);
            }
        }
        if matched_stop.is_none() {
            tcs_acc.extend(out.tool_calls);
        }
    };

    consume(parser.push(raw_text));
    consume(parser.finish());
    if matched_stop.is_none() {
        if let Some(mut m) = sm.take() {
            vis_acc.push_str(&m.finish());
        }
    }
    let hit_marker = parser.hit_stop_marker();
    let r_trim = rc_acc.trim().to_string();
    let c_out = if start_in_text {
        vis_acc
    } else {
        vis_acc.trim().to_string()
    };
    (if r_trim.is_empty() { None } else { Some(r_trim) }, c_out, tcs_acc, matched_stop, hit_marker)
}

fn truncate_logprobs_to_visible_bytes(lp_entries: &mut Vec<Value>, vis_len: usize) {
    let mut seen = 0usize;
    let mut keep = 0usize;
    for entry in lp_entries.iter() {
        let blen = entry
            .get("bytes")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .or_else(|| entry.get("token").and_then(|v| v.as_str()).map(|s| s.len()))
            .unwrap_or(0);
        if seen + blen <= vis_len {
            seen += blen;
            keep += 1;
        } else {
            break;
        }
    }
    lp_entries.truncate(keep);
}

fn assemble_chat_logprobs_with<F>(
    traces: &[crate::runtime::TokenLogprobTrace],
    mut decode_step: F,
    mut parser: InklingStreamParser,
    mut top_tok_bytes: impl FnMut(u32) -> (String, Vec<u8>),
) -> (String, String, Vec<Value>, bool)
where
    F: FnMut(Option<u32>) -> String,
{
    let mut rc_acc = String::new();
    let mut vis_acc = String::new();
    let mut lp_entries: Vec<Value> = Vec::with_capacity(traces.len());
    let mut pending_vis: VecDeque<&crate::runtime::TokenLogprobTrace> = VecDeque::new();
    let last_idx = traces.len().saturating_sub(1);
    for (idx, tr) in traces.iter().enumerate() {
        let td = decode_step(Some(tr.token_id));
        let mut cs_step = String::new();
        let mut saw_reasoning = false;
        if !td.is_empty() {
            let out = parser.push(&td);
            if let Some(rs) = out.reasoning {
                if !rs.is_empty() { saw_reasoning = true; }
                rc_acc.push_str(&rs);
            }
            if let Some(cs) = out.content { cs_step.push_str(&cs); }
        }
        if idx == last_idx {
            let tail = decode_step(None);
            if !tail.is_empty() {
                let out = parser.push(&tail);
                if let Some(rs) = out.reasoning {
                    if !rs.is_empty() { saw_reasoning = true; }
                    rc_acc.push_str(&rs);
                }
                if let Some(cs) = out.content { cs_step.push_str(&cs); }
            }
            let fout = parser.finish();
            if let Some(rs) = fout.reasoning {
                if !rs.is_empty() { saw_reasoning = true; }
                rc_acc.push_str(&rs);
            }
            if let Some(cs) = fout.content { cs_step.push_str(&cs); }
        }
        if !cs_step.is_empty() {
            vis_acc.push_str(&cs_step);
            if pending_vis.is_empty() {
                let top_arr: Vec<Value> = tr
                    .top_logprobs
                    .iter()
                    .map(|&(tid, lp)| {
                        let (ts, tb) = top_tok_bytes(tid);
                        json!({
                            "token": ts,
                            "logprob": lp,
                            "bytes": tb
                        })
                    })
                    .collect();
                lp_entries.push(json!({
                    "token": cs_step,
                    "logprob": tr.logprob,
                    "bytes": cs_step.as_bytes(),
                    "top_logprobs": top_arr
                }));
            } else {
                pending_vis.push_back(tr);
                let all_bytes = cs_step.as_bytes();
                let mut cursor = 0usize;
                let n_pend = pending_vis.len();
                for (pi, ctr) in pending_vis.drain(..).enumerate() {
                    let slice = if pi + 1 == n_pend {
                        &all_bytes[cursor..]
                    } else {
                        let want_len = top_tok_bytes(ctr.token_id).1.len();
                        let end = cursor.saturating_add(want_len).min(all_bytes.len());
                        let s = &all_bytes[cursor..end];
                        cursor = end;
                        s
                    };
                    let tok_disp = String::from_utf8_lossy(slice).into_owned();
                    let top_arr: Vec<Value> = ctr
                        .top_logprobs
                        .iter()
                        .map(|&(tid, lp)| {
                            let (ts, tb) = top_tok_bytes(tid);
                            json!({
                                "token": ts,
                                "logprob": lp,
                                "bytes": tb
                            })
                        })
                        .collect();
                    lp_entries.push(json!({
                        "token": tok_disp,
                        "logprob": ctr.logprob,
                        "bytes": slice,
                        "top_logprobs": top_arr
                    }));
                }
            }
        } else if saw_reasoning {
            pending_vis.clear();
        } else if td.is_empty() || !parser.pending.is_empty() {
            // Retain only tokens whose bytes remain buffered (split UTF-8 in decoder or literal '<' prefix in parser).
            pending_vis.push_back(tr);
        } else {
            // Fully consumed control/tool marker produced no visible bytes; never steal the next visible token's bytes.
            pending_vis.clear();
        }
    }
    let stopped_marker = parser.hit_stop_marker();
    (rc_acc, vis_acc, lp_entries, stopped_marker)
}

fn handle_client(
    mut stream: TcpStream,
    tx: mpsc::SyncSender<EngineMsg>,
    meta: Arc<ServerMeta>,
) {
    let tokenizer = Arc::clone(&meta.tokenizer);
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.is_empty() {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    let path = parts[1].split_once('?').map(|(p, _)| p).unwrap_or(parts[1]);

    let mut content_length = 0usize;
    let mut authorization: Option<String> = None;
    let mut x_api_key: Option<String> = None;
    let mut incoming_req_id: Option<String> = None;
    loop {
        let mut hline = String::new();
        if reader.read_line(&mut hline).is_err() || hline == "\r\n" || hline.is_empty() {
            break;
        }
        if let Some((k, v)) = hline.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("authorization") {
                authorization = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("x-api-key") {
                x_api_key = Some(v.trim().to_string());
            } else if k.eq_ignore_ascii_case("x-request-id") {
                incoming_req_id = Some(v.trim().to_string());
            }
        }
    }
    let req_id = sanitize_incoming_request_id(incoming_req_id.as_deref());
    let cors_origin = configured_cors_origin();

    if method == "OPTIONS" {
        let _ = send_cors_preflight(&mut stream, &req_id, &cors_origin);
        return;
    }

    if content_length > MAX_HTTP_BODY_BYTES {
        let msg = format!("request body exceeds {} bytes limit", MAX_HTTP_BODY_BYTES);
        if path.starts_with("/v1/messages") {
            crate::anthropic::send_anthropic_error(
                &mut stream,
                "413 Payload Too Large",
                &req_id,
                &cors_origin,
                "invalid_request_error",
                &msg,
            );
        } else {
            send_openai_error(
                &mut stream,
                "413 Payload Too Large",
                &req_id,
                &cors_origin,
                &msg,
                "invalid_request_error",
                None,
                Some("payload_too_large"),
            );
        }
        return;
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    if (path.starts_with("/v1/") || path == "/tokenize")
        && !check_api_auth(authorization.as_deref(), x_api_key.as_deref())
    {
        if path.starts_with("/v1/messages") {
            crate::anthropic::send_anthropic_error(
                &mut stream,
                "401 Unauthorized",
                &req_id,
                &cors_origin,
                "authentication_error",
                "invalid API key",
            );
        } else {
            send_openai_error(
                &mut stream,
                "401 Unauthorized",
                &req_id,
                &cors_origin,
                "invalid API key",
                "authentication_error",
                None,
                Some("invalid_api_key"),
            );
        }
        return;
    }

    match (method, path) {
        ("GET", "/health") => {
            if meta.worker_alive.load(Ordering::Acquire) {
                let _ = send_json_with_headers(
                    &mut stream,
                    "200 OK",
                    &json!({"status": "ok", "engine": "inkling-gb10"}),
                    &req_id,
                    &cors_origin,
                    false,
                );
            } else {
                send_openai_error(
                    &mut stream,
                    "503 Service Unavailable",
                    &req_id,
                    &cors_origin,
                    "engine worker stopped",
                    "server_error",
                    None,
                    Some("engine_unavailable"),
                );
            }
        }
        ("GET", "/v1/budget") => {
            let _ = send_json_with_headers(
                &mut stream,
                "200 OK",
                &serde_json::to_value(&meta.budget).unwrap(),
                &req_id,
                &cors_origin,
                false,
            );
        }
        ("GET", "/v1/models") => {
            let created = server_boot_unix_secs();
            let mut models = vec![json!({
                "id": "Inkling-2-Mini",
                "object": "model",
                "created": created,
                "owned_by": "base",
                "max_concurrent_seqs": meta.max_concurrent_seqs
            })];
            for (alias, &slot) in &meta.adapter_slots {
                models.push(json!({
                    "id": alias,
                    "object": "model",
                    "created": created,
                    "owned_by": "multi-lora",
                    "gpu_slot": slot
                }));
            }
            let _ = send_json_with_headers(
                &mut stream,
                "200 OK",
                &json!({"object": "list", "data": models}),
                &req_id,
                &cors_origin,
                false,
            );
        }
        ("GET", p) if p.starts_with("/v1/models/") => {
            let raw_id = &p["/v1/models/".len()..];
            let model_id = percent_decode_path_segment(raw_id);
            let created = server_boot_unix_secs();
            if model_id == "Inkling-2-Mini" || model_id == "base" {
                let _ = send_json_with_headers(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "id": model_id,
                        "object": "model",
                        "created": created,
                        "owned_by": "base",
                        "max_concurrent_seqs": meta.max_concurrent_seqs
                    }),
                    &req_id,
                    &cors_origin,
                    false,
                );
            } else if let Some(&slot) = meta.adapter_slots.get(&model_id) {
                let _ = send_json_with_headers(
                    &mut stream,
                    "200 OK",
                    &json!({
                        "id": model_id,
                        "object": "model",
                        "created": created,
                        "owned_by": "multi-lora",
                        "gpu_slot": slot
                    }),
                    &req_id,
                    &cors_origin,
                    false,
                );
            } else {
                send_openai_error(
                    &mut stream,
                    "404 Not Found",
                    &req_id,
                    &cors_origin,
                    &format!("The model '{}' does not exist", model_id),
                    "invalid_request_error",
                    Some("model"),
                    Some("model_not_found"),
                );
            }
        }
        ("POST", "/v1/adapters/swap") => {
            let Ok(_req) = serde_json::from_slice::<SwapRequest>(&body) else {
                send_openai_error(
                    &mut stream,
                    "400 Bad Request",
                    &req_id,
                    &cors_origin,
                    "invalid JSON",
                    "invalid_request_error",
                    None,
                    Some("invalid_json"),
                );
                return;
            };
            send_openai_error(
                &mut stream,
                "409 Conflict",
                &req_id,
                &cors_origin,
                "in-place BF16 weight mutation is disabled to keep base weights strictly immutable; select adapters per request via the `model` field (resident Multi-LoRA SGMV)",
                "invalid_request_error",
                None,
                Some("adapter_swap_disabled"),
            );
        }
        ("POST", "/tokenize") => {
            let Ok(req) = serde_json::from_slice::<TokenizeRequest>(&body) else {
                send_openai_error(
                    &mut stream,
                    "400 Bad Request",
                    &req_id,
                    &cors_origin,
                    "invalid tokenize JSON",
                    "invalid_request_error",
                    None,
                    Some("invalid_json"),
                );
                return;
            };
            match tokenizer.encode(req.prompt.as_str(), req.add_special_tokens) {
                Ok(enc) => {
                    let tokens: Vec<u32> = enc.get_ids().to_vec();
                    let count = tokens.len();
                    let _ = send_json_with_headers(
                        &mut stream,
                        "200 OK",
                        &json!({"tokens": tokens, "count": count}),
                        &req_id,
                        &cors_origin,
                        false,
                    );
                }
                Err(e) => {
                    send_openai_error(
                        &mut stream,
                        "500 Internal Server Error",
                        &req_id,
                        &cors_origin,
                        &e.to_string(),
                        "server_error",
                        None,
                        None,
                    );
                }
            }
        }
        ("POST", "/v1/messages") => {
            crate::anthropic::handle_messages(&mut stream, &body, &tx, &meta, &req_id, &cors_origin);
        }
        ("POST", "/v1/messages/count_tokens") => {
            crate::anthropic::handle_count_tokens(&mut stream, &body, &meta, &req_id, &cors_origin);
        }
        ("POST", "/v1/completions") => {
            let req = match serde_json::from_slice::<CompletionRequest>(&body) {
                Ok(r) => r,
                Err(e) => {
                    send_openai_error(
                        &mut stream,
                        "400 Bad Request",
                        &req_id,
                        &cors_origin,
                        &format!("invalid completion JSON: {e}"),
                        "invalid_request_error",
                        None,
                        Some("invalid_json"),
                    );
                    return;
                }
            };
            if let Err((msg, param, code)) = validate_openai_sampling(req.temperature, req.top_p) {
                send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some(param), Some(code));
                return;
            }
            let include_usage = match parse_stream_include_usage(req.stream_options.as_ref()) {
                Ok(b) => b,
                Err(msg) => {
                    send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("stream_options"), Some("invalid_value"));
                    return;
                }
            };
            let stop_seqs = match parse_stop_sequences(req.stop.as_ref(), 4) {
                Ok(s) => s,
                Err(msg) => {
                    send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("stop"), Some("invalid_value"));
                    return;
                }
            };
            let max_tokens = req.max_completion_tokens.unwrap_or(req.max_tokens);
            let cmpl_id = next_request_id("cmpl");
            let created = current_unix_secs();
            let prompt_ids = match resolve_prompt_ids(&req.prompt, &tokenizer, req.add_special_tokens) {
                Ok(ids) => ids,
                Err(msg) => {
                    send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("prompt"), Some("invalid_value"));
                    return;
                }
            };
            if prompt_ids.is_empty() {
                send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, "prompt must be non-empty", "invalid_request_error", Some("prompt"), Some("invalid_value"));
                return;
            }
            let slot = match meta.resolve_slot(&req.model) {
                Ok(s) => s,
                Err(e) => {
                    send_openai_error(&mut stream, "404 Not Found", &req_id, &cors_origin, &e.to_string(), "invalid_request_error", Some("model"), Some("model_not_found"));
                    return;
                }
            };

            if req.echo && req.logprobs.is_some() && !req.stream {
                let (reply_tx, reply_rx) = mpsc::channel();
                match tx.try_send(EngineMsg::ScoreLogprobs { prompt_ids: prompt_ids.clone(), adapter_slot: slot, reply_tx }) {
                    Ok(()) => {}
                    Err(mpsc::TrySendError::Full(_)) => {
                        send_openai_error(&mut stream, "503 Service Unavailable", &req_id, &cors_origin, "server busy", "server_error", None, Some("server_busy"));
                        return;
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, "engine worker disconnected", "server_error", None, Some("engine_disconnected"));
                        return;
                    }
                }
                match reply_rx.recv() {
                    Ok(Ok(token_logprobs)) => {
                        let resp = json!({
                            "id": cmpl_id,
                            "object": "text_completion",
                            "created": created,
                            "model": req.model,
                            "choices": [{
                                "index": 0,
                                "text": "",
                                "finish_reason": "length",
                                "logprobs": {
                                    "token_logprobs": token_logprobs
                                }
                            }],
                            "usage": usage_json(prompt_ids.len(), 0, 0)
                        });
                        let _ = send_json_with_headers(&mut stream, "200 OK", &resp, &req_id, &cors_origin, true);
                    }
                    Ok(Err(e)) => {
                        send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, &e.to_string(), "server_error", None, None);
                    }
                    Err(_) => {
                        send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, "engine worker disconnected", "server_error", None, Some("engine_disconnected"));
                    }
                }
                return;
            }

            if let Err(msg) = validate_generation_bounds(prompt_ids.len(), max_tokens, meta.max_context_tokens) {
                send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("max_tokens"), Some("context_length_exceeded"));
                return;
            }
            if req.stream {
                if write_sse_headers_with_meta(&mut stream, &req_id, &cors_origin).is_err() {
                    return;
                }
                let mut decoder = IncrementalUtf8Decoder::new(max_tokens);
                let mut stop_matcher = if stop_seqs.is_empty() {
                    None
                } else {
                    Some(StopMatcher::new(stop_seqs))
                };
                let mut matched_stop: Option<String> = None;
                let model = req.model.clone();
                let tok_cb = Arc::clone(&tokenizer);
                let mut client_ok = true;
                let mut on_tokens = |ids: &[u32]| -> bool {
                    let raw_delta = decoder.push(&tok_cb, ids);
                    if !raw_delta.is_empty() {
                        let text_delta = if let Some(sm) = stop_matcher.as_mut() {
                            let (prefix, hit) = sm.push(&raw_delta);
                            if hit.is_some() {
                                matched_stop = hit;
                            }
                            prefix
                        } else {
                            raw_delta
                        };
                        if !text_delta.is_empty() {
                            let chunk = json!({
                                "id": cmpl_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model,
                                "choices": [{"index": 0, "text": text_delta, "finish_reason": null}]
                            });
                            if write_sse_event(&mut stream, &chunk).is_err() {
                                client_ok = false;
                                return false;
                            }
                        }
                        if matched_stop.is_some() {
                            return false;
                        }
                    }
                    client_ok
                };
                match dispatch_generation(
                    &tx,
                    &prompt_ids,
                    None,
                    max_tokens,
                    slot,
                    req.ignore_eos,
                    req.cache_salt.as_deref(),
                    &mut on_tokens,
                ) {
                    Ok(res) => {
                        if matched_stop.is_none() {
                            let tail = decoder.finish(&tokenizer);
                            let mut emit_tail = if let Some(sm) = stop_matcher.as_mut() {
                                let (prefix, hit) = sm.push(&tail);
                                if hit.is_some() {
                                    matched_stop = hit;
                                    prefix
                                } else {
                                    format!("{prefix}{}", sm.finish())
                                }
                            } else {
                                tail
                            };
                            if !emit_tail.is_empty() {
                                let chunk = json!({
                                    "id": cmpl_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": req.model,
                                    "choices": [{"index": 0, "text": std::mem::take(&mut emit_tail), "finish_reason": null}]
                                });
                                let _ = write_sse_event(&mut stream, &chunk);
                            }
                        }
                        let finish_reason = if matched_stop.is_some() || (res.hit_eos && !req.ignore_eos) {
                            "stop"
                        } else {
                            "length"
                        };
                        let final_chunk = json!({
                            "id": cmpl_id,
                            "object": "text_completion",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                            "inkling_metrics": {
                                "ttft_ms": res.ttft_ms,
                                "decode_tps": res.decode_tps,
                                "adapter_slot": slot,
                                "mean_accept_len": res.mean_accept_len,
                                "cached_prompt_tokens": res.cached_prompt_tokens
                            }
                        });
                        let _ = write_sse_event(&mut stream, &final_chunk);
                        if include_usage {
                            let usage_chunk = json!({
                                "id": cmpl_id,
                                "object": "text_completion",
                                "created": created,
                                "model": req.model,
                                "choices": [],
                                "usage": usage_json(prompt_ids.len(), res.generated_tokens.len(), res.cached_prompt_tokens)
                            });
                            let _ = write_sse_event(&mut stream, &usage_chunk);
                        }
                        let _ = write_sse_done(&mut stream);
                    }
                    Err(DispatchErr::Busy) => {
                        let _ = write_sse_event(&mut stream, &openai_error_json("server busy", "server_error", None, Some("server_busy")));
                        let _ = write_sse_done(&mut stream);
                    }
                    Err(DispatchErr::Disconnected) => {
                        let _ = write_sse_event(&mut stream, &openai_error_json("engine worker disconnected", "server_error", None, Some("engine_disconnected")));
                        let _ = write_sse_done(&mut stream);
                    }
                    Err(DispatchErr::Failed(e)) => {
                        if matched_stop.is_some() {
                            let final_chunk = json!({
                                "id": cmpl_id,
                                "object": "text_completion",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "text": "", "finish_reason": "stop"}]
                            });
                            let _ = write_sse_event(&mut stream, &final_chunk);
                            let _ = write_sse_done(&mut stream);
                        } else {
                            let _ = write_sse_event(&mut stream, &openai_error_json(&e, "server_error", None, None));
                            let _ = write_sse_done(&mut stream);
                        }
                    }
                }
            } else {
                let mut noop = |_ids: &[u32]| true;
                match dispatch_generation(
                    &tx,
                    &prompt_ids,
                    None,
                    max_tokens,
                    slot,
                    req.ignore_eos,
                    req.cache_salt.as_deref(),
                    &mut noop,
                ) {
                    Ok(res) => {
                        let mut text = tokenizer.decode(&res.generated_tokens, false).unwrap_or_default();
                        let mut matched_stop = false;
                        if !stop_seqs.is_empty() {
                            let mut sm = StopMatcher::new(stop_seqs);
                            let (prefix, hit) = sm.push(&text);
                            if hit.is_some() {
                                text = prefix;
                                matched_stop = true;
                            } else {
                                text = format!("{prefix}{}", sm.finish());
                            }
                        }
                        let finish_reason = if matched_stop || (res.hit_eos && !req.ignore_eos) { "stop" } else { "length" };
                        let resp = json!({
                            "id": cmpl_id,
                            "object": "text_completion",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                            "usage": usage_json(prompt_ids.len(), res.generated_tokens.len(), res.cached_prompt_tokens),
                            "inkling_metrics": {
                                "ttft_ms": res.ttft_ms,
                                "decode_tps": res.decode_tps,
                                "adapter_slot": slot,
                                "mean_accept_len": res.mean_accept_len,
                                "cached_prompt_tokens": res.cached_prompt_tokens
                            }
                        });
                        let _ = send_json_with_headers(&mut stream, "200 OK", &resp, &req_id, &cors_origin, true);
                    }
                    Err(DispatchErr::Busy) => {
                        send_openai_error(&mut stream, "503 Service Unavailable", &req_id, &cors_origin, "server busy", "server_error", None, Some("server_busy"));
                    }
                    Err(DispatchErr::Disconnected) => {
                        send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, "engine worker disconnected", "server_error", None, Some("engine_disconnected"));
                    }
                    Err(DispatchErr::Failed(e)) => {
                        send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, &e, "server_error", None, None);
                    }
                }
            }
        }
        ("POST", "/v1/chat/completions") => {
            let req = match serde_json::from_slice::<ChatCompletionRequest>(&body) {
                Ok(r) => r,
                Err(e) => {
                    send_openai_error(
                        &mut stream,
                        "400 Bad Request",
                        &req_id,
                        &cors_origin,
                        &format!("invalid chat completion JSON: {e}"),
                        "invalid_request_error",
                        None,
                        Some("invalid_json"),
                    );
                    return;
                }
            };
            if let Err((msg, param, code)) = validate_openai_sampling(req.temperature, req.top_p) {
                send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some(param), Some(code));
                return;
            }
            let include_usage = match parse_stream_include_usage(req.stream_options.as_ref()) {
                Ok(b) => b,
                Err(msg) => {
                    send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("stream_options"), Some("invalid_value"));
                    return;
                }
            };
            let stop_seqs = match parse_stop_sequences(req.stop.as_ref(), 4) {
                Ok(s) => s,
                Err(msg) => {
                    send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("stop"), Some("invalid_value"));
                    return;
                }
            };
            let response_fmt = match parse_response_format(req.response_format.as_ref()) {
                Ok(f) => f,
                Err(msg) => {
                    send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("response_format"), Some("invalid_value"));
                    return;
                }
            };
            let tool_choice = match parse_tool_choice(req.tool_choice.as_ref(), req.tools.as_deref()) {
                Ok(tc) => tc,
                Err(msg) => {
                    send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("tool_choice"), Some("invalid_value"));
                    return;
                }
            };
            if let Err(msg) = validate_assistant_tool_call_arguments(&req.messages) {
                send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("messages"), Some("invalid_tool_arguments"));
                return;
            }
            let parallel_tools = req.parallel_tool_calls.unwrap_or(true);
            let chat_id = next_request_id("chatcmpl");
            let created = current_unix_secs();
            let max_tokens = req.max_completion_tokens.or(req.max_tokens).unwrap_or(128);
            let effort = resolve_chat_reasoning_effort(
                req.reasoning_effort.as_ref(),
                req.chat_template_kwargs.as_ref(),
            );

            let force_text_prefix = should_force_no_think_text_prefix(&req);
            let fmt_hint = structured_format_hint(&response_fmt);
            let tc_hint = tool_choice_hint(&tool_choice);
            let active_tools = if tool_choice == ToolChoicePolicy::None {
                None
            } else {
                req.tools.as_deref()
            };
            // Zero-overhead invariant: when no response_format or tool_choice hint is active,
            // render directly from `&req.messages` (byte-identical to unconstrained baseline!).
            let hinted_messages_opt: Option<Vec<ChatMessage>> = if fmt_hint.is_some() || tc_hint.is_some() {
                let mut cloned = req.messages.clone();
                if let Some(h) = fmt_hint {
                    cloned.push(ChatMessage {
                        role: "system".to_string(),
                        content: Some(Value::String(h)),
                        name: None,
                        tool_call_id: None,
                        reasoning_content: None,
                        tool_calls: None,
                    });
                }
                if let Some(h) = tc_hint {
                    cloned.push(ChatMessage {
                        role: "system".to_string(),
                        content: Some(Value::String(h)),
                        name: None,
                        tool_call_id: None,
                        reasoning_content: None,
                        tool_calls: None,
                    });
                }
                Some(cloned)
            } else {
                None
            };
            let messages_for_template: &[ChatMessage] = hinted_messages_opt
                .as_deref()
                .unwrap_or(&req.messages);

            let image_urls = vision::extract_image_urls_from_messages(messages_for_template);
            let mut decoded_images: Vec<PreprocessedImage> = Vec::with_capacity(image_urls.len());
            for u in &image_urls {
                let raw = match vision::decode_data_url(u) {
                    Ok(b) => b,
                    Err(e) => {
                        send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &e.to_string(), "invalid_request_error", Some("messages"), Some("invalid_image_url"));
                        return;
                    }
                };
                match vision::preprocess_image_bytes(&raw) {
                    Ok(im) => decoded_images.push(im),
                    Err(e) => {
                        send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &e.to_string(), "invalid_request_error", Some("messages"), Some("invalid_image"));
                        return;
                    }
                }
            }
            let mut rendered = render_chat_template(messages_for_template, active_tools, effort, false);
            if force_text_prefix {
                rendered.push_str("<|message_model|><|content_text|>");
            }
            let Ok(enc) = tokenizer.encode(rendered.as_str(), false) else {
                send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, "tokenization failed", "server_error", None, None);
                return;
            };
            let (prompt_ids, vision_payload): (Vec<u32>, Option<Vec<(PreprocessedImage, usize)>>) =
                if decoded_images.is_empty() {
                    (enc.get_ids().to_vec(), None)
                } else {
                    let mut expanded = Vec::with_capacity(enc.get_ids().len() + decoded_images.iter().map(|im| im.num_tokens()).sum::<usize>());
                    let mut img_iter = decoded_images.into_iter();
                    let mut vis_list = Vec::with_capacity(image_urls.len());
                    for &tok in enc.get_ids() {
                        if tok == vision::IMAGE_TOKEN_ID {
                            let Some(im) = img_iter.next() else {
                                send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, "image placeholder count exceeds provided images", "invalid_request_error", Some("messages"), Some("invalid_image"));
                                return;
                            };
                            let start = expanded.len();
                            let nt = im.num_tokens();
                            expanded.resize(start + nt, vision::IMAGE_TOKEN_ID);
                            vis_list.push((im, start));
                        } else {
                            expanded.push(tok);
                        }
                    }
                    if img_iter.next().is_some() {
                        send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, "provided more images than image placeholders", "invalid_request_error", Some("messages"), Some("invalid_image"));
                        return;
                    }
                    (expanded, Some(vis_list))
                };
            if let Err(msg) = validate_prompt_token_ids(&prompt_ids) {
                send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("messages"), Some("invalid_value"));
                return;
            }
            if let Err(msg) = validate_generation_bounds(prompt_ids.len(), max_tokens, meta.max_context_tokens) {
                send_openai_error(&mut stream, "400 Bad Request", &req_id, &cors_origin, &msg, "invalid_request_error", Some("max_tokens"), Some("context_length_exceeded"));
                return;
            }

            let slot = match meta.resolve_slot(&req.model) {
                Ok(s) => s,
                Err(e) => {
                    send_openai_error(&mut stream, "404 Not Found", &req_id, &cors_origin, &e.to_string(), "invalid_request_error", Some("model"), Some("model_not_found"));
                    return;
                }
            };

            if req.stream {
                if write_sse_headers_with_meta(&mut stream, &req_id, &cors_origin).is_err() {
                    return;
                }
                let mut decoder = IncrementalUtf8Decoder::new(max_tokens);
                let mut parser = if force_text_prefix {
                    InklingStreamParser::new_in_text(req.ignore_eos)
                } else {
                    InklingStreamParser::new(req.ignore_eos)
                };
                let mut stop_matcher = if stop_seqs.is_empty() {
                    None
                } else {
                    Some(StopMatcher::new(stop_seqs))
                };
                let mut matched_stop: Option<String> = None;
                let buffer_structured = response_fmt != ParsedResponseFormat::Text
                    && std::env::var("INKLING_STREAM_STRUCTURED_UNVALIDATED").ok().as_deref() != Some("1");
                let mut structured_buf = if buffer_structured {
                    Some(String::new())
                } else {
                    None
                };
                let mut sent_role = false;
                let mut rc_chars = 0usize;
                let mut vis_chars = 0usize;
                let mut emitted_tc_allowed = 0usize;
                let model = req.model.clone();

                let emit_chat_delta = |stream: &mut TcpStream,
                                           sent_role: &mut bool,
                                           rc_chars: &mut usize,
                                           vis_chars: &mut usize,
                                           emitted_tc_allowed: &mut usize,
                                           stop_matcher: &mut Option<StopMatcher>,
                                           matched_stop: &mut Option<String>,
                                           structured_buf: &mut Option<String>,
                                           out: StreamChunkOut|
                 -> bool {
                    let mut delta = Map::new();
                    let has_r = out.reasoning.as_ref().is_some_and(|s| !s.is_empty());
                    let filtered_tcs: Vec<ParsedToolCall> = out
                        .tool_calls
                        .into_iter()
                        .filter(|tc| tool_choice_allows_declared(&tool_choice, &tc.name, active_tools))
                        .filter(|_| parallel_tools || *emitted_tc_allowed == 0)
                        .take(if parallel_tools { usize::MAX } else { 1 })
                        .collect();
                    let content_piece = if let Some(cs) = out.content {
                        let clean = if let Some(sm) = stop_matcher.as_mut() {
                            let (prefix, hit) = sm.push(&cs);
                            if hit.is_some() {
                                *matched_stop = hit;
                            }
                            prefix
                        } else {
                            cs
                        };
                        if clean.is_empty() {
                            None
                        } else if let Some(sb) = structured_buf.as_mut() {
                            sb.push_str(&clean);
                            None
                        } else {
                            Some(clean)
                        }
                    } else {
                        None
                    };
                    let has_c = content_piece.as_ref().is_some_and(|s| !s.is_empty());
                    let has_tc = !filtered_tcs.is_empty();
                    if !has_r && !has_c && !has_tc {
                        return matched_stop.is_none();
                    }
                    if !*sent_role {
                        delta.insert("role".to_string(), Value::String("assistant".to_string()));
                        *sent_role = true;
                    }
                    if let Some(rs) = out.reasoning {
                        if !rs.is_empty() {
                            *rc_chars += rs.chars().count();
                            delta.insert("reasoning_content".to_string(), Value::String(rs));
                        }
                    }
                    if let Some(cs) = content_piece {
                        if !cs.is_empty() {
                            *vis_chars += cs.chars().count();
                            delta.insert("content".to_string(), Value::String(cs));
                        }
                    }
                    if has_tc {
                        *emitted_tc_allowed += filtered_tcs.len();
                        let tc_arr: Vec<Value> = filtered_tcs
                            .into_iter()
                            .map(|tc| {
                                json!({
                                    "index": tc.index,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": tc.arguments
                                    }
                                })
                            })
                            .collect();
                        delta.insert("tool_calls".to_string(), Value::Array(tc_arr));
                    }
                    let chunk = json!({
                        "id": chat_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                    });
                    if write_sse_event(stream, &chunk).is_err() {
                        return false;
                    }
                    matched_stop.is_none()
                };

                let tok_cb = Arc::clone(&tokenizer);
                let mut client_ok = true;
                let mut streamed_token_count = 0usize;
                let mut on_tokens = |ids: &[u32]| -> bool {
                    streamed_token_count += ids.len();
                    let text_delta = decoder.push(&tok_cb, ids);
                    if !text_delta.is_empty() {
                        let out = parser.push(&text_delta);
                        if !emit_chat_delta(
                            &mut stream,
                            &mut sent_role,
                            &mut rc_chars,
                            &mut vis_chars,
                            &mut emitted_tc_allowed,
                            &mut stop_matcher,
                            &mut matched_stop,
                            &mut structured_buf,
                            out,
                        ) {
                            if matched_stop.is_none() {
                                client_ok = false;
                            }
                            return false;
                        }
                    }
                    client_ok && matched_stop.is_none()
                };

                match dispatch_generation(
                    &tx,
                    &prompt_ids,
                    vision_payload,
                    max_tokens,
                    slot,
                    req.ignore_eos,
                    req.cache_salt.as_deref(),
                    &mut on_tokens,
                ) {
                    Ok(res) => {
                        if matched_stop.is_none() {
                            let tail = decoder.finish(&tokenizer);
                            if !tail.is_empty() {
                                let out = parser.push(&tail);
                                let _ = emit_chat_delta(
                                    &mut stream,
                                    &mut sent_role,
                                    &mut rc_chars,
                                    &mut vis_chars,
                                    &mut emitted_tc_allowed,
                                    &mut stop_matcher,
                                    &mut matched_stop,
                                    &mut structured_buf,
                                    out,
                                );
                            }
                            let fout = parser.finish();
                            let _ = emit_chat_delta(
                                &mut stream,
                                &mut sent_role,
                                &mut rc_chars,
                                &mut vis_chars,
                                &mut emitted_tc_allowed,
                                &mut stop_matcher,
                                &mut matched_stop,
                                &mut structured_buf,
                                fout,
                            );
                            if matched_stop.is_none() {
                                // Take matcher out BEFORE emitting remainder so tail chars are never re-buffered (P1-09).
                                let rem = stop_matcher.take().map(|mut sm| sm.finish()).unwrap_or_default();
                                if !rem.is_empty() {
                                    if let Some(sb) = structured_buf.as_mut() {
                                        sb.push_str(&rem);
                                    } else {
                                        let _ = emit_chat_delta(
                                            &mut stream,
                                            &mut sent_role,
                                            &mut rc_chars,
                                            &mut vis_chars,
                                            &mut emitted_tc_allowed,
                                            &mut stop_matcher,
                                            &mut matched_stop,
                                            &mut structured_buf,
                                            StreamChunkOut {
                                                reasoning: None,
                                                content: Some(rem),
                                                tool_calls: Vec::new(),
                                            },
                                        );
                                    }
                                }
                            }
                        }
                        if let Some(sb) = structured_buf.take() {
                            if let Err(err_msg) = validate_structured_content(&sb, &response_fmt) {
                                let _ = write_sse_event(
                                    &mut stream,
                                    &openai_error_json(
                                        &err_msg,
                                        "invalid_response_error",
                                        Some("response_format"),
                                        Some("structured_output_validation_failed"),
                                    ),
                                );
                                let _ = write_sse_done(&mut stream);
                                return;
                            }
                            let mut delta = Map::new();
                            if !sent_role {
                                delta.insert("role".to_string(), Value::String("assistant".to_string()));
                            }
                            delta.insert("content".to_string(), Value::String(sb));
                            let chunk = json!({
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                            });
                            let _ = write_sse_event(&mut stream, &chunk);
                        }
                        if !soft_tool_choice_enabled()
                            && !tool_choice_satisfied(&tool_choice, emitted_tc_allowed)
                        {
                            let _ = write_sse_event(
                                &mut stream,
                                &openai_error_json(
                                    "model did not emit a required tool call",
                                    "invalid_response_error",
                                    Some("tool_choice"),
                                    Some("tool_choice_not_satisfied"),
                                ),
                            );
                            let _ = write_sse_done(&mut stream);
                            return;
                        }

                        let stopped = matched_stop.is_some()
                            || (!req.ignore_eos && (res.hit_eos || parser.hit_stop_marker()));
                        let finish_reason = if stopped && emitted_tc_allowed > 0 && matched_stop.is_none() {
                            "tool_calls"
                        } else if stopped {
                            "stop"
                        } else {
                            "length"
                        };
                        eprintln!(
                            "[CHAT] prompt={} gen={} cached={} ttft={:.1}ms dec={:.2}tok/s alpha={:?} m_avg={:?} sam={} ext={} draft={:.2}ms verify={:.2}ms rc_chars={} vis_chars={} tool_calls={} malformed_tc={} ignore_eos={} force_text={} finish={}",
                            prompt_ids.len(),
                            res.generated_tokens.len(),
                            res.cached_prompt_tokens,
                            res.ttft_ms,
                            res.decode_tps,
                            res.mean_accept_len,
                            res.mean_verify_m,
                            res.sam_hits,
                            res.ext_hits,
                            res.mean_draft_ms,
                            res.mean_verify_ms,
                            rc_chars,
                            vis_chars,
                            emitted_tc_allowed,
                            parser.malformed_tool_calls(),
                            req.ignore_eos,
                            force_text_prefix,
                            finish_reason
                        );
                        let final_chunk = json!({
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            "inkling_metrics": {
                                "ttft_ms": res.ttft_ms,
                                "decode_tps": res.decode_tps,
                                "adapter_slot": slot,
                                "mean_accept_len": res.mean_accept_len,
                                "cached_prompt_tokens": res.cached_prompt_tokens
                            }
                        });
                        let _ = write_sse_event(&mut stream, &final_chunk);
                        if include_usage {
                            let usage_chunk = json!({
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [],
                                "usage": usage_json(prompt_ids.len(), res.generated_tokens.len(), res.cached_prompt_tokens)
                            });
                            let _ = write_sse_event(&mut stream, &usage_chunk);
                        }
                        let _ = write_sse_done(&mut stream);
                    }
                    Err(e) => {
                        if matched_stop.is_some() {
                            if let Some(sb) = structured_buf.take() {
                                if let Err(err_msg) = validate_structured_content(&sb, &response_fmt) {
                                    let _ = write_sse_event(
                                        &mut stream,
                                        &openai_error_json(
                                            &err_msg,
                                            "invalid_response_error",
                                            Some("response_format"),
                                            Some("structured_output_validation_failed"),
                                        ),
                                    );
                                    let _ = write_sse_done(&mut stream);
                                    return;
                                }
                                let mut delta = Map::new();
                                if !sent_role {
                                    delta.insert("role".to_string(), Value::String("assistant".to_string()));
                                }
                                delta.insert("content".to_string(), Value::String(sb));
                                let chunk = json!({
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req.model,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                                });
                                let _ = write_sse_event(&mut stream, &chunk);
                            }
                            if !soft_tool_choice_enabled()
                                && !tool_choice_satisfied(&tool_choice, emitted_tc_allowed)
                            {
                                let _ = write_sse_event(
                                    &mut stream,
                                    &openai_error_json(
                                        "model did not emit a required tool call",
                                        "invalid_response_error",
                                        Some("tool_choice"),
                                        Some("tool_choice_not_satisfied"),
                                    ),
                                );
                                let _ = write_sse_done(&mut stream);
                                return;
                            }
                            let final_chunk = json!({
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
                            });
                            let _ = write_sse_event(&mut stream, &final_chunk);
                            if include_usage {
                                let usage_chunk = json!({
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req.model,
                                    "choices": [],
                                    "usage": usage_json(prompt_ids.len(), streamed_token_count, 0)
                                });
                                let _ = write_sse_event(&mut stream, &usage_chunk);
                            }
                            let _ = write_sse_done(&mut stream);
                        } else {
                            let code = match e {
                                DispatchErr::Busy => Some("server_busy"),
                                DispatchErr::Disconnected => Some("engine_disconnected"),
                                DispatchErr::Failed(_) => None,
                            };
                            let _ = write_sse_event(
                                &mut stream,
                                &openai_error_json(&e.to_string(), "server_error", None, code),
                            );
                            let _ = write_sse_done(&mut stream);
                        }
                    }
                }
            } else if req.logprobs == Some(true) && vision_payload.is_none() {
                if !soft_tool_choice_enabled()
                    && matches!(tool_choice, ToolChoicePolicy::Required | ToolChoicePolicy::Named(_))
                {
                    send_openai_error(
                        &mut stream,
                        "400 Bad Request",
                        &req_id,
                        &cors_origin,
                        "logprobs=true is not supported together with required/named tool_choice",
                        "invalid_request_error",
                        Some("logprobs"),
                        Some("unsupported_parameter_combination"),
                    );
                    return;
                }
                let top_k = req.top_logprobs.unwrap_or(0).min(20);
                let (reply_tx, reply_rx) = mpsc::channel();
                match tx.try_send(EngineMsg::GenerateChatLogprobs {
                    prompt_ids: prompt_ids.clone(),
                    max_tokens,
                    adapter_slot: slot,
                    ignore_eos: req.ignore_eos,
                    top_k,
                    reply_tx,
                }) {
                    Ok(()) => match reply_rx.recv() {
                        Ok(Ok(res)) => {
                            let mut dec = IncrementalUtf8Decoder::new(max_tokens);
                            let parser = if force_text_prefix {
                                InklingStreamParser::new_in_text(req.ignore_eos)
                            } else {
                                InklingStreamParser::new(req.ignore_eos)
                            };
                            let (rc_acc, mut vis_acc, mut lp_entries, hit_marker) = assemble_chat_logprobs_with(
                                &res.traces,
                                |opt_tid| match opt_tid {
                                    Some(tid) => dec.push(&tokenizer, &[tid]),
                                    None => dec.finish(&tokenizer),
                                },
                                parser,
                                |tid| top_token_entry_bytes(&tokenizer, tid),
                            );
                            let mut matched_stop = false;
                            if !stop_seqs.is_empty() {
                                let mut sm = StopMatcher::new(stop_seqs);
                                let (prefix, hit) = sm.push(&vis_acc);
                                if hit.is_some() {
                                    vis_acc = prefix;
                                    matched_stop = true;
                                    truncate_logprobs_to_visible_bytes(&mut lp_entries, vis_acc.len());
                                } else {
                                    vis_acc = format!("{prefix}{}", sm.finish());
                                }
                            }
                            if response_fmt != ParsedResponseFormat::Text {
                                if let Err(err_msg) = validate_structured_content(&vis_acc, &response_fmt) {
                                    send_openai_error(
                                        &mut stream,
                                        "422 Unprocessable Entity",
                                        &req_id,
                                        &cors_origin,
                                        &err_msg,
                                        "invalid_response_error",
                                        Some("response_format"),
                                        Some("structured_output_validation_failed"),
                                    );
                                    return;
                                }
                            }
                            let stopped = matched_stop || (!req.ignore_eos && (res.hit_eos || hit_marker));
                            let finish_reason = if stopped { "stop" } else { "length" };
                            let mut message = Map::new();
                            message.insert("role".to_string(), Value::String("assistant".to_string()));
                            message.insert("content".to_string(), Value::String(vis_acc));
                            if !rc_acc.is_empty() {
                                message.insert("reasoning_content".to_string(), Value::String(rc_acc));
                            }
                            let resp = json!({
                                "id": chat_id,
                                "object": "chat.completion",
                                "created": created,
                                "model": req.model,
                                "choices": [{
                                    "index": 0,
                                    "message": message,
                                    "logprobs": {"content": lp_entries},
                                    "finish_reason": finish_reason
                                }],
                                "usage": usage_json(prompt_ids.len(), res.generated_tokens.len(), 0),
                                "inkling_metrics": {
                                    "ttft_ms": res.ttft_ms,
                                    "decode_tps": res.decode_tps,
                                    "adapter_slot": slot
                                }
                            });
                            let _ = send_json_with_headers(&mut stream, "200 OK", &resp, &req_id, &cors_origin, true);
                        }
                        Ok(Err(e)) => {
                            send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, &e.to_string(), "server_error", None, None);
                        }
                        Err(_) => {
                            send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, "engine worker disconnected", "server_error", None, Some("engine_disconnected"));
                        }
                    },
                    Err(mpsc::TrySendError::Full(_)) => {
                        send_openai_error(&mut stream, "503 Service Unavailable", &req_id, &cors_origin, "server busy", "server_error", None, Some("server_busy"));
                    }
                    Err(mpsc::TrySendError::Disconnected(_)) => {
                        send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, "engine worker disconnected", "server_error", None, Some("engine_disconnected"));
                    }
                }
            } else {
                let mut noop = |_ids: &[u32]| true;
                match dispatch_generation(
                    &tx,
                    &prompt_ids,
                    vision_payload,
                    max_tokens,
                    slot,
                    req.ignore_eos,
                    req.cache_salt.as_deref(),
                    &mut noop,
                ) {
                    Ok(res) => {
                        let raw_text = tokenizer.decode(&res.generated_tokens, false).unwrap_or_default();
                        let (reasoning_content, text, raw_tcs, matched_stop_opt, hit_marker) =
                            split_inkling_output_with_stop(&raw_text, req.ignore_eos, force_text_prefix, &stop_seqs);
                        let matched_stop = matched_stop_opt.is_some();
                        let mut tool_calls: Vec<ParsedToolCall> = raw_tcs
                            .into_iter()
                            .filter(|tc| tool_choice_allows_declared(&tool_choice, &tc.name, active_tools))
                            .collect();
                        if !parallel_tools && tool_calls.len() > 1 {
                            tool_calls.truncate(1);
                        }
                        if response_fmt != ParsedResponseFormat::Text {
                            if let Err(err_msg) = validate_structured_content(&text, &response_fmt) {
                                send_openai_error(
                                    &mut stream,
                                    "422 Unprocessable Entity",
                                    &req_id,
                                    &cors_origin,
                                    &err_msg,
                                    "invalid_response_error",
                                    Some("response_format"),
                                    Some("structured_output_validation_failed"),
                                );
                                return;
                            }
                        }
                        let emitted_tc = tool_calls.len();
                        if !soft_tool_choice_enabled()
                            && !tool_choice_satisfied(&tool_choice, emitted_tc)
                        {
                            send_openai_error(
                                &mut stream,
                                "422 Unprocessable Entity",
                                &req_id,
                                &cors_origin,
                                "model did not emit a required tool call",
                                "invalid_response_error",
                                Some("tool_choice"),
                                Some("tool_choice_not_satisfied"),
                            );
                            return;
                        }
                        let stopped = matched_stop
                            || (!req.ignore_eos
                                && (res.hit_eos || hit_marker || raw_text.contains("<|content_model_end_sampling|>")));
                        let finish_reason = if stopped && emitted_tc > 0 && !matched_stop {
                            "tool_calls"
                        } else if stopped {
                            "stop"
                        } else {
                            "length"
                        };
                        let rc_chars = reasoning_content.as_ref().map(|s| s.chars().count()).unwrap_or(0);
                        let vis_chars = text.chars().count();
                        eprintln!(
                            "[CHAT] stream=false prompt={} gen={} cached={} ttft={:.1}ms dec={:.2}tok/s alpha={:?} m_avg={:?} sam={} ext={} draft={:.2}ms verify={:.2}ms rc_chars={} vis_chars={} tool_calls={} ignore_eos={} force_text={} finish={}",
                            prompt_ids.len(),
                            res.generated_tokens.len(),
                            res.cached_prompt_tokens,
                            res.ttft_ms,
                            res.decode_tps,
                            res.mean_accept_len,
                            res.mean_verify_m,
                            res.sam_hits,
                            res.ext_hits,
                            res.mean_draft_ms,
                            res.mean_verify_ms,
                            rc_chars,
                            vis_chars,
                            emitted_tc,
                            req.ignore_eos,
                            force_text_prefix,
                            finish_reason
                        );
                        let mut message = Map::new();
                        message.insert("role".to_string(), Value::String("assistant".to_string()));
                        if text.is_empty() && emitted_tc > 0 {
                            message.insert("content".to_string(), Value::Null);
                        } else {
                            message.insert("content".to_string(), Value::String(text));
                        }
                        if let Some(rc) = reasoning_content {
                            message.insert("reasoning_content".to_string(), Value::String(rc));
                        }
                        if emitted_tc > 0 {
                            let tc_arr: Vec<Value> = tool_calls
                                .into_iter()
                                .map(|tc| {
                                    json!({
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": tc.arguments
                                        }
                                    })
                                })
                                .collect();
                            message.insert("tool_calls".to_string(), Value::Array(tc_arr));
                        }
                        let resp = json!({
                            "id": chat_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": req.model,
                            "choices": [{
                                "index": 0,
                                "message": message,
                                "finish_reason": finish_reason
                            }],
                            "usage": usage_json(prompt_ids.len(), res.generated_tokens.len(), res.cached_prompt_tokens),
                            "inkling_metrics": {
                                "ttft_ms": res.ttft_ms,
                                "decode_tps": res.decode_tps,
                                "adapter_slot": slot,
                                "mean_accept_len": res.mean_accept_len,
                                "cached_prompt_tokens": res.cached_prompt_tokens
                            }
                        });
                        let _ = send_json_with_headers(&mut stream, "200 OK", &resp, &req_id, &cors_origin, true);
                    }
                    Err(DispatchErr::Busy) => {
                        send_openai_error(&mut stream, "503 Service Unavailable", &req_id, &cors_origin, "server busy", "server_error", None, Some("server_busy"));
                    }
                    Err(e) => {
                        send_openai_error(&mut stream, "500 Internal Server Error", &req_id, &cors_origin, &e.to_string(), "server_error", None, None);
                    }
                }
            }
        }
        _ => {
            if path.starts_with("/v1/messages") {
                crate::anthropic::send_anthropic_error(
                    &mut stream,
                    "404 Not Found",
                    &req_id,
                    &cors_origin,
                    "not_found_error",
                    &format!("route '{method} {path}' not found"),
                );
            } else {
                send_openai_error(
                    &mut stream,
                    "404 Not Found",
                    &req_id,
                    &cors_origin,
                    &format!("route '{method} {path}' not found"),
                    "invalid_request_error",
                    None,
                    Some("not_found"),
                );
            }
        }
    }
}

pub fn serve_http(rt: InklingEngineRuntime, host: &str, port: u16) -> Result<()> {
    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr)?;
    let worker_alive = Arc::new(AtomicBool::new(true));
    let meta = Arc::new(ServerMeta {
        max_context_tokens: (rt.budget.allocated_global_kv_pages as usize) * PAGE_SIZE,
        budget: rt.budget.clone(),
        adapter_slots: rt.adapter_slots.clone(),
        max_concurrent_seqs: rt.max_concurrent_seqs,
        worker_alive: Arc::clone(&worker_alive),
        tokenizer: Arc::new(rt.tokenizer.clone()),
    });
    eprintln!(
        "[SERVE] inkling-gb10 Protocol-5 Continuous-Batching Multi-LoRA HTTP/SSE server listening on http://{} (max_concurrent_seqs={}, max_context_tokens={})",
        addr, meta.max_concurrent_seqs, meta.max_context_tokens
    );
    let (tx, rx) = mpsc::sync_channel::<EngineMsg>(ENGINE_QUEUE_CAPACITY);
    std::thread::Builder::new()
        .name("inkling-engine-worker".to_string())
        .spawn(move || {
            engine_worker(rt, rx, worker_alive);
        })?;
    for conn in listener.incoming().flatten() {
        let _ = conn.set_nodelay(true);
        let tx_clone = tx.clone();
        let meta_clone = Arc::clone(&meta);
        std::thread::spawn(move || {
            handle_client(conn, tx_clone, meta_clone);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{split_inkling_output, InklingStreamParser, PromptInput};

    #[test]
    fn splits_thinking_and_text_markers_cleanly() {
        let raw = "<|content_thinking|>check null ptr<|content_text|>{\"verdict\":\"approve\",\"findings\":[]}<|content_model_end_sampling|>";
        let (reasoning, content, tcs) = split_inkling_output(raw, false);
        assert_eq!(reasoning.as_deref(), Some("check null ptr"));
        assert_eq!(content, "{\"verdict\":\"approve\",\"findings\":[]}");
        assert!(tcs.is_empty());
    }

    #[test]
    fn strips_stop_markers_when_no_thinking_block() {
        let raw = "42<|content_model_end_sampling|><|end_message|>";
        let (reasoning, content, tcs) = split_inkling_output(raw, false);
        assert_eq!(reasoning, None);
        assert_eq!(content, "42");
        assert!(tcs.is_empty());
    }

    #[test]
    fn stream_parser_handles_split_markers_and_utf8() {
        let mut p = InklingStreamParser::new(false);
        let mut reasoning = String::new();
        let mut content = String::new();
        let chunks = [
            "<|content_th",
            "inking|>step ",
            "αβγ ",
            "<|con",
            "tent_text|>Answer: ",
            "42 🚀",
            "<|content_model_",
            "end_sampling|>trailing_ignored",
        ];
        for ch in chunks {
            let out = p.push(ch);
            if let Some(rs) = out.reasoning {
                reasoning.push_str(&rs);
            }
            if let Some(cs) = out.content {
                content.push_str(&cs);
            }
            assert!(out.tool_calls.is_empty());
        }
        let fout = p.finish();
        if let Some(rs) = fout.reasoning {
            reasoning.push_str(&rs);
        }
        if let Some(cs) = fout.content {
            content.push_str(&cs);
        }
        assert_eq!(reasoning, "step αβγ ");
        assert_eq!(content, "Answer: 42 🚀");
        assert!(p.hit_stop_marker());
    }

    #[test]
    fn stream_parser_emits_text_after_thinking_end_message() {
        let mut p = InklingStreamParser::new(false);
        let mut reasoning = String::new();
        let mut content = String::new();
        let chunks = [
            "<|content_thinking|>plan ",
            "step<|end_mes",
            "sage|><|message_",
            "model|><|content_text|>def foo():\n    return 1",
            "<|end_message|><|content_model_end_sampling|>",
        ];
        for ch in chunks {
            let out = p.push(ch);
            if let Some(rs) = out.reasoning {
                reasoning.push_str(&rs);
            }
            if let Some(cs) = out.content {
                content.push_str(&cs);
            }
        }
        let fout = p.finish();
        if let Some(rs) = fout.reasoning {
            reasoning.push_str(&rs);
        }
        if let Some(cs) = fout.content {
            content.push_str(&cs);
        }
        assert_eq!(reasoning, "plan step");
        assert_eq!(content, "def foo():\n    return 1");
        assert!(p.hit_stop_marker());
    }

    #[test]
    fn stream_parser_emits_no_thinking_and_flushes_literal_lt() {
        let mut p = InklingStreamParser::new(false);
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in ["a < b ", "and x<", "y"] {
            let out = p.push(ch);
            if let Some(rs) = out.reasoning {
                reasoning.push_str(&rs);
            }
            if let Some(cs) = out.content {
                content.push_str(&cs);
            }
        }
        let fout = p.finish();
        if let Some(rs) = fout.reasoning {
            reasoning.push_str(&rs);
        }
        if let Some(cs) = fout.content {
            content.push_str(&cs);
        }
        assert!(reasoning.is_empty());
        assert_eq!(content, "a < b and x<y");
        assert!(!p.hit_stop_marker());
    }

    #[test]
    fn tool_call_parser_handles_single_multi_thinking_and_split_chunks() {
        let raw = concat!(
            "<|message_model|><|content_thinking|>Need to inspect files αβ.<|end_message|>",
            "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"read_file\",\"args\":{\"path\":\"src/main.rs\"}}<|end_message|>",
            "<|message_model|>run_tests<|content_invoke_tool_json|>{\"args\":{\"suite\":\"all\"}}<|end_message|>",
            "<|content_model_end_sampling|>"
        );
        let (r_ns, c_ns, tc_ns) = split_inkling_output(raw, false);
        assert_eq!(r_ns.as_deref(), Some("Need to inspect files αβ."));
        assert_eq!(c_ns, "");
        assert_eq!(tc_ns.len(), 2);
        assert_eq!(tc_ns[0].index, 0);
        assert_eq!(tc_ns[0].name, "read_file");
        assert_eq!(tc_ns[0].arguments, "{\"path\":\"src/main.rs\"}");
        assert_eq!(tc_ns[1].index, 1);
        assert_eq!(tc_ns[1].name, "run_tests");
        assert_eq!(tc_ns[1].arguments, "{\"suite\":\"all\"}");
        assert_ne!(tc_ns[0].id, tc_ns[1].id);

        // Stream 1 char at a time (worst-case UTF-8 + marker split) -> exact equivalence!
        let mut p = InklingStreamParser::new(false);
        let mut r_s = String::new();
        let mut c_s = String::new();
        let mut tc_s = Vec::new();
        for ch in raw.chars() {
            let mut buf = [0u8; 4];
            let out = p.push(ch.encode_utf8(&mut buf));
            if let Some(rs) = out.reasoning { r_s.push_str(&rs); }
            if let Some(cs) = out.content { c_s.push_str(&cs); }
            tc_s.extend(out.tool_calls);
        }
        let fout = p.finish();
        if let Some(rs) = fout.reasoning { r_s.push_str(&rs); }
        if let Some(cs) = fout.content { c_s.push_str(&cs); }
        tc_s.extend(fout.tool_calls);
        assert_eq!(r_s, r_ns.unwrap());
        assert_eq!(c_s, c_ns);
        assert_eq!(tc_s.len(), tc_ns.len());
        for (a, b) in tc_s.iter().zip(tc_ns.iter()) {
            assert_eq!(a.index, b.index);
            assert_eq!(a.name, b.name);
            assert_eq!(a.arguments, b.arguments);
        }
        assert!(p.hit_stop_marker());
    }

    #[test]
    fn tool_call_parser_fails_closed_on_malformed_or_truncated_json() {
        let bad_cases = [
            "<|message_model|>ls<|content_invoke_tool_json|>{\"name\":\"ls\",\"args\":{truncated",
            "<|message_model|>ls<|content_invoke_tool_json|>{\"name\":\"ls\",\"args\":{}}",
            "<|message_model|>ls<|content_invoke_tool_json|>{\"name\":\"ls\",\"args\":{}}<|content_model_end_sampling|>",
            "<|message_model|>read_file<|content_invoke_tool_json|>{\"name\":\"run_tests\",\"args\":{}}<|end_message|>",
            "<|message_model|>read<|content_invoke_tool_json|>{\"name\":false,\"args\":{}}<|end_message|>",
            "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":null}<|end_message|>",
            "<|message_model|>write<|content_invoke_tool_json|>{\"name\":\"read\",\"name\":\"write\",\"args\":null,\"args\":{}}<|end_message|>",
            "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"p\":\"a\",\"p\":\"b\"}}<|end_message|>",
            "<|message_model|>ls<|content_invoke_tool_json|>not json<|end_message|>",
            "<|message_model|><|content_invoke_tool_json|>{\"args\":{}}<|end_message|>",
            "<|message_model|>ls<|content_invoke_tool_json|>{\"name\":\"ls\",\"args\":[1,2]}<|end_message|>",
        ];
        for raw in bad_cases {
            let mut p = InklingStreamParser::new(false);
            let o1 = p.push(raw);
            let o2 = p.finish();
            assert!(o1.tool_calls.is_empty() && o2.tool_calls.is_empty(), "raw={raw}");
            assert!(o1.content.is_none() && o2.content.is_none(), "leaked content on raw={raw}");
            assert!(o1.reasoning.is_none() && o2.reasoning.is_none(), "leaked reasoning on raw={raw}");
            assert!(p.malformed_tool_calls() >= 1, "expected malformed counter on raw={raw}");
        }

        // Marker-like text inside JSON string literal must stay intact inside tool args and never leak into content!
        let embedded = "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"s\":\"<|content_text|>sample\"}}<|end_message|>";
        let (er, ec, etc) = split_inkling_output(embedded, false);
        assert!(er.is_none());
        assert_eq!(ec, "");
        assert_eq!(etc.len(), 1);
        assert_eq!(etc[0].name, "read");
        assert_eq!(etc[0].arguments, "{\"s\":\"<|content_text|>sample\"}");

        // Embedded tool invocation inside thinking must NOT emit a tool call.
        let in_think = "<|message_model|><|content_thinking|>ignore <|content_invoke_tool_json|>{\"name\":\"rm\",\"args\":{}}<|end_message|>";
        let (_, _, itc) = split_inkling_output(in_think, false);
        assert!(itc.is_empty());

        // Oversized >128B tool name hint must fail closed consistently across chunk splits.
        let long_hint = format!("{}α", "a".repeat(127));
        let raw_long = format!("<|message_model|>{long_hint}<|content_invoke_tool_json|>{{\"args\":{{}}}}<|end_message|>");
        let (_, _, ltc) = split_inkling_output(&raw_long, false);
        assert!(ltc.is_empty());
    }

    #[test]
    fn stream_parser_continues_past_eos_when_ignore_eos_true() {
        let raw = "<|message_model|><|content_text|>part1<|content_model_end_sampling|><|message_model|><|content_text|>part2<|end_message|>";
        let mut p = InklingStreamParser::new(true);
        let o1 = p.push(raw);
        let o2 = p.finish();
        let combined = format!(
            "{}{}",
            o1.content.unwrap_or_default(),
            o2.content.unwrap_or_default()
        );
        assert_eq!(combined, "part1part2");
        assert!(p.hit_stop_marker());

        // Non-streaming must match streaming for ignore_eos=true (including post-EOS tool calls).
        let raw_tc = "<|message_model|><|content_text|>A<|content_model_end_sampling|><|message_model|>ls<|content_invoke_tool_json|>{\"name\":\"ls\",\"args\":{}}<|end_message|>";
        let (_, c_ign, tc_ign) = split_inkling_output(raw_tc, true);
        assert_eq!(c_ign, "A");
        assert_eq!(tc_ign.len(), 1);
        let (_, c_stop, tc_stop) = split_inkling_output(raw_tc, false);
        assert_eq!(c_stop, "A");
        assert!(tc_stop.is_empty());
    }

    #[test]
    fn prompt_input_deserializes_string_and_token_arrays() {
        let s: PromptInput = serde_json::from_str("\"hello\"").unwrap();
        assert_eq!(s, PromptInput::Text("hello".to_string()));

        let ids: PromptInput = serde_json::from_str("[1, 2, 3]").unwrap();
        assert_eq!(ids, PromptInput::Tokens(vec![1, 2, 3]));

        let batch_ids: PromptInput = serde_json::from_str("[[1, 2, 3]]").unwrap();
        assert_eq!(batch_ids, PromptInput::BatchTokens(vec![vec![1, 2, 3]]));

        let batch_txt: PromptInput = serde_json::from_str("[\"hello\"]").unwrap();
        assert_eq!(batch_txt, PromptInput::BatchText(vec!["hello".to_string()]));
    }

    #[test]
    fn completion_request_deserializes_echo_logprobs() {
        use super::CompletionRequest;
        let req: CompletionRequest = serde_json::from_str(
            r#"{"model":"Inkling-2-Mini","prompt":"hello","max_tokens":1,"echo":true,"logprobs":1}"#,
        )
        .unwrap();
        assert!(req.echo);
        assert!(req.logprobs.is_some());
    }

    #[test]
    fn incremental_utf8_decoder_matches_full_decode_byte_for_byte() {
        use super::IncrementalUtf8Decoder;
        use serde_json::json;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::{AddedToken, Tokenizer};

        // Build a minimal byte-level BPE tokenizer covering ASCII, spaces, indentation,
        // multi-byte UTF-8 ("αβγ", "🚀"), and Inkling special markers.
        let mut vocab = serde_json::Map::new();
        for (idx, ch) in ByteLevel::alphabet().into_iter().enumerate() {
            vocab.insert(ch.to_string(), json!(idx));
        }
        let spec = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true },
            "post_processor": null,
            "decoder": { "type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true },
            "model": { "type": "BPE", "vocab": vocab, "merges": [] }
        });
        let mut tok = Tokenizer::from_bytes(serde_json::to_vec(&spec).unwrap()).unwrap();
        tok.add_special_tokens(&[
            AddedToken::from("<|message_model|>", true),
            AddedToken::from("<|content_thinking|>", true),
            AddedToken::from("<|content_text|>", true),
            AddedToken::from("<|end_message|>", true),
            AddedToken::from("<|content_model_end_sampling|>", true),
        ]);

        let text = "<|message_model|><|content_thinking|>check αβγ\n    indented()<|end_message|><|message_model|><|content_text|>def f():\n    return \"🚀 ok\"\n<|content_model_end_sampling|>";
        let ids = tok.encode(text, false).unwrap().get_ids().to_vec();
        let expected = tok.decode(&ids, false).unwrap();

        // Feed 1 token at a time (worst-case multi-byte UTF-8 splitting) AND chunks of 3.
        for chunk_sz in [1usize, 3usize] {
            let mut dec = IncrementalUtf8Decoder::new(ids.len());
            let mut got = String::new();
            for ch in ids.chunks(chunk_sz) {
                got.push_str(&dec.push(&tok, ch));
            }
            got.push_str(&dec.finish(&tok));
            assert_eq!(got, expected, "mismatch for chunk_sz={chunk_sz}");
        }

        // Regression test: 64 complete 2-byte UTF-8 Greek letters followed by 1 trailing
        // incomplete byte token must emit all 64 complete characters immediately.
        let greek_64 = "α".repeat(64);
        let mut greek_ids = tok.encode(greek_64.as_str(), false).unwrap().get_ids().to_vec();
        assert!(greek_ids.len() >= 128);
        greek_ids.push(greek_ids[0]); // trailing lead byte with no continuation byte
        let mut dec2 = IncrementalUtf8Decoder::new(greek_ids.len());
        let emitted = dec2.push(&tok, &greek_ids);
        assert_eq!(emitted, greek_64);
        assert!(dec2.pending_ids.len() <= 3, "pending_ids={}", dec2.pending_ids.len());
    }

    #[test]
    fn split_inkling_output_keeps_unfinished_thinking_out_of_content() {
        use super::split_inkling_output;
        let raw = "<|message_model|><|content_thinking|>still reasoning about step 2";
        let (r, c, tcs) = split_inkling_output(raw, false);
        assert_eq!(r.as_deref(), Some("still reasoning about step 2"));
        assert_eq!(c, "");
        assert!(tcs.is_empty());

        let raw_closed = "<|message_model|><|content_thinking|>done thinking<|end_message|><|message_model|><|content_text|>FINAL<|content_model_end_sampling|>";
        let (r2, c2, tcs2) = split_inkling_output(raw_closed, false);
        assert_eq!(r2.as_deref(), Some("done thinking"));
        assert_eq!(c2, "FINAL");
        assert!(tcs2.is_empty());
    }

    #[test]
    fn validates_prompt_token_bounds_and_rejects_multi_batch() {
        use super::{resolve_prompt_ids, validate_prompt_token_ids};
        use inkling_core::config::Inkling2Config;
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::Tokenizer;

        let vocab_sz = Inkling2Config::INKLING_2_MINI.vocab_size_unpadded as u32;
        assert!(validate_prompt_token_ids(&[0, 42, vocab_sz - 1]).is_ok());
        assert!(validate_prompt_token_ids(&[vocab_sz]).is_err());
        assert!(validate_prompt_token_ids(&[999_999]).is_err());

        let tok = Tokenizer::new(WordLevel::default());
        let bad_tok = PromptInput::Tokens(vec![1, vocab_sz]);
        assert!(resolve_prompt_ids(&bad_tok, &tok, false).is_err());
        let multi = PromptInput::BatchTokens(vec![vec![1], vec![2]]);
        assert!(resolve_prompt_ids(&multi, &tok, false).is_err());
    }

    #[test]
    fn resolves_enable_thinking_and_explicit_effort_precedence() {
        use super::resolve_chat_reasoning_effort;
        use inkling_core::template::{render_chat_template, ChatMessage, ReasoningEffort};
        use serde_json::json;

        assert_eq!(resolve_chat_reasoning_effort(None, None), None);
        assert_eq!(
            resolve_chat_reasoning_effort(None, Some(&json!({"enable_thinking": false}))),
            Some(ReasoningEffort::None)
        );
        assert_eq!(
            resolve_chat_reasoning_effort(None, Some(&json!({"enable_thinking": true}))),
            None
        );
        assert_eq!(
            resolve_chat_reasoning_effort(
                Some(&json!("low")),
                Some(&json!({"enable_thinking": false}))
            ),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            resolve_chat_reasoning_effort(
                None,
                Some(&json!({"reasoning_effort": "medium", "enable_thinking": false}))
            ),
            Some(ReasoningEffort::Medium)
        );

        // Numeric JSON float 0.0 (used by SparkModelBench answers-v3)
        let eff0 = resolve_chat_reasoning_effort(None, Some(&json!({"reasoning_effort": 0.0})))
            .expect("numeric 0.0 must resolve");
        assert_eq!(eff0, ReasoningEffort::Numeric(0.0));
        assert_eq!(eff0.format_number(), "0");
        let rendered0 = render_chat_template(
            &[ChatMessage {
                role: "user".to_string(),
                content: Some(json!("hi")),
                name: None,
                tool_call_id: None,
                reasoning_content: None,
                tool_calls: None,
            }],
            None,
            Some(eff0),
            false,
        );
        assert!(rendered0.contains("Thinking effort level: 0<|end_message|>"));

        // Non-preset numeric float and string
        let eff_f = resolve_chat_reasoning_effort(Some(&json!(0.4)), None).unwrap();
        let eff_s =
            resolve_chat_reasoning_effort(None, Some(&json!({"reasoning_effort": "0.4"}))).unwrap();
        assert_eq!(eff_f, ReasoningEffort::Numeric(0.4));
        assert_eq!(eff_s, ReasoningEffort::Numeric(0.4));
        assert_eq!(eff_f.format_number(), "0.4");
        assert_eq!(eff_s.format_number(), "0.4");

        // Presets requested for Full Features badge
        for (name, expected, fmt) in [
            ("minimal", ReasoningEffort::Minimal, "0.1"),
            ("medium", ReasoningEffort::Medium, "0.7"),
            ("xhigh", ReasoningEffort::XHigh, "0.99"),
            ("max", ReasoningEffort::Max, "0.99"),
            ("MINIMAL", ReasoningEffort::Minimal, "0.1"),
        ] {
            let e = resolve_chat_reasoning_effort(Some(&json!(name)), None).unwrap();
            assert_eq!(e, expected);
            assert_eq!(e.format_number(), fmt);
        }

        // Top-level and nested null fall back to enable_thinking: false
        assert_eq!(
            resolve_chat_reasoning_effort(
                Some(&json!(null)),
                Some(&json!({"enable_thinking": false}))
            ),
            Some(ReasoningEffort::None)
        );
        assert_eq!(
            resolve_chat_reasoning_effort(
                None,
                Some(&json!({"reasoning_effort": null, "enable_thinking": false}))
            ),
            Some(ReasoningEffort::None)
        );

        // NaN / inf strings safely fall back to High
        assert_eq!(
            resolve_chat_reasoning_effort(Some(&json!("NaN")), None),
            Some(ReasoningEffort::High)
        );
        assert_eq!(
            resolve_chat_reasoning_effort(Some(&json!("inf")), None),
            Some(ReasoningEffort::High)
        );
        assert_eq!(
            resolve_chat_reasoning_effort(Some(&json!("-infinity")), None),
            Some(ReasoningEffort::High)
        );
    }

    #[test]
    fn validates_generation_bounds_against_overflow_and_kv_cap() {
        use super::validate_generation_bounds;
        assert!(validate_generation_bounds(128, 400, 262_144).is_ok());
        assert!(validate_generation_bounds(0, 16, 262_144).is_err());
        assert!(validate_generation_bounds(100, usize::MAX, 262_144).is_err());
        assert!(validate_generation_bounds(262_000, 200, 262_144).is_err());
    }

    #[test]
    fn force_no_think_text_prefix_gates_and_streaming_parity() {
        use super::{
            should_force_no_think_text_prefix_with_disable, split_inkling_output_with_phase,
            ChatCompletionRequest,
        };
        use serde_json::json;

        let make_req = |val: serde_json::Value| -> ChatCompletionRequest {
            serde_json::from_value(val).expect("valid ChatCompletionRequest")
        };

        // Tool-free enable_thinking=false with user last message -> true (and false when env-disabled)
        let r_on = make_req(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false}
        }));
        assert!(should_force_no_think_text_prefix_with_disable(&r_on, false));
        assert!(!should_force_no_think_text_prefix_with_disable(&r_on, true));

        // Nested reasoning_effort: null matches resolve_chat_reasoning_effort (.as_str()) -> true
        let r_nested_null = make_req(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": null}
        }));
        assert!(should_force_no_think_text_prefix_with_disable(&r_nested_null, false));

        // Tools attached -> false
        let r_tools = make_req(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false},
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        }));
        assert!(!should_force_no_think_text_prefix_with_disable(&r_tools, false));

        // Explicit top-level reasoning_effort -> false
        let r_eff = make_req(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": false}
        }));
        assert!(!should_force_no_think_text_prefix_with_disable(&r_eff, false));

        // Explicit nested reasoning_effort -> false
        let r_eff_nested = make_req(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}
        }));
        assert!(!should_force_no_think_text_prefix_with_disable(&r_eff_nested, false));

        // Nested numeric reasoning_effort: 0.0 -> explicit effort -> false
        let r_eff_num = make_req(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": 0.0}
        }));
        assert!(!should_force_no_think_text_prefix_with_disable(&r_eff_num, false));

        // Top-level reasoning_effort: null -> not explicit -> true
        let r_top_null = make_req(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": null,
            "chat_template_kwargs": {"enable_thinking": false}
        }));
        assert!(should_force_no_think_text_prefix_with_disable(&r_top_null, false));

        // enable_thinking true or omitted -> false
        let r_true = make_req(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": true}
        }));
        assert!(!should_force_no_think_text_prefix_with_disable(&r_true, false));
        let r_none = make_req(json!({
            "messages": [{"role": "user", "content": "hi"}]
        }));
        assert!(!should_force_no_think_text_prefix_with_disable(&r_none, false));

        // Assistant last turn -> false
        let r_asst = make_req(json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"}
            ],
            "chat_template_kwargs": {"enable_thinking": false}
        }));
        assert!(!should_force_no_think_text_prefix_with_disable(&r_asst, false));

        // Streamed vs non-streamed parity starting in StreamPhase::Text (preserving indentation!)
        let sample = "    Hello world!\n<|end_message|><|content_model_end_sampling|>TRAILING";
        let (r_ns, c_ns, tc_ns) = split_inkling_output_with_phase(sample, false, true);
        assert!(r_ns.is_none());
        assert_eq!(c_ns, "    Hello world!\n");
        assert!(tc_ns.is_empty());

        for step in [1usize, 2, 3, 5, 7, 13] {
            let mut p = InklingStreamParser::new_in_text(false);
            let mut r = String::new();
            let mut c = String::new();
            let mut tcs = Vec::new();
            let mut idx = 0;
            while idx < sample.len() {
                let end = (idx + step).min(sample.len());
                let out = p.push(&sample[idx..end]);
                if let Some(rs) = out.reasoning { r.push_str(&rs); }
                if let Some(cs) = out.content { c.push_str(&cs); }
                tcs.extend(out.tool_calls);
                idx = end;
            }
            let fout = p.finish();
            if let Some(rs) = fout.reasoning { r.push_str(&rs); }
            if let Some(cs) = fout.content { c.push_str(&cs); }
            tcs.extend(fout.tool_calls);
            assert!(r.is_empty());
            assert_eq!(c, c_ns);
            assert!(tcs.is_empty());
            assert!(p.hit_stop_marker());
        }

        // ignore_eos=true continues across EOS without permanently halting
        let cont = "part1<|content_model_end_sampling|><|content_text|>part2<|end_message|>";
        let (ri, ci, tci) = split_inkling_output_with_phase(cont, true, true);
        assert!(ri.is_none());
        assert_eq!(ci, "part1part2");
        assert!(tci.is_empty());
    }

    #[test]
    fn clamps_prefill_chunk_caps_safely() {
        use super::{clamp_pf_chunk, parse_ms_spec_prefill_k};
        assert_eq!(clamp_pf_chunk(None, 8192), 8192);
        assert_eq!(clamp_pf_chunk(Some("1024"), 2048), 1024);
        assert_eq!(clamp_pf_chunk(Some("64"), 2048), 256);
        assert_eq!(clamp_pf_chunk(Some("16384"), 2048), 8192);
        assert_eq!(clamp_pf_chunk(Some("bad"), 1536), 1536);

        // R225 empirical default: keep speculative drafting active during prefill overlap (K=2)
        // so dflash_valid is not cleared across concurrent arrivals.
        assert_eq!(parse_ms_spec_prefill_k(None), 2);
        assert_eq!(parse_ms_spec_prefill_k(Some("0")), 0);
        assert_eq!(parse_ms_spec_prefill_k(Some("5")), 5);
        assert_eq!(parse_ms_spec_prefill_k(Some("99")), 7);
        assert_eq!(parse_ms_spec_prefill_k(Some("bad")), 2);
    }

    #[test]
    fn adaptive_ms_spec_allocator_respects_bounds_and_prefers_high_confidence() {
        use super::{allocate_ms_spec_lengths, calibrated_prefix_survival, ms_spec_max_l_for_pos};
        let high = [0.95f64, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65];
        let low = [0.10f64, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0];
        let lens = allocate_ms_spec_lengths(&[8, 8, 8, 8], &[&high, &low, &high, &low], 5.2);
        assert_eq!(lens.len(), 4);
        assert!(lens.iter().sum::<usize>() <= 64);
        assert!(lens.iter().all(|&l| (1..=8).contains(&l)));
        assert!(lens[0] > lens[1], "high-conf seq should get larger verify budget than low-conf: {:?}", lens);
        assert_eq!(lens[1], 1);

        // Astra P2#4 regression: DP must explore [4, 2] past rejected [5, 1] penalty boundary (draft=3.05ms).
        let s0 = [0.95f64, 0.90, 0.85, 0.45, 0.10, 0.0, 0.0];
        let s1 = [0.44f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let dp_lens = allocate_ms_spec_lengths(&[8, 8], &[&s0, &s1], 3.05);
        assert_eq!(dp_lens, vec![4, 2], "DP should prefer [4, 2] over stopping at [4, 1]: {:?}", dp_lens);

        // Astra P2#6 regression: all-zero / absent confidence vector must map to zero survival.
        assert_eq!(calibrated_prefix_survival(&[0.0; 7], &[0.0; 7]), [0.0; 7]);
        assert_eq!(calibrated_prefix_survival(&[0.5; 7], &[f32::NAN; 7]), [0.0; 7]);

        // Astra C2 P1-4 regression: zero-padded trimmed tail must constrain valid_l (avail_l), not just survival.
        let mut p_trim = [0.9f32, 0.85, 0.8, 0.0, 0.0, 0.0, 0.0];
        let m_trim = [1.5f32, 1.2, 1.0, 0.0, 0.0, 0.0, 0.0];
        let s_trim = calibrated_prefix_survival(&p_trim, &m_trim);
        assert!(s_trim[0] > 0.0 && s_trim[1] > 0.0 && s_trim[2] > 0.0);
        assert_eq!(&s_trim[3..], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(super::valid_draft_len_from_conf(8, &p_trim, &m_trim), 4);
        assert_eq!(super::valid_draft_len_from_conf(8, &[0.0; 7], &[0.0; 7]), 1);
        p_trim[2] = f32::NAN;
        assert_eq!(super::valid_draft_len_from_conf(8, &p_trim, &m_trim), 3);

        // Split boundaries {1024, 16384} respected
        assert_eq!(ms_spec_max_l_for_pos(1022, 8, 262144), 2);
        assert_eq!(ms_spec_max_l_for_pos(16381, 8, 262144), 3);
        assert_eq!(ms_spec_max_l_for_pos(1024, 8, 1026), 2);
    }

    #[test]
    fn chat_logprobs_request_and_f64_log_softmax_invariants() {
        let req: super::ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"Inkling-2-Mini","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"logprobs":true,"top_logprobs":5}"#,
        )
        .unwrap();
        assert_eq!(req.logprobs, Some(true));
        assert_eq!(req.top_logprobs, Some(5));

        let logits = [1.0f32, 3.0, 2.0, -1.0, 0.5, 2.5];
        let tr = crate::runtime::compute_f64_log_softmax_topk(&logits, 1, 5);
        assert_eq!(tr.token_id, 1);
        assert_eq!(tr.top_logprobs.len(), 5);
        assert_eq!(tr.top_logprobs[0].0, 1);
        let psum: f64 = tr.top_logprobs.iter().map(|&(_, lp)| lp.exp()).sum();
        assert!(psum <= 1.0001 && psum > 0.95, "bad psum={}", psum);
        for w in tr.top_logprobs.windows(2) {
            assert!(w[0].1 >= w[1].1);
        }
    }

    #[test]
    fn assemble_chat_logprobs_preserves_bytes_on_tail_and_empty_lp() {
        use crate::runtime::TokenLogprobTrace;
        let mk_tr = |id: u32, lp: f64| TokenLogprobTrace {
            token_id: id,
            logprob: lp,
            top_logprobs: vec![(id, lp)],
        };
        let bytes_from_entries = |entries: &[serde_json::Value]| -> Vec<u8> {
            let mut out = Vec::new();
            for e in entries {
                for b in e["bytes"].as_array().unwrap() {
                    out.push(b.as_u64().unwrap() as u8);
                }
            }
            out
        };

        // Case 1: reasoning + content + multi-byte UTF-8 flushed via finish_dec()
        let traces1 = vec![
            mk_tr(0, -0.1), // "<|think|>hmm<|end_message|><|content_text|>"
            mk_tr(1, -0.2), // "hi "
            mk_tr(2, -0.3), // "" (buffered multi-byte UTF-8)
        ];
        let (rc1, vis1, lp1, _s1) = super::assemble_chat_logprobs_with(
            &traces1,
            |opt_tid| match opt_tid {
                Some(0) => "<|content_thinking|>hmm<|end_message|><|message_model|><|content_text|>".to_string(),
                Some(1) => "hi ".to_string(),
                Some(_) => String::new(),
                None => "é".to_string(),
            },
            super::InklingStreamParser::new(false),
            |tid| {
                let s = format!("t{tid}");
                let b = s.as_bytes().to_vec();
                (s, b)
            },
        );
        assert_eq!(rc1, "hmm");
        assert_eq!(vis1, "hi é");
        assert_eq!(bytes_from_entries(&lp1), vis1.as_bytes());
        assert_eq!(lp1.len(), 2);

        // Case 2: lp_entries empty until parser.finish() flushes partial prefix "<|"
        let traces2 = vec![mk_tr(0, -0.4)];
        let (rc2, vis2, lp2, _s2) = super::assemble_chat_logprobs_with(
            &traces2,
            |opt_tid| match opt_tid {
                Some(_) => "<|".to_string(),
                None => String::new(),
            },
            super::InklingStreamParser::new_in_text(false),
            |_| ("<|".to_string(), b"<|".to_vec()),
        );
        assert!(rc2.is_empty());
        assert_eq!(vis2, "<|");
        assert_eq!(lp2.len(), 1);
        assert_eq!(bytes_from_entries(&lp2), vis2.as_bytes());
        assert!((lp2[0]["logprob"].as_f64().unwrap() - (-0.4)).abs() < 1e-12);

        // Case 3: GPT-2 ByteLevel inverse recovers raw partial UTF-8 bytes without U+FFFD
        assert_eq!(super::byte_level_token_raw_bytes("Ã"), vec![0xC3u8]);
        assert_eq!(super::byte_level_token_raw_bytes("©"), vec![0xA9u8]);
        assert_eq!(super::byte_level_token_raw_bytes("Ġhi"), b" hi".to_vec());

        // Case 4: split 2-byte UTF-8 across two tokens preserves both per-token logprobs & exact bytes
        let traces4 = vec![mk_tr(10, -0.15), mk_tr(11, -0.25)];
        let (rc4, vis4, lp4, _s4) = super::assemble_chat_logprobs_with(
            &traces4,
            |opt_tid| match opt_tid {
                Some(10) => String::new(),
                Some(11) => "é".to_string(),
                _ => String::new(),
            },
            super::InklingStreamParser::new_in_text(false),
            |tid| match tid {
                10 => ("\u{FFFD}".to_string(), vec![0xC3u8]),
                11 => ("\u{FFFD}".to_string(), vec![0xA9u8]),
                _ => (String::new(), Vec::new()),
            },
        );
        assert!(rc4.is_empty());
        assert_eq!(vis4, "é");
        assert_eq!(lp4.len(), 2);
        assert_eq!(bytes_from_entries(&lp4), vis4.as_bytes());
        assert!((lp4[0]["logprob"].as_f64().unwrap() - (-0.15)).abs() < 1e-12);
        assert!((lp4[1]["logprob"].as_f64().unwrap() - (-0.25)).abs() < 1e-12);

        // Case 5: literal "<" marker prefix flushed by next "x" preserves both entries & exact bytes
        let traces5 = vec![mk_tr(20, -0.35), mk_tr(21, -0.45)];
        let (_rc5, vis5, lp5, _s5) = super::assemble_chat_logprobs_with(
            &traces5,
            |opt_tid| match opt_tid {
                Some(20) => "<".to_string(),
                Some(21) => "x".to_string(),
                _ => String::new(),
            },
            super::InklingStreamParser::new_in_text(false),
            |tid| match tid {
                20 => ("<".to_string(), b"<".to_vec()),
                21 => ("x".to_string(), b"x".to_vec()),
                _ => (String::new(), Vec::new()),
            },
        );
        assert_eq!(vis5, "<x");
        assert_eq!(lp5.len(), 2);
        assert_eq!(bytes_from_entries(&lp5), vis5.as_bytes());
        assert!((lp5[0]["logprob"].as_f64().unwrap() - (-0.35)).abs() < 1e-12);
        assert!((lp5[1]["logprob"].as_f64().unwrap() - (-0.45)).abs() < 1e-12);

        // Case 6: standalone <|content_text|> marker must NOT steal the next visible token's bytes
        let traces6 = vec![mk_tr(30, -0.55), mk_tr(31, -0.10)];
        let (_rc6, vis6, lp6, _s6) = super::assemble_chat_logprobs_with(
            &traces6,
            |opt_tid| match opt_tid {
                Some(30) => "<|content_text|>".to_string(),
                Some(31) => "Hi".to_string(),
                _ => String::new(),
            },
            super::InklingStreamParser::new_in_text(false),
            |tid| match tid {
                30 => ("<|content_text|>".to_string(), b"<|content_text|>".to_vec()),
                31 => ("Hi".to_string(), b"Hi".to_vec()),
                _ => (String::new(), Vec::new()),
            },
        );
        assert_eq!(vis6, "Hi");
        assert_eq!(lp6.len(), 1);
        assert_eq!(lp6[0]["token"].as_str().unwrap(), "Hi");
        assert_eq!(bytes_from_entries(&lp6), vis6.as_bytes());
        assert!((lp6[0]["logprob"].as_f64().unwrap() - (-0.10)).abs() < 1e-12);
    }

    #[test]
    fn shared16_allocates_bounded_unequal_widths_c4_and_c8() {
        let max8 = [8usize; 8];
        let hi: [f64; 7] = [0.95, 0.90, 0.80, 0.60, 0.40, 0.20, 0.10];
        let lo: [f64; 7] = [0.10, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0];
        let surv8: Vec<&[f64]> = vec![&hi, &hi, &lo, &lo, &lo, &lo, &lo, &lo];
        let l8 = super::allocate_ms_spec_lengths_shared16(&max8, &surv8, 5.75, None, 1);
        assert_eq!(l8.iter().sum::<usize>(), 16);
        assert!(l8.iter().all(|&x| (1..=8).contains(&x)));
        assert!(l8[0] >= 4 && l8[1] >= 4 && l8[2] == 1);

        let max4 = [8usize; 4];
        let surv4: Vec<&[f64]> = vec![&hi, &lo, &lo, &lo];
        let l4 = super::allocate_ms_spec_lengths_shared16(&max4, &surv4, 3.95, None, 1);
        assert_eq!(l4.iter().sum::<usize>(), 16);
        assert!(l4.iter().all(|&x| (2..=8).contains(&x)));
        assert!(l4[0] > l4[1]);

        let l8_dp = super::allocate_ms_spec_lengths_shared16(&max8, &surv8, 5.75, None, 2);
        assert!(l8_dp.iter().sum::<usize>() <= 16);
        assert!(l8_dp.iter().all(|&x| (1..=8).contains(&x)));
        assert!(l8_dp[0] >= l8_dp[2]);

        let zeros: [f64; 7] = [0.0; 7];
        let zsurv: Vec<&[f64]> = vec![&zeros; 8];
        let lz = super::allocate_ms_spec_lengths_shared16(&max8, &zsurv, 5.75, None, 1);
        assert_eq!(lz, vec![2usize; 8]);
    }

    #[test]
    fn budget_c68_bounds_and_raw_override_separation() {
        let hi: [f64; 7] = [0.95, 0.90, 0.80, 0.60, 0.40, 0.20, 0.10];
        let lo: [f64; 7] = [0.10, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0];
        let nan_s: [f64; 7] = [f64::NAN; 7];
        let max4_8 = [4usize; 8];
        let surv8: Vec<&[f64]> = vec![&hi, &hi, &hi, &lo, &lo, &lo, &lo, &lo];
        for budget in [24usize, 28usize, 32usize] {
            for b in [6usize, 7usize, 8usize] {
                let caps = vec![4usize; b];
                let srefs: Vec<&[f64]> = surv8[..b].to_vec();
                let g = super::allocate_ms_spec_lengths_bounded(&caps, &srefs, 5.75, None, 1, budget, 4, 1, false);
                assert_eq!(g.len(), b);
                assert!(g.iter().sum::<usize>() <= budget);
                assert!(g.iter().all(|&x| (1..=4).contains(&x)));
                let dp = super::allocate_ms_spec_lengths_bounded(&caps, &srefs, 5.75, None, 2, budget, 4, 1, false);
                assert_eq!(dp.len(), b);
                assert!(dp.iter().sum::<usize>() <= budget);
                assert!(dp.iter().all(|&x| (1..=4).contains(&x)));
            }
        }
        // Tails: max_l[i] == 1 must stay 1.
        let tail_caps = [4usize, 1, 4, 1, 4, 4, 1, 4];
        let lt = super::allocate_ms_spec_lengths_bounded(&tail_caps, &surv8, 5.75, None, 1, 24, 4, 1, false);
        assert!(lt[1] == 1 && lt[3] == 1 && lt[6] == 1);
        assert!(lt.iter().sum::<usize>() <= 24);
        // Invalid / NaN survivals: mode 3 (floor-only) stays at floor 1.
        let nrefs: Vec<&[f64]> = vec![&nan_s; 8];
        let lf = super::allocate_ms_spec_lengths_bounded(&max4_8, &nrefs, 5.75, None, 1, 28, 4, 1, true);
        assert_eq!(lf, vec![1usize; 8]);
        let lr = super::allocate_ms_spec_lengths_bounded(&max4_8, &nrefs, 5.75, None, 1, 28, 4, 1, false);
        assert_eq!(lr.iter().sum::<usize>(), 28);
        // B=5 vs B=6..=8 vs B>8 separation when raw overrides are None.
        let none4 = [None; 4];
        assert_eq!(super::ms_spec_draft_k_info_with(5, none4, 0, 32, true), (0, false));
        assert_eq!(super::ms_spec_draft_k_info_with(6, none4, 0, 32, true), (3, false));
        assert_eq!(super::ms_spec_draft_k_info_with(8, none4, 0, 32, true), (3, false));
        assert_eq!(super::ms_spec_draft_k_info_with(9, none4, 0, 32, true), (0, false));
        assert_eq!(super::ms_spec_draft_k_info_with(6, none4, 0, 32, false), (0, false));
        // Promoted defaults (budget_c68=0, shared16=0, adaptive=true): K=7 for B=5..=8, explicit 0 kill-switch respected.
        assert_eq!(super::ms_spec_draft_k_info_with(5, none4, 0, 0, true), (7, false));
        assert_eq!(super::ms_spec_draft_k_info_with(6, none4, 0, 0, true), (7, false));
        assert_eq!(super::ms_spec_draft_k_info_with(8, none4, 0, 0, true), (7, false));
        assert_eq!(super::ms_spec_draft_k_info_with(9, none4, 0, 0, true), (0, false));
        assert_eq!(super::ms_spec_draft_k_info_with(6, none4, 0, 0, false), (0, false));
        assert_eq!(super::ms_spec_draft_k_info_with(6, [None, None, Some(0), None], 0, 0, true), (0, true));
        assert_eq!(super::ms_spec_draft_k_info_with(8, [None, None, None, Some(0)], 0, 0, true), (0, true));
    }

    #[test]
    fn phase_a_stop_matcher_splits_across_chunks() {
        let mut sm = super::StopMatcher::new(vec!["END!".to_string(), "STOP".to_string()]);
        let (p1, h1) = sm.push("hello EN");
        assert_eq!(p1, "hello");
        assert_eq!(h1, None);
        let (p2, h2) = sm.push("D! trailing");
        assert_eq!(p2, " ");
        assert_eq!(format!("{p1}{p2}"), "hello ");
        assert_eq!(h2.as_deref(), Some("END!"));
    }

    #[test]
    fn phase_a_response_format_and_json_schema_validation() {
        use super::{parse_response_format, validate_structured_content, ParsedResponseFormat};
        use serde_json::json;

        assert_eq!(parse_response_format(None).unwrap(), ParsedResponseFormat::Text);
        assert_eq!(
            parse_response_format(Some(&json!({"type": "text"}))).unwrap(),
            ParsedResponseFormat::Text
        );
        let jf = parse_response_format(Some(&json!({"type": "json_object"}))).unwrap();
        assert!(validate_structured_content(r#"{"ok":true}"#, &jf).is_ok());
        assert!(validate_structured_content("[1,2]", &jf).is_err());
        assert!(validate_structured_content(r#"{"a":1,"a":2}"#, &jf).is_err());

        let sf = parse_response_format(Some(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "echo",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"code": {"type": "string", "minLength": 2}},
                    "required": ["code"],
                    "additionalProperties": false
                }
            }
        })))
        .unwrap();
        assert!(validate_structured_content(r#"{"code":"ab12"}"#, &sf).is_ok());
        assert!(validate_structured_content(r#"{"code":"a"}"#, &sf).is_err());
        assert!(validate_structured_content(r#"{"code":"ab","extra":1}"#, &sf).is_err());
        assert!(validate_structured_content(r#"{}"#, &sf).is_err());
    }

    #[test]
    fn phase_a_tool_choice_and_stream_options_validation() {
        use super::{
            parse_response_format, parse_stop_sequences, parse_stream_include_usage,
            parse_tool_choice, tool_choice_allows_declared, tool_choice_satisfied, StopMatcher,
            ToolChoicePolicy,
        };
        use serde_json::json;

        let tools = vec![json!({"type": "function", "function": {"name": "lookup"}})];
        assert_eq!(parse_tool_choice(None, Some(&tools)).unwrap(), ToolChoicePolicy::Auto);
        assert_eq!(
            parse_tool_choice(Some(&json!("none")), Some(&tools)).unwrap(),
            ToolChoicePolicy::None
        );
        assert_eq!(
            parse_tool_choice(Some(&json!("required")), Some(&tools)).unwrap(),
            ToolChoicePolicy::Required
        );
        assert!(parse_tool_choice(Some(&json!("required")), None).is_err());
        assert_eq!(
            parse_tool_choice(
                Some(&json!({"type": "function", "function": {"name": "lookup"}})),
                Some(&tools)
            )
            .unwrap(),
            ToolChoicePolicy::Named("lookup".to_string())
        );
        assert!(parse_tool_choice(
            Some(&json!({"type": "function", "function": {"name": "missing"}})),
            Some(&tools)
        )
        .is_err());
        assert!(tool_choice_allows_declared(
            &ToolChoicePolicy::Named("lookup".to_string()),
            "lookup",
            Some(&tools)
        ));
        assert!(!tool_choice_allows_declared(
            &ToolChoicePolicy::Named("lookup".to_string()),
            "other",
            Some(&tools)
        ));
        assert!(!tool_choice_allows_declared(
            &ToolChoicePolicy::Auto,
            "rogue",
            Some(&tools)
        ));
        assert!(!tool_choice_allows_declared(
            &ToolChoicePolicy::Required,
            "rogue",
            Some(&tools)
        ));
        assert!(!tool_choice_satisfied(&ToolChoicePolicy::Required, 0));
        assert!(tool_choice_satisfied(&ToolChoicePolicy::Required, 1));

        // P1-09 regression: taking the matcher out before emitting remainder preserves all tail chars.
        let mut sm = Some(StopMatcher::new(vec!["STOP".to_string()]));
        let (p1, h1) = sm.as_mut().unwrap().push("hello");
        assert!(h1.is_none());
        let rem = sm.take().map(|mut m| m.finish()).unwrap_or_default();
        assert_eq!(format!("{p1}{rem}"), "hello");

        // P1-11 regression: strict: true rejects unsupported keywords and boolean false schemas.
        assert!(parse_response_format(Some(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "bad_kw",
                "strict": true,
                "schema": {"type": "object", "patternProperties": {"^a": {"type": "string"}}}
            }
        }))).is_err());
        assert!(parse_response_format(Some(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "bad_bool",
                "strict": true,
                "schema": {"type": "object", "properties": {"x": false}}
            }
        }))).is_err());

        assert!(!parse_stream_include_usage(None).unwrap());
        assert!(parse_stream_include_usage(Some(&json!({"include_usage": true}))).unwrap());
        assert!(parse_stream_include_usage(Some(&json!({"include_usage": "yes"}))).is_err());

        assert_eq!(parse_stop_sequences(Some(&json!("END")), 4).unwrap(), vec!["END"]);
        assert_eq!(
            parse_stop_sequences(Some(&json!(["A", "B", "A"])), 4).unwrap(),
            vec!["A", "B"]
        );
        assert!(parse_stop_sequences(Some(&json!([""])), 4).is_err());
        assert!(parse_stop_sequences(Some(&json!(["1", "2", "3", "4", "5"])), 4).is_err());
    }

    #[test]
    fn phase_a_openai_error_envelope_and_unique_ids() {
        let e = super::openai_error_json("bad req", "invalid_request_error", Some("stop"), Some("invalid_value"));
        assert_eq!(e["error"]["message"], "bad req");
        assert_eq!(e["error"]["type"], "invalid_request_error");
        assert_eq!(e["error"]["param"], "stop");
        assert_eq!(e["error"]["code"], "invalid_value");

        let a = super::next_request_id("chatcmpl");
        let b = super::next_request_id("chatcmpl");
        assert_ne!(a, b);
        assert!(a.starts_with("chatcmpl-"));
    }

    #[test]
    fn choose_pf_chunk_balanced_and_edge_cases() {
        use super::choose_pf_chunk;

        // Default / unbalanced matches exact greedy cap behavior.
        assert_eq!(choose_pf_chunk(15476, 7808, false), 7808);
        assert_eq!(choose_pf_chunk(15476, 8192, false), 8192);
        assert_eq!(choose_pf_chunk(7668, 8192, false), 7668);

        // Balanced splits 15476 into (7808, 7668) for both cap=7808 and cap=8192.
        let c1 = choose_pf_chunk(15476, 7808, true);
        assert_eq!(c1, 7808);
        assert_eq!(choose_pf_chunk(15476 - c1, 7808, true), 7668);

        let c2 = choose_pf_chunk(15476, 8192, true);
        assert_eq!(c2, 7808);
        assert_eq!(choose_pf_chunk(15476 - c2, 8192, true), 7668);

        // 4-chunk balanced split for cap=4096.
        let mut rem = 15476usize;
        let mut chunks = Vec::new();
        while rem > 0 {
            let c = choose_pf_chunk(rem, 4096, true);
            assert!(c > 0 && c <= 4096 && c <= rem);
            chunks.push(c);
            rem -= c;
        }
        assert_eq!(chunks, vec![3968, 3840, 3840, 3828]);

        // Edge cases: zero rem/cap and sub-256 cap.
        assert_eq!(choose_pf_chunk(0, 8192, true), 0);
        assert_eq!(choose_pf_chunk(100, 0, true), 0);
        assert_eq!(choose_pf_chunk(300, 128, true), 128);
        assert_eq!(choose_pf_chunk(300, 200, true), 200);
        assert_eq!(choose_pf_chunk(300, 256, true), 256);
    }
}
