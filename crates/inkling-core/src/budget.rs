//! User-configurable GB10 121 GiB Unified Memory Budgeter.
//!
//! Explicitly lets the operator trade off GB10's unified LPDDR5X memory between:
//! - Number of resident fine-tunes (Multi-LoRA slots, ~87.5 MiB each for 264 modules)
//! - Maximum global context pool (256K–1M+ tokens across the 8 logical global KV visits)
//! - Maximum concurrent sequences (40 SWA-1024 ring buffers + 48 SConv4 states per sequence)
//! - Speculative drafter (3-layer MTP / DFlash2 + hot-vocab head)
//! - Optional vision encoder weights
//!
//! All arithmetic is checked (`u64::checked_*`) and formally verified via Z3 SMT & Kani
//! to guarantee zero overflow and strict adherence to `total_unified_bytes - os_headroom_bytes`.

use crate::config::{HardwareSpec, Inkling2Config};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvDtype {
    /// Exact BF16 KV cache (2 bytes/element -> 32 KiB/token across 8 global visits).
    Bf16,
    /// FP8 E4M3 KV cache (1 byte/element -> 16 KiB/token across 8 global visits).
    Fp8E4M3,
    /// Lossless 12-bit packed BF16 global KV (`KV12S`: 208 B/head primary slab +
    /// 1/32 worst-case spill pool reserve = 26,832 B/tok vs 32,768 B/tok BF16;
    /// 100% bit-exact BF16 roundtrip). SWA-1024 & drafter KV remain lossless BF16.
    Kv12S,
}

impl KvDtype {
    /// Element storage width for dense KV buffers (SWA-1024 & drafter KV).
    /// `Kv12S` packs the *global* KV cache losslessly while keeping SWA in exact BF16.
    pub const fn bytes_per_elem(self) -> u64 {
        match self {
            Self::Bf16 | Self::Kv12S => 2,
            Self::Fp8E4M3 => 1,
        }
    }
}

/// Primary `KV12S` head record size (bytes per 128-dim K or V head-token):
/// `128 B sign+mantissa + 64 B exp4 nibbles + 15 B inline escapes + 1 B base = 208 B`.
pub const KV12S_HEAD_BYTES: u64 = 208;

/// Overflow spill record size (bytes per raw-fallback 128-dim head-token): `13 * u32 = 52 B`.
/// Together with the first 51 words of `Head`, holds all 64 BF16 pairs verbatim (`204 + 52 = 256 B`).
pub const KV12S_SPILL_BYTES: u64 = 52;

/// Reserved raw-fallback spill slots per global token (across 128 head vectors/token = 1/32 = 3.125%).
/// `4 * 52 = 208 B/tok`.
pub const KV12S_SPILL_RESERVE_SLOTS_PER_TOKEN: u64 = 4;

/// Total budgeted `KV12S` bytes per global KV token for `Inkling-2-Mini`:
/// `128 heads * 208 B + 4 spill slots * 52 B = 26,624 + 208 = 26,832 B/tok` (~26.20 GiB at 1M tokens).
pub const KV12S_BYTES_PER_GLOBAL_KV_TOKEN: u64 =
    128 * KV12S_HEAD_BYTES + KV12S_SPILL_RESERVE_SLOTS_PER_TOKEN * KV12S_SPILL_BYTES;

/// User-facing budget configuration for GB10 unified memory partitioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBudgetRequest {
    /// Total unified memory on device (defaults to 121 GiB for DGX Spark GB10).
    pub total_unified_bytes: u64,
    /// Memory reserved for Ubuntu OS, CUDA driver, and page-cache safety margin (default 12 GiB).
    pub os_headroom_bytes: u64,
    /// Number of simultaneously resident fine-tune LoRA adapters in GPU memory.
    pub max_resident_loras: u32,
    /// Bytes per LoRA adapter (defaults to 91,717,632 B for rank-64 attn + rank-16 loop gates).
    pub bytes_per_lora: u64,
    /// Minimum guaranteed global KV context token pool (e.g., 262_144 or 1_048_576).
    pub min_global_kv_tokens: u64,
    /// Optional cap on global KV token pool (if None, expands into remaining free unified memory).
    pub max_global_kv_tokens: Option<u64>,
    /// Maximum concurrent active sequences (sizes SWA-1024 ring buffers + SConv4 states).
    pub max_concurrent_seqs: u32,
    /// KV cache storage dtype (BF16 = 32 KiB/tok, FP8 = 16 KiB/tok).
    pub kv_dtype: KvDtype,
    /// KV page size in tokens (default 128).
    pub page_size: u32,
    /// Keep 3-layer MTP / DFlash2 speculative drafter resident.
    pub enable_drafter: bool,
    /// Keep vision encoder resident (false for text-only serving saves 607 MiB).
    pub enable_vision: bool,
    /// Workspace / activation scratchpad + CUDA graph capture pool (default 4 GiB).
    pub workspace_bytes: u64,
}

impl MemoryBudgetRequest {
    /// Preset: Balanced 1M-context BF16 + 16 resident fine-tunes + DFlash2 + 32 concurrent seqs.
    pub const fn preset_1m_bf16_multi_lora() -> Self {
        Self {
            total_unified_bytes: HardwareSpec::DGX_SPARK_GB10.total_unified_bytes,
            os_headroom_bytes: 12 * 1024 * 1024 * 1024,
            max_resident_loras: 16,
            bytes_per_lora: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
            min_global_kv_tokens: 1_048_576,
            max_global_kv_tokens: Some(1_048_576),
            max_concurrent_seqs: 32,
            kv_dtype: KvDtype::Bf16,
            page_size: 128,
            enable_drafter: true,
            enable_vision: false,
            workspace_bytes: 4 * 1024 * 1024 * 1024,
        }
    }

    /// Preset: High-Concurrency 256K-context + 64 resident fine-tunes + 64 concurrent seqs.
    pub const fn preset_256k_fleet_multi_lora() -> Self {
        Self {
            total_unified_bytes: HardwareSpec::DGX_SPARK_GB10.total_unified_bytes,
            os_headroom_bytes: 12 * 1024 * 1024 * 1024,
            max_resident_loras: 64,
            bytes_per_lora: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
            min_global_kv_tokens: 262_144,
            max_global_kv_tokens: None, // auto-expand KV pool into leftover memory
            max_concurrent_seqs: 64,
            kv_dtype: KvDtype::Bf16,
            page_size: 128,
            enable_drafter: true,
            enable_vision: false,
            workspace_bytes: 4 * 1024 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBudgetPlan {
    pub usable_ceiling_bytes: u64,
    pub base_model_bytes: u64,
    pub vision_bytes: u64,
    pub drafter_bytes: u64,
    pub drafter_kv_bytes: u64,
    pub workspace_bytes: u64,
    pub lora_pool_bytes: u64,
    pub swa_kv_bytes: u64,
    pub sconv_state_bytes: u64,
    pub global_kv_bytes: u64,
    pub total_allocated_bytes: u64,
    pub unallocated_margin_bytes: u64,
    pub bytes_per_global_kv_token: u64,
    pub bytes_per_global_kv_page: u64,
    pub allocated_global_kv_pages: u64,
    pub allocated_global_kv_tokens: u64,
    pub max_resident_loras: u32,
    pub max_concurrent_seqs: u32,
    pub page_size: u32,
    pub kv_dtype: KvDtype,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BudgetError {
    #[error("invalid parameter: {0}")]
    InvalidParam(&'static str),
    #[error("arithmetic overflow while computing memory budget")]
    Overflow,
    #[error("os_headroom_bytes ({headroom}) exceeds total_unified_bytes ({total})")]
    HeadroomExceedsTotal { headroom: u64, total: u64 },
    #[error("insufficient unified memory: required {required_bytes} B > ceiling {ceiling_bytes} B (short by {deficit_bytes} B)")]
    InsufficientMemory {
        required_bytes: u64,
        ceiling_bytes: u64,
        deficit_bytes: u64,
    },
}

/// Compute exact bytes per token across all 8 logical global KV visits.
/// - `Bf16`:  `8 * 2 * 8 * 128 * 2 = 32,768 B/tok` (32.00 GiB at 1M tokens)
/// - `Fp8E4M3`: `8 * 2 * 8 * 128 * 1 = 16,384 B/tok` (16.00 GiB at 1M tokens)
/// - `Kv12S`: `128 heads * 208 B (Head) + 1/32 spill reserve (4 * 52 B) = 26,832 B/tok`
///   (~26.20 GiB at 1M tokens; 100% lossless bit-exact BF16 roundtrip)
pub fn bytes_per_global_kv_token(cfg: &Inkling2Config, dtype: KvDtype) -> Option<u64> {
    let visits = cfg.num_global_visits() as u64;
    match dtype {
        KvDtype::Bf16 | KvDtype::Fp8E4M3 => {
            let kv_elems = 2u64
                .checked_mul(cfg.num_kv_heads as u64)?
                .checked_mul(cfg.head_dim as u64)?;
            visits.checked_mul(kv_elems)?.checked_mul(dtype.bytes_per_elem())
        }
        KvDtype::Kv12S => {
            // `KV12S` packs 128-element BF16 heads into 208-byte `Head` records + 1/32 `Spill` reserve.
            let head_groups = (cfg.head_dim as u64).checked_div(128)?;
            if cfg.head_dim % 128 != 0 || head_groups == 0 {
                return None;
            }
            let heads_per_tok = visits
                .checked_mul(2)?
                .checked_mul(cfg.num_kv_heads as u64)?
                .checked_mul(head_groups)?;
            let primary = heads_per_tok.checked_mul(KV12S_HEAD_BYTES)?;
            let spill_slots = heads_per_tok.div_ceil(32);
            let spill = spill_slots.checked_mul(KV12S_SPILL_BYTES)?;
            primary.checked_add(spill)
        }
    }
}

/// Compute exact `DFlash2DraftModel` (V5) sliding-window physical ring bytes per concurrent sequence:
/// `3 local SWA layers * 4096 ring slots * 2 (K+V) * 8 kv_heads * 128 head_dim * elem_bytes`
/// = `50,331,648 B` (`48 MiB/seq` in BF16/Kv12S) or `25,165,824 B` (`24 MiB/seq` in FP8).
pub fn drafter_kv_bytes_per_seq(cfg: &Inkling2Config, dtype: KvDtype) -> Option<u64> {
    let layers = Inkling2Config::DFLASH2_V5_LOCAL_LAYERS as u64;
    let ring = Inkling2Config::DFLASH2_V5_SWA_PHYSICAL_RING_SLOTS as u64;
    let per_tok = 2u64
        .checked_mul(cfg.num_kv_heads as u64)?
        .checked_mul(cfg.head_dim as u64)?
        .checked_mul(dtype.bytes_per_elem())?;
    layers.checked_mul(ring)?.checked_mul(per_tok)
}

/// Compute exact bounded global drafter KV pool cap for 5-layer `DFlash2DraftModel` (V5):
/// `2 global layers * 263,168 tokens * 2 (K+V) * 8 kv_heads * 128 head_dim * elem_bytes`
/// = `2,155,872,256 B` (`2,056 MiB` in BF16/Kv12S) or `1,077,936,128 B` (`1,028 MiB` in FP8).
pub fn drafter_global_kv_cap_bytes(cfg: &Inkling2Config, dtype: KvDtype) -> Option<u64> {
    let layers = Inkling2Config::DFLASH2_V5_GLOBAL_LAYERS as u64;
    let cap_toks = Inkling2Config::DFLASH2_V5_GLOBAL_KV_CAP_TOKENS as u64;
    let per_tok = 2u64
        .checked_mul(cfg.num_kv_heads as u64)?
        .checked_mul(cfg.head_dim as u64)?
        .checked_mul(dtype.bytes_per_elem())?;
    layers.checked_mul(cap_toks)?.checked_mul(per_tok)
}

/// Physical SWA ring buffer capacity per local visit (`RT_SWA_RING = 2048`).
/// Matches CUDA `inkling_runtime.cu` double-window ring for Z3-safe prefill & speculation.
pub const SWA_PHYSICAL_RING_SLOTS: u64 = 2048;

/// Compute exact physical SWA ring-buffer bytes per concurrent sequence across all 40 local visits.
/// `40 visits * 2048 ring slots * 2 (K+V) * 8 kv_heads * 128 head_dim * elem_bytes`
/// = `335,544,320 B` (`320 MiB/seq` in BF16/Kv12S) or `167,772,160 B` (`160 MiB/seq` in FP8).
pub fn swa_bytes_per_seq(cfg: &Inkling2Config, dtype: KvDtype) -> Option<u64> {
    let visits = cfg.num_local_visits() as u64;
    let ring_slots = SWA_PHYSICAL_RING_SLOTS.max(cfg.sliding_window_size as u64);
    let per_tok = 2u64
        .checked_mul(cfg.num_kv_heads as u64)?
        .checked_mul(cfg.head_dim as u64)?
        .checked_mul(dtype.bytes_per_elem())?;
    visits.checked_mul(ring_slots)?.checked_mul(per_tok)
}

/// Compute exact SConv4 recurrent state bytes per concurrent sequence across all 48 logical visits.
/// Stored in FP32 for exact numerical fidelity: `48 * 6656 * 3 * 4 B = 3,833,856 B` (`3.66 MiB/seq`).
pub fn sconv_bytes_per_seq(cfg: &Inkling2Config) -> Option<u64> {
    let visits = cfg.num_logical_visits() as u64;
    let history = (cfg.sconv_kernel_size - 1) as u64;
    let ch = cfg.sconv_channels() as u64;
    visits.checked_mul(history)?.checked_mul(ch)?.checked_mul(4)
}

/// Plan a guaranteed-safe unified memory partition for GB10.
pub fn plan_memory_budget(
    cfg: &Inkling2Config,
    req: &MemoryBudgetRequest,
) -> Result<MemoryBudgetPlan, BudgetError> {
    if req.page_size == 0 || !req.page_size.is_power_of_two() {
        return Err(BudgetError::InvalidParam("page_size must be a non-zero power of two"));
    }
    if req.max_concurrent_seqs == 0 {
        return Err(BudgetError::InvalidParam("max_concurrent_seqs must be >= 1"));
    }
    if let Some(max_tok) = req.max_global_kv_tokens {
        if max_tok < req.min_global_kv_tokens {
            return Err(BudgetError::InvalidParam("max_global_kv_tokens < min_global_kv_tokens"));
        }
    }
    if req.os_headroom_bytes > req.total_unified_bytes {
        return Err(BudgetError::HeadroomExceedsTotal {
            headroom: req.os_headroom_bytes,
            total: req.total_unified_bytes,
        });
    }

    let usable_ceiling_bytes = req.total_unified_bytes - req.os_headroom_bytes;
    let base_model_bytes = Inkling2Config::BASE_LLM_WEIGHT_BYTES;
    let vision_bytes = if req.enable_vision {
        Inkling2Config::VISION_WEIGHT_BYTES
    } else {
        0
    };
    // Reserve conservatively for the 5-layer DFlash2DraftModel BF16 footprint (945 MiB),
    // which strictly dominates both DFlash2 FP8 (480 MiB) and legacy MTP (607 MiB).
    let drafter_bytes = if req.enable_drafter {
        Inkling2Config::DFLASH2_BF16_WEIGHT_BYTES
    } else {
        0
    };
    let drafter_kv_bytes = if req.enable_drafter {
        let per_seq = drafter_kv_bytes_per_seq(cfg, req.kv_dtype).ok_or(BudgetError::Overflow)?;
        let global_cap =
            drafter_global_kv_cap_bytes(cfg, req.kv_dtype).ok_or(BudgetError::Overflow)?;
        (req.max_concurrent_seqs as u64)
            .checked_mul(per_seq)
            .and_then(|v| v.checked_add(global_cap))
            .ok_or(BudgetError::Overflow)?
    } else {
        0
    };
    let workspace_bytes = req.workspace_bytes;

    let lora_pool_bytes = (req.max_resident_loras as u64)
        .checked_mul(req.bytes_per_lora)
        .ok_or(BudgetError::Overflow)?;

    let swa_per_seq = swa_bytes_per_seq(cfg, req.kv_dtype).ok_or(BudgetError::Overflow)?;
    let swa_kv_bytes = (req.max_concurrent_seqs as u64)
        .checked_mul(swa_per_seq)
        .ok_or(BudgetError::Overflow)?;

    let sconv_per_seq = sconv_bytes_per_seq(cfg).ok_or(BudgetError::Overflow)?;
    let sconv_state_bytes = (req.max_concurrent_seqs as u64)
        .checked_mul(sconv_per_seq)
        .ok_or(BudgetError::Overflow)?;

    let bpt = bytes_per_global_kv_token(cfg, req.kv_dtype).ok_or(BudgetError::Overflow)?;
    let page_sz = req.page_size as u64;
    let bytes_per_page = bpt.checked_mul(page_sz).ok_or(BudgetError::Overflow)?;

    // Round up min_global_kv_tokens to whole pages using overflow-safe ceiling division.
    let min_pages = if req.min_global_kv_tokens == 0 {
        0
    } else {
        (req.min_global_kv_tokens - 1) / page_sz + 1
    };
    let min_global_kv_bytes = min_pages
        .checked_mul(bytes_per_page)
        .ok_or(BudgetError::Overflow)?;

    let fixed_bytes = base_model_bytes
        .checked_add(vision_bytes)
        .and_then(|v| v.checked_add(drafter_bytes))
        .and_then(|v| v.checked_add(drafter_kv_bytes))
        .and_then(|v| v.checked_add(workspace_bytes))
        .and_then(|v| v.checked_add(lora_pool_bytes))
        .and_then(|v| v.checked_add(swa_kv_bytes))
        .and_then(|v| v.checked_add(sconv_state_bytes))
        .ok_or(BudgetError::Overflow)?;

    let min_required = fixed_bytes
        .checked_add(min_global_kv_bytes)
        .ok_or(BudgetError::Overflow)?;

    if min_required > usable_ceiling_bytes {
        return Err(BudgetError::InsufficientMemory {
            required_bytes: min_required,
            ceiling_bytes: usable_ceiling_bytes,
            deficit_bytes: min_required - usable_ceiling_bytes,
        });
    }

    // Determine final global KV pages: expand up to max_global_kv_tokens (if set) or ceiling.
    let remaining_for_kv = usable_ceiling_bytes - fixed_bytes;
    let max_fit_pages = remaining_for_kv / bytes_per_page;
    let allocated_pages = match req.max_global_kv_tokens {
        Some(cap_toks) => {
            let cap_pages = if cap_toks == 0 {
                0
            } else {
                (cap_toks - 1) / page_sz + 1
            };
            let target = if cap_pages < min_pages {
                min_pages
            } else {
                cap_pages
            };
            if target < max_fit_pages {
                target
            } else {
                max_fit_pages
            }
        }
        None => max_fit_pages,
    };

    let global_kv_bytes = allocated_pages
        .checked_mul(bytes_per_page)
        .ok_or(BudgetError::Overflow)?;
    let allocated_tokens = allocated_pages
        .checked_mul(page_sz)
        .ok_or(BudgetError::Overflow)?;
    let total_allocated_bytes = fixed_bytes
        .checked_add(global_kv_bytes)
        .ok_or(BudgetError::Overflow)?;

    // Invariant guaranteed by construction (and proved in Z3/Kani):
    debug_assert!(total_allocated_bytes <= usable_ceiling_bytes);
    debug_assert!(allocated_tokens >= req.min_global_kv_tokens);

    Ok(MemoryBudgetPlan {
        usable_ceiling_bytes,
        base_model_bytes,
        vision_bytes,
        drafter_bytes,
        drafter_kv_bytes,
        workspace_bytes,
        lora_pool_bytes,
        swa_kv_bytes,
        sconv_state_bytes,
        global_kv_bytes,
        total_allocated_bytes,
        unallocated_margin_bytes: usable_ceiling_bytes - total_allocated_bytes,
        bytes_per_global_kv_token: bpt,
        bytes_per_global_kv_page: bytes_per_page,
        allocated_global_kv_pages: allocated_pages,
        allocated_global_kv_tokens: allocated_tokens,
        max_resident_loras: req.max_resident_loras,
        max_concurrent_seqs: req.max_concurrent_seqs,
        page_size: req.page_size,
        kv_dtype: req.kv_dtype,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preset_1m_bf16_fits_comfortably_on_gb10() {
        let cfg = Inkling2Config::INKLING_2_MINI;
        let req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
        let plan = plan_memory_budget(&cfg, &req).expect("1M BF16 + 16 LoRAs must fit on GB10");
        assert_eq!(plan.bytes_per_global_kv_token, 32 * 1024);
        assert_eq!(plan.allocated_global_kv_tokens, 1_048_576);
        assert_eq!(plan.global_kv_bytes, 32 * 1024 * 1024 * 1024);
        assert!(plan.total_allocated_bytes <= plan.usable_ceiling_bytes);
        // Should still have >35 GiB margin for auto-expanding KV or more LoRAs (with 320 MiB/seq SWA-2048 ring)!
        assert!(plan.unallocated_margin_bytes > 35 * 1024 * 1024 * 1024);
    }

    #[test]
    fn preset_256k_fleet_auto_expands_kv_pool() {
        let cfg = Inkling2Config::INKLING_2_MINI;
        let req = MemoryBudgetRequest::preset_256k_fleet_multi_lora();
        let plan = plan_memory_budget(&cfg, &req).expect("256K + 64 LoRAs + 64 seqs must fit");
        assert!(plan.allocated_global_kv_tokens >= 1_800_000);
        assert!(plan.total_allocated_bytes <= plan.usable_ceiling_bytes);
    }

    #[test]
    fn rejects_over_budget_request_cleanly() {
        let cfg = Inkling2Config::INKLING_2_MINI;
        let mut req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
        req.min_global_kv_tokens = 4_000_000; // 128 GiB just in KV > 109 GiB ceiling
        req.max_global_kv_tokens = None;
        let err = plan_memory_budget(&cfg, &req).unwrap_err();
        assert!(matches!(err, BudgetError::InsufficientMemory { .. }));
    }

    #[test]
    fn rejects_overflow_cleanly() {
        let cfg = Inkling2Config::INKLING_2_MINI;
        let mut req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
        req.bytes_per_lora = u64::MAX;
        let err = plan_memory_budget(&cfg, &req).unwrap_err();
        assert_eq!(err, BudgetError::Overflow);
    }

    #[test]
    fn kv12s_shrinks_1m_global_kv_and_accounts_for_drafter_kv() {
        let cfg = Inkling2Config::INKLING_2_MINI;
        let mut req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
        req.kv_dtype = KvDtype::Kv12S;
        let plan_bf16 = plan_memory_budget(&cfg, &MemoryBudgetRequest::preset_1m_bf16_multi_lora())
            .expect("bf16 plan");
        let plan_kv12s = plan_memory_budget(&cfg, &req).expect("kv12s plan");

        assert_eq!(plan_kv12s.bytes_per_global_kv_token, KV12S_BYTES_PER_GLOBAL_KV_TOKEN);
        assert_eq!(plan_kv12s.bytes_per_global_kv_token, 26_832);
        assert_eq!(plan_kv12s.allocated_global_kv_tokens, 1_048_576);
        assert!(plan_kv12s.global_kv_bytes < plan_bf16.global_kv_bytes);
        // Saves nearly 6 GiB at 1M context while keeping 100% bit-exact BF16 math!
        assert!(plan_bf16.global_kv_bytes - plan_kv12s.global_kv_bytes > 5 * 1024 * 1024 * 1024);

        // Drafter footprint (945 MiB BF16) + V5 drafter KV (32 * 48 MiB local SWA-4096 ring + 2056 MiB global = 3592 MiB) accounted for
        assert_eq!(plan_kv12s.drafter_bytes, Inkling2Config::DFLASH2_BF16_WEIGHT_BYTES);
        assert_eq!(
            plan_kv12s.drafter_kv_bytes,
            32 * (48 * 1024 * 1024) + 2056 * 1024 * 1024
        );
        assert_eq!(
            plan_kv12s.total_allocated_bytes + plan_kv12s.unallocated_margin_bytes,
            plan_kv12s.usable_ceiling_bytes
        );

        // Disabling drafter zeroes both drafter weight and drafter KV reservations
        req.enable_drafter = false;
        let plan_no_draft = plan_memory_budget(&cfg, &req).expect("no-drafter plan");
        assert_eq!(plan_no_draft.drafter_bytes, 0);
        assert_eq!(plan_no_draft.drafter_kv_bytes, 0);
    }
}
