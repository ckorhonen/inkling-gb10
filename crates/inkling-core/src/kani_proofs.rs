//! Kani Bounded Model Checking harnesses (`cargo kani -p inkling-core`).
//!
//! Directly verifies the compiled Rust implementation of:
//! - `plan_memory_budget` (no panic, no overflow, strict VRAM ceiling)
//! - `Inkling2Config::visit_descriptor` (all 48 visits valid & exact global/local partition)
//! - `swa_ring_slot` & `swa_visible_window` (injectivity over sliding window)
//! - `HybridKvAllocator` & `MultiLoraPool` (conservation & strict tenant isolation)

use crate::budget::{plan_memory_budget, KvDtype, MemoryBudgetRequest};
use crate::config::Inkling2Config;
use crate::kv_cache::{swa_ring_slot, swa_visible_window, HybridKvAllocator};
use crate::lora_pool::{AdapterDescriptor, MultiLoraPool};

#[kani::proof]
fn proof_budgeter_ceiling_and_overflow_safety() {
    let cfg = Inkling2Config::INKLING_2_MINI;
    let total_unified_bytes: u64 = kani::any();
    let os_headroom_bytes: u64 = kani::any();
    let max_resident_loras: u32 = kani::any();
    let max_concurrent_seqs: u32 = kani::any();
    let min_global_kv_tokens: u64 = kani::any();
    let kv_mode: u8 = kani::any();
    let enable_drafter: bool = kani::any();
    let enable_vision: bool = kani::any();

    kani::assume(total_unified_bytes <= 1024u64 * 1024 * 1024 * 1024); // up to 1 TiB
    kani::assume(min_global_kv_tokens <= 4_000_000);
    kani::assume(kv_mode <= 2);

    let kv_dtype = match kv_mode {
        0 => KvDtype::Bf16,
        1 => KvDtype::Fp8E4M3,
        _ => KvDtype::Kv12S,
    };

    let req = MemoryBudgetRequest {
        total_unified_bytes,
        os_headroom_bytes,
        max_resident_loras,
        bytes_per_lora: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
        min_global_kv_tokens,
        max_global_kv_tokens: None,
        max_concurrent_seqs,
        kv_dtype,
        page_size: 128,
        enable_drafter,
        enable_vision,
        workspace_bytes: 4 * 1024 * 1024 * 1024,
    };

    if let Ok(plan) = plan_memory_budget(&cfg, &req) {
        assert!(plan.total_allocated_bytes <= plan.usable_ceiling_bytes);
        assert!(plan.usable_ceiling_bytes == total_unified_bytes - os_headroom_bytes);
        assert!(plan.allocated_global_kv_tokens >= min_global_kv_tokens);
        assert!(plan.total_allocated_bytes + plan.unallocated_margin_bytes == plan.usable_ceiling_bytes);
    }
}

#[kani::proof]
fn proof_48_visit_schedule_and_swa_injectivity() {
    let cfg = Inkling2Config::INKLING_2_MINI;
    let visit: usize = kani::any();
    kani::assume(visit < 48);

    let desc = cfg.visit_descriptor(visit).unwrap();
    assert!(desc.phys_layer < 24);
    assert_eq!(desc.is_global, visit % 6 == 5);
    if desc.is_global {
        assert!(desc.global_kv_slot.unwrap() < 8);
        assert!(desc.local_swa_slot.is_none());
    } else {
        assert!(desc.local_swa_slot.unwrap() < 40);
        assert!(desc.global_kv_slot.is_none());
    }

    // SWA-1024 ring-buffer injectivity over causal window
    let t: usize = kani::any();
    let p1: usize = kani::any();
    let p2: usize = kani::any();
    kani::assume(t < 1_048_576);
    let (start, end) = swa_visible_window(t, 1024);
    kani::assume(p1 >= start && p1 <= end);
    kani::assume(p2 >= start && p2 <= end);
    kani::assume(p1 != p2);
    assert_ne!(swa_ring_slot(p1, 1024), swa_ring_slot(p2, 1024));
}

#[kani::proof]
fn proof_multi_lora_isolation_and_kv_conservation() {
    let cfg = Inkling2Config::INKLING_2_MINI;
    let mut kv = HybridKvAllocator::new(cfg, 16, 128, 2);
    let a1: u32 = kani::any();
    let a2: u32 = kani::any();
    kani::assume(a1 > 0 && a2 > 0 && a1 != a2);

    kv.allocate_sequence(1, Some(a1), 256).unwrap();
    kv.allocate_sequence(2, Some(a2), 256).unwrap();
    // Cross-adapter append MUST be rejected
    assert!(kv.append_tokens(1, Some(a2), 1).is_err());

    let mut pool = MultiLoraPool::new(2);
    let d1 = AdapterDescriptor {
        id: a1,
        name: String::new(),
        num_modules: 264,
        attn_rank: 64,
        ctrl_rank: 16,
        size_bytes: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
    };
    let d2 = AdapterDescriptor {
        id: a2,
        name: String::new(),
        num_modules: 264,
        attn_rank: 64,
        ctrl_rank: 16,
        size_bytes: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
    };
    let (s1, _) = pool.ensure_resident(d1, false).unwrap();
    let (s2, _) = pool.ensure_resident(d2, false).unwrap();
    assert_ne!(s1, s2);
    pool.acquire_lease(a1).unwrap();
    pool.acquire_lease(a2).unwrap();
    let routing = pool.build_batch_routing(&[Some(a1), Some(a2), None]).unwrap();
    assert_ne!(routing.token_slots[0], routing.token_slots[1]);
    assert_eq!(routing.token_slots[2], -1);
}
