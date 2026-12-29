//! Formally verified core invariants for the Inkling-2-Mini DGX Spark (GB10, sm_121) inference engine.
//!
//! Covers:
//! - Exact `inkling2_loop` 24-physical / 48-logical-visit schedule (8 global + 40 SWA-1024+SConv4)
//! - User-configurable 121 GiB unified memory budgeter with strict overflow & ceiling proofs
//! - Paged global KV block allocator + SWA-1024 ring buffer + SConv4 recurrent state allocator
//! - Multi-LoRA slot allocator, ref-counting, LRU eviction & strict tenant/adapter isolation
//! - Exact `Inkling-2-Mini` chat template renderer & thinking/tool/EOS marker validator
//! - SMT-LIB2 theorem generator for Z3 formal verification + `#[cfg(kani)]` bounded model checking

pub mod budget;
pub mod config;
pub mod kv_cache;
pub mod lora_pool;
pub mod pico12;
pub mod scalepal4;
pub mod smt_export;
pub mod template;

#[cfg(kani)]
pub mod kani_proofs;
