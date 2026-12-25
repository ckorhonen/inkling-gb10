//! Continuous-batching Multi-LoRA + Hybrid KV + DFlash2 scheduler for `Inkling-2-Mini`.

use inkling_core::budget::{plan_memory_budget, MemoryBudgetPlan, MemoryBudgetRequest};
use inkling_core::config::Inkling2Config;
use inkling_core::kv_cache::{HybridKvAllocator, SeqId};
use inkling_core::lora_pool::{AdapterDescriptor, AdapterId, BatchLoraRouting, MultiLoraPool};

#[allow(dead_code)]
#[derive(Debug)]
pub struct MultiLoraScheduler {
    pub cfg: Inkling2Config,
    pub budget: MemoryBudgetPlan,
    pub kv: HybridKvAllocator,
    pub lora_pool: MultiLoraPool,
    next_seq_id: SeqId,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ScheduledStep {
    pub seq_ids: Vec<SeqId>,
    pub routing: BatchLoraRouting,
    pub draft_block_size: usize,
}

#[allow(dead_code)]
impl MultiLoraScheduler {
    pub fn new(req: &MemoryBudgetRequest) -> anyhow::Result<Self> {
        let cfg = Inkling2Config::INKLING_2_MINI;
        let budget = plan_memory_budget(&cfg, req)?;
        let kv = HybridKvAllocator::new(
            cfg,
            budget.allocated_global_kv_pages as usize,
            budget.page_size as usize,
            budget.max_concurrent_seqs as usize,
        );
        let lora_pool = MultiLoraPool::new(budget.max_resident_loras as usize);
        Ok(Self {
            cfg,
            budget,
            kv,
            lora_pool,
            next_seq_id: 1,
        })
    }

    /// Admit a new sequence targeting either Base (`None`) or a specific fine-tune (`Some(desc)`).
    pub fn admit_sequence(
        &mut self,
        adapter: Option<AdapterDescriptor>,
        prompt_tokens: usize,
    ) -> anyhow::Result<SeqId> {
        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;

        let adapter_id = match adapter {
            None => None,
            Some(desc) => {
                let id = desc.id;
                let _ = self.lora_pool.ensure_resident(desc, false)?;
                let _ = self.lora_pool.acquire_lease(id)?;
                Some(id)
            }
        };

        if let Err(e) = self.kv.allocate_sequence(seq_id, adapter_id, prompt_tokens) {
            if let Some(id) = adapter_id {
                let _ = self.lora_pool.release_lease(id);
            }
            return Err(e.into());
        }
        Ok(seq_id)
    }

    /// Build a strictly tenant-isolated decode/verify batch across active sequences.
    pub fn schedule_batch(&self, seq_ids: &[SeqId], draft_block_size: usize) -> anyhow::Result<ScheduledStep> {
        let mut token_adapters: Vec<Option<AdapterId>> = Vec::with_capacity(seq_ids.len() * draft_block_size);
        for &sid in seq_ids {
            let st = self
                .kv
                .get_sequence(sid)
                .ok_or_else(|| anyhow::anyhow!("unknown sequence {}", sid))?;
            for _ in 0..draft_block_size {
                token_adapters.push(st.adapter_id);
            }
        }
        let routing = self.lora_pool.build_batch_routing(&token_adapters)?;
        Ok(ScheduledStep {
            seq_ids: seq_ids.to_vec(),
            routing,
            draft_block_size,
        })
    }

    /// Finish a sequence, reclaiming all global KV pages, SWA/SConv slot, and adapter lease.
    pub fn finish_sequence(&mut self, seq_id: SeqId) -> anyhow::Result<()> {
        let adapter_id = self
            .kv
            .get_sequence(seq_id)
            .ok_or_else(|| anyhow::anyhow!("unknown sequence {}", seq_id))?
            .adapter_id;
        self.kv.release_sequence(seq_id)?;
        if let Some(id) = adapter_id {
            self.lora_pool.release_lease(id)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_tyche_code_review_and_base_isolation() {
        let req = MemoryBudgetRequest::preset_1m_bf16_multi_lora();
        let mut sched = MultiLoraScheduler::new(&req).unwrap();

        let tyche = AdapterDescriptor {
            id: 1,
            name: "tyche-astro-v4.9".into(),
            num_modules: 264,
            attn_rank: 64,
            ctrl_rank: 16,
            size_bytes: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
        };
        let code_review = AdapterDescriptor {
            id: 2,
            name: "code-review-v1".into(),
            num_modules: 264,
            attn_rank: 64,
            ctrl_rank: 16,
            size_bytes: Inkling2Config::DEFAULT_LORA_ADAPTER_BYTES,
        };

        let s_base = sched.admit_sequence(None, 4096).unwrap();
        let s_tyche = sched.admit_sequence(Some(tyche), 262_144).unwrap();
        let s_cr = sched.admit_sequence(Some(code_review), 524_288).unwrap();

        // Schedule heterogeneous DFlash2 M=8 verify batch across Base + Tyche + Code-Review!
        let step = sched.schedule_batch(&[s_base, s_tyche, s_cr], 8).unwrap();
        assert_eq!(step.routing.token_slots.len(), 24);
        assert!(step.routing.token_slots[0..8].iter().all(|&s| s == -1));
        assert!(step.routing.token_slots[8..16].iter().all(|&s| s == 0));
        assert!(step.routing.token_slots[16..24].iter().all(|&s| s == 1));

        sched.finish_sequence(s_base).unwrap();
        sched.finish_sequence(s_tyche).unwrap();
        sched.finish_sequence(s_cr).unwrap();
        sched.kv.check_invariants().unwrap();
        sched.lora_pool.check_invariants().unwrap();
    }
}
