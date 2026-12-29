//! Exact `Inkling-2-Mini` (`inkling2_loop`) architecture parameters and 48-visit looped layer schedule.

use serde::{Deserialize, Serialize};

/// Canonical hardware envelope for a single NVIDIA DGX Spark (GB10, sm_121a).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareSpec {
    /// Total unified LPDDR5X memory in bytes (Spark GB10 reports 121.69 GiB = 130,663,000,000 B).
    pub total_unified_bytes: u64,
    /// Peak LPDDR5X memory bandwidth in GB/s (273 GB/s on GB10).
    pub peak_bandwidth_gbps: u32,
    /// SM count (48 SMs on GB10, compute capability 12.1).
    pub sm_count: u32,
    /// Compute capability major * 10 + minor (121 for sm_121).
    pub sm_arch: u32,
}

impl HardwareSpec {
    pub const DGX_SPARK_GB10: Self = Self {
        total_unified_bytes: 121 * 1024 * 1024 * 1024, // conservative 121 GiB floor
        peak_bandwidth_gbps: 273,
        sm_count: 48,
        sm_arch: 121,
    };
}

/// Exact `Inkling-2-Mini` (`inkling2_loop`) configuration verified against `~/inkling2/hf/config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2Config {
    pub hidden_size: usize,
    pub num_physical_layers: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub attn_res_block_size: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub vocab_size_padded: usize,
    pub vocab_size_unpadded: usize,
    pub model_max_length: usize,
    pub eos_token_id: u32,
    pub mtp_num_layers: usize,
    pub mtp_block_size: usize,
}

impl Inkling2Config {
    pub const INKLING_2_MINI: Self = Self {
        hidden_size: 2304,
        num_physical_layers: 24,
        core_start: 6,
        core_end: 18,
        num_passes: 3,
        gate_rank: 64,
        num_attention_heads: 24,
        num_kv_heads: 8,
        head_dim: 128,
        d_rel: 16,
        rel_extent: 1024,
        sliding_window_size: 1024,
        sconv_kernel_size: 4,
        attn_res_block_size: 6,
        n_routed_experts: 128,
        num_experts_per_tok: 8,
        moe_intermediate_size: 1152,
        vocab_size_padded: 201_024,
        vocab_size_unpadded: 200_058,
        model_max_length: 1_048_576,
        eos_token_id: 200_006,
        mtp_num_layers: 3,
        mtp_block_size: 8,
    };

    /// Total logical layer visits = prelude (6) + 3 * core (36) + postlude (6) = 48.
    pub const fn num_logical_visits(&self) -> usize {
        self.num_physical_layers + (self.num_passes - 1) * (self.core_end - self.core_start)
    }

    /// Physical global attention layers are layers 5, 11, 17, 23 (every 6th layer, last of each attn_res block).
    pub const fn is_physical_layer_global(&self, phys_layer: usize) -> bool {
        phys_layer < self.num_physical_layers && (phys_layer % self.attn_res_block_size == self.attn_res_block_size - 1)
    }

    /// Map a logical visit `v in [0, 48)` to `(physical_layer, pass_idx, uses_loop_gate, global_kv_idx)`.
    ///
    /// Visit layout:
    /// - `0..6`: prelude -> phys `0..6`, pass 0, no loop gate
    /// - `6..18`: core pass 0 -> phys `6..18`, pass 0, no loop gate
    /// - `18..30`: core pass 1 -> phys `6..18`, pass 1, loop gate active
    /// - `30..42`: core pass 2 -> phys `6..18`, pass 2, loop gate active
    /// - `42..48`: postlude -> phys `18..24`, pass 0, no loop gate
    pub const fn visit_descriptor(&self, visit: usize) -> Option<VisitDescriptor> {
        let total = self.num_logical_visits();
        if visit >= total {
            return None;
        }
        let core_len = self.core_end - self.core_start;
        let core_total = self.num_passes * core_len;

        let (phys_layer, pass_idx, uses_loop_gate) = if visit < self.core_start {
            (visit, 0, false)
        } else if visit < self.core_start + core_total {
            let rel = visit - self.core_start;
            let pass = rel / core_len;
            let phys = self.core_start + (rel % core_len);
            (phys, pass, pass > 0)
        } else {
            let phys = self.core_end + (visit - (self.core_start + core_total));
            (phys, 0, false)
        };

        let is_global = self.is_physical_layer_global(phys_layer);
        // Global visits occur at visit % 6 == 5: {5, 11, 17, 23, 29, 35, 41, 47}
        let global_kv_slot = if is_global {
            Some(visit / self.attn_res_block_size)
        } else {
            None
        };
        let local_swa_slot = if !is_global {
            // Count non-global visits strictly before `visit`
            let full_blocks = visit / self.attn_res_block_size;
            let rem = visit % self.attn_res_block_size;
            Some(full_blocks * (self.attn_res_block_size - 1) + rem)
        } else {
            None
        };

        Some(VisitDescriptor {
            visit,
            phys_layer,
            pass_idx,
            uses_loop_gate,
            is_global,
            global_kv_slot,
            local_swa_slot,
        })
    }

    /// Number of logical global attention visits = 8 (1 + 3 + 3 + 1).
    pub const fn num_global_visits(&self) -> usize {
        self.num_logical_visits() / self.attn_res_block_size
    }

    /// Number of logical SWA-1024 visits = 40.
    pub const fn num_local_visits(&self) -> usize {
        self.num_logical_visits() - self.num_global_visits()
    }

    /// Number of SConv4 channels stored per logical visit:
    /// `K (1024) + V (1024) + attn_out (2304) + ffn_out (2304) = 6656`.
    pub const fn sconv_channels(&self) -> usize {
        2 * (self.num_kv_heads * self.head_dim) + 2 * self.hidden_size
    }

    /// Canonical ToggleLoRALinear module count:
    /// 24 layers * 5 attn projections (120) + 12 core layers * 4 controllers * 3 projs (144) = 264.
    pub const fn num_toggle_lora_modules(&self) -> usize {
        self.num_physical_layers * 5 + (self.core_end - self.core_start) * 12
    }

    /// Measured base LLM weight footprint from `model-00001-of-00001.safetensors` (excluding vision).
    /// MoE NVFP4 (14,944.52 MiB) + Attention BF16 (1,234.44 MiB) + Embed/Unembed/Norms (1,781.33 MiB)
    /// + Loop Controllers BF16 (54.00 MiB) = 18,014.29 MiB (~17.59 GiB).
    pub const BASE_LLM_WEIGHT_BYTES: u64 = 18_889_400_000;

    /// Measured vision encoder footprint (`model.vision.*`) = 607.03 MiB.
    pub const VISION_WEIGHT_BYTES: u64 = 636_520_000;

    /// Measured MTP / DFlash2 drafter footprint (`mtp.safetensors`) = 607 MiB.
    pub const DRAFTER_WEIGHT_BYTES: u64 = 636_500_000;

    /// 5-layer `DFlash2DraftModel` footprint in BF16 (~945 MiB).
    pub const DFLASH2_BF16_WEIGHT_BYTES: u64 = 945 * 1024 * 1024;

    /// 5-layer `DFlash2DraftModel` footprint in FP8 (~480 MiB).
    pub const DFLASH2_FP8_WEIGHT_BYTES: u64 = 480 * 1024 * 1024;

    /// Number of layers in `DFlash2DraftModel`.
    pub const DFLASH2_NUM_LAYERS: usize = 5;

    /// Drafter sliding window size (logical tokens per sequence).
    pub const DFLASH2_SLIDING_WINDOW_SIZE: usize = 2048;

    /// Drafter physical SWA ring capacity (`2 * DFLASH2_SLIDING_WINDOW_SIZE`, alias-free prefix restore).
    pub const DFLASH2_V5_SWA_PHYSICAL_RING_SLOTS: usize = 4096;

    /// Global drafter KV pool cap (legacy 3-layer DFlash2, tokens).
    pub const DFLASH2_GLOBAL_KV_CAP_TOKENS: usize = 32_768;

    /// Global drafter KV pool cap for 5-layer `DFlash2DraftModel` (2 global layers, 3 SWA-2048 layers).
    pub const DFLASH2_V5_GLOBAL_KV_CAP_TOKENS: usize = 263_168;

    /// Number of global and local SWA layers in 5-layer `DFlash2DraftModel`.
    pub const DFLASH2_V5_GLOBAL_LAYERS: usize = 2;
    pub const DFLASH2_V5_LOCAL_LAYERS: usize = 3;

    /// Measured standard rank-64/16 BF16 ToggleLoRA adapter size (264 modules) = 87.47 MiB (`91,717,632` B).
    pub const DEFAULT_LORA_ADAPTER_BYTES: u64 = 91_717_632;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisitDescriptor {
    pub visit: usize,
    pub phys_layer: usize,
    pub pass_idx: usize,
    pub uses_loop_gate: bool,
    pub is_global: bool,
    pub global_kv_slot: Option<usize>,
    pub local_swa_slot: Option<usize>,
}

/// Canonical 264 ToggleLoRALinear module target specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraModuleKind {
    AttnQ,
    AttnK,
    AttnV,
    AttnGate,
    AttnO,
    CtrlAttnDown,
    CtrlAttnForget,
    CtrlAttnGain,
    CtrlKDown,
    CtrlKForget,
    CtrlKGain,
    CtrlVDown,
    CtrlVForget,
    CtrlVGain,
    CtrlMlpDown,
    CtrlMlpForget,
    CtrlMlpGain,
}

impl LoraModuleKind {
    pub const fn safetensors_suffix(self) -> &'static str {
        match self {
            Self::AttnQ => "attn.wq_du.weight",
            Self::AttnK => "attn.wk_dv.weight",
            Self::AttnV => "attn.wv_dv.weight",
            Self::AttnGate => "attn.gate_attn.weight",
            Self::AttnO => "attn.wo_ud.weight",
            Self::CtrlAttnDown => "controllers.attn.down_weight",
            Self::CtrlAttnForget => "controllers.attn.forget_weight",
            Self::CtrlAttnGain => "controllers.attn.gain_weight",
            Self::CtrlKDown => "controllers.k.down_weight",
            Self::CtrlKForget => "controllers.k.forget_weight",
            Self::CtrlKGain => "controllers.k.gain_weight",
            Self::CtrlVDown => "controllers.v.down_weight",
            Self::CtrlVForget => "controllers.v.forget_weight",
            Self::CtrlVGain => "controllers.v.gain_weight",
            Self::CtrlMlpDown => "controllers.mlp.down_weight",
            Self::CtrlMlpForget => "controllers.mlp.forget_weight",
            Self::CtrlMlpGain => "controllers.mlp.gain_weight",
        }
    }

    /// `(out_features, in_features)` for `Inkling-2-Mini`.
    pub const fn dims(self) -> (usize, usize) {
        match self {
            Self::AttnQ | Self::AttnGate => (3072, 2304),
            Self::AttnK | Self::AttnV => (1024, 2304),
            Self::AttnO => (2304, 3072),
            Self::CtrlAttnDown | Self::CtrlKDown | Self::CtrlVDown | Self::CtrlMlpDown => (64, 4608),
            Self::CtrlAttnForget
            | Self::CtrlAttnGain
            | Self::CtrlKForget
            | Self::CtrlKGain
            | Self::CtrlVForget
            | Self::CtrlVGain
            | Self::CtrlMlpForget
            | Self::CtrlMlpGain => (2304, 64),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_48_visit_schedule_exact() {
        let cfg = Inkling2Config::INKLING_2_MINI;
        assert_eq!(cfg.num_logical_visits(), 48);
        assert_eq!(cfg.num_global_visits(), 8);
        assert_eq!(cfg.num_local_visits(), 40);
        assert_eq!(cfg.num_toggle_lora_modules(), 264);

        let mut globals = Vec::new();
        let mut locals = Vec::new();
        for v in 0..48 {
            let d = cfg.visit_descriptor(v).unwrap();
            assert!(d.phys_layer < 24);
            if d.is_global {
                assert_eq!(d.global_kv_slot, Some(globals.len()));
                assert!(d.local_swa_slot.is_none());
                globals.push((v, d.phys_layer, d.pass_idx));
            } else {
                assert_eq!(d.local_swa_slot, Some(locals.len()));
                assert!(d.global_kv_slot.is_none());
                locals.push(v);
            }
        }
        assert_eq!(
            globals,
            vec![
                (5, 5, 0),
                (11, 11, 0),
                (17, 17, 0),
                (23, 11, 1),
                (29, 17, 1),
                (35, 11, 2),
                (41, 17, 2),
                (47, 23, 0),
            ]
        );
        assert_eq!(locals.len(), 40);
        assert!(cfg.visit_descriptor(48).is_none());
    }
}
