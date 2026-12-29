//! Multi-LoRA `.ilora` (zero-copy safetensors) loader and `.pt` checkpoint inspector
//! for `Inkling-2-Mini` 264-module `ToggleLoRALinear` fine-tunes (`adapter-a`, `adapter-b`, etc.).

use crate::safetensors::{DType, SafeTensorsFile, WeightError};
use inkling_core::lora_pool::AdapterDescriptor;
use std::collections::BTreeMap;
use std::path::Path;

/// One loaded BF16 LoRA module (`lora_A [r, in_features]`, `lora_B [out_features, r]`, `scale = alpha / r`).
#[derive(Debug, Clone)]
pub struct LoraModuleSlice {
    pub target_key: String,
    pub rank: usize,
    pub out_features: usize,
    pub in_features: usize,
    pub scale: f32,
    pub a_key: String,
    pub b_key: String,
}

/// Zero-copy memory-mapped `.ilora` adapter bundle containing all 264 `ToggleLoRALinear` modules.
pub struct IloraBundle {
    file: SafeTensorsFile,
    pub descriptor: AdapterDescriptor,
    pub modules: BTreeMap<String, LoraModuleSlice>,
}

impl IloraBundle {
    /// Load a `.ilora` safetensors bundle converted from `lora_weights.pt`.
    pub fn open(adapter_id: u32, path: impl AsRef<Path>) -> Result<Self, WeightError> {
        let file = SafeTensorsFile::open(path)?;
        let meta = file.metadata();

        let name = meta
            .get("run_id")
            .cloned()
            .unwrap_or_else(|| format!("adapter-{}", adapter_id));
        let default_attn_alpha: f32 = meta
            .get("alpha")
            .and_then(|s| s.parse().ok())
            .unwrap_or(128.0);
        let default_ctrl_alpha: f32 = meta
            .get("ctrl_alpha")
            .and_then(|s| s.parse().ok())
            .unwrap_or(32.0);

        let mut modules = BTreeMap::new();
        let mut attn_rank = 0u32;
        let mut ctrl_rank = 0u32;
        let mut total_bytes = 0u64;

        for (k, info_a) in file.tensors() {
            if !k.ends_with(".lora_A") {
                continue;
            }
            let target_key = k.trim_end_matches(".lora_A").to_string();
            let b_key = format!("{}.lora_B", target_key);
            let info_b = file.get_info(&b_key)?;

            if info_a.dtype != DType::BF16 || info_b.dtype != DType::BF16 {
                return Err(WeightError::InvalidFormat(format!(
                    "LoRA module {} must be BF16, got {:?}/{:?}",
                    target_key, info_a.dtype, info_b.dtype
                )));
            }
            if info_a.shape.len() != 2 || info_b.shape.len() != 2 {
                return Err(WeightError::InvalidFormat(format!(
                    "LoRA module {} must be rank-2 tensors",
                    target_key
                )));
            }
            let r_a = info_a.shape[0];
            let in_f = info_a.shape[1];
            let out_f = info_b.shape[0];
            let r_b = info_b.shape[1];
            if r_a != r_b || r_a == 0 {
                return Err(WeightError::InvalidFormat(format!(
                    "LoRA rank mismatch on {}: A={:?}, B={:?}",
                    target_key, info_a.shape, info_b.shape
                )));
            }

            let is_ctrl = target_key.contains(".controllers.");
            if is_ctrl {
                ctrl_rank = ctrl_rank.max(r_a as u32);
            } else {
                attn_rank = attn_rank.max(r_a as u32);
            }
            let alpha_key = format!("alpha:{}", target_key);
            let alpha = meta
                .get(&alpha_key)
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(if is_ctrl {
                    default_ctrl_alpha
                } else {
                    default_attn_alpha
                });

            total_bytes += (info_a.nbytes() + info_b.nbytes()) as u64;
            modules.insert(
                target_key.clone(),
                LoraModuleSlice {
                    target_key,
                    rank: r_a,
                    out_features: out_f,
                    in_features: in_f,
                    scale: alpha / (r_a as f32),
                    a_key: k.clone(),
                    b_key,
                },
            );
        }

        let descriptor = AdapterDescriptor {
            id: adapter_id,
            name,
            num_modules: modules.len(),
            attn_rank,
            ctrl_rank,
            size_bytes: total_bytes,
        };

        Ok(Self {
            file,
            descriptor,
            modules,
        })
    }

    pub fn tensor_bytes(&self, key: &str) -> Result<&[u8], WeightError> {
        self.file.tensor_bytes(key)
    }
}

/// Write a valid `.ilora` safetensors file in tests or synthetic benchmark generation.
pub fn write_synthetic_ilora(
    path: impl AsRef<Path>,
    run_id: &str,
    attn_rank: usize,
    ctrl_rank: usize,
) -> std::io::Result<u64> {
    use inkling_core::config::LoraModuleKind;
    use std::io::Write;

    let attn_kinds = [
        LoraModuleKind::AttnQ,
        LoraModuleKind::AttnK,
        LoraModuleKind::AttnV,
        LoraModuleKind::AttnGate,
        LoraModuleKind::AttnO,
    ];
    let ctrl_kinds = [
        LoraModuleKind::CtrlAttnDown,
        LoraModuleKind::CtrlAttnForget,
        LoraModuleKind::CtrlAttnGain,
        LoraModuleKind::CtrlKDown,
        LoraModuleKind::CtrlKForget,
        LoraModuleKind::CtrlKGain,
        LoraModuleKind::CtrlVDown,
        LoraModuleKind::CtrlVForget,
        LoraModuleKind::CtrlVGain,
        LoraModuleKind::CtrlMlpDown,
        LoraModuleKind::CtrlMlpForget,
        LoraModuleKind::CtrlMlpGain,
    ];

    let mut header = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("run_id".into(), serde_json::Value::String(run_id.to_string()));
    meta.insert("alpha".into(), serde_json::Value::String((attn_rank * 2).to_string()));
    meta.insert("ctrl_alpha".into(), serde_json::Value::String((ctrl_rank * 2).to_string()));
    header.insert("__metadata__".into(), serde_json::Value::Object(meta));

    let mut offset = 0usize;
    let mut add_pair = |key: &str, out_f: usize, in_f: usize, r: usize| {
        let a_bytes = r * in_f * 2;
        let b_bytes = out_f * r * 2;
        header.insert(
            format!("{}.lora_A", key),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [r, in_f],
                "data_offsets": [offset, offset + a_bytes]
            }),
        );
        offset += a_bytes;
        header.insert(
            format!("{}.lora_B", key),
            serde_json::json!({
                "dtype": "BF16",
                "shape": [out_f, r],
                "data_offsets": [offset, offset + b_bytes]
            }),
        );
        offset += b_bytes;
    };

    for l in 0..24 {
        for kind in attn_kinds {
            let (out_f, in_f) = kind.dims();
            add_pair(
                &format!("model.llm.layers.{}.{}", l, kind.safetensors_suffix()),
                out_f,
                in_f,
                attn_rank,
            );
        }
    }
    for l in 6..18 {
        for kind in ctrl_kinds {
            let (out_f, in_f) = kind.dims();
            add_pair(
                &format!("model.llm.layers.{}.{}", l, kind.safetensors_suffix()),
                out_f,
                in_f,
                ctrl_rank,
            );
        }
    }

    let header_bytes = serde_json::to_vec(&header).unwrap();
    let mut f = std::fs::File::create(path)?;
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&header_bytes)?;
    // Write zeroed BF16 payload in 1 MiB chunks
    let chunk = vec![0u8; 1024 * 1024];
    let mut rem = offset;
    while rem > 0 {
        let n = rem.min(chunk.len());
        f.write_all(&chunk[..n])?;
        rem -= n;
    }
    Ok(offset as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_264_module_ilora_matches_exact_bf16_footprint() {
        let tmp = std::env::temp_dir().join("test_adapter_264.ilora");
        let payload_bytes = write_synthetic_ilora(&tmp, "adapter-synthetic", 64, 16).unwrap();
        // Exact pure-BF16 footprint across 264 modules (120 attn r=64 + 144 loop gates r=16):
        // 69,992,448 (attn) + 14,450,688 (ctrl) = 84,443,136 B (80.53 MiB).
        // (Raw PyTorch .pt is 91,717,632 B because the 96 forget/gain controllers are stored in FP32.)
        assert_eq!(payload_bytes, 84_443_136);

        let bundle = IloraBundle::open(1, &tmp).unwrap();
        assert_eq!(bundle.descriptor.num_modules, 264);
        assert_eq!(bundle.descriptor.attn_rank, 64);
        assert_eq!(bundle.descriptor.ctrl_rank, 16);
        assert_eq!(bundle.descriptor.size_bytes, 84_443_136);
        let _ = std::fs::remove_file(&tmp);
    }
}
