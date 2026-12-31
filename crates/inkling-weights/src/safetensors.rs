//! Zero-copy `mmap` Safetensors reader tailored to `Inkling-2-Mini` (`NVFP4` MoE + `BF16` Dense + `MTP`).

use memmap2::Mmap;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    F8E4M3,
    U8,
    I32,
    I64,
}

impl DType {
    pub fn parse(s: &str) -> Result<Self, WeightError> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "U8" => Ok(Self::U8),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            other => Err(WeightError::UnsupportedDtype(other.to_string())),
        }
    }

    pub const fn elem_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::F8E4M3 | Self::U8 => 1,
            Self::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

impl TensorInfo {
    pub fn nbytes(&self) -> usize {
        self.data_end - self.data_start
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Debug, Error)]
pub enum WeightError {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid safetensors file: {0}")]
    InvalidFormat(String),
    #[error("unsupported dtype: {0}")]
    UnsupportedDtype(String),
    #[error("missing required tensor: {0}")]
    MissingTensor(String),
    #[error("shape mismatch on {name}: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("dtype mismatch on {name}: expected {expected:?}, got {actual:?}")]
    DtypeMismatch {
        name: String,
        expected: DType,
        actual: DType,
    },
    #[error("byte-length mismatch on {name}: expected {expected} bytes, got {actual} bytes")]
    ByteLengthMismatch {
        name: String,
        expected: usize,
        actual: usize,
    },
    #[error("unexpected tensor in DFlash2-v5 checkpoint: {0}; expected exactly the 81-tensor v5/v7/v8 layout")]
    UnexpectedTensor(String),
}

#[derive(Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub struct SafeTensorsFile {
    path: PathBuf,
    mmap: Mmap,
    data_base: usize,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorInfo>,
}

impl SafeTensorsFile {
    /// Open and memory-map a `.safetensors` file without copying weights into heap RAM.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|source| WeightError::Io {
            path: path.clone(),
            source,
        })?;
        // Safety: standard read-only mmap of immutable model checkpoint.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|source| WeightError::Io {
                path: path.clone(),
                source,
            })?
        };
        if mmap.len() < 8 {
            return Err(WeightError::InvalidFormat("file smaller than 8-byte header length".into()));
        }
        let header_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_base = 8usize
            .checked_add(header_len)
            .ok_or_else(|| WeightError::InvalidFormat("header length overflow".into()))?;
        if data_base > mmap.len() {
            return Err(WeightError::InvalidFormat(format!(
                "header_len {} exceeds file size {}",
                header_len,
                mmap.len()
            )));
        }

        let header_val: serde_json::Value = serde_json::from_slice(&mmap[8..data_base])
            .map_err(|e| WeightError::InvalidFormat(format!("invalid JSON header: {}", e)))?;
        let obj = header_val
            .as_object()
            .ok_or_else(|| WeightError::InvalidFormat("header is not a JSON object".into()))?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                if let Some(m) = v.as_object() {
                    for (mk, mv) in m {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let raw: RawTensorEntry = serde_json::from_value(v.clone())
                .map_err(|e| WeightError::InvalidFormat(format!("bad entry {}: {}", k, e)))?;
            let dtype = DType::parse(&raw.dtype)?;
            let start = data_base
                .checked_add(raw.data_offsets[0])
                .ok_or_else(|| WeightError::InvalidFormat("offset overflow".into()))?;
            let end = data_base
                .checked_add(raw.data_offsets[1])
                .ok_or_else(|| WeightError::InvalidFormat("offset overflow".into()))?;
            if start > end || end > mmap.len() {
                return Err(WeightError::InvalidFormat(format!(
                    "tensor {} byte range [{}..{}] out of bounds (file={})",
                    k,
                    start,
                    end,
                    mmap.len()
                )));
            }
            tensors.insert(
                k.clone(),
                TensorInfo {
                    name: k.clone(),
                    dtype,
                    shape: raw.shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }

        Ok(Self {
            path,
            mmap,
            data_base,
            metadata,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    pub fn get_info(&self, name: &str) -> Result<&TensorInfo, WeightError> {
        self.tensors
            .get(name)
            .ok_or_else(|| WeightError::MissingTensor(name.to_string()))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], WeightError> {
        let info = self.get_info(name)?;
        Ok(&self.mmap[info.data_start..info.data_end])
    }

    /// Validate every host buffer consumed by the fixed-dimension DFlash2-v5 CUDA loader.
    /// v7 and the v8 export contract use this same 81-tensor BF16 layout. The padded
    /// selector vocabulary has 201,024 rows and 200,058 valid token IDs.
    pub fn validate_dflash2_v5(&self) -> Result<(), WeightError> {
        validate_dflash2_v5_tensors(&self.tensors, self.data_base..self.mmap.len())
    }

    /// Returns true if the checkpoint contains any `loop_controller.*` tensors
    /// (Apache-2.0 `cfkydev/Inkling-2-Mini-Looped-DFlash2` 86-tensor layout).
    pub fn has_loop_controller(&self) -> bool {
        self.tensors
            .keys()
            .any(|name| name.starts_with("loop_controller."))
    }

    /// Auto-dispatch safetensors validation for either:
    /// - standard `v5`/`v7`/`v8` DFlash2 (**exact 81 BF16 tensors** -> `Ok(false)`), or
    /// - `Looped-DFlash2` with `loop_controller.*` (**exact 86 BF16 tensors** -> `Ok(true)`).
    ///
    /// Preserves strict `P0-08` 81-tensor validation whenever `loop_controller.*` is absent.
    pub fn validate_dflash2_v5_or_looped(&self) -> Result<bool, WeightError> {
        if self.has_loop_controller() {
            validate_dflash2_looped_tensors(&self.tensors, self.data_base..self.mmap.len())?;
            Ok(true)
        } else {
            validate_dflash2_v5_tensors(&self.tensors, self.data_base..self.mmap.len())?;
            Ok(false)
        }
    }

    /// Audit that a checkpoint matches the exact `Inkling-2-Mini` (`inkling2_loop`) NVFP4 layout.
    pub fn audit_inkling2_mini(&self) -> Result<CheckpointAudit, WeightError> {
        let mut moe_bytes = 0u64;
        let mut attn_bytes = 0u64;
        let mut ctrl_bytes = 0u64;
        let mut vision_bytes = 0u64;
        let mut other_bytes = 0u64;

        for (k, info) in &self.tensors {
            let nb = info.nbytes() as u64;
            if k.contains("vision") || k.contains("visual") {
                vision_bytes += nb;
            } else if k.contains(".experts.") {
                moe_bytes += nb;
            } else if k.contains(".controllers.") {
                ctrl_bytes += nb;
            } else if k.contains(".attn.") {
                attn_bytes += nb;
            } else {
                other_bytes += nb;
            }
        }

        // Spot-check critical layer 0 NVFP4 & layer 6 loop controller tensors
        let w13 = self.get_info("model.llm.layers.0.mlp.experts.w13_weight")?;
        if w13.shape != [128, 2304, 1152] || w13.dtype != DType::U8 {
            return Err(WeightError::ShapeMismatch {
                name: w13.name.clone(),
                expected: vec![128, 2304, 1152],
                actual: w13.shape.clone(),
            });
        }
        let w2 = self.get_info("model.llm.layers.0.mlp.experts.w2_weight")?;
        if w2.shape != [128, 2304, 576] || w2.dtype != DType::U8 {
            return Err(WeightError::ShapeMismatch {
                name: w2.name.clone(),
                expected: vec![128, 2304, 576],
                actual: w2.shape.clone(),
            });
        }
        let _ = self.get_info("model.llm.layers.6.controllers.attn.down_weight")?;

        Ok(CheckpointAudit {
            tensor_count: self.tensors.len(),
            total_file_bytes: self.mmap.len() as u64,
            data_base: self.data_base,
            moe_bytes,
            attn_bytes,
            ctrl_bytes,
            vision_bytes,
            other_bytes,
        })
    }
}

fn dflash2_v5_schema() -> BTreeMap<String, Vec<usize>> {
    let mut schema = BTreeMap::new();
    for (name, shape) in [
        ("fc.weight", vec![2304, 9216]),
        ("hidden_norm.weight", vec![2304]),
        ("norm.weight", vec![2304]),
        (
            "candidate_selector.hidden_projection.weight",
            vec![256, 2304],
        ),
        (
            "candidate_selector.predecessor_codebook",
            vec![201_024, 256],
        ),
        ("candidate_selector.successor_codebook", vec![201_024, 256]),
    ] {
        schema.insert(name.to_string(), shape);
    }
    for layer in 0..5 {
        for (suffix, shape) in [
            ("input_layernorm.weight", vec![2304]),
            ("post_attention_layernorm.weight", vec![2304]),
            ("self_attn.q_proj.weight", vec![4096, 2304]),
            ("self_attn.k_proj.weight", vec![1024, 2304]),
            ("self_attn.v_proj.weight", vec![1024, 2304]),
            ("self_attn.o_proj.weight", vec![2304, 4096]),
            ("self_attn.q_norm.weight", vec![128]),
            ("self_attn.k_norm.weight", vec![128]),
            ("attention_conv.base_kernel", vec![2, 2, 2304]),
            ("attention_conv.kernel_projection.weight", vec![576, 2304]),
            ("mlp_conv.base_kernel", vec![2, 2, 2304]),
            ("mlp_conv.kernel_projection.weight", vec![576, 2304]),
            ("mlp.gate_proj.weight", vec![6912, 2304]),
            ("mlp.up_proj.weight", vec![6912, 2304]),
            ("mlp.down_proj.weight", vec![2304, 6912]),
        ] {
            schema.insert(format!("layers.{layer}.{suffix}"), shape);
        }
    }
    schema
}

fn dflash2_looped_schema() -> BTreeMap<String, Vec<usize>> {
    // 81 standard DFlash2 tensors + 5 Apache-2.0 Looped-DFlash2 `loop_controller.*` tensors = 86.
    let mut schema = dflash2_v5_schema();
    for (name, shape) in [
        ("loop_controller.msg_norm.weight", vec![2304]),
        ("loop_controller.down.weight", vec![64, 4608]),
        ("loop_controller.forget.weight", vec![2304, 64]),
        ("loop_controller.gain.weight", vec![2304, 64]),
        ("loop_controller.step_emb", vec![3, 2304]),
    ] {
        schema.insert(name.to_string(), shape);
    }
    schema
}

fn validate_dflash2_schema_tensors(
    tensors: &BTreeMap<String, TensorInfo>,
    payload: std::ops::Range<usize>,
    schema: &BTreeMap<String, Vec<usize>>,
) -> Result<(), WeightError> {
    for (name, expected_shape) in schema {
        let info = tensors
            .get(name)
            .ok_or_else(|| WeightError::MissingTensor(name.clone()))?;
        if info.dtype != DType::BF16 {
            return Err(WeightError::DtypeMismatch {
                name: name.clone(),
                expected: DType::BF16,
                actual: info.dtype,
            });
        }
        if info.shape != *expected_shape {
            return Err(WeightError::ShapeMismatch {
                name: name.clone(),
                expected: expected_shape.clone(),
                actual: info.shape.clone(),
            });
        }
        // Multiply trusted schema dimensions only, after rejecting arbitrary input shapes.
        let expected_bytes = expected_shape.iter().product::<usize>() * DType::BF16.elem_size();
        let actual_bytes = info.data_end.checked_sub(info.data_start).ok_or_else(|| {
            WeightError::InvalidFormat(format!("tensor {name} has a reversed byte range"))
        })?;
        if actual_bytes != expected_bytes {
            return Err(WeightError::ByteLengthMismatch {
                name: name.clone(),
                expected: expected_bytes,
                actual: actual_bytes,
            });
        }
    }
    if let Some(name) = tensors.keys().find(|name| !schema.contains_key(*name)) {
        return Err(WeightError::UnexpectedTensor(name.clone()));
    }
    // Correct individual lengths can still alias another tensor or leave gaps.
    let mut ranges: Vec<_> = tensors.values().collect();
    ranges.sort_unstable_by_key(|t| t.data_start);
    let mut next = payload.start;
    for tensor in ranges {
        if tensor.data_start != next {
            return Err(WeightError::InvalidFormat(format!(
                "tensor {} starts at byte {}, expected {next} (gap or overlap)",
                tensor.name, tensor.data_start
            )));
        }
        next = tensor.data_end;
    }
    if next != payload.end {
        return Err(WeightError::InvalidFormat(format!(
            "DFlash2 tensors end at byte {next}, file ends at byte {}", payload.end
        )));
    }
    Ok(())
}

fn validate_dflash2_v5_tensors(
    tensors: &BTreeMap<String, TensorInfo>,
    payload: std::ops::Range<usize>,
) -> Result<(), WeightError> {
    let schema = dflash2_v5_schema();
    debug_assert_eq!(schema.len(), 81);
    validate_dflash2_schema_tensors(tensors, payload, &schema)
}

fn validate_dflash2_looped_tensors(
    tensors: &BTreeMap<String, TensorInfo>,
    payload: std::ops::Range<usize>,
) -> Result<(), WeightError> {
    let schema = dflash2_looped_schema();
    debug_assert_eq!(schema.len(), 86);
    validate_dflash2_schema_tensors(tensors, payload, &schema)
}

#[derive(Debug, Clone)]
pub struct CheckpointAudit {
    pub tensor_count: usize,
    pub total_file_bytes: u64,
    pub data_base: usize,
    pub moe_bytes: u64,
    pub attn_bytes: u64,
    pub ctrl_bytes: u64,
    pub vision_bytes: u64,
    pub other_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_metadata(tensors: &BTreeMap<String, TensorInfo>) -> Result<(), WeightError> {
        validate_dflash2_v5_tensors(tensors, 0..989_966_848)
    }

    // Header extracted without weight data from artifacts_v7/model.safetensors.
    // The v8 design requires exactly this v7 schema, not a new model architecture.
    fn dflash2_v7_metadata() -> BTreeMap<String, TensorInfo> {
        let raw: BTreeMap<String, RawTensorEntry> =
            serde_json::from_str(include_str!("../tests/fixtures/dflash2_v7_header.json")).unwrap();
        raw.into_iter()
            .map(|(name, entry)| {
                let info = TensorInfo {
                    name: name.clone(),
                    dtype: DType::parse(&entry.dtype).unwrap(),
                    shape: entry.shape,
                    data_start: entry.data_offsets[0],
                    data_end: entry.data_offsets[1],
                };
                (name, info)
            })
            .collect()
    }

    #[test]
    fn dflash2_v7_header_matches_all_81_runtime_tensors() {
        let tensors = dflash2_v7_metadata();
        assert_eq!(tensors.len(), 81);
        assert_eq!(
            tensors.values().map(TensorInfo::numel).sum::<usize>(),
            494_983_424
        );
        assert_eq!(
            tensors.values().map(TensorInfo::nbytes).sum::<usize>(),
            989_966_848
        );
        validate_metadata(&tensors).unwrap();
    }

    #[test]
    fn dflash2_v8_contract_accepts_repacked_81_tensor_metadata() {
        // Synthetic v8 export metadata: its required names/dtypes/shapes match v7,
        // while buffer offsets need not match the original writer's ordering.
        // This is not evidence of an actual trained v8 checkpoint.
        let mut tensors = dflash2_v7_metadata();
        let mut offset = 0;
        for info in tensors.values_mut().rev() {
            let nbytes = info.nbytes();
            info.data_start = offset;
            info.data_end = offset + nbytes;
            offset += nbytes;
        }
        assert_eq!(tensors.len(), 81);
        validate_metadata(&tensors).unwrap();
    }

    #[test]
    fn dflash2_rejects_each_missing_required_tensor() {
        let valid = dflash2_v7_metadata();
        for name in valid.keys() {
            let mut tensors = valid.clone();
            tensors.remove(name);
            assert!(matches!(validate_metadata(&tensors),
                Err(WeightError::MissingTensor(actual)) if actual == *name));
        }
    }

    #[test]
    fn dflash2_rejects_each_wrong_dtype() {
        let valid = dflash2_v7_metadata();
        for name in valid.keys() {
            let mut tensors = valid.clone();
            // F16 has the same byte width, so length validation cannot catch this.
            tensors.get_mut(name).unwrap().dtype = DType::F16;
            assert!(matches!(validate_metadata(&tensors),
                Err(WeightError::DtypeMismatch { name: actual, expected: DType::BF16, actual: DType::F16 })
                    if actual == *name));
        }
    }

    #[test]
    fn dflash2_rejects_each_wrong_shape_even_with_same_byte_count() {
        let valid = dflash2_v7_metadata();
        for name in valid.keys() {
            let mut tensors = valid.clone();
            // Keep the product unchanged, rejecting dimension/rank mismatches too.
            tensors.get_mut(name).unwrap().shape.push(1);
            assert!(matches!(validate_metadata(&tensors),
                Err(WeightError::ShapeMismatch { name: actual, .. }) if actual == *name));
        }
    }

    #[test]
    fn dflash2_rejects_each_short_or_long_buffer() {
        let valid = dflash2_v7_metadata();
        for name in valid.keys() {
            for delta in [-2isize, 2] {
                let mut tensors = valid.clone();
                let info = tensors.get_mut(name).unwrap();
                info.data_end = info.data_end.checked_add_signed(delta).unwrap();
                assert!(matches!(validate_metadata(&tensors),
                    Err(WeightError::ByteLengthMismatch { name: actual, .. }) if actual == *name));
            }
        }
    }

    #[test]
    fn dflash2_rejects_unpadded_codebook_and_transposed_fc() {
        for (name, shape) in [
            (
                "candidate_selector.predecessor_codebook",
                vec![200_058, 256],
            ),
            ("candidate_selector.successor_codebook", vec![200_058, 256]),
            ("fc.weight", vec![9216, 2304]),
        ] {
            let mut tensors = dflash2_v7_metadata();
            tensors.get_mut(name).unwrap().shape = shape;
            assert!(matches!(
                validate_metadata(&tensors),
                Err(WeightError::ShapeMismatch { .. })
            ));
        }
    }

    #[test]
    fn dflash2_rejects_extra_tensor_and_reversed_range() {
        let mut tensors = dflash2_v7_metadata();
        let info = tensors["fc.weight"].clone();
        tensors.insert("training_adapter.weight".into(), info);
        assert!(matches!(validate_metadata(&tensors),
            Err(WeightError::UnexpectedTensor(name)) if name == "training_adapter.weight"));
        tensors.remove("training_adapter.weight");
        tensors.get_mut("fc.weight").unwrap().data_end = 0;
        assert!(matches!(
            validate_metadata(&tensors),
            Err(WeightError::InvalidFormat(_))
        ));
    }

    #[test]
    fn dflash2_rejects_overlapping_buffers_and_trailing_bytes() {
        let mut tensors = dflash2_v7_metadata();
        assert!(matches!(
            validate_dflash2_v5_tensors(&tensors, 0..989_966_850),
            Err(WeightError::InvalidFormat(_))
        ));
        let fc = tensors.get_mut("fc.weight").unwrap();
        fc.data_start -= 2;
        fc.data_end -= 2;
        assert!(matches!(
            validate_metadata(&tensors),
            Err(WeightError::InvalidFormat(message)) if message.contains("fc.weight")
        ));
    }

    #[test]
    fn dflash2_looped_accepts_exact_86_tensor_bf16_schema_and_preserves_81() {
        let base81 = dflash2_v7_metadata();
        assert_eq!(base81.len(), 81);
        // Auto-dispatch on 81-tensor header must still succeed via strict 81-tensor check.
        assert!(!validate_dflash2_v5_tensors(&base81, 0..989_966_848)
            .map(|_| false)
            .unwrap());

        // Append exact 5 Looped-DFlash2 BF16 tensors -> 86 total.
        let mut looped = base81.clone();
        let mut offset = 989_966_848usize;
        let extras = [
            ("loop_controller.msg_norm.weight", vec![2304usize]),
            ("loop_controller.down.weight", vec![64, 4608]),
            ("loop_controller.forget.weight", vec![2304, 64]),
            ("loop_controller.gain.weight", vec![2304, 64]),
            ("loop_controller.step_emb", vec![3, 2304]),
        ];
        for (name, shape) in &extras {
            let nbytes = shape.iter().product::<usize>() * 2;
            looped.insert(
                (*name).to_string(),
                TensorInfo {
                    name: (*name).to_string(),
                    dtype: DType::BF16,
                    shape: shape.clone(),
                    data_start: offset,
                    data_end: offset + nbytes,
                },
            );
            offset += nbytes;
        }
        assert_eq!(looped.len(), 86);
        validate_dflash2_looped_tensors(&looped, 0..offset).unwrap();
        // Standard 81-tensor validator must reject 86-tensor header.
        assert!(matches!(
            validate_dflash2_v5_tensors(&looped, 0..offset),
            Err(WeightError::UnexpectedTensor(name)) if name.starts_with("loop_controller.")
        ));

        // Missing any single loop_controller tensor (e.g. 85 tensors) must fail.
        for (name, _) in &extras {
            let mut partial = looped.clone();
            partial.remove(*name);
            assert!(matches!(
                validate_dflash2_looped_tensors(&partial, 0..offset),
                Err(WeightError::MissingTensor(actual)) if actual == *name
            ));
        }

        // Wrong dtype (F16) on a loop_controller tensor must fail.
        let mut bad_dtype = looped.clone();
        bad_dtype
            .get_mut("loop_controller.down.weight")
            .unwrap()
            .dtype = DType::F16;
        assert!(matches!(
            validate_dflash2_looped_tensors(&bad_dtype, 0..offset),
            Err(WeightError::DtypeMismatch { name, expected: DType::BF16, actual: DType::F16 })
                if name == "loop_controller.down.weight"
        ));

        // Wrong shape on step_emb must fail.
        let mut bad_shape = looped.clone();
        bad_shape
            .get_mut("loop_controller.step_emb")
            .unwrap()
            .shape = vec![2, 2304];
        assert!(matches!(
            validate_dflash2_looped_tensors(&bad_shape, 0..offset),
            Err(WeightError::ShapeMismatch { name, .. }) if name == "loop_controller.step_emb"
        ));

        // Extra unexpected tensor on top of 86 must fail.
        let mut extra = looped;
        let info = extra["loop_controller.msg_norm.weight"].clone();
        extra.insert("loop_controller.extra".into(), info);
        assert!(matches!(
            validate_dflash2_looped_tensors(&extra, 0..offset),
            Err(WeightError::UnexpectedTensor(name)) if name == "loop_controller.extra"
        ));
    }

    #[test]
    #[ignore = "requires INKLING_TEST_DFLASH_CHECKPOINT pointing to a local model.safetensors"]
    fn dflash2_local_checkpoint_host_validation() {
        let path = std::env::var_os("INKLING_TEST_DFLASH_CHECKPOINT")
            .expect("set INKLING_TEST_DFLASH_CHECKPOINT to a local model.safetensors");
        SafeTensorsFile::open(path)
            .unwrap()
            .validate_dflash2_v5()
            .unwrap();
    }
}
