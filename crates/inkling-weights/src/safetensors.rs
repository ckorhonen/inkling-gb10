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
