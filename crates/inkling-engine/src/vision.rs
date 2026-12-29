//! Native `Inkling2ImageProcessor` preprocessor matching HuggingFace `transformers`.
//!
//! Exact pipeline (verified against `transformers/models/inkling2/image_processing_inkling2.py`):
//!   1. Decode PNG/JPEG/WebP (inline `data:image/...;base64,...` data URLs).
//!   2. Convert to RGB (compositing RGBA alpha onto an 8x8 `(204, 153)` checkerboard).
//!   3. Pad right & bottom to multiples of `40` (`patch_size=20 * merge_size=2`) with `-1.0` on 0..255 scale.
//!   4. Rescale `x / 255.0`, normalize `(x - 0.5) / 0.5`.
//!   5. Emit patches `[grid_h_tok * grid_w_tok * 4, 1200]` FP32 in `2x2` spatial-merge-block order,
//!      with each `20x20x3` sub-patch flattened as `(py, px, channel)`!

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use image::ImageReader;
use std::io::Cursor;

pub const IMAGE_TOKEN_ID: u32 = 200_054;
pub const VIS_PATCH_SIZE: usize = 20;
pub const VIS_MERGE: usize = 2;
pub const VIS_CELL: usize = 40;
pub const VIS_PATCH_DIM: usize = VIS_PATCH_SIZE * VIS_PATCH_SIZE * 3; // 1200
pub const MAX_IMAGE_DIM: usize = 4096;

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// `[grid_h_tok * grid_w_tok * 4 * 1200]` FP32 in exact `2x2` merge-block order.
    pub patches: Vec<f32>,
    pub grid_h_tok: usize,
    pub grid_w_tok: usize,
}

impl PreprocessedImage {
    pub fn num_tokens(&self) -> usize {
        self.grid_h_tok * self.grid_w_tok
    }
}

/// Decode a `data:image/...;base64,...` URI into raw image bytes.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((_meta, b64)) = rest.split_once(";base64,") else {
            bail!("unsupported data URL (expected base64 encoding)");
        };
        let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        base64::engine::general_purpose::STANDARD
            .decode(cleaned)
            .context("failed to decode base64 image payload")
    } else {
        bail!("unsupported image_url scheme (only inline data:image/...;base64,... URLs are accepted)")
    }
}

/// Convert decoded `DynamicImage` to RGB `[H, W, 3]` on `0.0..=255.0` scale,
/// compositing alpha onto the exact HuggingFace `Inkling2ImageProcessor` 8x8 `(204, 153)` checkerboard.
fn to_rgb_f32(img: image::DynamicImage) -> (usize, usize, Vec<f32>) {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let has_alpha = img.color().has_alpha();
    let mut out = vec![0.0f32; h * w * 3];
    if has_alpha {
        let rgba = img.to_rgba8();
        for y in 0..h {
            for x in 0..w {
                let p = rgba.get_pixel(x as u32, y as u32).0;
                let bg = if ((y / 8) + (x / 8)) % 2 == 0 { 204i32 } else { 153i32 };
                let a = p[3] as i32;
                let base = (y * w + x) * 3;
                for c in 0..3 {
                    let v = ((p[c] as i32 * a + bg * (255 - a) + 127) / 255).clamp(0, 255);
                    out[base + c] = v as f32;
                }
            }
        }
    } else {
        let rgb = img.to_rgb8();
        for y in 0..h {
            for x in 0..w {
                let p = rgb.get_pixel(x as u32, y as u32).0;
                let base = (y * w + x) * 3;
                out[base] = p[0] as f32;
                out[base + 1] = p[1] as f32;
                out[base + 2] = p[2] as f32;
            }
        }
    }
    (h, w, out)
}

/// Preprocess raw PNG/JPEG/WebP bytes into exact `Inkling2` vision patches.
pub fn preprocess_image_bytes(bytes: &[u8]) -> Result<PreprocessedImage> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .context("failed to detect image format")?;
    let img = reader.decode().context("failed to decode image")?;
    let w = img.width() as usize;
    let h = img.height() as usize;
    if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM {
        bail!("image dimensions {}x{} out of supported range 1..={}", w, h, MAX_IMAGE_DIM);
    }
    let (h, w, rgb) = to_rgb_f32(img);
    let grid_h_tok = h.div_ceil(VIS_CELL);
    let grid_w_tok = w.div_ceil(VIS_CELL);
    let n_tok = grid_h_tok * grid_w_tok;
    let n_patch = n_tok * VIS_MERGE * VIS_MERGE;
    let mut patches = vec![0.0f32; n_patch * VIS_PATCH_DIM];
    let rescale = 1.0f32 / 255.0f32;

    // Exact match to Inkling2ImageProcessor + Inkling2VisionEmbeddings:
    //   pad with -1.0 on 0..255 scale -> rescale /255 -> normalize (x - 0.5)/0.5
    //   emit (block_row, block_col, in_row, in_col, py, px, channel)
    let mut p_idx = 0usize;
    for br in 0..grid_h_tok {
        for bc in 0..grid_w_tok {
            for ir in 0..VIS_MERGE {
                for ic in 0..VIS_MERGE {
                    let y0 = (br * VIS_MERGE + ir) * VIS_PATCH_SIZE;
                    let x0 = (bc * VIS_MERGE + ic) * VIS_PATCH_SIZE;
                    let dst = &mut patches[p_idx * VIS_PATCH_DIM..(p_idx + 1) * VIS_PATCH_DIM];
                    let mut k = 0usize;
                    for py in 0..VIS_PATCH_SIZE {
                        let y = y0 + py;
                        for px in 0..VIS_PATCH_SIZE {
                            let x = x0 + px;
                            if y < h && x < w {
                                let src = (y * w + x) * 3;
                                dst[k] = (rgb[src] * rescale - 0.5f32) * 2.0f32;
                                dst[k + 1] = (rgb[src + 1] * rescale - 0.5f32) * 2.0f32;
                                dst[k + 2] = (rgb[src + 2] * rescale - 0.5f32) * 2.0f32;
                            } else {
                                let pad_val = (-1.0f32 * rescale - 0.5f32) * 2.0f32;
                                dst[k] = pad_val;
                                dst[k + 1] = pad_val;
                                dst[k + 2] = pad_val;
                            }
                            k += 3;
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }

    Ok(PreprocessedImage {
        patches,
        grid_h_tok,
        grid_w_tok,
    })
}

/// Extract image data URLs in exact message appearance order (matching `render_chat_template`).
pub fn extract_image_urls_from_messages(messages: &[inkling_core::template::ChatMessage]) -> Vec<String> {
    let mut urls = Vec::new();
    for m in messages {
        if m.role != "user" && m.role != "tool" {
            continue;
        }
        let Some(serde_json::Value::Array(arr)) = &m.content else {
            continue;
        };
        for part in arr {
            let Some(obj) = part.as_object() else {
                continue;
            };
            let ptype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("text");
            if ptype != "image" && ptype != "input_image" && ptype != "image_url" {
                continue;
            }
            if let Some(u) = obj.get("image_url").and_then(|v| {
                v.as_str()
                    .or_else(|| v.get("url").and_then(|s| s.as_str()))
            }) {
                urls.push(u.to_string());
            } else if let Some(u) = obj.get("url").and_then(|v| v.as_str()) {
                urls.push(u.to_string());
            }
        }
    }
    urls
}
