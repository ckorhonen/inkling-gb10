//! Rust FFI bindings and safe wrappers for the custom GB10 `sm_121a` CUDA/PTX kernel library.

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct InklingGpuInfo {
    pub device_id: i32,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub total_global_mem: u64,
    pub free_global_mem: u64,
    pub l2_cache_bytes: i32,
    pub memory_clock_khz: i32,
    pub memory_bus_width_bits: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct InklingKernelBenchReport {
    pub measured_dram_bw_gbps: f64,
    pub moe_v0_scalar_us: f64,
    pub moe_v1_vec128_us: f64,
    pub moe_v2_fused_ptx_us: f64,
    pub moe_v2_effective_bw_gbps: f64,
    pub moe_m8_verify_us: f64,
    pub dense_m1_v0_us: f64,
    pub dense_m1_v1_vec128_us: f64,
    pub dense_m1_effective_bw_gbps: f64,
    pub dense_m8_verify_us: f64,
    pub multi_lora_sgmv_m1_total_us: f64,
    pub multi_lora_sgmv_m8_total_us: f64,
    pub inplace_delta_swap_ms: f64,
    pub global_attn_4k_8visits_us: f64,
    pub global_attn_32k_8visits_us: f64,
    pub global_attn_256k_8visits_us: f64,
    pub global_attn_1m_8visits_us: f64,
    pub swa_40visits_us: f64,
    pub sconv4_48visits_us: f64,
    pub depth_mix_48visits_us: f64,
    pub full_48visit_m1_ms: f64,
    pub full_48visit_m8_verify_ms: f64,
    pub max_abs_err_moe: f32,
    pub max_abs_err_dense: f32,
    pub max_abs_err_lora: f32,
    pub status_code: i32,
}

#[derive(Debug, Error)]
pub enum CudaError {
    #[error("CUDA sm_121a backend not compiled on this host (no nvcc)")]
    NotAvailable,
    #[error("CUDA error code {0}")]
    Runtime(i32),
}

#[cfg(has_cuda_sm121)]
use std::ffi::c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct InklingLayerUpload {
    pub attn_norm: *const u8,
    pub q_input_norm: *const u8,
    pub k_input_norm: *const u8,
    pub v_input_norm: *const u8,
    pub mlp_norm: *const u8,
    pub wq: *const u8,
    pub wk: *const u8,
    pub wv: *const u8,
    pub wr: *const u8,
    pub gate_attn: *const u8,
    pub wo: *const u8,
    pub attn_sink_proj: *const u8,
    pub q_l2_clip: *const u8,
    pub rel_l2_clip: *const u8,
    pub rel_logits_proj: *const u8,
    pub k_sconv: *const u8,
    pub v_sconv: *const u8,
    pub k_sconv_proj: *const u8,
    pub v_sconv_proj: *const u8,
    pub attn_sconv: *const u8,
    pub mlp_sconv: *const u8,
    pub ctrl_down: [*const u8; 4],
    pub ctrl_forget: [*const u8; 4],
    pub ctrl_gain: [*const u8; 4],
    pub mlp_gate_w: *const u8,
    pub mlp_gate_bias: *const u8,
    pub is_mxfp8: i32,
    pub w13_fp4: *const u8,
    pub w13_scale: *const u8,
    pub w13_amax: *const u8,
    pub w13_outer_denom: f32,
    pub w2_fp4: *const u8,
    pub w2_scale: *const u8,
    pub w2_amax: *const u8,
    pub w2_outer_denom: f32,
}

#[cfg(has_cuda_sm121)]
extern "C" {
    fn inkling_cuda_get_gpu_info(out_info: *mut InklingGpuInfo) -> i32;
    fn inkling_cuda_run_kernel_bench(
        warmup_iters: i32,
        bench_iters: i32,
        include_1m_kv_test: i32,
        out_report: *mut InklingKernelBenchReport,
    ) -> i32;
    fn inkling_runtime_create(max_global_pages: i32, max_lora_slots: i32) -> *mut c_void;
    fn inkling_runtime_reset_kv(handle: *mut c_void) -> i32;
    fn inkling_runtime_upload_root(
        handle: *mut c_void,
        embed: *const u8,
        embed_bytes: usize,
        embed_norm: *const u8,
        final_norm: *const u8,
        unembed: *const u8,
        unembed_bytes: usize,
        output_q: *const u8,
        cross_pass_q: *const u8,
        cross_pass_kv_q: *const u8,
    ) -> i32;
    fn inkling_runtime_upload_attn_res_query(
        handle: *mut c_void,
        is_mlp: i32,
        idx: i32,
        data: *const u8,
        nbytes: usize,
    ) -> i32;
    fn inkling_runtime_upload_layer(
        handle: *mut c_void,
        phys: i32,
        is_global: i32,
        up: *const InklingLayerUpload,
    ) -> i32;
    fn inkling_runtime_upload_lora_module(
        handle: *mut c_void,
        slot: i32,
        is_ctrl: i32,
        phys_layer: i32,
        sub_idx: i32,
        rank: i32,
        scale: f32,
        a_bf16: *const u8,
        a_bytes: usize,
        b_bf16: *const u8,
        b_bytes: usize,
    ) -> i32;
    fn inkling_runtime_swap_inplace_adapter(handle: *mut c_void, target_slot: i32) -> i32;
    fn inkling_runtime_forward_token(
        handle: *mut c_void,
        token_id: i32,
        pos: i32,
        adapter_slot: i32,
        compute_logits: i32,
        out_argmax_token: *mut i32,
        out_logits_host: *mut f32,
    ) -> i32;
    fn inkling_runtime_destroy(handle: *mut c_void);
}

/// Safe Rust wrapper around the resident `sm_121a` 48-visit Inkling-2-Mini GPU runtime.
pub struct GpuRuntime {
    #[cfg(has_cuda_sm121)]
    handle: *mut c_void,
    #[cfg(not(has_cuda_sm121))]
    _marker: (),
}

unsafe impl Send for GpuRuntime {}

impl GpuRuntime {
    pub fn create(max_global_pages: i32, max_lora_slots: i32) -> Result<Self, CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let h = unsafe { inkling_runtime_create(max_global_pages, max_lora_slots) };
            if h.is_null() {
                return Err(CudaError::Runtime(-1));
            }
            Ok(Self { handle: h })
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (max_global_pages, max_lora_slots);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn reset_kv(&mut self) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_reset_kv(self.handle) };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        Err(CudaError::NotAvailable)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_root(
        &mut self,
        embed: &[u8],
        embed_norm: &[u8],
        final_norm: &[u8],
        unembed: &[u8],
        output_q: &[u8],
        cross_pass_q: &[u8],
        cross_pass_kv_q: &[u8],
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe {
                inkling_runtime_upload_root(
                    self.handle,
                    embed.as_ptr(),
                    embed.len(),
                    embed_norm.as_ptr(),
                    final_norm.as_ptr(),
                    unembed.as_ptr(),
                    unembed.len(),
                    output_q.as_ptr(),
                    cross_pass_q.as_ptr(),
                    cross_pass_kv_q.as_ptr(),
                )
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (embed, embed_norm, final_norm, unembed, output_q, cross_pass_q, cross_pass_kv_q);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn upload_attn_res_query(&mut self, is_mlp: bool, idx: i32, data: &[u8]) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe {
                inkling_runtime_upload_attn_res_query(
                    self.handle,
                    if is_mlp { 1 } else { 0 },
                    idx,
                    data.as_ptr(),
                    data.len(),
                )
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (is_mlp, idx, data);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn upload_layer(&mut self, phys: i32, is_global: bool, up: &InklingLayerUpload) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe {
                inkling_runtime_upload_layer(self.handle, phys, if is_global { 1 } else { 0 }, up)
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (phys, is_global, up);
            Err(CudaError::NotAvailable)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_lora_module(
        &mut self,
        slot: i32,
        is_ctrl: bool,
        phys_layer: i32,
        sub_idx: i32,
        rank: i32,
        scale: f32,
        a_bf16: &[u8],
        b_bf16: &[u8],
    ) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe {
                inkling_runtime_upload_lora_module(
                    self.handle,
                    slot,
                    if is_ctrl { 1 } else { 0 },
                    phys_layer,
                    sub_idx,
                    rank,
                    scale,
                    a_bf16.as_ptr(),
                    a_bf16.len(),
                    b_bf16.as_ptr(),
                    b_bf16.len(),
                )
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (slot, is_ctrl, phys_layer, sub_idx, rank, scale, a_bf16, b_bf16);
            Err(CudaError::NotAvailable)
        }
    }

    pub fn swap_inplace_adapter(&mut self, target_slot: i32) -> Result<(), CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let rc = unsafe { inkling_runtime_swap_inplace_adapter(self.handle, target_slot) };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(())
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = target_slot;
            Err(CudaError::NotAvailable)
        }
    }

    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        adapter_slot: i32,
        compute_logits: bool,
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, CudaError> {
        #[cfg(has_cuda_sm121)]
        {
            let mut argmax: i32 = 0;
            let logits_ptr = match out_logits {
                Some(slice) => {
                    assert!(slice.len() >= 200_058);
                    slice.as_mut_ptr()
                }
                None => std::ptr::null_mut(),
            };
            let rc = unsafe {
                inkling_runtime_forward_token(
                    self.handle,
                    token_id as i32,
                    pos as i32,
                    adapter_slot,
                    if compute_logits { 1 } else { 0 },
                    &mut argmax,
                    logits_ptr,
                )
            };
            if rc != 0 { return Err(CudaError::Runtime(rc)); }
            Ok(argmax as u32)
        }
        #[cfg(not(has_cuda_sm121))]
        {
            let _ = (token_id, pos, adapter_slot, compute_logits, out_logits);
            Err(CudaError::NotAvailable)
        }
    }
}

impl Drop for GpuRuntime {
    fn drop(&mut self) {
        #[cfg(has_cuda_sm121)]
        unsafe {
            inkling_runtime_destroy(self.handle);
        }
    }
}

pub fn has_sm121_backend() -> bool {
    cfg!(has_cuda_sm121)
}

pub fn gpu_info() -> Result<InklingGpuInfo, CudaError> {
    #[cfg(has_cuda_sm121)]
    {
        let mut info = InklingGpuInfo::default();
        let rc = unsafe { inkling_cuda_get_gpu_info(&mut info) };
        if rc != 0 {
            return Err(CudaError::Runtime(rc));
        }
        Ok(info)
    }
    #[cfg(not(has_cuda_sm121))]
    {
        Err(CudaError::NotAvailable)
    }
}

pub fn run_kernel_bench(
    warmup_iters: i32,
    bench_iters: i32,
    include_1m_kv_test: bool,
) -> Result<InklingKernelBenchReport, CudaError> {
    #[cfg(has_cuda_sm121)]
    {
        let mut report = InklingKernelBenchReport::default();
        let rc = unsafe {
            inkling_cuda_run_kernel_bench(
                warmup_iters,
                bench_iters,
                if include_1m_kv_test { 1 } else { 0 },
                &mut report,
            )
        };
        if rc != 0 {
            return Err(CudaError::Runtime(rc));
        }
        Ok(report)
    }
    #[cfg(not(has_cuda_sm121))]
    {
        let _ = (warmup_iters, bench_iters, include_1m_kv_test);
        Err(CudaError::NotAvailable)
    }
}
