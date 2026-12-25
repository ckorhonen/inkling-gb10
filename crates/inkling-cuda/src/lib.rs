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
extern "C" {
    fn inkling_cuda_get_gpu_info(out_info: *mut InklingGpuInfo) -> i32;
    fn inkling_cuda_run_kernel_bench(
        warmup_iters: i32,
        bench_iters: i32,
        include_1m_kv_test: i32,
        out_report: *mut InklingKernelBenchReport,
    ) -> i32;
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
