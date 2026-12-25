// Shared L2 cache streaming helpers for NVIDIA Blackwell GB10 (sm_121a)
//
// GB10 has a 24 MiB L2 cache. Large once-per-step streams (MoE weights, lm_head scans,
// long-context Global Attention KV tiles) should use L1::no_allocate + L2::evict_first
// so shared activations, router metadata, norms, and SWA rings stay hot in L2.
//
// Guarded by __CUDA_ARCH__ >= 800 and INKLING_L2_HINTS (default 1).
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#ifndef INKLING_L2_HINTS
#define INKLING_L2_HINTS 1
#endif

namespace inkling {

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
#if INKLING_L2_HINTS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    unsigned long long pol = 0;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return static_cast<uint64_t>(pol);
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ uint4 ld_stream_evict_first_u4(const void* ptr, uint64_t pol) {
#if INKLING_L2_HINTS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr), "l"(pol));
    return r;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr));
    return r;
#else
    return __ldg(static_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ uint2 ld_stream_evict_first_u2(const void* ptr, uint64_t pol) {
#if INKLING_L2_HINTS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
        : "=r"(r.x), "=r"(r.y)
        : "l"(ptr), "l"(pol));
    return r;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint2 r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
        : "=r"(r.x), "=r"(r.y)
        : "l"(ptr));
    return r;
#else
    return __ldg(static_cast<const uint2*>(ptr));
#endif
}

__device__ __forceinline__ uint32_t ld_stream_evict_first_u32(const void* ptr, uint64_t pol) {
#if INKLING_L2_HINTS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(r)
        : "l"(ptr), "l"(pol));
    return r;
#else
    return __ldg(static_cast<const uint32_t*>(ptr));
#endif
}

__device__ __forceinline__ void prefetch_l2_evict_last(const void* ptr) {
#if INKLING_L2_HINTS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(ptr));
#else
    (void)ptr;
#endif
}

} // namespace inkling
