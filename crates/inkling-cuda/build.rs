use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<PathBuf> {
    let candidates = [
        env::var("NVCC").ok().map(PathBuf::from),
        Some(PathBuf::from("/usr/local/cuda-13.0/bin/nvcc")),
        Some(PathBuf::from("/usr/local/cuda/bin/nvcc")),
        Some(PathBuf::from("nvcc")),
    ];
    for c in candidates.into_iter().flatten() {
        if Command::new(&c).arg("--version").output().is_ok() {
            return Some(c);
        }
    }
    None
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_cuda_sm121)");
    println!("cargo:rerun-if-env-changed=INKLING_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=NVCC");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let kernels_dir = manifest_dir.join("../../kernels/sm121");
    let cu_files = [
        "nvfp4_moe_gemv.cu",
        "dense_proj_gemv.cu",
        "multi_lora_sgmv.cu",
        "attention_rel_swa.cu",
        "inkling_batch_verify.cu",
        "dflash2_drafter.cu",
        "inkling_prefill.cu",
        "inkling_vision.cu",
        "inkling_runtime.cu",
        "bench_sm121.cu",
    ];

    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_sm121.h").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_l2.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_pico12_kv12.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_scalepal4.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_exppal3.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_prefill.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_vision.cuh").display());
    for f in &cu_files {
        println!("cargo:rerun-if-changed={}", kernels_dir.join(f).display());
    }

    let Some(nvcc) = find_nvcc() else {
        println!("cargo:warning=nvcc not found; building inkling-cuda without sm_121a GPU kernels (host verification mode)");
        return;
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("INKLING_CUDA_ARCH").unwrap_or_else(|_| "sm_121a".to_string());

    let mut objs = Vec::new();
    for f in &cu_files {
        let src = kernels_dir.join(f);
        let obj = out_dir.join(format!("{}.o", f.trim_end_matches(".cu")));
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "--use_fast_math",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-lineinfo",
                "-gencode",
                &format!("arch=compute_{},code={}", arch.trim_start_matches("sm_"), arch),
                "-I",
                kernels_dir.to_str().unwrap(),
                "-c",
                src.to_str().unwrap(),
                "-o",
                obj.to_str().unwrap(),
            ])
            .status()
            .expect("failed to execute nvcc");
        assert!(status.success(), "nvcc failed compiling {}", src.display());
        objs.push(obj);
    }

    let lib_path = out_dir.join("libinkling_sm121.a");
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_path);
    for o in &objs {
        ar.arg(o);
    }
    assert!(ar.status().expect("ar failed").success(), "ar failed");

    println!("cargo:rustc-cfg=has_cuda_sm121");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=inkling_sm121");

    // Link CUDA runtime & C++ stdlib
    for cuda_lib in ["/usr/local/cuda-13.0/lib64", "/usr/local/cuda/lib64"] {
        if Path::new(cuda_lib).exists() {
            println!("cargo:rustc-link-search=native={}", cuda_lib);
            break;
        }
    }
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=stdc++");
}
