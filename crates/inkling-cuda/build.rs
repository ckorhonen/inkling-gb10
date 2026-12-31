use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<(PathBuf, String)> {
    let candidates = [
        env::var("NVCC").ok().map(PathBuf::from),
        Some(PathBuf::from("/usr/local/cuda-13.0/bin/nvcc")),
        Some(PathBuf::from("/usr/local/cuda/bin/nvcc")),
    ];
    let path = env::var_os("PATH").unwrap_or_default();
    let on_path = env::split_paths(&path).map(|p| p.join("nvcc"));
    for c in candidates.into_iter().flatten().chain(on_path) {
        if let Ok(output) = Command::new(&c).arg("--version").output() {
            if output.status.success() {
                return Some((c, String::from_utf8_lossy(&output.stdout).trim().to_string()));
            }
        }
    }
    None
}

fn cuda_release(nvcc_ver: &str) -> Option<(u32, u32)> {
    // "Cuda compilation tools, release 13.0, V13.0.88"
    let mut parts = nvcc_ver.split_once("release ")?.1.split([',', '.']);
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_cuda_sm121)");
    println!("cargo:rerun-if-env-changed=INKLING_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=INKLING_L2_HINTS");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=PATH");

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
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_head_score.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_prefill.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("pf_wgemm_w13.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_pf_fused_nvfp4_quant.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("pf_swa_tc_bias.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_gate_fused_ctrl.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_pf_swa_direct.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("sector_moe_tr32.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("sector_moe_mxfp8_tr32.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_sector_moe.cuh").display());
    println!("cargo:rerun-if-changed={}", kernels_dir.join("inkling_vision.cuh").display());
    for f in &cu_files {
        println!("cargo:rerun-if-changed={}", kernels_dir.join(f).display());
    }

    let Some((nvcc, nvcc_ver)) = find_nvcc() else {
        println!("cargo:warning=nvcc not found; building inkling-cuda without sm_121a GPU kernels (host verification mode)");
        return;
    };
    println!("cargo:rerun-if-changed={}", nvcc.display());

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("INKLING_CUDA_ARCH").unwrap_or_else(|_| "sm_121a".to_string());
    let l2_hints = match env::var("INKLING_L2_HINTS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        Err(env::VarError::NotPresent) => match cuda_release(&nvcc_ver) {
            Some(version) => version >= (13, 4),
            None => {
                println!("cargo:warning=unknown nvcc release, disabling L2 hints");
                false
            }
        },
        _ => panic!("INKLING_L2_HINTS must be 0 or 1"),
    };
    let l2_flag = format!("-DINKLING_L2_HINTS={}", u8::from(l2_hints));
    let flags_sig = format!(
        "arch={arch}\nnvcc={nvcc}\nver={nvcc_ver}\nflags=-O3 --use_fast_math -std=c++17 -Xcompiler -fPIC -lineinfo {l2_flag}\n",
        nvcc = nvcc.display()
    );
    let arch_stamp = out_dir.join(".build_fingerprint");
    let prev_fp = std::fs::read_to_string(&arch_stamp).unwrap_or_default();
    let force_all = prev_fp != flags_sig;
    let headers = [
        "inkling_sm121.h",
        "inkling_l2.cuh",
        "inkling_pico12_kv12.cuh",
        "inkling_scalepal4.cuh",
        "inkling_exppal3.cuh",
        "inkling_head_score.cuh",
        "inkling_prefill.cuh",
        "pf_wgemm_w13.cuh",
        "inkling_pf_fused_nvfp4_quant.cuh",
        "pf_swa_tc_bias.cuh",
        "inkling_gate_fused_ctrl.cuh",
        "inkling_pf_swa_direct.cuh",
        "sector_moe_tr32.cuh",
        "sector_moe_mxfp8_tr32.cuh",
        "inkling_sector_moe.cuh",
        "inkling_vision.cuh",
    ];
    let latest_hdr_mtime = headers
        .iter()
        .filter_map(|h| std::fs::metadata(kernels_dir.join(h)).ok()?.modified().ok())
        .max();

    let objs: Vec<PathBuf> = cu_files
        .iter()
        .map(|f| out_dir.join(format!("{}.o", f.trim_end_matches(".cu"))))
        .collect();
    let to_build: Vec<(&str, PathBuf)> = cu_files
        .iter()
        .zip(objs.iter())
        .filter(|(f, obj)| {
            if force_all || !obj.exists() {
                return true;
            }
            let obj_m = std::fs::metadata(obj).ok().and_then(|m| m.modified().ok());
            let src_m = std::fs::metadata(kernels_dir.join(f)).ok().and_then(|m| m.modified().ok());
            match (obj_m, src_m) {
                (Some(om), Some(sm)) => sm > om || latest_hdr_mtime.map_or(false, |hm| hm > om),
                _ => true,
            }
        })
        .map(|(&f, obj)| (f, obj.clone()))
        .collect();

    if !to_build.is_empty() {
        // Invalidate fingerprint BEFORE compiling so a failed A->B->A arch switch cannot poison cache.
        if let Err(e) = std::fs::remove_file(&arch_stamp) {
            if e.kind() != std::io::ErrorKind::NotFound {
                panic!("failed to remove stale arch stamp {:?}: {}", arch_stamp, e);
            }
        }
        let gencode = format!("arch=compute_{},code={}", arch.trim_start_matches("sm_"), arch);
        let max_jobs = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let pid = std::process::id();
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(max_jobs.min(to_build.len()));
            for _ in 0..max_jobs.min(to_build.len()) {
                let nvcc = &nvcc;
                let kernels_dir = &kernels_dir;
                let gencode = &gencode;
                let l2_flag = &l2_flag;
                let to_build = &to_build;
                let next_idx = &next_idx;
                handles.push(s.spawn(move || loop {
                    let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= to_build.len() {
                        break;
                    }
                    let (f, obj) = &to_build[i];
                    let src = kernels_dir.join(f);
                    let tmp_obj = obj.with_extension(format!("o.tmp.{pid}.{i}"));
                    let status = Command::new(nvcc)
                        .args([
                            "-O3",
                            "--use_fast_math",
                            "-std=c++17",
                            "-Xcompiler",
                            "-fPIC",
                            "-lineinfo",
                            l2_flag,
                            "-gencode",
                            gencode,
                            "-I",
                            kernels_dir.to_str().unwrap(),
                            "-c",
                            src.to_str().unwrap(),
                            "-o",
                            tmp_obj.to_str().unwrap(),
                        ])
                        .status()
                        .expect("failed to execute nvcc");
                    if !status.success() {
                        let _ = std::fs::remove_file(&tmp_obj);
                        panic!("nvcc failed compiling {}", src.display());
                    }
                    std::fs::rename(&tmp_obj, obj).expect("failed to atomically rename object file");
                }));
            }
            for h in handles {
                h.join().expect("nvcc thread panicked");
            }
        });
        std::fs::write(&arch_stamp, &flags_sig).expect("failed to write CUDA build fingerprint");
    }

    let lib_path = out_dir.join("libinkling_sm121.a");
    let lib_tmp = out_dir.join(format!("libinkling_sm121.a.tmp.{}", std::process::id()));
    if let Err(e) = std::fs::remove_file(&lib_tmp) {
        if e.kind() != std::io::ErrorKind::NotFound {
            panic!("failed to remove stale archive temp {:?}: {}", lib_tmp, e);
        }
    }
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_tmp);
    for o in &objs {
        ar.arg(o);
    }
    if !ar.status().expect("ar failed").success() {
        if let Err(e) = std::fs::remove_file(&lib_tmp) {
            if e.kind() != std::io::ErrorKind::NotFound {
                eprintln!("warning: failed to remove failed archive temp {:?}: {}", lib_tmp, e);
            }
        }
        panic!("ar failed");
    }
    std::fs::rename(&lib_tmp, &lib_path).expect("failed to atomically rename libinkling_sm121.a");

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
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=stdc++");
}
