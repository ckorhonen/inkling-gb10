# AGENTS.md

These are repository-specific engineering conventions for human and automated contributors.

- Scope work to the public source tree. Do not import private development trees, artifacts, credentials, customer data, private infrastructure details, or model checkpoints.
- Keep behavior changes small and reviewable. Do not alter published release tags, binaries, SHA256SUMS, or historical benchmark records. New results belong to a new version or an explicitly labeled correction.
- Never infer full serving correctness from a codec proof: distinguish bit-exact storage, numerical parity, benchmark quality, and throughput. Preserve independent benchmark protocol, raw measurements, precision categories, checkpoint attribution, context and modality limits.
- Use the exact source commit, binary hash, target/draft checkpoints, config, GPU, CUDA/driver versions, warm/cold cache state, concurrency and workload for every performance claim. Include failures and regressions. Do not silently change the baseline or report unmeasured performance.
- Inspect the relevant Rust/CUDA implementation and CLI parsing before updating commands. Do not treat a README claim as test evidence.
- For code changes, run the smallest relevant tests first, then `cargo test --workspace` and `./verification/prove_all.sh` where the prerequisites and hardware are available. A successful host-only check is not a GB10 runtime verification. Report skipped checks, and state why. Kani is optional in the verification script.
- Use an isolated test process and avoid interrupting a serving workload. GPU runs, model downloads and system changes require an explicitly available test environment. Keep servers bound to loopback for local validation.
- Keep upstream attributions and existing licensing notices intact. If license metadata is inconsistent, raise it explicitly; do not silently relicense.
- Keep documentation examples aligned with source and release notes. Prefer public links, relative in-repo paths, and clear reproduction steps; avoid secrets, local paths and unsupported claims.
- Open focused PRs with scope, evidence, test results and limitations. Do not merge or publish releases merely because a benchmark or static check passes.
