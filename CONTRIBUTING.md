# Contributing

Thanks for helping make Inkling-2-Mini efficient on GB10.

## Before opening a PR

1. Reproduce on a known release or commit; use a separate branch and a small, focused diff.
2. For Rust or CUDA changes, run the relevant tests and, when supported, `cargo test --workspace` and `./verification/prove_all.sh`. The verification script requires Cargo, Z3 and Python; Kani is optional. Record failures and skipped checks.
3. For a serving or kernel change, verify actual behavior on GB10 before claiming hardware or performance results. Avoid concurrent unrelated GPU work. Report any correctness, memory or performance regression.
4. Preserve upstream attributions, model licenses and the published release artifacts.

## Reproducible performance reports

Include:

- engine tag and commit, binary hash, target and drafter checkpoint revisions and optional hot-vocab digest;
- device, RAM, OS, CUDA/driver, boost/power settings and competing GPU workload;
- full launch arguments and relevant environment overrides;
- prompt/output lengths, concurrency, warm/cold cache, lane/protocol and raw measurements;
- relevant correctness checks, latency distributions, tokens per second, failures, and limitations;
- evidence of numerical/precision changes, rather than just checkpoint-file identity.

Link the original benchmark record. Do not rewrite historical data or mix numbers from different runs. When a test is unavailable, say so instead of marking it passed.

## Reporting issues

Use [GitHub Issues](https://github.com/ckorhonen/inkling-gb10/issues) for reproducible problems and feature requests. Strip credentials, private machine names/addresses, user prompts, and unreleased material from logs. Don't attach model weights or personal data.

For financial sponsorship or compute contributions, contact the maintainer through their [public GitHub profile](https://github.com/ckorhonen); this repository does not currently advertise a verified donation checkout.
