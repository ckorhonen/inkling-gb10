#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== 1. Cargo Test (Unit + Property + Embedded Z3 SMT Proof Suite) ==="
cargo test --workspace

echo "=== 2. Export & Verify Standalone SMT-LIB2 Proofs via Z3 ==="
cargo run -q --bin inkling-gb10 -- verify-smt --out-dir verification/smt
proved=0
total=0
queries=0
for f in verification/smt/*.smt2; do
  total=$((total + 1))
  res="$(z3 "$f")"
  non_empty="$(printf '%s\n' "$res" | sed '/^[[:space:]]*$/d')"
  q_count="$(printf '%s\n' "$non_empty" | wc -l | tr -d ' ')"
  bad_lines="$(printf '%s\n' "$non_empty" | grep -vx 'unsat' || true)"
  echo "  [z3] $(basename "$f") -> ${q_count}q ($(printf '%s' "$non_empty" | tr '\n' ' ' | sed 's/[[:space:]]*$//'))"
  if [[ -z "$non_empty" || -n "$bad_lines" ]]; then
    echo "ERROR: Z3 proof failed for $f (got: $res)" >&2
    exit 1
  fi
  proved=$((proved + 1))
  queries=$((queries + q_count))
done
echo "  Verified ${proved}/${total} standalone Z3 SMT-LIB2 files (${queries} direct unsat queries QED)."
if [[ "$total" -lt 25 ]]; then
  echo "ERROR: expected at least 25 SMT theorems, found $total" >&2
  exit 1
fi

echo "=== 3. Byte-for-Byte Inkling-2-Mini Marker & Chat Template Parity ==="
python3 scripts/check_marker_parity.py

if command -v cargo-kani >/dev/null 2>&1; then
  echo "=== 4. Kani Bounded Model Checking ==="
  cargo kani -p inkling-core
else
  echo "=== 4. [SKIP] cargo-kani not installed locally (kani_proofs.rs is cfg(kani)-gated and NOT compiled or checked by ordinary cargo test) ==="
fi

echo "=== ALL FORMAL VERIFICATION CHECKS PASSED ==="
