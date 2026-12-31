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
  base="$(basename "$f")"
  res="$(z3 -T:180 "$f")"
  non_empty="$(printf '%s\n' "$res" | sed '/^[[:space:]]*$/d')"
  q_count="$(printf '%s\n' "$non_empty" | wc -l | tr -d ' ')"
  actual="$(printf '%s' "$non_empty" | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
  case "$base" in
    27_ms_shared16_allocator.smt2) expected="unsat sat unsat" ;;
    30_kv12s_overflow_fail_closed.smt2) expected="unsat sat" ;;
    31_softcap_tie_collapse_and_cert_head.smt2) expected="sat unsat" ;;
    32_fouroversix_1536_scale_bounds.smt2) expected="unsat sat" ;;
    33_bank_capacity_and_shared16_guard_bugs.smt2) expected="sat sat unsat unsat" ;;
    *) expected="" ;;
  esac
  echo "  [z3] ${base} -> ${q_count}q (${actual})"
  if [[ -n "$expected" ]]; then
    if [[ "$actual" != "$expected" ]]; then
      echo "ERROR: Z3 proof mismatch for $f (expected: '$expected', got: '$actual')" >&2
      exit 1
    fi
  else
    bad_lines="$(printf '%s\n' "$non_empty" | grep -vx 'unsat' || true)"
    if [[ -z "$non_empty" || -n "$bad_lines" ]]; then
      echo "ERROR: Z3 proof failed for $f (got: $res)" >&2
      exit 1
    fi
  fi
  proved=$((proved + 1))
  queries=$((queries + q_count))
done
echo "  Verified ${proved}/${total} standalone Z3 SMT-LIB2 files (${queries} queries QED)."
if [[ "$total" -lt 43 ]]; then
  echo "ERROR: expected at least 43 SMT theorems, found $total" >&2
  exit 1
fi

if [[ -d verification/smt_sat ]]; then
  sat_ok=0
  sat_tot=0
  for sf in verification/smt_sat/*_sat.smt2; do
    [[ -f "$sf" ]] || continue
    sat_tot=$((sat_tot + 1))
    sres="$(z3 -T:30 "$sf" | sed '/^[[:space:]]*$/d' | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
    echo "  [z3-sat] $(basename "$sf") -> ${sres}"
    if [[ "$sres" != "sat" ]]; then
      echo "ERROR: Vacuous premise in $sf (expected 'sat', got: '$sres')" >&2
      exit 1
    fi
    sat_ok=$((sat_ok + 1))
  done
  echo "  Verified ${sat_ok}/${sat_tot} premise-satisfiability witness checks (non-vacuous)."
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
