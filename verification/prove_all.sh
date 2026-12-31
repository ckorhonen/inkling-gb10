#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"

# Keep generated files and solver output out of the checked-in proof suite.
work_dir="$(mktemp -d "${TMPDIR:-/tmp}/inkling-proofs.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT

normalize_output() {
  tr '\r\n\t' '   ' | sed -E 's/[[:space:]]+/ /g; s/^ //; s/ $//'
}

# Do not pipe Z3 through a formatter: preserve its exit status and stderr.
run_z3() {
  local file="$1" timeout="$2" status
  if z3 "-T:$timeout" "$file" >"$work_dir/stdout" 2>"$work_dir/stderr"; then
    :
  else
    status=$?
    echo "ERROR: Z3 exited $status for $file" >&2
    cat "$work_dir/stdout" "$work_dir/stderr" >&2
    exit 1
  fi
  if [[ -s "$work_dir/stderr" ]]; then
    echo "ERROR: Z3 wrote stderr for $file" >&2
    cat "$work_dir/stderr" >&2
    exit 1
  fi
  Z3_RESULT="$(normalize_output <"$work_dir/stdout")"
}

echo "=== 1. Cargo Test (Unit + Property + Embedded Z3 SMT Proof Suite) ==="
cargo test --workspace --locked

echo "=== 2. Export & Verify Standalone SMT-LIB2 Proofs via Z3 ==="
# Run each standalone proof directly with its timeout, including the slow theorem 08.
cargo run -q --locked --bin inkling-gb10 -- verify-smt --out-dir "$work_dir/exported" --export-only
cmp "$work_dir/exported/25_long_dp_and_route_prof.smt2" verification/smt/25_long_dp_and_route_prof.smt2
echo "  Exported theorem 25 matches the checked-in proof byte-for-byte."

# 60 theorem IDs, with four separate theorem-54 files: exactly 63 files.
# The fixed manifest checks coverage as well as exact ordered query signatures.
shopt -s nullglob
proof_files=(verification/smt/*.smt2)
if [[ "${#proof_files[@]}" -ne 63 ]]; then
  echo "ERROR: expected exactly 63 SMT files covering 01..60, found ${#proof_files[@]}" >&2
  exit 1
fi
proved=0
queries=0
while IFS='|' read -r base expected; do
  f="verification/smt/$base"
  if [[ ! -f "$f" ]]; then
    echo "ERROR: missing expected theorem $f" >&2
    exit 1
  fi
  timeout=180
  if [[ "$base" == 08_* ]]; then
    timeout=600
    echo "  [z3] $base starting (timeout ${timeout}s)"
  fi
  started=$SECONDS
  run_z3 "$f" "$timeout"
  elapsed=$((SECONDS - started))
  actual="$Z3_RESULT"
  echo "  [z3] $base -> $actual (${elapsed}s, timeout ${timeout}s)"
  if [[ "$actual" != "$expected" ]]; then
    echo "ERROR: Z3 proof mismatch for $f (expected '$expected', got '$actual')" >&2
    exit 1
  fi
  # Count only a signature that has already matched exactly.
  q_count="$(printf '%s\n' "$expected" | wc -w | tr -d '[:space:]')"
  queries=$((queries + q_count))
  proved=$((proved + 1))
done <<'THEOREMS'
01_unified_memory_budget_safety.smt2|unsat
02_loop_schedule_and_swa_ring_safety.smt2|unsat
03_multi_lora_tenant_isolation.smt2|unsat
04_marker_state_machine_soundness.smt2|unsat
05_certified_lm_head_argmax_soundness.smt2|unsat
06_pico12_kv12s_lossless_roundtrip.smt2|unsat
07_scalepal4_lossless_roundtrip.smt2|unsat
08_ddtree_sconv4_ancestor_soundness.smt2|unsat
09_prefix_cache_salt_swa_safety.smt2|unsat
10_multiseq_hetero_lora_isolation.smt2|unsat
11_stream_tool_roundtrip.smt2|unsat
12_moe_tile_partition_bijection.smt2|unsat
13_moe_ordered_reduction.smt2|unsat
14_prefill_swa_subtile_safety.smt2|unsat unsat
15_batched_spec_commit_isolation.smt2|unsat
16_multiseq_kv12s_accepted_only.smt2|unsat
17_drafter_seq_context_isolation.smt2|unsat
18_ragged_spec_sconv4_soundness.smt2|unsat
19_batched_dflash2_slot_isolation.smt2|unsat
20_kv12s_overflow_reserved_sink.smt2|unsat
21_scalepal4_transposed_bijection.smt2|unsat
22_kv12s_pipe_and_far_bias.smt2|unsat
23_dflash2_ring_wrap_mod.smt2|unsat
24_pf_fg_strip_partition.smt2|unsat
25_long_dp_and_route_prof.smt2|unsat
26_dflash2_v5_x_h_bounds.smt2|unsat
27_ms_shared16_allocator.smt2|unsat sat unsat
28_pf_ctrl_window_safety.smt2|unsat
29_pf_fa2_split_far_soundness.smt2|unsat unsat
30_kv12s_overflow_fail_closed.smt2|unsat
31_softcap_tie_collapse_and_cert_head.smt2|sat unsat
32_fouroversix_1536_scale_bounds.smt2|unsat sat
33_bank_capacity_and_shared16_guard_bugs.smt2|sat sat unsat unsat
34_recent256_stage2.smt2|unsat
35_clean_after_reset.smt2|unsat
36_hot_vocab_b4_smem.smt2|unsat
37_d5_batch32_bounds.smt2|unsat
38_nvfp4_g4_chunk_partition.smt2|unsat
39_nvfp4_g4_paired_decode.smt2|unsat
40_pf_ctrl_graph_binding_soundness.smt2|unsat
41_d5_trim_valid_prefix.smt2|unsat
42_cuda_build_cache_publication.smt2|unsat
43_nvfp4_ordered_fma_equivalence.smt2|unsat
44_multiseq_mr2_exact_order.smt2|unsat
45_sconv4_float4_res_alignment.smt2|unsat
46_dflash2_w4a4_tc_bounds.smt2|unsat
47_reasoning_effort_parse_contract.smt2|unsat
48_graph_meta_pack_and_c4_deadline.smt2|unsat
49_nvfp4_g68_partition.smt2|unsat
50_swa_sproj_reuse_exact.smt2|unsat
51_d5_fused_mlp_and_msgraph_key.smt2|unsat
52_d5_global_kv8_and_qkv_w4a4.smt2|unsat
53_d5_head_w4a4_and_recent_iso.smt2|unsat unsat unsat unsat
54_solo_cert_argmax_soundness.smt2|unsat
54_solo_cert_norm_hoist_bounds.smt2|unsat
54_solo_moe_group_partition.smt2|unsat
54_solo_swa_mr2_ownership.smt2|unsat
55_exppal3_lane_tail_roundtrip.smt2|unsat
56_softcap_safe_pruning_and_tiebreak.smt2|unsat unsat
57_bf11_mxscalepal2_roundtrip.smt2|unsat unsat unsat unsat unsat unsat unsat
58_ddtree_swa40_winning_path_commit.smt2|unsat
59_pf_fused_nvfp4_quant_barrier_discard.smt2|unsat
60_single_pass_8k_fuse_post_ckpt_safety.smt2|unsat
THEOREMS
if [[ "$proved" -ne 63 || "$queries" -ne 82 ]]; then
  echo "ERROR: expected exactly 63 theorem files and 82 query results, got $proved files/$queries queries" >&2
  exit 1
fi
echo "  Verified $proved/63 standalone SMT files (82 exact query results)."

# Every *_sat file is required. Most emit just 'sat'; five also emit fixed
# get-value results, compared exactly after whitespace normalization.
witness_files=(verification/smt_sat/*_sat.smt2)
if [[ "${#witness_files[@]}" -ne 39 ]]; then
  echo "ERROR: expected exactly 39 SMT witnesses, found ${#witness_files[@]}" >&2
  exit 1
fi
sat_ok=0
while IFS='|' read -r base expected; do
  sf="verification/smt_sat/$base"
  if [[ ! -f "$sf" ]]; then
    echo "ERROR: missing expected witness $sf" >&2
    exit 1
  fi
  run_z3 "$sf" 30
  echo "  [z3-sat] $base -> $Z3_RESULT"
  if [[ "$Z3_RESULT" != "$expected" ]]; then
    echo "ERROR: Z3 witness mismatch for $sf (expected '$expected', got '$Z3_RESULT')" >&2
    exit 1
  fi
  sat_ok=$((sat_ok + 1))
done <<'WITNESSES'
25_long_dp_and_route_prof_sat.smt2|sat
26_dflash2_v5_x_h_bounds_sat.smt2|sat
27_ms_shared16_allocator_sat.smt2|sat
28_pf_ctrl_window_safety_sat.smt2|sat
29_pf_fa2_split_far_soundness_sat.smt2|sat
30_kv12s_overflow_fail_closed_sat.smt2|sat ((k true) (d true) (h true) (cap 1) (escapes 16) (f 1) (logits true) (argmax true) (hostLogits false) (waits true) (lastError 0) (rc 0))
31_softcap_tie_collapse_and_cert_head_sat.smt2|sat
32_fouroversix_1536_scale_bounds_sat.smt2|sat
33_bank_capacity_and_shared16_guard_bugs_sat.smt2|sat
34_recent256_stage2_sat.smt2|sat
35_clean_after_reset_sat.smt2|sat
36_hot_vocab_b4_smem_sat.smt2|sat
37_d5_batch32_bounds_sat.smt2|sat
38_nvfp4_g4_chunk_partition_sat.smt2|sat
39_nvfp4_g4_paired_decode_sat.smt2|sat
40_pf_ctrl_graph_binding_soundness_sat.smt2|sat
41_d5_trim_valid_prefix_sat.smt2|sat
42_cuda_build_cache_publication_sat.smt2|sat
43_nvfp4_ordered_fma_equivalence_sat.smt2|sat
44_multiseq_mr2_exact_order_sat.smt2|sat
45_sconv4_float4_res_alignment_sat.smt2|sat
46_dflash2_w4a4_tc_bounds_sat.smt2|sat
47_reasoning_effort_parse_contract_sat.smt2|sat
48_graph_meta_pack_and_c4_deadline_sat.smt2|sat
49_nvfp4_g68_partition_sat.smt2|sat
50_swa_sproj_reuse_exact_sat.smt2|sat
51_d5_fused_mlp_and_msgraph_key_sat.smt2|sat
52_d5_global_kv8_and_qkv_w4a4_sat.smt2|sat
53_d5_head_w4a4_and_recent_iso_sat.smt2|sat
54_solo_cert_argmax_soundness_sat.smt2|sat ((x 1.0) (h 1.0) (l 1.0) (z 1.0) (i 0) (j 16))
54_solo_cert_norm_hoist_bounds_sat.smt2|sat ((m 6) (r 5) (w 11))
54_solo_moe_group_partition_sat.smt2|sat ((g 3) (t 2))
54_solo_swa_mr2_ownership_sat.smt2|sat ((m 5) (q 4))
55_exppal3_lane_tail_roundtrip_sat.smt2|sat
56_fp32_presaturation_division_collapse_sat.smt2|sat
56_softcap_safe_pruning_and_tiebreak_sat.smt2|sat
57_bf11_mxscalepal2_roundtrip_sat.smt2|sat
59_pf_fused_nvfp4_quant_barrier_discard_sat.smt2|sat
60_single_pass_8k_fuse_post_ckpt_safety_sat.smt2|sat
WITNESSES
if [[ "$sat_ok" -ne 39 ]]; then
  echo "ERROR: expected exactly 39 witness checks, got $sat_ok" >&2
  exit 1
fi
echo "  Verified $sat_ok/39 premise and counterexample witnesses."

echo "=== 3. Byte-for-Byte Inkling-2-Mini Marker & Chat Template Parity ==="
python3 scripts/check_marker_parity.py

if command -v cargo-kani >/dev/null 2>&1; then
  echo "=== 4. Kani Bounded Model Checking ==="
  cargo kani -p inkling-core
else
  echo "=== 4. [SKIP] cargo-kani not installed locally (kani_proofs.rs is cfg(kani)-gated and NOT compiled or checked by ordinary cargo test) ==="
fi

echo "=== ALL FORMAL VERIFICATION CHECKS PASSED ==="
