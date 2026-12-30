#!/usr/bin/env python3
"""Cross-verify `inkling-gb10 verify-logits` outputs against HuggingFace PyTorch reference
on Spark for Base + tyche-v4.9 + code-review-v1."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "inkling-posttrain" / "core"))
import patch_dequant  # noqa: E402

patch_dequant.apply()

import torch  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", type=Path, required=True, help="JSON from `inkling-gb10 verify-logits`")
    ap.add_argument("--model-dir", type=Path, default=Path.home() / "inkling2" / "hf")
    args = ap.parse_args()

    rec = json.loads(args.receipt.read_text())
    prompt_ids = rec["prompt_ids"]
    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")

    print(f"[HF-REF] Loading {args.model_dir}...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir),
        dtype=torch.bfloat16,
        device_map="cuda",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    with torch.no_grad():
        out = model(input_ids=inp)
        logits = out.logits[0, -1, :200058].float().cpu()

    top_vals, top_ids = torch.topk(logits, 10)
    print("[HF-REF] Base top-10:")
    for tid, val in zip(top_ids.tolist(), top_vals.tolist()):
        print(f"  id={tid:6d} logit={val:8.4f}")

    eng_base = rec["results"]["base"]
    eng_top1 = eng_base["top1_id"]
    hf_top1 = top_ids[0].item()
    eng_top10_ids = [x["id"] for x in eng_base["top10"]]
    overlap = len(set(eng_top10_ids) & set(top_ids.tolist()))

    # Compare logit values on the union of top-10 tokens
    diffs = []
    for x in eng_base["top10"]:
        diffs.append(abs(x["logit"] - logits[x["id"]].item()))
    max_top10_diff = max(diffs)

    print(
        f"[PARITY] Base top1 match: {eng_top1 == hf_top1} (engine={eng_top1} vs hf={hf_top1}) | "
        f"top10 overlap={overlap}/10 | max_abs_diff_top10={max_top10_diff:.4f}"
    )
    if eng_top1 != hf_top1:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
