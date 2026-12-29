#!/usr/bin/env python3
"""Convert an Inkling-2-Mini 264-module ToggleLoRALinear .pt checkpoint into a zero-copy .ilora safetensors bundle."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", type=Path, required=True, help="Input PyTorch lora_weights.pt")
    ap.add_argument("--out", type=Path, required=True, help="Output .ilora safetensors bundle")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ckpt = torch.load(str(args.pt), map_location="cpu", weights_only=False)
    raw_meta = ckpt.get("meta") or {}
    mods = ckpt.get("modules", ckpt)

    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, str] = {
        "run_id": str(raw_meta.get("run_id", args.pt.stem)),
        "rank": str(raw_meta.get("rank", 64)),
        "alpha": str(raw_meta.get("alpha", 128.0)),
        "ctrl_alpha": "32.0",
        "num_modules": str(len(mods)),
    }

    for k, v in sorted(mods.items()):
        a = v["lora_A"].detach().to(torch.bfloat16).contiguous()
        b = v["lora_B"].detach().to(torch.bfloat16).contiguous()
        tensors[f"{k}.lora_A"] = a
        tensors[f"{k}.lora_B"] = b
        if "alpha" in v:
            meta[f"alpha:{k}"] = str(float(v["alpha"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out), metadata=meta)
    dt = time.perf_counter() - t0
    sz_mib = args.out.stat().st_size / (1024 * 1024)
    print(f"[OK] Converted {len(mods)} ToggleLoRA modules -> {args.out} ({sz_mib:.2f} MiB) in {dt:.2f}s")


if __name__ == "__main__":
    main()
