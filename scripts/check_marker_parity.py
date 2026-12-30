#!/usr/bin/env python3
"""Cross-language byte-for-byte parity test between Rust `inkling-gb10 render-template`
and canonical `~/Repos/inkling-posttrain/core/validate_markers.py`."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

VALIDATE_DIR = Path.home() / "Repos" / "inkling-posttrain" / "core"
sys.path.insert(0, str(VALIDATE_DIR))
import validate_markers as vm  # noqa: E402


TEST_CASES = [
    {
        "name": "multi_turn_thinking_and_nested_tool_call_high",
        "reasoning_effort": "high",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Edit a file with exact replacements",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "edits": {"type": "array"},
                        },
                        "required": ["path", "edits"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "You are Tyche-1, an astrophysics research agent."},
            {"role": "user", "content": "Inspect candidate KBO parallax fit and patch the script."},
            {
                "role": "assistant",
                "reasoning_content": "Let's sort the nested edit keys deterministically before patching.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "function": {
                            "name": "edit_file",
                            "arguments": {
                                "path": "fit.py",
                                "edits": [{"oldText": "x=1", "newText": "x=2", "aKey": True}],
                            },
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc",
                "content": "{\"ok\": true}",
            },
            {
                "role": "assistant",
                "reasoning_content": "Patch succeeded; report final fit.",
                "content": "Updated fit.py cleanly.",
            },
        ],
    },
]

# Also test all 6 reasoning effort levels
for level in ("none", "minimal", "low", "medium", "high", "xhigh"):
    TEST_CASES.append(
        {
            "name": f"effort_{level}",
            "reasoning_effort": level,
            "tools": None,
            "messages": [
                {"role": "user", "content": f"Compute 19 * 23 at effort={level}."},
                {"role": "assistant", "content": "437"},
            ],
        }
    )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bin_path = repo_root / "target" / "debug" / "inkling-gb10"
    if not bin_path.exists():
        bin_path = repo_root / "target" / "release" / "inkling-gb10"
    if not bin_path.exists():
        raise SystemExit("Build inkling-gb10 first with `cargo build`")

    with tempfile.TemporaryDirectory() as td:
        for case in TEST_CASES:
            py_rendered = vm.render_inkling_engine_chat_template(
                case["messages"],
                tools=case["tools"],
                reasoning_effort=case["reasoning_effort"],
            )
            in_path = Path(td) / f"{case['name']}.json"
            in_path.write_text(json.dumps(case))
            py_bytes = py_rendered.encode("utf-8")
            rs_bytes = subprocess.check_output(
                [str(bin_path), "render-template", "--input-json", str(in_path)],
            )
            if py_bytes != rs_bytes:
                first_diff = next(
                    (i for i, (a, b) in enumerate(zip(py_bytes, rs_bytes)) if a != b),
                    min(len(py_bytes), len(rs_bytes)),
                )
                print(
                    f"[FAIL] {case['name']} mismatch at byte {first_diff} "
                    f"(py={len(py_bytes)}B rs={len(rs_bytes)}B)!"
                )
                print("  PY:", repr(py_bytes))
                print("  RS:", repr(rs_bytes))
                raise SystemExit(1)

            rs_rendered = rs_bytes.decode("utf-8")
            asst_turns = sum(1 for m in case["messages"] if m.get("role") == "assistant")
            errs = vm.validate_rendered_trajectory(rs_rendered, expected_assistant_turns=asst_turns)
            if errs:
                print(f"[FAIL] {case['name']} marker validation errors: {errs}")
                raise SystemExit(1)
            print(f"  [PASS] {case['name']} ({len(rs_bytes)} bytes exact parity)")

    print(f"[DONE] All {len(TEST_CASES)} Inkling-2-Mini chat template & marker parity cases PASSED byte-for-byte.")


if __name__ == "__main__":
    main()
