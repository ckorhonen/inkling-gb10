#!/usr/bin/env python3
"""Verify Inkling-2-Mini chat template & control-marker rendering from `inkling-gb10 render-template`.

Optionally cross-checks byte-for-byte against an external `validate_markers.py` when
`INKLING_VALIDATE_MARKERS_DIR` is set.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

VALIDATE_DIR = os.environ.get("INKLING_VALIDATE_MARKERS_DIR", "").strip()
vm = None
if VALIDATE_DIR and Path(VALIDATE_DIR).is_dir():
    sys.path.insert(0, VALIDATE_DIR)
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
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Inspect the script and patch the bug."},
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
                "reasoning_content": "Patch succeeded; report the result.",
                "content": "Updated fit.py cleanly.",
            },
        ],
    },
]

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


def check_markers(rendered: str, expected_asst: int, name: str) -> None:
    starts = (
        rendered.count("<|message_system|>")
        + rendered.count("<|message_user|>")
        + rendered.count("<|message_model|>")
        + rendered.count("<|message_tool|>")
        + rendered.count("<|message_tool_response|>")
    )
    ends = rendered.count("<|end_message|>")
    assert rendered.count("<|message_model|>") >= expected_asst, f"{name}: too few <|message_model|> markers"
    assert ends == starts, f"{name}: unbalanced messages (starts={starts}, ends={ends})"
    assert rendered.endswith("<|content_model_end_sampling|>"), f"{name}: missing end_sampling marker"
    assert "<|content_thinking|><|content_thinking|>" not in rendered, f"{name}: nested thinking marker"
    if vm is not None:
        errs = vm.validate_rendered_trajectory(rendered, expected_assistant_turns=expected_asst)
        if errs:
            raise SystemExit(f"[FAIL] {name} marker validation errors: {errs}")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bin_path = repo_root / "target" / "debug" / "inkling-gb10"
    if not bin_path.exists():
        bin_path = repo_root / "target" / "release" / "inkling-gb10"
    if not bin_path.exists():
        raise SystemExit("Build inkling-gb10 first with `cargo build`")

    with tempfile.TemporaryDirectory() as td:
        for case in TEST_CASES:
            in_path = Path(td) / f"{case['name']}.json"
            in_path.write_text(json.dumps(case))
            rs_rendered = subprocess.check_output(
                [str(bin_path), "render-template", "--input-json", str(in_path)],
                text=True,
            )
            asst_turns = sum(1 for m in case["messages"] if m.get("role") == "assistant")
            check_markers(rs_rendered, asst_turns, case["name"])
            if vm is not None:
                py_rendered = vm.render_inkling_engine_chat_template(
                    case["messages"],
                    tools=case["tools"],
                    reasoning_effort=case["reasoning_effort"],
                )
                if py_rendered != rs_rendered:
                    print(f"[FAIL] {case['name']} mismatch!")
                    print("  PY:", repr(py_rendered))
                    print("  RS:", repr(rs_rendered))
                    raise SystemExit(1)
                print(f"  [PASS] {case['name']} ({len(rs_rendered)} bytes exact parity vs validate_markers.py)")
            else:
                print(f"  [PASS] {case['name']} ({len(rs_rendered)} bytes self-check)")

    print(f"[DONE] All {len(TEST_CASES)} Inkling-2-Mini chat template & marker cases PASSED.")


if __name__ == "__main__":
    main()
