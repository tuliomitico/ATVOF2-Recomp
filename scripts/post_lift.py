#!/usr/bin/env python3
"""Idempotent post-lift hook injector for PS2Recomp generated C++ sources."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

INCLUDE_GUARD = "/* POST_LIFT_HOOK:INCLUDE */"
INCLUDE_LINE = f'{INCLUDE_GUARD}\n#include "enhancement_hooks.hpp"'

HOOK_SPECS = [
    {
        "file": "sub_00152360_0x152360.cpp",
        "label": "    ctx->pc = 0x152360u;",
        "marker": "/* POST_LIFT_HOOK:WIDESCREEN_HOR_PLUS */",
        "call": "    atv2_hook_widescreen_projection(ctx);",
    },
    {
        "file": "sub_0011A9B0_0x11a9b0.cpp",
        "label": "label_11a9b0:",
        "marker": "/* POST_LIFT_HOOK:SUBTICK_CAMERA */",
        "call": "    atv2_hook_subtick_render_snapshot(1u, ctx, rdram);",
    },
    {
        "file": "sub_001E5260_0x1e5260.cpp",
        "label": "label_1e5260:",
        "marker": "/* POST_LIFT_HOOK:SUBTICK_VEHICLE */",
        "call": "    atv2_hook_subtick_render_snapshot(2u, ctx, rdram);",
    },
]


def apply_hooks_to_text(text: str, spec: dict[str, str]) -> str:
    broken = (
        "    // 0x152360:\n"
        "    /* POST_LIFT_HOOK:WIDESCREEN_HOR_PLUS */\n"
        "    atv2_hook_widescreen_projection(ctx); "
    )
    if broken in text:
        text = text.replace(
            broken,
            "    /* POST_LIFT_HOOK:WIDESCREEN_HOR_PLUS */\n"
            "    atv2_hook_widescreen_projection(ctx);\n"
            "    // 0x152360: ",
            1,
        )

    if INCLUDE_GUARD not in text:
        anchor = '#include "ps2_stubs.h"'
        if anchor not in text:
            raise RuntimeError(f"Anchor {anchor!r} not found in {spec['file']}")
        text = text.replace(anchor, f"{anchor}\n{INCLUDE_LINE}", 1)

    marker = spec["marker"]
    if marker not in text:
        label = spec["label"]
        if label not in text:
            raise RuntimeError(f"Label {label!r} not found in {spec['file']}")
        injected = f"{label}\n    {marker}\n{spec['call']}"
        text = text.replace(label, injected, 1)
    return text


def hash_tree(gen_dir: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for spec in HOOK_SPECS:
        p = gen_dir / spec["file"]
        digests[spec["file"]] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digests


def apply_all(gen_dir: Path) -> None:
    for spec in HOOK_SPECS:
        p = gen_dir / spec["file"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing generated file: {p}")
        original = p.read_text(encoding="utf-8")
        updated = apply_hooks_to_text(original, spec)
        if updated != original:
            p.write_text(updated, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply idempotent post-lift hooks")
    ap.add_argument("generated_dir", type=Path)
    ap.add_argument("--check-idempotent", action="store_true")
    args = ap.parse_args()

    apply_all(args.generated_dir)
    if args.check_idempotent:
        before = hash_tree(args.generated_dir)
        apply_all(args.generated_dir)
        after = hash_tree(args.generated_dir)
        if before != after:
            print("post_lift.py is NOT idempotent!", file=sys.stderr)
            return 1
        print(
            f"post_lift.py idempotency OK ({len(after)} hooked files verified)"
        )
    else:
        print(
            f"post_lift.py applied {len(HOOK_SPECS)} hooks in {args.generated_dir}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
