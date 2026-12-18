#!/usr/bin/env python3
"""Unicorn single-instruction + FPU conformance fuzzer for MIPS III / R5900.

Run: ``python tools/isa_fuzzer/fuzzer.py`` (prints a JSON report, exit 0 only
with zero mismatches). Sections live in ``fuzz_integer`` / ``fuzz_fpu``.
"""

from __future__ import annotations

import json
import sys

from fuzz_fpu import fuzz_ieee_single, fuzz_r5900_cop1
from fuzz_integer import (
    fuzz_add_sub,
    fuzz_compare_logic_immediate,
    fuzz_loads,
    fuzz_mul_div,
    fuzz_shifts,
    make_operand_pairs,
)
from fuzz_support import FuzzContext, SplitMix64, make_uc
from shim_binding import ensure_shim_built


def run_fuzzer() -> dict:
    ctx = FuzzContext(lib=ensure_shim_built(), uc=make_uc(), rng=SplitMix64())
    pairs32, pairs64 = make_operand_pairs(ctx)
    fuzz_add_sub(ctx, pairs32, pairs64)
    fuzz_compare_logic_immediate(ctx, pairs64)
    fuzz_shifts(ctx)
    fuzz_mul_div(ctx, pairs32, pairs64)
    fuzz_loads(ctx)
    fuzz_ieee_single(ctx)
    fuzz_r5900_cop1(ctx)
    return {
        "checks": ctx.checks,
        "mismatches": len(ctx.mismatches),
        "sample_mismatches": ctx.mismatches,
    }


if __name__ == "__main__":
    report = run_fuzzer()
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["mismatches"] == 0 else 1)
