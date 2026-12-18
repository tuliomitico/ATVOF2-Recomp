"""Single-precision FPU and R5900-specific COP1 fuzz sections."""

from __future__ import annotations

import struct

from unicorn.mips_const import (
    UC_MIPS_REG_F0,
    UC_MIPS_REG_F2,
    UC_MIPS_REG_F4,
    UC_MIPS_REG_FCSR,
)

from fuzz_support import EDGE32, FuzzContext, enc_cop1, run_insn

FPU_EDGES = [
    0x00000000,  # +0.0
    0x80000000,  # -0.0
    0x00000001,  # smallest +denormal
    0x80000001,  # smallest -denormal
    0x007FFFFF,  # largest +denormal
    0x807FFFFF,  # largest -denormal
    0x00800000,  # FLT_MIN
    0x80800000,  # -FLT_MIN
    0x3F800000,  # 1.0
    0xBF800000,  # -1.0
    0x3FC00000,  # 1.5
    0x40200000,  # 2.5
    0x4B000000,  # 2^23
    0x4EFFFFFF,  # near INT32_MAX
    0x7F7FFFFF,  # FLT_MAX
    0xFF7FFFFF,  # -FLT_MAX
    0x7F800000,  # +Inf
    0xFF800000,  # -Inf
    0x7FC00000,  # qNaN
    0x7FBFFFFF,  # legacy qNaN
]
LOW32 = 0xFFFFFFFF


def _f4(ctx: FuzzContext) -> int:
    return ctx.uc.reg_read(UC_MIPS_REG_F4) & LOW32


def _fuzz_binary_and_compare(ctx: FuzzContext, a: int, b: int) -> None:
    lib, uc = ctx.lib, ctx.uc
    for name, funct, cfn in (
        ("ADD.S", 0x00, lib.c_ieee_fadd_s),
        ("SUB.S", 0x01, lib.c_ieee_fsub_s),
        ("MUL.S", 0x02, lib.c_ieee_fmul_s),
        ("DIV.S", 0x03, lib.c_ieee_fdiv_s),
    ):
        run_insn(
            uc,
            enc_cop1(16, 2, 0, 4, funct),
            {UC_MIPS_REG_F0: a, UC_MIPS_REG_F2: b},
        )
        ctx.check_eq(f"{name}(0x{a:08x},0x{b:08x})", _f4(ctx), cfn(a, b))
    for name, funct, cfn in (
        ("C.EQ.S", 0x32, lib.c_ieee_c_eq_s),
        ("C.LT.S", 0x3C, lib.c_ieee_c_lt_s),
        ("C.LE.S", 0x3E, lib.c_ieee_c_le_s),
    ):
        regs = {UC_MIPS_REG_F0: a, UC_MIPS_REG_F2: b, UC_MIPS_REG_FCSR: 0}
        run_insn(uc, enc_cop1(16, 2, 0, 0, funct), regs)
        got_cc = (uc.reg_read(UC_MIPS_REG_FCSR) >> 23) & 1
        ctx.check_eq(f"{name}(0x{a:08x},0x{b:08x})", got_cc, int(cfn(a, b)))


def _fuzz_unary(ctx: FuzzContext, a: int) -> None:
    lib, uc = ctx.lib, ctx.uc
    for name, funct, cfn in (
        ("SQRT.S", 0x04, lib.c_ieee_fsqrt_s),
        ("ABS.S", 0x05, lib.c_ieee_fabs_s),
        ("NEG.S", 0x07, lib.c_ieee_fneg_s),
    ):
        run_insn(uc, enc_cop1(16, 0, 0, 4, funct), {UC_MIPS_REG_F0: a})
        ctx.check_eq(f"{name}(0x{a:08x})", _f4(ctx), cfn(a))
    # CVT.W.S is only compared for finite, in-range inputs.
    fa = struct.unpack("<f", struct.pack("<I", a))[0]
    if (a & 0x7F800000) != 0x7F800000 and -2147483520.0 <= fa <= 2147483520.0:
        run_insn(
            uc,
            enc_cop1(16, 0, 0, 4, 0x24),
            {UC_MIPS_REG_F0: a, UC_MIPS_REG_FCSR: 0},
        )
        ctx.check_eq(f"CVT.W.S(0x{a:08x})", _f4(ctx), lib.c_ieee_cvt_w_s(a))


def fuzz_ieee_single(ctx: FuzzContext) -> None:
    """IEEE-754 single precision vs. Unicorn (+/-0, denormals, Inf, NaN)."""
    pairs = [(a, b) for a in FPU_EDGES for b in FPU_EDGES]
    for _ in range(300):
        pairs.append((ctx.rng.next_u32(), ctx.rng.next_u32()))
    ctx.uc.reg_write(UC_MIPS_REG_FCSR, 0)
    for a, b in pairs:
        _fuzz_binary_and_compare(ctx, a, b)
    for a in FPU_EDGES + [ctx.rng.next_u32() for _ in range(200)]:
        _fuzz_unary(ctx, a)
    for w in EDGE32 + [ctx.rng.next_u32() for _ in range(100)]:
        run_insn(ctx.uc, enc_cop1(20, 0, 0, 4, 0x20), {UC_MIPS_REG_F0: w})
        ctx.check_eq(f"CVT.S.W(0x{w:08x})", _f4(ctx), ctx.lib.c_ieee_cvt_s_w(w))


def fuzz_r5900_cop1(ctx: FuzzContext) -> None:
    """R5900 FTZ, exponent-255 and overflow-clamp (+-0x7FFFFFFF) semantics."""
    lib, eq = ctx.lib, ctx.check_eq
    eq("R5900.FTZ.add", lib.c_r5900_fadd_s(0x00000001, 0x00000001), 0x00000000)
    eq("R5900.FTZ.neg", lib.c_r5900_fadd_s(0x807FFFFF, 0x80000000), 0x80000000)
    eq("R5900.div0.+", lib.c_r5900_fdiv_s(0x3F800000, 0x00000000), 0x7FFFFFFF)
    eq("R5900.div0.-", lib.c_r5900_fdiv_s(0xBF800000, 0x00000000), 0xFFFFFFFF)
    eq(
        "R5900.div_denorm",
        lib.c_r5900_fdiv_s(0x3F800000, 0x00000001),
        0x7FFFFFFF,
    )
    # Exponent 255 represents 2^128..2^129-ulp rather than Inf/NaN.
    eq(
        "R5900.exp255.add",
        lib.c_r5900_fadd_s(0x7F800000, 0x7F800000),
        0x7FFFFFFF,
    )
    eq(
        "R5900.exp255.half",
        lib.c_r5900_fmul_s(0x7F800000, 0x3F000000),
        0x7F000000,
    )
    eq("R5900.sqrt.-0", lib.c_r5900_fsqrt_s(0x80000000), 0x00000000)
    eq(
        "R5900.rsqrt.0",
        lib.c_r5900_frsqrt_s(0x3F800000, 0x00000000),
        0x7FFFFFFF,
    )
