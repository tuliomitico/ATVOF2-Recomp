"""Integer ALU, shift, mul/div and load fuzz sections vs. Unicorn."""

from __future__ import annotations

import ctypes
import struct

from unicorn.mips_const import (
    UC_MIPS_REG_A0,
    UC_MIPS_REG_A1,
    UC_MIPS_REG_HI,
    UC_MIPS_REG_LO,
    UC_MIPS_REG_V0,
)

from fuzz_support import (
    DATA_ADDR,
    EDGE32,
    EDGE64,
    MASK64,
    FuzzContext,
    enc_i,
    enc_r,
    run_insn,
    sext32,
)

PairList = list[tuple[int, int]]
SHIFT_AMOUNTS = (0, 1, 7, 15, 16, 31)


def make_operand_pairs(ctx: FuzzContext) -> tuple[PairList, PairList]:
    """Edge-case cross products plus 300 PRNG pairs, for 32- and 64-bit."""
    pairs32 = [(sext32(a), sext32(b)) for a in EDGE32 for b in EDGE32]
    for _ in range(300):
        pairs32.append((sext32(ctx.rng.next_u32()), sext32(ctx.rng.next_u32())))
    pairs64 = [(a, b) for a in EDGE64 for b in EDGE64]
    for _ in range(300):
        pairs64.append((ctx.rng.next_u64(), ctx.rng.next_u64()))
    return pairs32, pairs64


def _check_add_sub(ctx: FuzzContext, pairs: PairList, specs: list) -> None:
    for rs, rt in pairs:
        for name, funct, cfn, can_overflow in specs:
            regs = {
                UC_MIPS_REG_A0: rs,
                UC_MIPS_REG_A1: rt,
                UC_MIPS_REG_V0: 0xDEAD,
            }
            ok, _ = run_insn(ctx.uc, enc_r(0, 4, 5, 2, 0, funct), regs)
            res = cfn(rs, rt)
            tag = f"(0x{rs:x},0x{rt:x})"
            if can_overflow:
                ctx.check_eq(f"{name}.ov{tag}", 0 if ok else 1, res.overflow)
            else:
                ctx.check_eq(f"{name}.ok{tag}", 1 if ok else 0, 1)
            if ok or not can_overflow:
                ctx.check_eq(
                    f"{name}.val{tag}",
                    ctx.uc.reg_read(UC_MIPS_REG_V0),
                    res.value,
                )


def fuzz_add_sub(
    ctx: FuzzContext, pairs32: PairList, pairs64: PairList
) -> None:
    lib = ctx.lib
    _check_add_sub(
        ctx,
        pairs32,
        [
            ("ADD", 0x20, lib.c_add32, True),
            ("ADDU", 0x21, lib.c_addu32, False),
            ("SUB", 0x22, lib.c_sub32, True),
            ("SUBU", 0x23, lib.c_subu32, False),
        ],
    )
    _check_add_sub(
        ctx,
        pairs64,
        [
            ("DADD", 0x2C, lib.c_dadd64, True),
            ("DADDU", 0x2D, lib.c_daddu64, False),
            ("DSUB", 0x2E, lib.c_dsub64, True),
            ("DSUBU", 0x2F, lib.c_dsubu64, False),
        ],
    )


def _fuzz_compare_and_logic(ctx: FuzzContext, pairs64: PairList) -> None:
    lib = ctx.lib
    specs = [
        ("SLT", 0x2A, lib.c_slt64),
        ("SLTU", 0x2B, lib.c_sltu64),
        ("AND", 0x24, lib.c_and64),
        ("OR", 0x25, lib.c_or64),
        ("XOR", 0x26, lib.c_xor64),
        ("NOR", 0x27, lib.c_nor64),
    ]
    for rs, rt in pairs64:
        for name, funct, cfn in specs:
            ok, _ = run_insn(
                ctx.uc,
                enc_r(0, 4, 5, 2, 0, funct),
                {UC_MIPS_REG_A0: rs, UC_MIPS_REG_A1: rt},
            )
            ctx.check_eq(f"{name}.ok", 1 if ok else 0, 1)
            ctx.check_eq(
                f"{name}(0x{rs:x},0x{rt:x})",
                ctx.uc.reg_read(UC_MIPS_REG_V0),
                cfn(rs, rt),
            )


def _fuzz_immediates(ctx: FuzzContext) -> None:
    lib, uc = ctx.lib, ctx.uc
    for imm in (0x0000, 0x0001, 0x7FFF, 0x8000, 0xFFFF, 0x1234, 0xABCD):
        run_insn(uc, enc_i(0x0F, 0, 2, imm), {})
        ctx.check_eq(
            f"LUI(0x{imm:x})", uc.reg_read(UC_MIPS_REG_V0), lib.c_lui64(imm)
        )
        simm = (imm - 0x10000) if (imm & 0x8000) else imm
        simm64 = simm & MASK64
        for rs in EDGE64[:6]:
            for name, op, expected in (
                ("ADDIU", 0x09, lib.c_addu32(rs, simm64).value),
                ("SLTI", 0x0A, lib.c_slt64(rs, simm64)),
                ("SLTIU", 0x0B, lib.c_sltu64(rs, simm64)),
            ):
                run_insn(uc, enc_i(op, 4, 2, imm), {UC_MIPS_REG_A0: rs})
                ctx.check_eq(name, uc.reg_read(UC_MIPS_REG_V0), expected)


def fuzz_compare_logic_immediate(ctx: FuzzContext, pairs64: PairList) -> None:
    _fuzz_compare_and_logic(ctx, pairs64)
    _fuzz_immediates(ctx)


def fuzz_shifts(ctx: FuzzContext) -> None:
    lib = ctx.lib

    def regs_for(rt, sa, variable):
        if variable:
            return {UC_MIPS_REG_A0: sa, UC_MIPS_REG_A1: rt}
        return {UC_MIPS_REG_A1: rt}

    specs32 = [
        ("SLL", 0x00, lib.c_sll32, False),
        ("SRL", 0x02, lib.c_srl32, False),
        ("SRA", 0x03, lib.c_sra32, False),
    ]
    specs32v = [
        ("SLLV", 0x04, lib.c_sll32, True),
        ("SRLV", 0x06, lib.c_srl32, True),
        ("SRAV", 0x07, lib.c_sra32, True),
    ]
    for raw in EDGE32 + [ctx.rng.next_u32() for _ in range(100)]:
        rt32 = sext32(raw)
        # Original ordering per sa: immediate forms, then variable forms.
        for sa in SHIFT_AMOUNTS:
            for group in (specs32, specs32v):
                _shift_one_amount(ctx, rt32, sa, group, regs_for, lambda s: s)
    specs64 = [
        ("DSLL", 0x38, lib.c_dsll64, False),
        ("DSRL", 0x3A, lib.c_dsrl64, False),
        ("DSRA", 0x3B, lib.c_dsra64, False),
    ]
    specs64_hi = [
        ("DSLL32", 0x3C, lib.c_dsll64, False),
        ("DSRL32", 0x3E, lib.c_dsrl64, False),
        ("DSRA32", 0x3F, lib.c_dsra64, False),
    ]
    for rt in EDGE64 + [ctx.rng.next_u64() for _ in range(100)]:
        for sa in SHIFT_AMOUNTS:
            _shift_one_amount(ctx, rt, sa, specs64, regs_for, lambda s: s)
            _shift_one_amount(
                ctx, rt, sa, specs64_hi, regs_for, lambda s: s + 32
            )


def _shift_one_amount(ctx, rt, sa, specs, regs_for, shift_for) -> None:
    for name, funct, cfn, variable in specs:
        word = enc_r(
            0, 4 if variable else 0, 5, 2, 0 if variable else sa, funct
        )
        run_insn(ctx.uc, word, regs_for(rt, sa, variable))
        ctx.check_eq(
            f"{name}(0x{rt:x},{sa})",
            ctx.uc.reg_read(UC_MIPS_REG_V0),
            cfn(rt, shift_for(sa)),
        )


def _check_mul_div(
    ctx: FuzzContext, pairs: PairList, specs: list, divisor_mask: int
) -> None:
    for rs, rt in pairs:
        for name, funct, cfn, is_div in specs:
            if is_div and (rt & divisor_mask) == 0:
                continue
            run_insn(
                ctx.uc,
                enc_r(0, 4, 5, 0, 0, funct),
                {UC_MIPS_REG_A0: rs, UC_MIPS_REG_A1: rt},
            )
            res = cfn(rs, rt)
            ctx.check_eq(f"{name}.hi", ctx.uc.reg_read(UC_MIPS_REG_HI), res.hi)
            ctx.check_eq(f"{name}.lo", ctx.uc.reg_read(UC_MIPS_REG_LO), res.lo)


def fuzz_mul_div(
    ctx: FuzzContext, pairs32: PairList, pairs64: PairList
) -> None:
    lib = ctx.lib
    _check_mul_div(
        ctx,
        pairs32[:200],
        [
            ("MULT", 0x18, lib.c_mult32, False),
            ("MULTU", 0x19, lib.c_multu32, False),
            ("DIV", 0x1A, lib.c_div32, True),
            ("DIVU", 0x1B, lib.c_divu32, True),
        ],
        0xFFFFFFFF,
    )
    _check_mul_div(
        ctx,
        pairs64[:200],
        [
            ("DMULT", 0x1C, lib.c_dmult64, False),
            ("DMULTU", 0x1D, lib.c_dmultu64, False),
            ("DDIV", 0x1E, lib.c_ddiv64, True),
            ("DDIVU", 0x1F, lib.c_ddivu64, True),
        ],
        MASK64,
    )


def fuzz_loads(ctx: FuzzContext) -> None:
    lib, uc = ctx.lib, ctx.uc
    specs = [
        ("LB", 0x20, lib.c_load_s8),
        ("LBU", 0x24, lib.c_load_u8),
        ("LH", 0x21, lib.c_load_s16),
        ("LHU", 0x25, lib.c_load_u16),
        ("LW", 0x23, lib.c_load_s32),
        ("LWU", 0x27, lib.c_load_u32),
        ("LD", 0x37, lib.c_load_u64),
    ]
    for _ in range(100):
        val = ctx.rng.next_u64()
        uc.mem_write(DATA_ADDR, struct.pack("<Q", val))
        buf = (ctypes.c_uint8 * 8).from_buffer_copy(struct.pack("<Q", val))
        for name, op, cfn in specs:
            run_insn(uc, enc_i(op, 4, 2, 0), {UC_MIPS_REG_A0: DATA_ADDR})
            ctx.check_eq(
                name, uc.reg_read(UC_MIPS_REG_V0), cfn(ctypes.byref(buf))
            )
