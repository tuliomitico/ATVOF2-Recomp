#!/usr/bin/env python3
"""Unicorn single-instruction + FPU conformance fuzzer for MIPS III / R5900."""

from __future__ import annotations

import ctypes
import json
import struct
import subprocess
import sys
from pathlib import Path

from unicorn import (
    UC_ARCH_MIPS,
    UC_ERR_OK,
    UC_MODE_LITTLE_ENDIAN,
    UC_MODE_MIPS64,
    Uc,
)
from unicorn.mips_const import (
    UC_MIPS_REG_F0,
    UC_MIPS_REG_F2,
    UC_MIPS_REG_F4,
    UC_MIPS_REG_FCSR,
    UC_MIPS_REG_HI,
    UC_MIPS_REG_LO,
    UC_MIPS_REG_PC,
    UC_MIPS_REG_V0,
    UC_MIPS_REG_V1,
    UC_MIPS_REG_A0,
    UC_MIPS_REG_A1,
)

ROOT = Path(__file__).resolve().parents[2]
SHIM_SO = ROOT / "build" / "libisa_conformance.so"

CODE_ADDR = 0x00100000
DATA_ADDR = 0x00200000


class SplitMix64:
    """Deterministic PRNG (avoids host random module per no-drift rules)."""

    def __init__(self, seed: int = 0x5A17D2025900BEEF) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_u32(self) -> int:
        return self.next_u64() & 0xFFFFFFFF


class CAluResult(ctypes.Structure):
    _fields_ = [("value", ctypes.c_uint64), ("overflow", ctypes.c_uint8)]


class CMulDivResult(ctypes.Structure):
    _fields_ = [
        ("hi", ctypes.c_uint64),
        ("lo", ctypes.c_uint64),
        ("valid", ctypes.c_uint8),
    ]


def ensure_shim_built() -> ctypes.CDLL:
    SHIM_SO.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "g++",
        "-std=c++20",
        "-O2",
        "-shared",
        "-fPIC",
        "-fno-strict-aliasing",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-frounding-math",
        "-mfpmath=sse",
        "-msse2",
        "-I",
        str(ROOT / "native" / "runtime"),
        str(ROOT / "native" / "runtime" / "r5900_isa_ops.cpp"),
        str(ROOT / "tools" / "isa_fuzzer" / "isa_conformance_shim.cpp"),
        "-o",
        str(SHIM_SO),
    ]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SHIM_SO))

    for fn in (
        "c_add32",
        "c_addu32",
        "c_sub32",
        "c_subu32",
        "c_dadd64",
        "c_daddu64",
        "c_dsub64",
        "c_dsubu64",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        f.restype = CAluResult

    for fn in (
        "c_slt64",
        "c_sltu64",
        "c_and64",
        "c_or64",
        "c_xor64",
        "c_nor64",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        f.restype = ctypes.c_uint64

    lib.c_lui64.argtypes = [ctypes.c_uint16]
    lib.c_lui64.restype = ctypes.c_uint64

    for fn in (
        "c_sll32",
        "c_srl32",
        "c_sra32",
        "c_dsll64",
        "c_dsrl64",
        "c_dsra64",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_uint64, ctypes.c_uint32]
        f.restype = ctypes.c_uint64

    for fn in (
        "c_mult32",
        "c_multu32",
        "c_div32",
        "c_divu32",
        "c_dmult64",
        "c_dmultu64",
        "c_ddiv64",
        "c_ddivu64",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        f.restype = CMulDivResult

    for fn in (
        "c_load_s8",
        "c_load_u8",
        "c_load_s16",
        "c_load_u16",
        "c_load_s32",
        "c_load_u32",
        "c_load_u64",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p]
        f.restype = ctypes.c_uint64

    for fn in ("c_store_8", "c_store_16", "c_store_32", "c_store_64"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        f.restype = None

    for fn in (
        "c_ieee_fadd_s",
        "c_ieee_fsub_s",
        "c_ieee_fmul_s",
        "c_ieee_fdiv_s",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        f.restype = ctypes.c_uint32

    for fn in (
        "c_ieee_fsqrt_s",
        "c_ieee_fabs_s",
        "c_ieee_fneg_s",
        "c_ieee_cvt_w_s",
        "c_ieee_cvt_s_w",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_uint32]
        f.restype = ctypes.c_uint32

    for fn in ("c_ieee_c_eq_s", "c_ieee_c_lt_s", "c_ieee_c_le_s"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        f.restype = ctypes.c_uint8

    for fn in (
        "c_r5900_fadd_s",
        "c_r5900_fsub_s",
        "c_r5900_fmul_s",
        "c_r5900_fdiv_s",
        "c_r5900_frsqrt_s",
    ):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        f.restype = ctypes.c_uint32

    for fn in ("c_r5900_fsqrt_s", "c_r5900_cvt_w_s", "c_r5900_cvt_s_w"):
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_uint32]
        f.restype = ctypes.c_uint32

    return lib


def enc_r(op: int, rs: int, rt: int, rd: int, sa: int, funct: int) -> int:
    return (
        ((op & 0x3F) << 26)
        | ((rs & 31) << 21)
        | ((rt & 31) << 16)
        | ((rd & 31) << 11)
        | ((sa & 31) << 6)
        | (funct & 0x3F)
    )


def enc_i(op: int, rs: int, rt: int, imm: int) -> int:
    return (
        ((op & 0x3F) << 26)
        | ((rs & 31) << 21)
        | ((rt & 31) << 16)
        | (imm & 0xFFFF)
    )


def enc_cop1(fmt: int, ft: int, fs: int, fd: int, funct: int) -> int:
    return (
        (0x11 << 26)
        | ((fmt & 31) << 21)
        | ((ft & 31) << 16)
        | ((fs & 31) << 11)
        | ((fd & 31) << 6)
        | (funct & 0x3F)
    )


def make_uc() -> Uc:
    uc = Uc(UC_ARCH_MIPS, UC_MODE_MIPS64 | UC_MODE_LITTLE_ENDIAN)
    uc.mem_map(CODE_ADDR, 0x10000)
    uc.mem_map(DATA_ADDR, 0x10000)
    # Enable COP1 (Status.CU1 bit 29) and FR=1 (Status.FR bit 26) via COP0 Status?
    # Unicorn MIPS64 enables CP1 in user mode; let's verify in first FPU vector.
    return uc


def run_insn(
    uc: Uc, word: int, regs: dict[int, int] | None = None
) -> tuple[bool, int]:
    uc.mem_write(CODE_ADDR, struct.pack("<I", word))
    if regs:
        for r, v in regs.items():
            uc.reg_write(r, v & 0xFFFFFFFFFFFFFFFF)
    try:
        uc.emu_start(CODE_ADDR, CODE_ADDR + 4, count=1)
        return True, UC_ERR_OK
    except Exception as exc:
        err = getattr(exc, "errno", -1)
        return False, err


def sext32(v: int) -> int:
    v &= 0xFFFFFFFF
    return (v | 0xFFFFFFFF00000000) if (v & 0x80000000) else v


def run_fuzzer() -> dict:
    lib = ensure_shim_built()
    uc = make_uc()
    rng = SplitMix64()
    mismatches: list[str] = []
    checks = 0

    def check_eq(label: str, got: int, exp: int) -> None:
        nonlocal checks
        checks += 1
        if got != exp:
            if len(mismatches) < 25:
                mismatches.append(
                    f"{label}: got=0x{got:016x} expected=0x{exp:016x}"
                )

    edge32 = [
        0x00000000,
        0x00000001,
        0x00000002,
        0x00007FFF,
        0x00008000,
        0x0000FFFF,
        0x7FFFFFFF,
        0x80000000,
        0x80000001,
        0xFFFFFFFF,
    ]
    edge64 = [
        0x0000000000000000,
        0x0000000000000001,
        0x000000007FFFFFFF,
        0xFFFFFFFF80000000,
        0xFFFFFFFFFFFFFFFF,
        0x7FFFFFFFFFFFFFFF,
        0x8000000000000000,
        0x8000000000000001,
        0x0123456789ABCDEF,
        0xFEDCBA9876543210,
    ]

    # 1. 32-bit & 64-bit signed/unsigned arithmetic & overflow traps
    pairs32 = [(sext32(a), sext32(b)) for a in edge32 for b in edge32]
    for _ in range(300):
        pairs32.append((sext32(rng.next_u32()), sext32(rng.next_u32())))

    alu32_specs = [
        ("ADD", 0x20, lib.c_add32, True),
        ("ADDU", 0x21, lib.c_addu32, False),
        ("SUB", 0x22, lib.c_sub32, True),
        ("SUBU", 0x23, lib.c_subu32, False),
    ]
    for rs, rt in pairs32:
        for name, funct, cfn, can_ov in alu32_specs:
            word = enc_r(0, 4, 5, 2, 0, funct)  # op a0, a1 -> v0
            ok, _ = run_insn(
                uc,
                word,
                {
                    UC_MIPS_REG_A0: rs,
                    UC_MIPS_REG_A1: rt,
                    UC_MIPS_REG_V0: 0xDEAD,
                },
            )
            res = cfn(rs, rt)
            if can_ov:
                check_eq(
                    f"{name}.ov(0x{rs:x},0x{rt:x})",
                    0 if ok else 1,
                    res.overflow,
                )
                if ok:
                    check_eq(
                        f"{name}.val(0x{rs:x},0x{rt:x})",
                        uc.reg_read(UC_MIPS_REG_V0),
                        res.value,
                    )
            else:
                check_eq(f"{name}.ok(0x{rs:x},0x{rt:x})", 1 if ok else 0, 1)
                check_eq(
                    f"{name}.val(0x{rs:x},0x{rt:x})",
                    uc.reg_read(UC_MIPS_REG_V0),
                    res.value,
                )

    pairs64 = [(a, b) for a in edge64 for b in edge64]
    for _ in range(300):
        pairs64.append((rng.next_u64(), rng.next_u64()))

    alu64_specs = [
        ("DADD", 0x2C, lib.c_dadd64, True),
        ("DADDU", 0x2D, lib.c_daddu64, False),
        ("DSUB", 0x2E, lib.c_dsub64, True),
        ("DSUBU", 0x2F, lib.c_dsubu64, False),
    ]
    for rs, rt in pairs64:
        for name, funct, cfn, can_ov in alu64_specs:
            word = enc_r(0, 4, 5, 2, 0, funct)
            ok, _ = run_insn(
                uc,
                word,
                {
                    UC_MIPS_REG_A0: rs,
                    UC_MIPS_REG_A1: rt,
                    UC_MIPS_REG_V0: 0xDEAD,
                },
            )
            res = cfn(rs, rt)
            if can_ov:
                check_eq(
                    f"{name}.ov(0x{rs:x},0x{rt:x})",
                    0 if ok else 1,
                    res.overflow,
                )
                if ok:
                    check_eq(
                        f"{name}.val(0x{rs:x},0x{rt:x})",
                        uc.reg_read(UC_MIPS_REG_V0),
                        res.value,
                    )
            else:
                check_eq(f"{name}.ok(0x{rs:x},0x{rt:x})", 1 if ok else 0, 1)
                check_eq(
                    f"{name}.val(0x{rs:x},0x{rt:x})",
                    uc.reg_read(UC_MIPS_REG_V0),
                    res.value,
                )

    # 2. Signed/unsigned comparisons, bitwise, LUI, ADDI/ADDIU/SLTI/SLTIU
    for rs, rt in pairs64:
        for name, funct, cfn in [
            ("SLT", 0x2A, lib.c_slt64),
            ("SLTU", 0x2B, lib.c_sltu64),
            ("AND", 0x24, lib.c_and64),
            ("OR", 0x25, lib.c_or64),
            ("XOR", 0x26, lib.c_xor64),
            ("NOR", 0x27, lib.c_nor64),
        ]:
            ok, _ = run_insn(
                uc,
                enc_r(0, 4, 5, 2, 0, funct),
                {UC_MIPS_REG_A0: rs, UC_MIPS_REG_A1: rt},
            )
            check_eq(f"{name}.ok", 1 if ok else 0, 1)
            check_eq(
                f"{name}(0x{rs:x},0x{rt:x})",
                uc.reg_read(UC_MIPS_REG_V0),
                cfn(rs, rt),
            )

    for imm in (0x0000, 0x0001, 0x7FFF, 0x8000, 0xFFFF, 0x1234, 0xABCD):
        ok, _ = run_insn(uc, enc_i(0x0F, 0, 2, imm), {})
        check_eq(
            f"LUI(0x{imm:x})", uc.reg_read(UC_MIPS_REG_V0), lib.c_lui64(imm)
        )
        for rs in edge64[:6]:
            simm = (imm - 0x10000) if (imm & 0x8000) else imm
            simm64 = simm & 0xFFFFFFFFFFFFFFFF
            ok, _ = run_insn(uc, enc_i(0x09, 4, 2, imm), {UC_MIPS_REG_A0: rs})
            check_eq(
                "ADDIU",
                uc.reg_read(UC_MIPS_REG_V0),
                lib.c_addu32(rs, simm64).value,
            )
            ok, _ = run_insn(uc, enc_i(0x0A, 4, 2, imm), {UC_MIPS_REG_A0: rs})
            check_eq(
                "SLTI", uc.reg_read(UC_MIPS_REG_V0), lib.c_slt64(rs, simm64)
            )
            ok, _ = run_insn(uc, enc_i(0x0B, 4, 2, imm), {UC_MIPS_REG_A0: rs})
            check_eq(
                "SLTIU", uc.reg_read(UC_MIPS_REG_V0), lib.c_sltu64(rs, simm64)
            )

    # 3. Shifts (32-bit on canonical sign-extended 32-bit inputs, & 64-bit on full 64-bit inputs)
    for rt32_raw in edge32 + [rng.next_u32() for _ in range(100)]:
        rt32 = sext32(rt32_raw)
        for sa in (0, 1, 7, 15, 16, 31):
            for name, funct, cfn in [
                ("SLL", 0x00, lib.c_sll32),
                ("SRL", 0x02, lib.c_srl32),
                ("SRA", 0x03, lib.c_sra32),
            ]:
                run_insn(
                    uc, enc_r(0, 0, 5, 2, sa, funct), {UC_MIPS_REG_A1: rt32}
                )
                check_eq(
                    f"{name}(0x{rt32:x},{sa})",
                    uc.reg_read(UC_MIPS_REG_V0),
                    cfn(rt32, sa),
                )
            for name, funct, cfn in [
                ("SLLV", 0x04, lib.c_sll32),
                ("SRLV", 0x06, lib.c_srl32),
                ("SRAV", 0x07, lib.c_sra32),
            ]:
                run_insn(
                    uc,
                    enc_r(0, 4, 5, 2, 0, funct),
                    {UC_MIPS_REG_A0: sa, UC_MIPS_REG_A1: rt32},
                )
                check_eq(
                    f"{name}(0x{rt32:x},{sa})",
                    uc.reg_read(UC_MIPS_REG_V0),
                    cfn(rt32, sa),
                )

    for rt in edge64 + [rng.next_u64() for _ in range(100)]:
        for sa in (0, 1, 7, 15, 16, 31):
            for name, funct, cfn in [
                ("DSLL", 0x38, lib.c_dsll64),
                ("DSRL", 0x3A, lib.c_dsrl64),
                ("DSRA", 0x3B, lib.c_dsra64),
            ]:
                run_insn(uc, enc_r(0, 0, 5, 2, sa, funct), {UC_MIPS_REG_A1: rt})
                check_eq(
                    f"{name}(0x{rt:x},{sa})",
                    uc.reg_read(UC_MIPS_REG_V0),
                    cfn(rt, sa),
                )
            for name, funct, cfn in [
                ("DSLL32", 0x3C, lib.c_dsll64),
                ("DSRL32", 0x3E, lib.c_dsrl64),
                ("DSRA32", 0x3F, lib.c_dsra64),
            ]:
                run_insn(uc, enc_r(0, 0, 5, 2, sa, funct), {UC_MIPS_REG_A1: rt})
                check_eq(
                    f"{name}(0x{rt:x},{sa})",
                    uc.reg_read(UC_MIPS_REG_V0),
                    cfn(rt, sa + 32),
                )

    # 4. Multiply & Divide (32-bit & 64-bit)
    for rs, rt in pairs32[:200]:
        for name, funct, cfn, is_div in [
            ("MULT", 0x18, lib.c_mult32, False),
            ("MULTU", 0x19, lib.c_multu32, False),
            ("DIV", 0x1A, lib.c_div32, True),
            ("DIVU", 0x1B, lib.c_divu32, True),
        ]:
            if is_div and (rt & 0xFFFFFFFF) == 0:
                continue
            run_insn(
                uc,
                enc_r(0, 4, 5, 0, 0, funct),
                {UC_MIPS_REG_A0: rs, UC_MIPS_REG_A1: rt},
            )
            res = cfn(rs, rt)
            check_eq(f"{name}.hi", uc.reg_read(UC_MIPS_REG_HI), res.hi)
            check_eq(f"{name}.lo", uc.reg_read(UC_MIPS_REG_LO), res.lo)

    for rs, rt in pairs64[:200]:
        for name, funct, cfn, is_div in [
            ("DMULT", 0x1C, lib.c_dmult64, False),
            ("DMULTU", 0x1D, lib.c_dmultu64, False),
            ("DDIV", 0x1E, lib.c_ddiv64, True),
            ("DDIVU", 0x1F, lib.c_ddivu64, True),
        ]:
            if is_div and rt == 0:
                continue
            run_insn(
                uc,
                enc_r(0, 4, 5, 0, 0, funct),
                {UC_MIPS_REG_A0: rs, UC_MIPS_REG_A1: rt},
            )
            res = cfn(rs, rt)
            check_eq(f"{name}.hi", uc.reg_read(UC_MIPS_REG_HI), res.hi)
            check_eq(f"{name}.lo", uc.reg_read(UC_MIPS_REG_LO), res.lo)

    # 5. Memory Loads & Stores (signed/unsigned byte/half/word/dword)
    for _ in range(100):
        val = rng.next_u64()
        uc.mem_write(DATA_ADDR, struct.pack("<Q", val))
        buf = (ctypes.c_uint8 * 8).from_buffer_copy(struct.pack("<Q", val))
        for name, op, cfn in [
            ("LB", 0x20, lib.c_load_s8),
            ("LBU", 0x24, lib.c_load_u8),
            ("LH", 0x21, lib.c_load_s16),
            ("LHU", 0x25, lib.c_load_u16),
            ("LW", 0x23, lib.c_load_s32),
            ("LWU", 0x27, lib.c_load_u32),
            ("LD", 0x37, lib.c_load_u64),
        ]:
            run_insn(uc, enc_i(op, 4, 2, 0), {UC_MIPS_REG_A0: DATA_ADDR})
            check_eq(
                f"{name}", uc.reg_read(UC_MIPS_REG_V0), cfn(ctypes.byref(buf))
            )

    # 6. Single-precision IEEE-754 FPU conformance against Unicorn (including +/-0, denormals, Inf, NaN)
    fpu_edges = [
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
    fpu_pairs = [(a, b) for a in fpu_edges for b in fpu_edges]
    for _ in range(300):
        fpu_pairs.append((rng.next_u32(), rng.next_u32()))

    uc.reg_write(UC_MIPS_REG_FCSR, 0)
    for a, b in fpu_pairs:
        for name, funct, cfn in [
            ("ADD.S", 0x00, lib.c_ieee_fadd_s),
            ("SUB.S", 0x01, lib.c_ieee_fsub_s),
            ("MUL.S", 0x02, lib.c_ieee_fmul_s),
            ("DIV.S", 0x03, lib.c_ieee_fdiv_s),
        ]:
            run_insn(
                uc,
                enc_cop1(16, 2, 0, 4, funct),
                {UC_MIPS_REG_F0: a, UC_MIPS_REG_F2: b},
            )
            got = uc.reg_read(UC_MIPS_REG_F4) & 0xFFFFFFFF
            exp = cfn(a, b)
            check_eq(f"{name}(0x{a:08x},0x{b:08x})", got, exp)

        for name, funct, cfn in [
            ("C.EQ.S", 0x32, lib.c_ieee_c_eq_s),
            ("C.LT.S", 0x3C, lib.c_ieee_c_lt_s),
            ("C.LE.S", 0x3E, lib.c_ieee_c_le_s),
        ]:
            run_insn(
                uc,
                enc_cop1(16, 2, 0, 0, funct),
                {UC_MIPS_REG_F0: a, UC_MIPS_REG_F2: b, UC_MIPS_REG_FCSR: 0},
            )
            got_cc = (uc.reg_read(UC_MIPS_REG_FCSR) >> 23) & 1
            check_eq(f"{name}(0x{a:08x},0x{b:08x})", got_cc, int(cfn(a, b)))

    for a in fpu_edges + [rng.next_u32() for _ in range(200)]:
        for name, funct, cfn in [
            ("SQRT.S", 0x04, lib.c_ieee_fsqrt_s),
            ("ABS.S", 0x05, lib.c_ieee_fabs_s),
            ("NEG.S", 0x07, lib.c_ieee_fneg_s),
        ]:
            run_insn(uc, enc_cop1(16, 0, 0, 4, funct), {UC_MIPS_REG_F0: a})
            check_eq(
                f"{name}(0x{a:08x})",
                uc.reg_read(UC_MIPS_REG_F4) & 0xFFFFFFFF,
                cfn(a),
            )

        # CVT.W.S (in-range floats)
        fa = struct.unpack("<f", struct.pack("<I", a))[0]
        if (
            a & 0x7F800000
        ) != 0x7F800000 and -2147483520.0 <= fa <= 2147483520.0:
            run_insn(
                uc,
                enc_cop1(16, 0, 0, 4, 0x24),
                {UC_MIPS_REG_F0: a, UC_MIPS_REG_FCSR: 0},
            )
            check_eq(
                f"CVT.W.S(0x{a:08x})",
                uc.reg_read(UC_MIPS_REG_F4) & 0xFFFFFFFF,
                lib.c_ieee_cvt_w_s(a),
            )

    for w in edge32 + [rng.next_u32() for _ in range(100)]:
        run_insn(uc, enc_cop1(20, 0, 0, 4, 0x20), {UC_MIPS_REG_F0: w})
        check_eq(
            f"CVT.S.W(0x{w:08x})",
            uc.reg_read(UC_MIPS_REG_F4) & 0xFFFFFFFF,
            lib.c_ieee_cvt_s_w(w),
        )

    # 7. PS2 R5900 COP1 hardware FTZ + exponent-255 + overflow-clamp (+-0x7FFFFFFF) semantics
    # Denormal flush to zero
    check_eq(
        "R5900.FTZ.add", lib.c_r5900_fadd_s(0x00000001, 0x00000001), 0x00000000
    )
    check_eq(
        "R5900.FTZ.neg", lib.c_r5900_fadd_s(0x807FFFFF, 0x80000000), 0x80000000
    )
    # Divide by zero -> +-0x7FFFFFFF
    check_eq(
        "R5900.div0.+", lib.c_r5900_fdiv_s(0x3F800000, 0x00000000), 0x7FFFFFFF
    )
    check_eq(
        "R5900.div0.-", lib.c_r5900_fdiv_s(0xBF800000, 0x00000000), 0xFFFFFFFF
    )
    check_eq(
        "R5900.div_denorm",
        lib.c_r5900_fdiv_s(0x3F800000, 0x00000001),
        0x7FFFFFFF,
    )
    # Exponent 255 represents 2^128..2^129-ulp rather than Inf/NaN
    check_eq(
        "R5900.exp255.add",
        lib.c_r5900_fadd_s(0x7F800000, 0x7F800000),
        0x7FFFFFFF,
    )
    check_eq(
        "R5900.exp255.half",
        lib.c_r5900_fmul_s(0x7F800000, 0x3F000000),
        0x7F000000,
    )
    check_eq("R5900.sqrt.-0", lib.c_r5900_fsqrt_s(0x80000000), 0x00000000)
    check_eq(
        "R5900.rsqrt.0",
        lib.c_r5900_frsqrt_s(0x3F800000, 0x00000000),
        0x7FFFFFFF,
    )

    return {
        "checks": checks,
        "mismatches": len(mismatches),
        "sample_mismatches": mismatches,
    }


if __name__ == "__main__":
    report = run_fuzzer()
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["mismatches"] == 0 else 1)
