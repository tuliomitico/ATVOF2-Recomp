"""Shared fuzzer plumbing: PRNG, instruction encoders, Unicorn harness, checker."""

from __future__ import annotations

import ctypes
import struct
from dataclasses import dataclass, field

from unicorn import (
    UC_ARCH_MIPS,
    UC_ERR_OK,
    UC_MODE_LITTLE_ENDIAN,
    UC_MODE_MIPS64,
    Uc,
)

CODE_ADDR = 0x00100000
DATA_ADDR = 0x00200000
MAX_RECORDED_MISMATCHES = 25
MASK64 = 0xFFFFFFFFFFFFFFFF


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


@dataclass
class FuzzContext:
    """Everything a fuzz section needs: shim lib, Unicorn, PRNG, tallies."""

    lib: ctypes.CDLL
    uc: Uc
    rng: SplitMix64
    mismatches: list[str] = field(default_factory=list)
    checks: int = 0

    def check_eq(self, label: str, got: int, exp: int) -> None:
        self.checks += 1
        if got == exp or len(self.mismatches) >= MAX_RECORDED_MISMATCHES:
            return
        self.mismatches.append(
            f"{label}: got=0x{got:016x} expected=0x{exp:016x}"
        )


EDGE32 = [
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
EDGE64 = [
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
