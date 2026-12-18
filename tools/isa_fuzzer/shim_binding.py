"""Builds the C++ conformance shim and binds its ctypes signatures."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHIM_SO = ROOT / "build" / "libisa_conformance.so"


class CAluResult(ctypes.Structure):
    _fields_ = [("value", ctypes.c_uint64), ("overflow", ctypes.c_uint8)]


class CMulDivResult(ctypes.Structure):
    _fields_ = [
        ("hi", ctypes.c_uint64),
        ("lo", ctypes.c_uint64),
        ("valid", ctypes.c_uint8),
    ]


U64, U32, U16, U8 = (
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_uint16,
    ctypes.c_uint8,
)

# (function names, argtypes, restype) — one row per shared C signature.
SIGNATURES: list[tuple[tuple[str, ...], list, object]] = [
    (
        (
            "c_add32",
            "c_addu32",
            "c_sub32",
            "c_subu32",
            "c_dadd64",
            "c_daddu64",
            "c_dsub64",
            "c_dsubu64",
        ),
        [U64, U64],
        CAluResult,
    ),
    (
        ("c_slt64", "c_sltu64", "c_and64", "c_or64", "c_xor64", "c_nor64"),
        [U64, U64],
        U64,
    ),
    (("c_lui64",), [U16], U64),
    (
        ("c_sll32", "c_srl32", "c_sra32", "c_dsll64", "c_dsrl64", "c_dsra64"),
        [U64, U32],
        U64,
    ),
    (
        (
            "c_mult32",
            "c_multu32",
            "c_div32",
            "c_divu32",
            "c_dmult64",
            "c_dmultu64",
            "c_ddiv64",
            "c_ddivu64",
        ),
        [U64, U64],
        CMulDivResult,
    ),
    (
        (
            "c_load_s8",
            "c_load_u8",
            "c_load_s16",
            "c_load_u16",
            "c_load_s32",
            "c_load_u32",
            "c_load_u64",
        ),
        [ctypes.c_void_p],
        U64,
    ),
    (
        ("c_store_8", "c_store_16", "c_store_32", "c_store_64"),
        [ctypes.c_void_p, U64],
        None,
    ),
    (
        ("c_ieee_fadd_s", "c_ieee_fsub_s", "c_ieee_fmul_s", "c_ieee_fdiv_s"),
        [U32, U32],
        U32,
    ),
    (
        (
            "c_ieee_fsqrt_s",
            "c_ieee_fabs_s",
            "c_ieee_fneg_s",
            "c_ieee_cvt_w_s",
            "c_ieee_cvt_s_w",
        ),
        [U32],
        U32,
    ),
    (("c_ieee_c_eq_s", "c_ieee_c_lt_s", "c_ieee_c_le_s"), [U32, U32], U8),
    (
        (
            "c_r5900_fadd_s",
            "c_r5900_fsub_s",
            "c_r5900_fmul_s",
            "c_r5900_fdiv_s",
            "c_r5900_frsqrt_s",
        ),
        [U32, U32],
        U32,
    ),
    (("c_r5900_fsqrt_s", "c_r5900_cvt_w_s", "c_r5900_cvt_s_w"), [U32], U32),
]


def _compile_shim() -> None:
    SHIM_SO.parent.mkdir(parents=True, exist_ok=True)
    runtime = ROOT / "native" / "runtime"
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
        str(runtime),
        str(runtime / "r5900_isa_ops.cpp"),
        str(ROOT / "tools" / "isa_fuzzer" / "isa_conformance_shim.cpp"),
        "-o",
        str(SHIM_SO),
    ]
    subprocess.run(cmd, check=True)


def ensure_shim_built() -> ctypes.CDLL:
    """Compile the shim and return it with all ctypes signatures bound.

    Example: ``lib = ensure_shim_built(); lib.c_add32(1, 2).value``
    """
    _compile_shim()
    lib = ctypes.CDLL(str(SHIM_SO))
    for names, argtypes, restype in SIGNATURES:
        for name in names:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
    return lib
