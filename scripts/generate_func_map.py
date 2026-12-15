#!/usr/bin/env python3
"""Generate authoritative PS2Recomp function map CSV for SCUS_972.11."""

from __future__ import annotations

import bisect
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ELF_PATH = ROOT / "extracted" / "SCUS_972.11"
FUNC_HDR = ROOT / "generated" / "ps2recomp" / "ps2_recompiled_functions.h"
TOML_PATH = ROOT / "recomp" / "atv2_scus_972_11.toml"
OUT_CSV = ROOT / "recomp" / "atv2_functions.csv"

TEXT_START = 0x00100008
TEXT_END = 0x003B5680
RODATA_END = 0x00460F80
CTORS_CODE_START = 0x0044C000
CTORS_CODE_END = 0x00451670
CTORS_TABLE_START = 0x00451670
CTORS_TABLE_END = 0x00451900


def parse_pt_load(elf_bytes: bytes) -> tuple[int, int, int]:
    phoff = struct.unpack_from("<I", elf_bytes, 28)[0]
    phentsize, phnum = struct.unpack_from("<HH", elf_bytes, 42)
    for i in range(phnum):
        pt, off, va, _pa, fsz, _msz, _fl, _al = struct.unpack_from(
            "<8I", elf_bytes, phoff + i * phentsize
        )
        if pt == 1 and fsz > 0:
            return va, off, fsz
    raise RuntimeError("PT_LOAD segment not found in SCUS_972.11")


def read_u32(elf_bytes: bytes, base_va: int, base_off: int, va: int) -> int:
    return struct.unpack_from("<I", elf_bytes, base_off + (va - base_va))[0]


def main() -> int:
    elf_bytes = ELF_PATH.read_bytes()
    base_va, base_off, _fsz = parse_pt_load(elf_bytes)
    toml_text = TOML_PATH.read_text(encoding="utf-8")

    # Collect jump-table branch case targets so switch targets aren't split into separate functions.
    jump_targets: set[int] = set()
    jt_pos = toml_text.find("[[jump_tables")
    if jt_pos >= 0:
        for m in re.finditer(
            r'target\s*=\s*"0x([0-9a-fA-F]+)"', toml_text[jt_pos:]
        ):
            jump_targets.add(int(m.group(1), 16))

    # Preserve existing lifted function starts in .text and all stub entry points.
    text_starts: set[int] = set()
    if FUNC_HDR.is_file():
        hdr_text = FUNC_HDR.read_text(encoding="utf-8")
        for m in re.finditer(r"_0x([0-9a-fA-F]+)\(", hdr_text):
            addr = int(m.group(1), 16)
            if TEXT_START <= addr < TEXT_END:
                text_starts.add(addr)

    stubs_m = re.search(r"(?ms)^stubs\s*=\s*\[(.*?)\]", toml_text)
    if stubs_m:
        for m in re.finditer(r"@0x([0-9a-fA-F]+)", stubs_m.group(1)):
            addr = int(m.group(1), 16)
            if TEXT_START <= addr < TEXT_END:
                text_starts.add(addr)

    # Scan vtables and function-pointer tables in .rodata/.data for un-discovered .text methods.
    vtbl_added = 0
    for ptr_va in range(TEXT_END, RODATA_END, 4):
        target = read_u32(elf_bytes, base_va, base_off, ptr_va)
        if not (TEXT_START <= target < TEXT_END) or (target & 7) != 0:
            continue
        if target in text_starts or target in jump_targets:
            continue
        w0 = read_u32(elf_bytes, base_va, base_off, target)
        is_prologue = (w0 >> 16) == 0x27BD and (w0 & 0x8000) != 0
        prev_words = [
            read_u32(elf_bytes, base_va, base_off, target - k * 4)
            for k in range(2, 6)
            if target - k * 4 >= base_va
        ]
        after_ret = 0x03E00008 in prev_words
        after_tail_jump = any(
            (read_u32(elf_bytes, base_va, base_off, target - k * 4) >> 26) == 2
            and all(
                read_u32(elf_bytes, base_va, base_off, target - m * 4) == 0
                for m in range(1, k - 1)
            )
            for k in range(2, 6)
            if target - k * 4 >= base_va
        )
        if is_prologue or after_ret or after_tail_jump:
            text_starts.add(target)
            vtbl_added += 1

    # Scan code-materialized function pointers (lui rX, hi; addiu rX, rX, lo) for un-discovered .text
    # methods, e.g. callbacks stored into objects by sub_002DF430 (0x2DF120 / 0x2DF1F0).
    def follows_block_end(target: int) -> bool:
        k = 1
        while (
            k < 6
            and target - k * 4 >= TEXT_START
            and read_u32(elf_bytes, base_va, base_off, target - k * 4) == 0
        ):
            k += 1
        for j in (
            k,
            k + 1,
        ):  # jr/j itself (NOP delay slot skipped) or jr/j before a non-NOP delay slot
            if target - j * 4 < TEXT_START:
                continue
            p = read_u32(elf_bytes, base_va, base_off, target - j * 4)
            if (p & 0xFC1FFFFF) == 0x00000008 or (p >> 26) == 2:  # jr rs / j
                return True
        return False

    code_ptr_added = 0
    for va in range(TEXT_START, TEXT_END - 4, 4):
        w = read_u32(elf_bytes, base_va, base_off, va)
        if (w >> 26) != 0x0F:  # lui
            continue
        rt = (w >> 16) & 31
        for k in range(1, 16):
            if va + k * 4 >= TEXT_END:
                break
            w2 = read_u32(elf_bytes, base_va, base_off, va + k * 4)
            op2 = w2 >> 26
            if op2 == 0x09 and ((w2 >> 21) & 31) == rt:  # addiu rX, rX, lo
                target = (
                    ((w & 0xFFFF) << 16) + ((w2 & 0xFFFF) ^ 0x8000) - 0x8000
                )
                if (
                    TEXT_START <= target < TEXT_END
                    and (target & 3) == 0
                    and target not in text_starts
                    and target not in jump_targets
                ):
                    w0 = read_u32(elf_bytes, base_va, base_off, target)
                    if (
                        (w0 >> 16) == 0x27BD and (w0 & 0x8000) != 0
                    ) or follows_block_end(target):
                        text_starts.add(target)
                        code_ptr_added += 1
                break
            # Stop when rX is overwritten before being consumed.
            if op2 == 0 and ((w2 >> 11) & 31) == rt:
                break
            if (
                op2
                in (
                    0x08,
                    0x09,
                    0x0A,
                    0x0B,
                    0x0C,
                    0x0D,
                    0x0E,
                    0x0F,
                    0x20,
                    0x21,
                    0x23,
                    0x24,
                    0x25,
                    0x27,
                    0x37,
                )
                and ((w2 >> 16) & 31) == rt
            ):
                break

    # Discover all EE kernel syscall stubs (addiu $v1, $zero, imm; syscall; jr $ra)
    syscall_added = 0
    for va in range(TEXT_START, TEXT_END - 12, 4):
        w0 = read_u32(elf_bytes, base_va, base_off, va)
        w1 = read_u32(elf_bytes, base_va, base_off, va + 4)
        w2 = read_u32(elf_bytes, base_va, base_off, va + 8)
        if (w0 >> 16) == 0x2403 and w1 == 0x0000000C and w2 == 0x03E00008:
            if va not in text_starts:
                text_starts.add(va)
                syscall_added += 1

    # Discover all C++ global constructors in [0x44c000, 0x451670).
    ctor_starts: set[int] = set()
    for table_va in range(CTORS_TABLE_START, CTORS_TABLE_END, 4):
        fn_va = read_u32(elf_bytes, base_va, base_off, table_va)
        if CTORS_CODE_START <= fn_va < CTORS_CODE_END and (fn_va & 3) == 0:
            ctor_starts.add(fn_va)
    for va in range(CTORS_CODE_START, CTORS_CODE_END, 4):
        w0 = read_u32(elf_bytes, base_va, base_off, va)
        if (w0 >> 16) == 0x27BD and (w0 & 0x8000) != 0:
            ctor_starts.add(va)

    # Ensure every JAL target and every cross-function J tail-call target is a function start.
    def owner_start(
        addr: int, sorted_starts: list[int], end_limit: int
    ) -> int | None:
        idx = bisect.bisect_right(sorted_starts, addr) - 1
        if idx >= 0 and sorted_starts[idx] <= addr < (
            sorted_starts[idx + 1]
            if idx + 1 < len(sorted_starts)
            else end_limit
        ):
            return sorted_starts[idx]
        return None

    j_jal_added = 0
    while True:
        s_text = sorted(text_starts)
        s_ctors = sorted(ctor_starts)
        added_round = 0
        for lo, hi in (
            (TEXT_START, TEXT_END),
            (CTORS_CODE_START, CTORS_CODE_END),
        ):
            for va in range(lo, hi, 4):
                w = read_u32(elf_bytes, base_va, base_off, va)
                op = w >> 26
                if op not in (2, 3):
                    continue
                tgt = ((va + 4) & 0xF0000000) | ((w & 0x03FFFFFF) << 2)
                if tgt in jump_targets:
                    continue
                if TEXT_START <= tgt < TEXT_END:
                    tgt_set, tgt_list, tgt_end = text_starts, s_text, TEXT_END
                elif CTORS_CODE_START <= tgt < CTORS_CODE_END:
                    tgt_set, tgt_list, tgt_end = (
                        ctor_starts,
                        s_ctors,
                        CTORS_CODE_END,
                    )
                else:
                    continue
                if tgt in tgt_set:
                    continue
                if op == 3:  # JAL
                    tgt_set.add(tgt)
                    added_round += 1
                else:  # J (add only if cross-function tail jump)
                    src_list, src_end = (
                        (s_text, TEXT_END)
                        if va < TEXT_END
                        else (s_ctors, CTORS_CODE_END)
                    )
                    if owner_start(va, src_list, src_end) != owner_start(
                        tgt, tgt_list, tgt_end
                    ):
                        tgt_set.add(tgt)
                        added_round += 1
        j_jal_added += added_round
        if added_round == 0:
            break

    sorted_text = sorted(text_starts)
    sorted_ctors = sorted(ctor_starts)

    rows: list[str] = []
    for i, start in enumerate(sorted_text):
        end = sorted_text[i + 1] if i + 1 < len(sorted_text) else TEXT_END
        rows.append(f"sub_{start:08X},0x{start:08x},0x{end:08x},{end - start}")
    for i, start in enumerate(sorted_ctors):
        end = (
            sorted_ctors[i + 1] if i + 1 < len(sorted_ctors) else CTORS_CODE_END
        )
        rows.append(f"sub_{start:08X},0x{start:08x},0x{end:08x},{end - start}")

    OUT_CSV.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Pin ghidra_output in recomp/atv2_scus_972_11.toml
    updated_toml, n_subs = re.subn(
        r'(?m)^ghidra_output\s*=\s*".*?"$',
        'ghidra_output = "recomp/atv2_functions.csv"',
        toml_text,
        count=1,
    )
    if n_subs != 1:
        raise RuntimeError(
            "Could not update ghidra_output in recomp/atv2_scus_972_11.toml"
        )
    TOML_PATH.write_text(updated_toml, encoding="utf-8")

    print(
        f"Wrote {len(rows)} functions to {OUT_CSV} "
        f"(.text={len(sorted_text)} [+{vtbl_added} vtable, +{code_ptr_added} code-ptr, +{syscall_added} syscall, +{j_jal_added} j/jal], .ctors={len(sorted_ctors)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
