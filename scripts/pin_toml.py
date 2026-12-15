#!/usr/bin/env python3
"""Deterministically pin recomp/atv2_scus_972_11.toml from docs/ram-map.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAM_MAP = ROOT / "docs" / "ram-map.json"
FUNC_HDR = ROOT / "generated" / "ps2recomp" / "ps2_recompiled_functions.h"
TOML_PATH = ROOT / "recomp" / "atv2_scus_972_11.toml"


def main() -> int:
    ram_map = json.loads(RAM_MAP.read_text(encoding="utf-8"))
    non_code_ranges = []
    for sec in ram_map["sections"]:
        if sec["name"] in (".vutext_dma", ".data_globals", ".rodata"):
            non_code_ranges.append(
                (int(sec["va_start"], 16), int(sec["va_end"], 16))
            )

    hdr_text = FUNC_HDR.read_text(encoding="utf-8")
    skip_names: list[str] = []
    for m in re.finditer(r"void ([A-Za-z0-9_]+)_0x([0-9a-fA-F]+)\(", hdr_text):
        base_name, addr = m.group(1), int(m.group(2), 16)
        if any(lo <= addr < hi for lo, hi in non_code_ranges):
            skip_names.append(f"{base_name}@0x{addr:08x}")

    toml_text = TOML_PATH.read_text(encoding="utf-8")
    # Keep guest PRNG symbols (0x0036E7A0 / 0x0036E788) as literal lifted MIPS code so _rand_next (0x00412270) is updated in RDRAM
    toml_text = toml_text.replace('  "rand@0x0036E7A0",\n', "")
    toml_text = toml_text.replace('  "srand@0x0036E788",\n', "")
    skip_block = (
        "skip = [\n" + "".join(f'  "{name}",\n' for name in skip_names) + "]\n"
    )

    # Remove any existing skip = [...] line or block and insert pinned skip block under [general]
    toml_text = re.sub(r"(?ms)^skip\s*=\s*\[.*?\]\s*\n?", "", toml_text)
    toml_text = toml_text.replace(
        "patch_cache = true\n",
        "patch_cache = true\n\n" + skip_block,
        1,
    )
    TOML_PATH.write_text(toml_text, encoding="utf-8")
    print(
        f"Pinned {len(skip_names)} non-code .vutext_dma/.rodata entries into skip list in {TOML_PATH}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
