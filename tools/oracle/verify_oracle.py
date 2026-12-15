#!/usr/bin/env python3
import json
import sys
from pathlib import Path

REQUIRED_KEYS = {
    "frame",
    "elf_loaded",
    "input_mask",
    "timer_ticks",
    "rng_state",
    "game",
    "camera",
    "player",
    "opponents",
    "data_bss_crc32",
    "ram_crc32",
}


def verify_oracle_jsonl(path: Path, expected_frames: int = 300) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Oracle fixture not found: {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != expected_frames:
        raise AssertionError(
            f"Expected {expected_frames} frames, got {len(lines)}"
        )

    ram_crcs = set()
    bss_crcs = set()
    elf_loaded_frames = []
    timer_ticks = []
    game_ptrs = set()

    for idx, line in enumerate(lines):
        rec = json.loads(line)
        missing = REQUIRED_KEYS - rec.keys()
        if missing:
            raise AssertionError(f"Frame {idx} missing keys: {sorted(missing)}")
        if rec["frame"] != idx:
            raise AssertionError(
                f"Non-sequential frame index: expected {idx}, got {rec['frame']}"
            )
        ram_crcs.add(rec["ram_crc32"])
        bss_crcs.add(rec["data_bss_crc32"])
        if rec["elf_loaded"]:
            elf_loaded_frames.append(idx)
        timer_ticks.append(rec["timer_ticks"])
        game_ptrs.add(rec["game"]["ptr"])

    if len(ram_crcs) <= 1:
        raise AssertionError(
            "ram_crc32 never changed across 300 frames (emulation did not advance)"
        )
    if not elf_loaded_frames:
        raise AssertionError(
            "SCUS_972.11 ELF entry instruction was never loaded in EE RAM"
        )

    return {
        "frames": len(lines),
        "unique_ram_crc32": len(ram_crcs),
        "unique_data_bss_crc32": len(bss_crcs),
        "first_elf_loaded_frame": elf_loaded_frames[0],
        "elf_loaded_count": len(elf_loaded_frames),
        "max_timer_ticks": max(timer_ticks),
        "game_ptrs": sorted(game_ptrs),
    }


def main() -> int:
    if len(sys.argv) < 2:
        print(
            "Usage: verify_oracle.py <path.oracle.jsonl> [expected_frames]",
            file=sys.stderr,
        )
        return 2
    path = Path(sys.argv[1])
    expected = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    summary = verify_oracle_jsonl(path, expected)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
