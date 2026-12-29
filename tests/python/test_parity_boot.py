#!/usr/bin/env python3
"""Parity and deterministic fixture verification against boot_300f.oracle.jsonl."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = (
    REPO_ROOT / "tools" / "oracle" / "fixtures" / "boot_300f.oracle.jsonl"
)
MANIFEST_PATH = REPO_ROOT / "docs" / "binary-manifest.json"
RAM_MAP_PATH = REPO_ROOT / "docs" / "ram-map.json"
TOML_PATH = REPO_ROOT / "recomp" / "atv2_scus_972_11.toml"
POST_LIFT = REPO_ROOT / "scripts" / "post_lift.py"


class TestParityBoot(unittest.TestCase):
    def test_boot_oracle_fixture_invariants(self) -> None:
        self.assertTrue(
            FIXTURE_PATH.is_file(), f"Missing fixture: {FIXTURE_PATH}"
        )
        rows = [
            json.loads(line)
            for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), 300)
        for idx, row in enumerate(rows):
            self.assertEqual(row["frame"], idx)
            self.assertTrue(row["elf_loaded"])

        self.assertGreaterEqual(max(int(r["timer_ticks"]) for r in rows), 80)
        self.assertGreater(len({r["ram_crc32"] for r in rows}), 200)
        self.assertGreater(len({r["data_bss_crc32"] for r in rows}), 250)

    def test_manifest_ram_map_and_pinned_toml_alignment(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        ram_map = json.loads(RAM_MAP_PATH.read_text(encoding="utf-8"))
        self.assertIn("recompiler", manifest)
        self.assertEqual(manifest["recompiler"]["toolchain"], "PS2Recomp")
        self.assertIn("globals", ram_map)
        self.assertTrue(TOML_PATH.is_file())
        toml_text = TOML_PATH.read_text(encoding="utf-8")
        self.assertIn("skip = [", toml_text)
        stubs_block = toml_text.split("skip = [")[0].split("stubs = [")[-1]
        for lifted_addr in (
            "0x003684D0",  # cos (double GPR ABI)
            "0x003685F8",  # fabs (double GPR ABI)
            "0x00368650",  # floor (double GPR ABI)
            "0x00368D18",  # sin (double GPR ABI)
            "0x0036E788",  # guest PRNG seed (srand, updates _rand_next)
            "0x0036E7A0",  # guest PRNG (rand, updates _rand_next in RDRAM)
        ):
            self.assertNotIn(lifted_addr, stubs_block)

    def test_post_lift_idempotent_when_generated_present(self) -> None:
        gen_dir = REPO_ROOT / "generated" / "ps2recomp"
        if not gen_dir.is_dir():
            self.skipTest(
                "generated/ps2recomp not present in clean CI checkout"
            )
        proc = subprocess.run(
            [
                sys.executable,
                str(POST_LIFT),
                str(gen_dir),
                "--check-idempotent",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
