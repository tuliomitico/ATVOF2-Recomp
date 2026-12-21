#!/usr/bin/env python3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from check_no_drift import scan_repo


class CheckNoDriftTests(unittest.TestCase):
    def _scan_single(self, filename: str, content: str) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / filename
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return scan_repo(root)

    def test_clean_file_passes(self) -> None:
        violations = self._scan_single(
            "native/sim.cpp",
            "void step(int fixed_tick) { (void)fixed_tick; }\n",
        )
        self.assertEqual(violations, [])

    def test_blocks_wall_clock(self) -> None:
        violations = self._scan_single(
            "scripts/timer.py", "t = time.monotonic()\n"
        )
        self.assertTrue(any("[NO_WALL_CLOCK]" in v for v in violations))

    def test_blocks_host_rng(self) -> None:
        violations = self._scan_single("native/rng.cpp", "int r = rand();\n")
        self.assertTrue(any("[NO_HOST_RNG]" in v for v in violations))

    def test_blocks_float_delta_physics(self) -> None:
        violations = self._scan_single(
            "native/phys.cpp", "pos_x += vel_x * dt;\n"
        )
        self.assertTrue(
            any("[NO_FLOAT_DELTA_PHYSICS]" in v for v in violations)
        )

    def test_blocks_engine_physics_solver(self) -> None:
        violations = self._scan_single(
            "native/world.cpp", "b2World world(gravity);\n"
        )
        self.assertTrue(
            any("[NO_ENGINE_PHYSICS_SOLVER]" in v for v in violations)
        )

    def test_blocks_per_stage_hack(self) -> None:
        violations = self._scan_single(
            "scripts/track.py",
            "if track_id == 3:\n    boost = 2\n",
        )
        self.assertTrue(any("[NO_PER_STAGE_HACK]" in v for v in violations))

    def test_blocks_parity_without_oracle_fixture(self) -> None:
        violations = self._scan_single(
            "tests/python/test_parity_player.py",
            "def test_x(): assert 1 == 1\n",
        )
        self.assertTrue(
            any("[PARITY_REQUIRES_ORACLE_FIXTURE]" in v for v in violations)
        )

    def test_allows_parity_with_oracle_fixture(self) -> None:
        violations = self._scan_single(
            "tests/python/test_parity_player.py",
            "FIXTURE = 'tools/oracle/fixtures/boot_300f.oracle.jsonl'\n",
        )
        self.assertEqual(violations, [])

    def test_excludes_vendored_ps2recomp_trees(self) -> None:
        violations = self._scan_single(
            "native/ps2_runtime/src/lib/ps2_runtime.cpp",
            "auto t = std::chrono::steady_clock::now();\n",
        )
        self.assertEqual(violations, [])
        atv2_violations = self._scan_single(
            "native/runtime/custom.cpp",
            "auto t = std::chrono::steady_clock::now();\n",
        )
        self.assertTrue(
            any("[NO_WALL_CLOCK]" in v for v in atv2_violations)
        )


if __name__ == "__main__":
    unittest.main()
