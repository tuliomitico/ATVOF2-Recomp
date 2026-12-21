#!/usr/bin/env python3
"""Static drift-prevention audit for deterministic recompilation."""

from __future__ import annotations

import re
import sys
from pathlib import Path

SOURCE_EXTENSIONS = {
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".py",
    ".rs",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".cs",
    ".gd",
}

EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    "build",
    "private",
    "generated",
    "extracted",
    "assets",
    "roms",
    "docs",
    "third_party",
    ".venv",
}

EXCLUDED_REL_PATHS = {
    "scripts/check_no_drift.py",
    "tests/python/test_check_no_drift.py",
    "tools/oracle/libretro_minimal.h",
}

EXCLUDED_REL_PREFIXES = (
    "native/ps2_runtime/",
    "native/ps2_iop/",
    "tools/ps2recomp/",
)

RULE_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "NO_WALL_CLOCK",
        "Wall-clock or host high-resolution timer API is forbidden",
        re.compile(
            r"\b(?:"
            r"time\.time|time\.monotonic|time\.perf_counter|datetime\.now|"
            r"steady_clock|system_clock|high_resolution_clock|"
            r"gettimeofday|clock_gettime|QueryPerformanceCounter|"
            r"SDL_GetTicks|SDL_GetPerformanceCounter|glfwGetTime|"
            r"performance\.now|Date\.now"
            r")\b"
        ),
    ),
    (
        "NO_HOST_RNG",
        "Host PRNG API is forbidden; use mapped target RNG state",
        re.compile(
            r"\b(?:"
            r"random\.random|random\.randint|random\.uniform|random\.choice|"
            r"random\.randrange|random\.seed|"
            r"std::random_device|std::mt19937|std::default_random_engine|"
            r"arc4random|getrandom|Math\.random|os\.urandom"
            r")\b"
            r"|(?<![A-Za-z0-9_.:>])(?:rand|srand)\s*\("
        ),
    ),
    (
        "NO_FLOAT_DELTA_PHYSICS",
        "Float variable delta-time physics integration is forbidden; use fixed-step deterministic tick",
        re.compile(
            r"\b(?:delta_time|deltaTime|frame_time|frameTime|GetFrameTime)\b"
            r"|\bdt\s*\*(?!=)"
            r"|(?<!\*)\*\s*dt\b"
        ),
    ),
    (
        "NO_ENGINE_PHYSICS_SOLVER",
        "Third-party physics solver is forbidden",
        re.compile(
            r"\b(?:"
            r"pybullet|pymunk|Box2D|b2World|btDynamicsWorld|btRigidBody|"
            r"PxPhysics|PhysX|JPH::PhysicsSystem|rapier|chipmunk"
            r")\b"
            r"|ode/ode\.h"
        ),
    ),
    (
        "NO_PER_STAGE_HACK",
        "Per-stage/track/level conditional hack is forbidden",
        re.compile(
            r"\b(?:if|elif|else\s+if|switch)\b[^\n;]*\b(?:stage|level|track|event)_?(?:id|name|num|index)\s*(?:==|!=|\bin\b|\()"
            r"|[\"']t\d{2}_[a-z0-9_]+[\"']"
        ),
    ),
]


def _is_excluded(rel_path: Path) -> bool:
    rel_str = rel_path.as_posix()
    if rel_str in EXCLUDED_REL_PATHS:
        return True
    if rel_str.startswith(EXCLUDED_REL_PREFIXES):
        return True
    for part in rel_path.parts[:-1]:
        if part in EXCLUDED_DIRS:
            return True
    return False


def scan_repo(root: Path) -> list[str]:
    violations: list[str] = []
    root = root.resolve()

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if _is_excluded(rel):
            continue
        if path.suffix not in SOURCE_EXTENSIONS:
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            violations.append(f"{rel.as_posix()}:0: [IO_ERROR] {exc}")
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule, desc, pattern in RULE_PATTERNS:
                if pattern.search(line):
                    violations.append(
                        f"{rel.as_posix()}:{lineno}: [{rule}] {desc}"
                    )

        if "parity" in rel.name.lower() and ".oracle.jsonl" not in text:
            violations.append(
                f"{rel.as_posix()}:1: [PARITY_REQUIRES_ORACLE_FIXTURE] "
                "Parity test must load an .oracle.jsonl fixture"
            )

    return violations


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else Path.cwd()
    violations = scan_repo(target)
    if violations:
        for v in violations:
            print(v, file=sys.stderr)
        return 1
    print(f"check_no_drift: OK ({target.resolve()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
