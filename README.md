# ATV Offroad Fury 2 Recomp

A native C++20 static recompilation of the PlayStation 2 game **ATV Offroad
Fury 2 (USA, v2.00)** (`SCUS-97211`).

Instead of emulating the MIPS R5900 Emotion Engine CPU at runtime, this project
lifts the original `SCUS_972.11` ELF executable into native C++ using
`PS2Recomp` and pairs the generated code with high-level emulation (HLE)
subsystems, Vulkan rendering, SPU2 audio, and deterministic verification tools.

## Target binary overview

| Property | Value |
| --- | --- |
| Title | ATV Offroad Fury 2 (USA) (v2.00) |
| Serial and video mode | `SCUS-97211` (`NTSC`) |
| Architecture | MIPS R5900 (`ELF32`, little-endian, `EF_MIPS_MACH_5900`, `eabi64`, `mips3`) |
| Original compiler | `MW MIPS C Compiler (2.4.1.01) PlayStation2` |
| Main EE RAM | 32 MiB (`0x00000000` to `0x01FFFFFF`) |
| Entry point (`_start`) | `0x00100008` |
| `main` function | `0x00156210` |
| Global pointer (`$gp`) | `0x00468ef0` |
| Boot config (`SYSTEM.CNF`) | `BOOT2 = cdrom0:\SCUS_972.11;1`, `VER = 2.00`, `VMODE = NTSC` |

## Documentation

Read the guides in `docs/` to set up, build, verify, and extend the project:

- [Getting started](docs/getting-started.md): Install dependencies, extract
  disc assets, build `PS2Recomp` and `atv2_recomp`, and launch the game.
- [Architecture](docs/architecture.md): Explore the play-mode runtime, native
  HLE subsystems, GS/Vulkan pipeline, SPU2 DSP, and enhancement hooks.
- [Recompilation pipeline](docs/recompilation-pipeline.md): Learn how function
  discovery, TOML pinning, C++ lifting, and idempotent post-lift hooks work.
- [Verification and determinism](docs/verification-and-determinism.md): Run
  lockstep verification, CTest suites, the R5900 ISA fuzzer, the libretro
  oracle, and the static drift audit.

Reference metadata files in `docs/`:

- [Binary manifest](docs/binary-manifest.json): ISO, ELF, boot configuration,
  and pinned `PS2Recomp` metadata.
- [RAM map](docs/ram-map.json): Memory sections, global pointers, PRNG state,
  input polling, and game struct offsets.

## Quick start

Before building, ensure you have extracted your legally owned NTSC USA v2.00
disc image and built `third_party/PS2Recomp`. See
[Getting started](docs/getting-started.md) for full prerequisite details.

Follow these steps to build and run the project from the repository root:

1. Install Python tooling dependencies:

   ```bash
   poetry install --no-root
   ```

2. Build `PS2Recomp` (required once):

   ```bash
   ./scripts/setup_ps2recomp.sh
   ```

3. Configure and build the native binaries and shaders:

   ```bash
   cmake -B build -G Ninja
   cmake --build build
   ```

4. Launch the game in play mode (pass `--iso` so raw sector reads succeed):

   ```bash
   ./build/atv2_recomp --play --iso "/path/to/ATV Offroad Fury 2 (USA) (v2.00).iso"
   ```

5. Run the deterministic verification suite:

   ```bash
   ctest --test-dir build --output-on-failure
   ```

## Repository layout

- `native/`: Host entry point (`game_main.cpp`), unit test fixture
  (`subsystem_fixture.cpp`), HLE (`hle/`), GS/Vulkan (`gpu/`), SPU2 audio
  (`audio/`), and R5900 runtime and lockstep tools (`runtime/`).
- `recomp/`: `PS2Recomp` TOML configuration (`atv2_scus_972_11.toml`) and
  authoritative function map (`atv2_functions.csv`).
- `generated/ps2recomp/`: Lifted C++ sources and headers produced by
  `PS2Recomp` (never edit these files manually).
- `scripts/`: Disc extraction, `PS2Recomp` setup, function map generation, TOML
  pinning, post-lift hook injection, and drift auditing.
- `tools/`: Libretro oracle harness and fixtures (`oracle/`), and the Unicorn
  R5900 ISA conformance fuzzer (`isa_fuzzer/`).
- `tests/python/`: Python unit tests for boot oracle invariants, manifest
  alignment, idempotency, and drift-prevention rules.
- `third_party/PS2Recomp/`: Submodule or cloned `PS2Recomp` compiler and
  runtime libraries.
- `extracted/`: Extracted disc files (`SCUS_972.11`, `SYSTEM.CNF`, `disc/`),
  and memory card directories (`mc0/`, `mc1/`).
