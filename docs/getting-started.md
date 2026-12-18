# Getting started

This guide explains how to prepare your environment, extract game assets from
your legal copy of **ATV Offroad Fury 2 (USA, v2.00)** (`SCUS-97211`), build
the toolchain and native binaries, and run the game.

## Prerequisites

Make sure your Linux host provides the following tools and development
libraries before configuring the build:

- A C++20 compiler (`g++` or `clang++`) with `x86-64` SSE4.1 support.
- `cmake` (3.24 or newer), `ninja`, and `pkg-config`.
- `glslc` (from `shaderc`) to compile GS shaders to SPIR-V.
- Vulkan loader and development headers.
- FFmpeg development libraries (`libavformat`, `libavcodec`, `libswresample`,
  `libswscale`, and `libavutil`).
- OpenGL, GLX, GLU, X11, and pthreads development packages.
- Python 3.11 or newer and Poetry (the repository pins Python tooling in
  `pyproject.toml` and `poetry.toml`, using `.venv/`).
- `bsdtar` or `7z` for extracting the ISO image.
- `git` for cloning and building `third_party/PS2Recomp` (network access is
  required on the first run of `./scripts/setup_ps2recomp.sh`).

## Prepare Python dependencies and disc files

You need an uncompressed ISO image of **ATV Offroad Fury 2 (USA) (v2.00)**
(`SCUS-97211`). To set up the Python environment and extract the disc files,
follow these steps from the repository root:

1. Install the Python development dependencies (`unicorn` for ISA conformance
   fuzzing):

   ```bash
   poetry install --no-root
   ```

2. Extract your ISO image into `extracted/disc/`:

   ```bash
   ./scripts/extract_disc.sh "/path/to/ATV Offroad Fury 2 (USA) (v2.00).iso" extracted/disc
   ```

3. Verify that `extracted/disc/SCUS_972.11` and `extracted/disc/SYSTEM.CNF`
   exist (or copy them to `extracted/SCUS_972.11` and `extracted/SYSTEM.CNF`).
   By default, `atv2_recomp` checks `extracted/disc/SCUS_972.11` first and falls
   back to `extracted/SCUS_972.11`.

## Build PS2Recomp and atv2_recomp

The native build links against static libraries compiled from
`third_party/PS2Recomp` (`libps2_runtime.a`, `libps2_iop.a`, and `libraylib.a`).
Follow these steps to build both the recompiler toolchain and the game binary:

1. Clone and build `third_party/PS2Recomp`:

   ```bash
   ./scripts/setup_ps2recomp.sh
   ```

   This script configures `third_party/PS2Recomp/build` with Ninja and builds
   the `ps2_recomp`, `ps2_analyzer`, and `ps2_runtime` targets.

2. Configure the main CMake project from the repository root:

   ```bash
   cmake -B build -G Ninja
   ```

3. Build all native targets (`atv2_shaders`, `atv2_subsystems`,
   `atv2_generated`, `atv2_recomp`, `atv2_subsystem_tests`, and
   `atv2_vu1_tests`):

   ```bash
   cmake --build build
   ```

## Run in play mode

`atv2_recomp` defaults to play mode (`--play`) when `--verify` isn't passed.
Because the game issues raw logical block number (LBN) reads through
`sceCdRead`, pass `--iso` pointing to your ISO file (or place the image at
`extracted/ATV2.iso` for automatic detection).

Run the game with the following command:

```bash
./build/atv2_recomp --play --iso "/path/to/ATV Offroad Fury 2 (USA) (v2.00).iso"
```

Play mode enables the asynchronous `FastAsyncGSBackend` rasterizer by default.
Set `PS2X_GS_ASYNC=0` in the environment to force synchronous GS rasterization.

### Play mode flags

| Flag | Default | Description |
| --- | --- | --- |
| `--play` | Enabled by default | Launches the interactive window and runtime loop. |
| `--elf <path>` | `extracted/disc/SCUS_972.11` or `extracted/SCUS_972.11` | Path to the target PS2 ELF executable. |
| `--cd-root <dir>` | `extracted/disc` (or ELF parent directory) | Root directory for extracted disc files and host I/O. |
| `--iso <path>` | `extracted/ATV2.iso` (if present) | ISO image path used for raw LBN `sceCdRead` sector reads. |
| `--mc-root <dir>` | `extracted/mc0` | Directory used for virtual Memory Card storage. |
| `--title <string>` | `ATV Offroad Fury 2 (USA v2.00) \| Static Recomp` | Window title string. |
| `--widescreen-hor-plus <0\|1>` | `0` | Enables (`1`) or disables (`0`) Hor+ widescreen projection scaling. |
| `--subtick-interp <0\|1>` | `0` | Enables (`1`) or disables (`0`) sub-tick camera and vehicle pose snapshots. |

### Default controls

Play mode supports SDL gamepads as well as the following keyboard bindings:

| PS2 input | Keyboard key |
| --- | --- |
| D-Pad | Arrow keys |
| Left Analog Stick | `W`, `A`, `S`, `D` |
| Square / Cross / Circle / Triangle | `Z` / `X` / `C` / `V` |
| L1 / R1 / L2 / R2 | `Q` / `E` / `1` / `3` |
| Start | `Enter` |
| Select | `Right Shift` |

## Run in verification mode

To run headless deterministic lockstep verification comparing the lifted
recompiled functions against the reference `R5900Interpreter`, pass `--verify`:

```bash
./build/atv2_recomp --verify --frames 10000
```

See [Verification and determinism](verification-and-determinism.md) for all
`--verify` flags, output fields, and test suites.
