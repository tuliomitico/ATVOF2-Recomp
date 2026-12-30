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
- OpenGL, EGL, GLX, GLU, X11, and pthreads development packages (`EGL` is
  required to build the optional OpenGL 4.3 Core GS fallback).
- Python 3.11 or newer and Poetry (the repository pins Python tooling in
  `pyproject.toml` and `poetry.toml`, using `.venv/`).
- `bsdtar` or `7z` for extracting the ISO image.
- `git` for CMake `FetchContent` dependencies (`raylib`, `ELFIO`, `toml11`,
  `fmt`, `libdwarf`, `rabbitizer`); network access is required on first
  configure.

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

## Build tools, lift ELF, and build `atv2_recomp`

The `PS2Recomp` AOT tool (`tools/ps2recomp/`) and customized EE/IOP runtime
libraries (`native/ps2_runtime/`, `native/ps2_iop/`) are version-controlled
directly in this repository and built from a single unified CMake project:

1. Configure CMake and build the AOT recompiler tool (`ps2_recomp`):

   ```bash
   cmake -B build -G Ninja
   cmake --build build --target ps2_recomp
   ```

2. Lift `extracted/SCUS_972.11` into `generated/ps2recomp/` and apply post-lift
   hooks (required once on a fresh clone, or whenever `recomp/` changes):

   ```bash
   ./build/ps2_recomp recomp/atv2_scus_972_11.toml
   poetry run python scripts/post_lift.py generated/ps2recomp --check-idempotent
   ```

3. Reconfigure so CMake picks up `generated/ps2recomp/*.cpp`, then build all
   native targets (`ps2_recomp`, `ps2_iop`, `ps2_runtime`, `ps2_gs_vk_shaders`,
   `atv2_shaders`, `atv2_subsystems`, `atv2_generated`, `atv2_recomp`,
   `atv2_subsystem_tests`, `atv2_vu1_tests`, and `atv2_runtime_tests`):

   ```bash
   cmake -B build -G Ninja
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

Play mode selects the GS rasterizer backend in the order **Vulkan 1.3 ->
OpenGL 4.3 Core -> CPU (`FastAsyncGSBackend`)** and enables
`FastVU1Interpreter` / `VU1BlockJit` by default. You can override runtime
behavior with environment variables:

- `PS2X_GS_BACKEND=vulkan|opengl|cpu`: Selects the preferred GS backend
  (`vulkan` by default; `gl` is accepted as an alias for `opengl`; OpenGL
  support requires CMake option `PS2X_ENABLE_OPENGL_GS=ON` and `EGL` headers).
- `PS2X_GS_ASYNC=0`: Runs the CPU GS backend synchronously.
- `PS2X_GS_THREADS=<N>` / `PS2X_GS_STATS=1`: Configures CPU GS worker thread
  count and prints CPU rasterizer flush statistics.
- `PS2X_VU1_FAST=0`: Falls back from `FastVU1Interpreter`/`VU1BlockJit` to the
  reference `VU1Interpreter`.
- `PS2X_AUDIO_ASYNC=0`: Disables the decoupled real-time `IopAudioThread` and
  couples IOP/SPU2 audio advancement back to EE cycles (enabled by default so
  music and SFX stay at 48 kHz during framerate drops).
- `PS2X_PERF_LOG=1`: Prints periodic 5-second `[vkgs]` / `[glgs]`, VU1, and
  frame performance stats.
- `PS2X_GL_DEBUG=1`: Enables `GL_KHR_debug` messages from `GSOpenGLBackend`.
- `PS2X_AUDIO_CAPTURE=<path>` / `PS2X_TRACE_CALLS=1`: Records SPU2 PCM output
  to a WAV file or enables opt-in call tracing (`ps2_log.txt`).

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
