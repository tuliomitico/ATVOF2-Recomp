# ATV Offroad Fury 2 Recomp

A native C++20 static recompilation of the PlayStation 2 game **ATV Offroad
Fury 2 (USA, v2.00)** (`SCUS-97211`).The game's own code is translated ahead of time into C++ and compiled to native machine code; the PS2 hardware it talks to is reproduced in software, and graphics run on **Vulkan**. Nothing generates code while the game runs.

> [!IMPORTANT]
> **You need your own original copy of the game.** ATVOF2-Recomp does not include or distribute ATV Offroad Fury 2. We only
> distribute the natively recompiled system that runs the game. To play, make a disc image of your own
> **ATV Offroad Fury 2 (USA, v2.00, SCUS-97211)** disc as a plain `.iso`.

## Current Progress & Parity Status

### Implemented & Verified

- **Boot & Static Recompilation (`SCUS-97211`)**: All `8,934` EE functions statically lifted via `PS2Recomp` with automated vtable `J`-thunk and `lui`/`addiu` code-pointer recovery (`scripts/generate_func_map.py`), pinned `sceCdDiskReady@0x00376408` stub, lifted `rand`/`srand` (`_rand_next` at `0x00412270`), `INTC_GS` VSync & W1C `GS_CSR` IRQ clearing, `INTC_VIF1` + `VIF1_FBRST.STC` 3-slot VRAM texture streaming stall/resume, `SetupThread(stack=-1)` main/async stack separation, R5900 `CVT.W.S` saturation, `dispatchGuestBranch` unwind epoch tracking across recursive yields, and non-resident `USBD.IRX` thread cleanup so `KEYBD.IRX` initializes cleanly.
- **Intro FMVs & Movie Playback (`RAINBOW.PSS`, `INTRO.PSS`, `ATTRACT*.PSS`)**: Integrated synchronous `sceMpegDemuxPssRing` PCM/ADPCM callback dispatch in `native/ps2_runtime/src/lib/Kernel/Stubs/MPEG.cpp` (fixing `kMpegStrPCM`/`kMpegStrADPCM` IDs, `0xC000`-byte EE audio ring buffer byte-shift white noise, and `EeDispatcherTransfer` exception stalls), stubbed `sceMpegIsEnd@0x003584B0` in `recomp/atv2_scus_972_11.toml` with Program End (`0xB9`) EOF finalization for clean transitions (`RAINBOW.PSS` → Safety Alert → `INTRO.PSS`), and fixed `TEST.ZTE` (bit 16) handling in `native/ps2_runtime/src/lib/gs/gs_cpu_backend.cpp:MakePixelPipeline()` so `TEST_1=0x1001` `640×448` MPEG sprite draws render visibly.
- **Menu Audio & `PS2SOUND.IRX` SFX/Streams (`UI.AUD`, `AUDIO.RES`)**: Shared EE/IOP ISO9660 and virtual-ISO LBN resolution integrated into `native/ps2_runtime/src/lib/iso_lbn_map.cpp` and `Helpers/Support.h:registerCdFile()`, plus `KE_EVF_ILPAT` (`-423`) immediate return for `WaitEventFlag`/`PollEventFlag` with `bits == 0` in `native/ps2_iop/src/emulator/core/iop_kernel.cpp:dispatchEventImport()` — unblocking `SoundEntry`/`StreamEntry` SPU2 playback without runtime RAM patches or SIF RPC wrappers.
- **Stable Real-Time IOP/SPU2 Audio at Low FPS (`IopAudioThread` + WSOLA Safety Net)**: Decoupled `IopAudioThread` in `native/ps2_runtime/src/lib/ps2_runtime.cpp` (enabled by default; `PS2X_AUDIO_ASYNC=0` falls back to EE-coupled stepping) paces IOP/SPU2 at 36.864 MHz real time in 256-frame slices with single-mutex EE-IOP synchronization and cross-thread `EeScheduler::postInvocation()`, keeping BGM and SFX at steady 48 kHz during framerate dips while `Spu2FrameRing` retains WSOLA time-stretching and a 64-frame linear underrun fade-in as a fallback.
- **60 FPS Menu Shell & VU1/GS Acceleration**: Cycle- and bit-exact `FastVU1Interpreter` + SSE4.1 `VU1BlockJit` (`native/ps2_runtime/src/lib/vu/vu1_fast.cpp`, `vu1_jit.cpp`) with direct block tail-chaining and active-XGKICK batching owned by `PS2Runtime` (`PS2X_VU1_FAST=0` falls back to reference `VU1Interpreter`), paired with `FastAsyncGSBackend` (`native/ps2_runtime/src/lib/gs/gs_fast_async_backend.cpp`, instantiated directly in `PS2Runtime::run()`) adding lazy 512-page `TEXFLUSH` tracking, depth-free Z-alias unblocking, degenerate/offscreen primitive culling, scanline-hoisted `PSMCT32`/`PSMT8`/`PSMT4` uploads, and GS/VIF1/VU1 fast paths — raising Main Menu, Single Player, Race Prep, and ATV & Rider Select from `4.2–4.8 FPS` to `59.6–60.0 FPS` (`0` audio underruns, `0` black frames).
- **3D Camera FOV & R5900 `double` `libm` ABI Fix**: Un-stubbed double-precision newlib functions `cos@0x003684D0`, `fabs@0x003685F8`, `floor@0x00368650`, and `sin@0x00368D18` in `recomp/atv2_scus_972_11.toml` and fixed `ps2_stubs::{sin,cos,floor,fabs}` in `native/ps2_runtime/src/lib/Kernel/Stubs/LibC.cpp` to pass/return 64-bit IEEE-754 `double` via GPRs `$a0 → $v0` (instead of COP1 `$f12 → $f0`), fixing corruption of the 6,001-entry trig lookup table (`0x00498930`) built by `sub_001AACC0` and restoring PCSX2-matching 3D camera zoom/FOV and ATV rotation on ATV & Rider Select (`Page07`) and across the engine (guarded by `atv2_runtime_tests` and `tests/python/test_parity_boot.py`).
- **Deterministic Verification & Parity Tooling**: Headless lockstep execution (`atv2_recomp --verify`), `boot_300f.oracle.jsonl` 300-frame libretro oracle parity, Unicorn R5900 ISA conformance fuzzer (`tools/isa_fuzzer/fuzzer.py`), 17-test bit-exact `atv2_vu1_tests` (`native_vu1_conformance`), 17-test `atv2_runtime_tests` (`native_runtime_contracts`), `atv2_subsystem_tests`, and static drift-prevention audit (`scripts/check_no_drift.py`).

## Target binary overview

| Property                   | Value                                                                       |
| -------------------------- | --------------------------------------------------------------------------- |
| Title                      | ATV Offroad Fury 2 (USA) (v2.00)                                            |
| Serial and video mode      | `SCUS-97211` (`NTSC`)                                                       |
| Architecture               | MIPS R5900 (`ELF32`, little-endian, `EF_MIPS_MACH_5900`, `eabi64`, `mips3`) |
| Original compiler          | `MW MIPS C Compiler (2.4.1.01) PlayStation2`                                |
| Main EE RAM                | 32 MiB (`0x00000000` to `0x01FFFFFF`)                                       |
| Entry point (`_start`)     | `0x00100008`                                                                |
| `main` function            | `0x00156210`                                                                |
| Global pointer (`$gp`)     | `0x00468ef0`                                                                |
| Boot config (`SYSTEM.CNF`) | `BOOT2 = cdrom0:\SCUS_972.11;1`, `VER = 2.00`, `VMODE = NTSC`               |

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
disc image. See [Getting started](docs/getting-started.md) for full prerequisite
details.

Follow these steps to build and run the project from the repository root:

1. Install Python tooling dependencies:

   ```bash
   poetry install --no-root
   ```

2. Configure and build the AOT recompiler tool (`ps2_recomp`), then lift
   `extracted/SCUS_972.11` into `generated/ps2recomp/` (first clone):

   ```bash
   cmake -B build -G Ninja
   cmake --build build --target ps2_recomp
   ./build/ps2_recomp recomp/atv2_scus_972_11.toml
   poetry run python scripts/post_lift.py generated/ps2recomp --check-idempotent
   ```

3. Reconfigure (so CMake picks up `generated/ps2recomp/*.cpp`) and build all
   native binaries and shaders:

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

## Principles

- Clean Architecture
- SOLID: Single Responsibility (SRP), Open/Closed (OCP), Liskov Substitution (LSP), Interface Segregation (ISP), Dependency Inversion (DIP)
- Separation of Concerns (SOC)
- Test-Driven Development (TDD)
- Don't Repeat Yourself (DRY)
- You Aren't Gonna Need It (YAGNI)
- Keep It Simple, Silly (KISS)
- Composition Over Inheritance
- Small Commits

## Design Patterns

- Dirty Flag
- Command Buffer (Batching)
- Arena Allocator / Object Pool
- Double / Ring Buffer
- Flyweight (Resource/State cache)
- Data Locality (Flat Arrays / SoA)
- Dispatch Tables (Jump Tables / Static Polymorphism)

## Repository layout

- `native/`: Host entry point (`game_main.cpp`), unit test fixtures
  (`subsystem_fixture.cpp`, `vu1_fixture.cpp`, `runtime_fixture.cpp`), vendored
  PS2 EE runtime (`ps2_runtime/`) and IOP emulator (`ps2_iop/`), HLE (`hle/`),
  GS/Vulkan (`gpu/`), SPU2 audio (`audio/`), and R5900 runtime and lockstep
  tools (`runtime/`).
- `tools/`: Host-side AOT MIPS R5900 static recompiler (`ps2recomp/`),
  libretro oracle harness and fixtures (`oracle/`), audit helpers (`audit/`),
  and the Unicorn R5900 ISA conformance fuzzer (`isa_fuzzer/`).
- `recomp/`: `PS2Recomp` TOML configuration (`atv2_scus_972_11.toml`) and
  authoritative function map (`atv2_functions.csv`).
- `generated/ps2recomp/`: Lifted C++ sources and headers produced by
  `ps2_recomp` (never edit these files manually).
- `scripts/`: Disc extraction, function map generation, TOML pinning, post-lift
  hook injection, and drift auditing.
- `tests/python/`: Python unit tests for boot oracle invariants, manifest
  alignment, idempotency, and drift-prevention rules.
- `THIRD_PARTY.md` & `licenses/`: Upstream provenance and licenses for vendored
  components.
- `extracted/`: Extracted disc files (`SCUS_972.11`, `SYSTEM.CNF`, `disc/`),
  and memory card directories (`mc0/`, `mc1/`).
