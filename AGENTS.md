# AGENTS.md

This file guides every AI coding agent (Claude Code, Codex, OpenCode and others) working in this repository. `GEMINI.md` only points here.

## Target Binary Invariants

- **Game**: ATV Offroad Fury 2 (USA, v2.00, NTSC) — `SCUS-97211` (`MW MIPS C Compiler (2.4.1.01) PlayStation2`), MIPS R5900 `ELF32` little-endian, 32 MiB EE RAM (`0x00000000..0x01FFFFFF`).
- **Key addresses**: `_start = 0x00100008`, `main = 0x00156210`, `$gp = 0x00468ef0`, guest PRNG `_rand_next = 0x00412270`. Full metadata/symbols: `docs/binary-manifest.json` and `docs/ram-map.json`.

## Setup & Build Commands

- **Python tooling** (in-project `.venv/` via `poetry.toml`, `poetry`/`python` managed by `mise.toml`; `CMakeLists.txt` auto-detects `.venv/bin/python` — use `.venv/bin/python` directly in non-interactive shells if `poetry` isn't on `PATH`):
  ```bash
  poetry install --no-root
  ```
- **Build `third_party/PS2Recomp` once** (clones/builds `ps2_recomp`, `ps2_analyzer`, `ps2_runtime` in `third_party/PS2Recomp/build`):
  ```bash
  ./scripts/setup_ps2recomp.sh
  ```
- **Configure & build native targets** (requires `cmake >= 3.24`, `ninja`, `glslc`, Vulkan, FFmpeg `libav*`/`libsw*`, OpenGL/GLX/GLU):
  ```bash
  cmake -B build -G Ninja
  cmake --build build
  ```
- **Focused target rebuilds**:
  ```bash
  cmake --build build --target atv2_recomp
  cmake --build build --target atv2_subsystem_tests
  cmake --build build --target atv2_vu1_tests
  cmake --build build --target atv2_shaders
  ```
- **Play mode**: pass `--iso` (or place image at `extracted/ATV2.iso`) because ATV2 issues raw LBN `sceCdRead` calls; `--cd-root` alone is insufficient for raw sector reads:
  ```bash
  ./build/atv2_recomp --play --iso "/path/to/ATV Offroad Fury 2 (USA) (v2.00).iso"
  ```

## Verification & Single-Test Commands

- **All CTest suites** (`native_subsystems`, `native_vu1_conformance`, `python_native_contracts`, `python_no_drift_audit`):
  ```bash
  ctest --test-dir build --output-on-failure
  ```
- **Single CTest or native test binary**:
  ```bash
  ctest --test-dir build -R native_vu1_conformance --output-on-failure
  ./build/atv2_subsystem_tests
  ./build/atv2_vu1_tests
  ```
- **Single Python test module**:
  ```bash
  poetry run python -m unittest tests.python.test_check_no_drift -v
  poetry run python -m unittest tests.python.test_parity_boot -v
  ```
- **Exact CI checks** (`.github/workflows/ci.yml` — run all four before finishing):
  ```bash
  poetry run python scripts/check_no_drift.py
  poetry run python -m json.tool docs/binary-manifest.json > /dev/null
  poetry run python -m json.tool docs/ram-map.json > /dev/null
  poetry run python tools/oracle/verify_oracle.py tools/oracle/fixtures/boot_300f.oracle.jsonl 300
  poetry run python -m unittest discover -s tests/python -p "test_*.py" -v
  ```
- **Headless lockstep verification** (defaults to `--elf extracted/SCUS_972.11 --frames 10000`, prints JSON summary, exits `0` only with `divergences == 0`):
  ```bash
  ./build/atv2_recomp --verify --frames 10000
  ```
- **R5900 ISA conformance fuzzer** (compiles `build/libisa_conformance.so` and checks `r5900_isa_ops.cpp` against Unicorn):
  ```bash
  poetry run python tools/isa_fuzzer/fuzzer.py
  ```
- **Libretro oracle binary** (`tools/oracle/atv2_oracle`): `make -C tools/oracle`

## Re-Lift Pipeline (Exact Order Required)

`generated/ps2recomp/` is gitignored and **must never be edited by hand**. Changes to lifted code go through `recomp/atv2_scus_972_11.toml`, `scripts/generate_func_map.py`, `scripts/pin_toml.py`, or `scripts/post_lift.py`:

```bash
poetry run python scripts/generate_func_map.py
./third_party/PS2Recomp/build/ps2xRecomp/ps2_recomp recomp/atv2_scus_972_11.toml
# If section bounds/symbols changed, refresh non-code skips and re-lift:
poetry run python scripts/pin_toml.py
./third_party/PS2Recomp/build/ps2xRecomp/ps2_recomp recomp/atv2_scus_972_11.toml
# Required after every lift (must stay idempotent; asserted by test_parity_boot.py):
poetry run python scripts/post_lift.py generated/ps2recomp --check-idempotent
cmake --build build
```

- Keep `rand@0x0036E7A0` and `srand@0x0036E788` lifted (not stubbed) so `_rand_next` (`0x00412270`) updates in guest RDRAM (`test_parity_boot.py` asserts this).
- Keep `sceCdDiskReady@0x00376408` pinned in `recomp/atv2_scus_972_11.toml` `stubs` (`ps2xIOP` does not serve SIF RPC `0x8000059A`). Note `sub_00376B78` is `sceCdPowerOff(int*)`, not `sceCdTrayReq`.

## Architecture & Runtime Gotchas

- **Two runtime layers share `atv2_generated`**:
  - `--play` (`native/game_main.cpp:run_play_mode()`): uses `third_party/PS2Recomp`'s `PS2Runtime` + `ps2xIOP` + `raylib`, layered with ATV2 runtime overrides installed _after_ `runtime.loadELF()` (because `loadELF()` calls `configureIoPathsFromElf()` and resets I/O paths).
  - `--verify` & `atv2_subsystem_tests`: run on isolated deterministic `atv2_subsystems` (`native/{hle,gpu,audio}`, `r5900_isa_ops`, `enhancement_hooks`) + `R5900Interpreter`.
- **Prefer `native/runtime/` overrides over editing `third_party/PS2Recomp`**: `third_party/` is gitignored and holds local engine patches. Hook behavior non-invasively in `native/game_main.cpp` via `runtime.replaceFunction()`, `PS2Memory::setVu1MscalCallback()`/`setVu1MscntCallback()`, or `runtime.gs().setRasterBackend()` (see `mpeg_audio_demux.cpp`, `ps2sound_overrides.cpp`, `vu1_fast.cpp`/`vu1_jit.cpp`, `gs_menu_opt.cpp`).
- **`PS2X_GS_ASYNC` override quirk**: `native/runtime/gs_menu_opt.cpp` reads `PS2X_GS_ASYNC` (`0` = sync, default async) to configure `FastAsyncGSBackend`, then forces `setenv("PS2X_GS_ASYNC", "0", 1)` so `PS2Runtime::run()` does not overwrite the custom raster backend.
- **Build quirks (`native/CMakeLists.txt`)**:
  - `atv2_generated` uses `UNITY_BUILD ON` (`UNITY_BUILD_BATCH_SIZE 64`), PCH, and `-O1`; `atv2_recomp` links `-flto=auto` and lists `atv2_generated` twice around `libps2_runtime.a`/`libps2_iop.a`/`libraylib.a` to satisfy static circular symbol resolution.
  - `vu1_fast.cpp`, `vu1_jit.cpp`, and `gs_menu_opt.cpp` are compiled at `-O3` (other `atv2_recomp` sources use `-O2`).
  - Keep `ATV2_STRICT_FLAGS` (`-fno-strict-aliasing -fno-fast-math -ffp-contract=off -frounding-math -fno-associative-math -fno-reciprocal-math -mfpmath=sse -msse4.1`) on all native targets to match R5900 FP semantics.

## Determinism & Drift Audit (`scripts/check_no_drift.py`)

`scripts/check_no_drift.py` scans all tracked source files (`.c/.cpp/.h/.hpp/.py/...`, excluding `build/`, `generated/`, `extracted/`, `docs/`, `third_party/`, `.venv/`, `assets/`, `roms/`, `private/`) and fails CI on:

- `NO_WALL_CLOCK`: host clocks/timers (`steady_clock`, `system_clock`, `high_resolution_clock`, `gettimeofday`, `clock_gettime`, `SDL_GetTicks`, `glfwGetTime`, `time.time`, `time.monotonic`, `time.perf_counter`, `datetime.now`, etc.).
- `NO_HOST_RNG`: `rand(`, `srand(`, `std::mt19937`, `std::random_device`, `random.*`, `os.urandom`, etc. Use guest RDRAM RNG state or an explicit deterministic PRNG (e.g., `SplitMix64`).
- `NO_FLOAT_DELTA_PHYSICS`: identifiers `delta_time`, `deltaTime`, `frame_time`, `frameTime`, `GetFrameTime`, **and any `dt *` or `* dt` expression** (even in non-physics code—avoid naming variables `dt`).
- `NO_ENGINE_PHYSICS_SOLVER`: third-party physics solvers (`Box2D`, `Bullet`, `PhysX`, `JPH::PhysicsSystem`, `rapier`, `pybullet`, `pymunk`, `ode/ode.h`).
- `NO_PER_STAGE_HACK`: conditionals comparing `stage/level/track/event_{id,name,num,index}` or `"tNN_..."` track string literals.
- `PARITY_REQUIRES_ORACLE_FIXTURE`: any source file with `parity` in its filename must reference an `.oracle.jsonl` fixture.

## Code style

- Functions: 4-20 lines. Split if longer.
- Files: under 500 lines. Split by responsibility.
- One thing per function, one responsibility per module (SRP).
- Names: specific and unique. Avoid `data`, `handler`, `Manager`.
  Prefer names that return <5 grep hits in the codebase.
- Types: explicit. No `Dict`, no untyped functions.
- No code duplication. Extract shared logic into a function/module.
- Early returns over nested ifs. Max 2 levels of indentation.
- Exception messages must include the offending value and expected shape.

## Comments

- Keep your own comments. Don't strip them on refactor — they carry
  intent and provenance.
- Write WHY, not WHAT. Skip `// increment counter` above `i++`.
- Docstrings on public functions: intent + one usage example.
- Reference issue numbers / commit SHAs when a line exists because
  of a specific bug or upstream constraint.

## Formatting

- Use the language default formatter (`black`, C++ formatter that idk). Don't discuss style beyond that.

## Logging

- Structured JSON when logging for debugging / observability.
- Plain text only for user-facing CLI output

## Workflow

- Ask the owner only for decisions and gameplay tests, not code review.

## Further References

- Guides: `docs/getting-started.md`, `docs/architecture.md`, `docs/recompilation-pipeline.md`, `docs/verification-and-determinism.md`.
- Local investigation notes (if present): `.notebook/INDEX.md` (boot flow, PS2Recomp gotchas, MPEG/PS2SOUND audio, VU1 JIT, and GS menu performance).
