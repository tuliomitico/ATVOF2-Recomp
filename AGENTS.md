# AGENTS.md

This file guides every AI coding agent (Claude Code, Codex, OpenCode, Antigravity and others) working in this repository. `GEMINI.md` only points here.

## Target Binary Invariants

- **Game**: ATV Offroad Fury 2 (USA, v2.00, NTSC) — `SCUS-97211` (`MW MIPS C Compiler (2.4.1.01) PlayStation2`), MIPS R5900 `ELF32` little-endian, 32 MiB EE RAM (`0x00000000..0x01FFFFFF`).
- **Key addresses**: `_start = 0x00100008`, `main = 0x00156210`, `$gp = 0x00468ef0`, guest PRNG `_rand_next = 0x00412270`. Full metadata/symbols: `docs/binary-manifest.json` and `docs/ram-map.json`.

## Setup & Build Commands

- **Python tooling** (in-project `.venv/` via `poetry.toml`, `poetry`/`python` managed by `mise.toml`; `CMakeLists.txt` auto-detects `.venv/bin/python` — use `.venv/bin/python` directly in non-interactive shells if `poetry` isn't on `PATH`):
  ```bash
  poetry install --no-root
  ```
- **Configure & build native targets and AOT tools** (defaults `CMAKE_BUILD_TYPE=Release`; requires `cmake >= 3.24`, `ninja`, `glslc`, Vulkan, FFmpeg `libav*`/`libsw*`, OpenGL/GLX/GLU, plus `EGL`/`X11` for the optional OpenGL 4.3 Core GS fallback; network access is needed on first configure for CMake `FetchContent` deps `raylib`, `ELFIO`, `toml11`, `fmt`, `libdwarf`, `rabbitizer`):
  ```bash
  cmake -B build -G Ninja
  cmake --build build
  ```
  - On a clean checkout without `generated/ps2recomp/*.cpp`, CMake skips `atv2_generated` and `atv2_recomp` while still building `ps2_recomp` and all three native test fixtures (`atv2_subsystem_tests`, `atv2_vu1_tests`, `atv2_runtime_tests`); lift first and reconfigure.
  - Useful CMake toggles: `-DATV2_BUILD_TOOLS=OFF`, `-DPS2X_ENABLE_VULKAN_GS=OFF`, `-DPS2X_ENABLE_OPENGL_GS=OFF`, `-DPS2X_ENABLE_FFMPEG=OFF`, `-DPS2X_ENABLE_AGRESSIVE_LOGS=ON`.
- **Focused target rebuilds**:
  ```bash
  cmake --build build --target ps2_recomp
  cmake --build build --target atv2_recomp
  cmake --build build --target atv2_subsystem_tests
  cmake --build build --target atv2_vu1_tests
  cmake --build build --target atv2_runtime_tests
  cmake --build build --target atv2_shaders
  cmake --build build --target ps2_gs_vk_shaders
  ```
- **Play mode**: pass `--iso` (or place image at `extracted/ATV2.iso`) because ATV2 issues raw LBN `sceCdRead` calls; `--cd-root` alone is insufficient for raw sector reads:
  ```bash
  ./build/atv2_recomp --play --iso "/path/to/ATV Offroad Fury 2 (USA) (v2.00).iso"
  ```

## Verification & Single-Test Commands

- **All CTest suites** (`native_subsystems`, `native_vu1_conformance`, `native_runtime_contracts`, `python_native_contracts`, `python_no_drift_audit`):
  ```bash
  ctest --test-dir build --output-on-failure
  ```
- **Single CTest or native test binary**:
  ```bash
  ctest --test-dir build -R native_vu1_conformance --output-on-failure
  ./build/atv2_subsystem_tests
  ./build/atv2_vu1_tests
  ./build/atv2_runtime_tests
  ```
- **Single Python test module**:
  ```bash
  poetry run python -m unittest tests.python.test_check_no_drift -v
  poetry run python -m unittest tests.python.test_parity_boot -v
  ```
- **Exact CI checks** (`.github/workflows/ci.yml` — run all six before finishing):
  ```bash
  poetry run python scripts/check_no_drift.py
  poetry run black --check --exclude '(\.venv|assets|build|extracted|generated|mc0|mc1|private|roms|third_party|native/ps2_runtime|native/ps2_iop|tools/ps2recomp)' .
  poetry run pylint --errors-only scripts tests/python tools/oracle/verify_oracle.py tools/isa_fuzzer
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
cmake --build build --target ps2_recomp
poetry run python scripts/generate_func_map.py
./build/ps2_recomp recomp/atv2_scus_972_11.toml
# If section bounds/symbols changed, refresh non-code skips and re-lift:
poetry run python scripts/pin_toml.py
./build/ps2_recomp recomp/atv2_scus_972_11.toml
# Required after every lift (must stay idempotent; asserted by test_parity_boot.py):
poetry run python scripts/post_lift.py generated/ps2recomp --check-idempotent
cmake -B build -G Ninja
cmake --build build
```

- Keep `rand@0x0036E7A0`, `srand@0x0036E788`, and software-`double` libm functions `cos@0x003684D0`, `fabs@0x003685F8`, `floor@0x00368650`, `sin@0x00368D18` lifted (not stubbed) so `_rand_next` (`0x00412270`) updates in guest RDRAM and R5900 GPR `$a0 -> $v0` double ABI is preserved (`test_parity_boot.py` asserts these).
- Keep `sceCdDiskReady@0x00376408` (`ps2xIOP` does not serve SIF RPC `0x8000059A`) and `sceMpegIsEnd@0x003584B0` pinned in `recomp/atv2_scus_972_11.toml` `stubs`. Note `sub_00376B78` is `sceCdPowerOff(int*)`, not `sceCdTrayReq`.

## Architecture & Runtime Gotchas

- **Principles**
  - Clean Architecture, SOLID (SRP, OCP, LSP, ISP, DIP), Separation of Concerns (SOC), TDD, DRY, YAGNI, KISS, Composition Over Inheritance, Small Commits

- **Design Patterns**
  - Dirty Flag
  - Command Buffer (Batching)
  - Arena Allocator / Object Pool
  - Double / Ring Buffer
  - Flyweight (Resource/State cache)
  - Data Locality (Flat Arrays / SoA)
  - Dispatch Tables (Jump Tables / Static Polymorphism)

- **Two runtime layers share `atv2_generated`**:
  - `--play` (`native/game_main.cpp:run_play_mode()`): uses the vendored `native/ps2_runtime` (`PS2Runtime`, with GPU GS backend fallback chain **Vulkan 1.3 `GSVulkanBackend` -> OpenGL 4.3 Core `GSOpenGLBackend` -> CPU `FastAsyncGSBackend`**, `FastVU1Interpreter`/`VU1BlockJit`, `TEST.ZTE`, synchronous MPEG audio backpressure, decoupled real-time `IopAudioThread` with WSOLA SPU2 safety net, and shared EE/IOP LBN resolution) + `native/ps2_iop` (`ps2_iop`, including `WaitEventFlag` `bits==0` -> `-423`) + `raylib`, with only the ATV2-specific `atv2_play_malloc_hle` headroom guard installed _after_ `runtime.loadELF()` (because `loadELF()` calls `configureIoPathsFromElf()` and resets I/O paths).
  - `--verify` & `atv2_subsystem_tests`: run on isolated deterministic `atv2_subsystems` (`native/{hle,gpu,audio}`, `r5900_isa_ops`, `enhancement_hooks`) + `R5900Interpreter`.
  - `atv2_vu1_tests` and `atv2_runtime_tests` link `native/test_function_table.cpp` instead of `atv2_generated`, so they build and test `ps2_runtime` (including Vulkan/OpenGL GPU-vs-CPU GS conformance, VU1 JIT, IOP, ABI, and DMA contracts) without lifted sources.

- **Runtime env toggles**:
  - `PS2X_GS_BACKEND=vulkan|opengl|gl|cpu`: selects GS rasterizer (default tries Vulkan 1.3 -> OpenGL 4.3 Core -> CPU; `opengl`/`gl` skips Vulkan; `cpu` forces `FastAsyncGSBackend`).
  - `PS2X_GS_ASYNC=0`: runs CPU `FastAsyncGSBackend` synchronously (default async); `PS2X_GS_THREADS=<N>` / `PS2X_GS_STATS=1` tune/log CPU GS workers.
  - `PS2X_VU1_FAST=0`: falls back from `FastVU1Interpreter`/`VU1BlockJit` to reference `VU1Interpreter`.
  - `PS2X_AUDIO_ASYNC=0`: disables the decoupled real-time `IopAudioThread` and couples IOP/SPU2 audio back to EE cycles (default async).
  - `PS2X_PERF_LOG=1`: logs periodic `[vkgs]`/`[glgs]`/VU1/runtime perf metrics; `PS2X_AUDIO_CAPTURE=<path>` dumps SPU2 audio; `PS2X_TRACE_CALLS=1` traces calls.

- **Build quirks (`native/CMakeLists.txt` & `native/ps2_runtime/CMakeLists.txt`)**:
  - `atv2_generated` uses `UNITY_BUILD ON` (`UNITY_BUILD_BATCH_SIZE 64`), PCH, and `-O2`; `atv2_recomp` links `-flto=auto` and uses `$<LINK_GROUP:RESCAN,atv2_generated,ps2_runtime>` to satisfy static circular symbol resolution.
  - `ps2_runtime` (including `vu1_fast.cpp`, `vu1_jit.cpp`, `gs_vulkan_backend.cpp`, `gs_opengl_backend.cpp`, `gs_fast_async_backend.cpp`) and `ps2_iop` compile at `-O3`; Vulkan GS GLSL shaders under `native/ps2_runtime/src/lib/gs/vulkan/shaders/` are compiled via `glslc --target-env=vulkan1.3 -O` and embedded as `.spv.h` headers (`ps2_gs_vk_shaders`).
  - Keep `ATV2_STRICT_FLAGS` (`-fno-strict-aliasing -fno-fast-math -ffp-contract=off -frounding-math -fno-associative-math -fno-reciprocal-math -mfpmath=sse -msse4.1`) on all native targets to match R5900 FP semantics.

## Determinism & Drift Audit (`scripts/check_no_drift.py`)

`scripts/check_no_drift.py` scans all tracked source files (`.c/.cpp/.h/.hpp/.py/...`, excluding `build/`, `generated/`, `extracted/`, `docs/`, `third_party/`, `.venv/`, `assets/`, `roms/`, `private/`, and the vendored upstream trees `native/ps2_runtime/`, `native/ps2_iop/`, `tools/ps2recomp/`) and fails CI on:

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

## Formatting & Linting

- Use the repo configs (`clang-format` with `.clang-format` Google C++20 80-col; `black` via `pyproject.toml` 80-col and `pylint` via `.pylintrc`). Don't discuss style beyond that.
- Respect `.clang-format-ignore`: do not reformat vendored upstream trees (`native/ps2_runtime/`, `native/ps2_iop/`, `tools/ps2recomp/`) or `generated/`.

## Logging

- Structured JSON when logging for debugging / observability.
- Plain text only for user-facing CLI output

## Workflow

- Speak Brazilian Portuguese with the owner, in plain lay language. Keep all repository docs, reports, prompts and code comments in en-US.
- Ask the owner only for decisions and gameplay tests, not code review.

## Further References

- Guides: `docs/getting-started.md`, `docs/architecture.md`, `docs/recompilation-pipeline.md`, `docs/verification-and-determinism.md`, `THIRD_PARTY.md`.
- Local investigation notes (if present): `.notebook/INDEX.md` (boot flow, PS2Recomp gotchas, Vulkan/OpenGL GPU GS backends, MPEG/PS2SOUND audio, VU1 JIT, and GS performance).
