# Verification and determinism

**ATV Offroad Fury 2 Recomp** enforces strict bit-exact determinism across its
C++ runtime, Python tooling, and CI checks. This guide explains the rules and
how to run every verification target.

## Determinism rules and compiler flags

### Strict C++ compilation flags

In `native/CMakeLists.txt`, `ATV2_STRICT_FLAGS` compiles `atv2_subsystems`,
`atv2_generated`, `atv2_recomp`, `atv2_subsystem_tests`, `atv2_vu1_tests`, and
`atv2_runtime_tests` with:

- `-fno-strict-aliasing`
- `-fno-fast-math`
- `-ffp-contract=off`
- `-frounding-math`
- `-fno-associative-math`
- `-fno-reciprocal-math`
- `-mfpmath=sse`
- `-msse4.1`

These flags prevent host compiler optimizations (such as FMA contraction or
algebraic reassociation) from drifting away from R5900 floating-point results.

### Static drift-prevention audit (`scripts/check_no_drift.py`)

Run the drift audit across tracked source files (excluding `build/`,
`generated/`, `extracted/`, `docs/`, `third_party/`, `.venv/`, `private/`,
`assets/`, `roms/`, the vendored upstream trees `native/ps2_runtime/`,
`native/ps2_iop/`, and `tools/ps2recomp/`, plus `scripts/check_no_drift.py`,
`tests/python/test_check_no_drift.py`, and `tools/oracle/libretro_minimal.h`):

```bash
poetry run python scripts/check_no_drift.py
```

The scanner rejects five categories of non-deterministic or hacky patterns, plus
a parity fixture requirement:

- `NO_WALL_CLOCK`: Forbids host wall-clock and high-resolution timer APIs such
  as `steady_clock`, `system_clock`, `gettimeofday`, `SDL_GetTicks`,
  `glfwGetTime`, `time.time`, and `time.monotonic`.
- `NO_HOST_RNG`: Forbids host PRNG APIs (`rand()`, `srand()`,
  `std::mt19937`, `random.random`, `os.urandom`, and similar). Use mapped
  guest RDRAM RNG state instead.
- `NO_FLOAT_DELTA_PHYSICS`: Forbids variable `delta_time` or `* dt` float
  physics integration in favor of fixed-step deterministic ticks. Because the
  scanner flags any `dt *` or `* dt` expression anywhere in scanned code,
  don't name variables `dt`.
- `NO_ENGINE_PHYSICS_SOLVER`: Forbids third-party physics engines (`Box2D`,
  `PhysX`, `Bullet`, `JPH::PhysicsSystem`, `rapier`, and similar).
- `NO_PER_STAGE_HACK`: Forbids stage/track/level conditional hacks.
- `PARITY_REQUIRES_ORACLE_FIXTURE`: Requires any source file with `parity` in
  its filename to reference an `.oracle.jsonl` fixture.

## Lockstep verification (`atv2_recomp --verify`)

`atv2_recomp --verify` executes the statically lifted `PS2Recomp` functions
headlessly alongside the reference `R5900Interpreter` across isolated 32 MiB
EE RAM buffers and compares register and full RAM hashes on every frame.

Run 10,000 frames of lockstep verification (or pass `--frames <N>` for a custom
count):

```bash
./build/atv2_recomp --verify --frames 10000
```

### Verification mode flags

| Flag | Default | Description |
| --- | --- | --- |
| `--verify` | Off | Enables headless lockstep verification mode. |
| `--elf <path>` | `extracted/SCUS_972.11` | Path to the guest ELF executable. |
| `--inputs <path>` | Empty | Optional deterministic input script path. |
| `--frames <N>` | `10000` | Number of frames to execute in lockstep. |
| `--widescreen-hor-plus <0\|1>` | `0` | Tests A/B widescreen projection hook activation. |
| `--subtick-interp <0\|1>` | `0` | Tests A/B sub-tick pose snapshot hook activation. |
| `--dump-jsonl <path>` | Empty | Optional path to write per-frame JSONL records. |

On completion, `atv2_recomp --verify` prints a single-line JSON summary with
`frames`, `divergences`, `final_recomp_reg_hash`, `final_interp_reg_hash`,
`final_recomp_ram_hash`, `final_interp_ram_hash`, `timer_ticks`, `rand_next`,
`hor_plus_scale`, `widescreen_hits`, `subtick_camera_hits`, and
`subtick_vehicle_hits`. It exits with status `0` only when no divergences
occur.

## CTest and native subsystem tests

Run the registered CTest suite (`native_subsystems`, `native_vu1_conformance`,
`native_runtime_contracts`, `python_native_contracts`, and
`python_no_drift_audit`) with:

```bash
ctest --test-dir build --output-on-failure
```

You can also run any native test binary directly:

```bash
./build/atv2_subsystem_tests
./build/atv2_vu1_tests
./build/atv2_runtime_tests
```

`atv2_subsystem_tests` exercises `EeKernel`, `EeTimers`, `SifIopHle`,
`GsGifDecoder`, `VulkanRenderer` (loading SPIR-V shaders from `build/shaders`),
`Spu2Dsp`, and `enhancement_hooks`.

`atv2_vu1_tests` runs 17 bit-exact conformance tests comparing
`FastVU1Interpreter` and `VU1BlockJit` against `PS2Recomp`'s reference
`VU1Interpreter`, covering FMAC overflow and flags, `CLIP`/`FDIV`/`EFU`/waits,
upper shadow and branch VI delay hazards, self-loops, `XGKICK` transitions and
double-buffered overlaps, `JR`/`JALR` immediate VI writes and flag-scan parity,
inlined ops and `ACC` caching, MAC-only JIT and `FMAND` parity, inline
`CLIP`/`EFU` parity, high `VF16..VF31` EFU register decoding, chronological
`m_flag_pipeline` commit order, RZ `MADD`/`MSUB`/`OPMSUB` saturation plus
`MAX`/`MINI`/`ABS` edge cases, and long microprogram loops exceeding the former
`65536`-cycle budget.

`atv2_runtime_tests` (`native/runtime_fixture.cpp`) runs 17 regression
tests against `ps2_runtime` and `ps2_iop`: recursive `dispatchGuestBranch()`
checkpoint yield unwinding, R5900 `ps2_cvt_w_s()` saturation, R5900 software
`double` libm stub ABI (`$a0` -> `$v0`), GS Local-to-Host reverse VIF1 DMA
(`DIR=0`), pending DMAC1 interrupt delivery on `EnableDmac`/`iEnableDmac`,
`fseek` negative-offset sign extension, EE `LQ`/`SQ` 16-byte alignment, FPU
`FCR` reads and flags, IOP `WaitEventFlag(bits=0)` returning `-423`
(`KE_EVF_ILPAT`), GS `TEST.ZTE=0` disabling depth testing, shared EE/IOP CD LBN
resolution against the virtual ISO, synchronous MPEG audio backpressure with
`0xB9` Program End EOF, SPU2 frame-ring WSOLA pitch handling and underrun
fade-in recovery, decoupled async IOP thread advancement without EE ticks, and
GPU-vs-CPU conformance (`run_gs_gpu_conformance()`) for both `GSVulkanBackend`
and `GSOpenGLBackend` against `GSCpuBackend`.

## Python unit tests

Run the Python test suite (`tests/python/test_parity_boot.py` and
`tests/python/test_check_no_drift.py`):

```bash
poetry run python -m unittest discover -s tests/python -p "test_*.py" -v
```

These tests verify the 300-frame oracle fixture invariants, alignment between
`docs/binary-manifest.json`, `docs/ram-map.json`, and
`recomp/atv2_scus_972_11.toml`, idempotency of `scripts/post_lift.py`, and all
rules enforced by `scripts/check_no_drift.py`.

## R5900 ISA conformance fuzzer

`tools/isa_fuzzer/fuzzer.py` compiles `native/runtime/r5900_isa_ops.cpp` and
`tools/isa_fuzzer/isa_conformance_shim.cpp` into `build/libisa_conformance.so`
and checks 32-bit/64-bit integer instructions, shifts, multiply/divide, memory
loads, IEEE-754 single-precision FPU ops against Unicorn MIPS64, and PS2 R5900
hardware COP1 edge cases (FTZ, divide-by-zero clamp, and exponent-255 values).

Run the fuzzer with Poetry:

```bash
poetry run python tools/isa_fuzzer/fuzzer.py
```

## Libretro oracle and fixture verification

`tools/oracle/verify_oracle.py` validates recorded `.oracle.jsonl` traces
(checking frame sequence, ELF load state, advancing `timer_ticks`, and unique
`ram_crc32` and `data_bss_crc32` hashes):

```bash
poetry run python tools/oracle/verify_oracle.py tools/oracle/fixtures/boot_300f.oracle.jsonl 300
```

To build the C++17 libretro headless oracle runner (`tools/oracle/atv2_oracle`)
that captures traces using a libretro PS2 core and deterministic input scripts
like `tools/oracle/inputs/boot_300f.txt`, run:

```bash
make -C tools/oracle
```

## Continuous integration checks

The GitHub Actions workflow in `.github/workflows/ci.yml` runs these six
checks on every push and pull request:

1. `poetry run python scripts/check_no_drift.py`
2. `poetry run black --check --exclude '(\.venv|assets|build|extracted|generated|mc0|mc1|private|roms|third_party|native/ps2_runtime|native/ps2_iop|tools/ps2recomp)' .`
3. `poetry run pylint --errors-only scripts tests/python tools/oracle/verify_oracle.py tools/isa_fuzzer`
4. JSON syntax validation for `docs/binary-manifest.json` and
   `docs/ram-map.json`
5. Oracle verification with `tools/oracle/verify_oracle.py` on
   `tools/oracle/fixtures/boot_300f.oracle.jsonl` (300 frames)
6. `poetry run python -m unittest discover -s tests/python -p "test_*.py" -v`
