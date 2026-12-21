# Recompilation pipeline

This guide describes how `SCUS_972.11` is analyzed, lifted into
`generated/ps2recomp/`, and patched with post-lift enhancement hooks.

> [!IMPORTANT]
> Never edit files inside `generated/ps2recomp/` by hand. All changes to lifted
> code must go through `recomp/atv2_scus_972_11.toml`,
> `scripts/generate_func_map.py`, `scripts/pin_toml.py`, or
> `scripts/post_lift.py`.

## Pipeline overview

1. **Function discovery (`scripts/generate_func_map.py`)**: Scans
   `extracted/SCUS_972.11` and writes the authoritative function boundary table
   to `recomp/atv2_functions.csv`, then pins `ghidra_output` in
   `recomp/atv2_scus_972_11.toml`.
2. **Non-code skip pinning (`scripts/pin_toml.py`)**: Reads `docs/ram-map.json`
   and `generated/ps2recomp/ps2_recompiled_functions.h` to add non-code
   entries (`.vutext_dma`, `.data_globals`, and `.rodata`) to the `skip` list
   in `recomp/atv2_scus_972_11.toml` while keeping guest PRNG symbols
   (`rand@0x0036E7A0` and `srand@0x0036E788`) as lifted MIPS code.
3. **C++ lifting (`ps2_recomp`)**: Generates per-function C++ sources,
   `register_functions.cpp`, `ps2_recompiled_functions.h`, and
   `ps2_recompiled_stubs.h` in `generated/ps2recomp/`.
4. **Post-lift hook injection (`scripts/post_lift.py`)**: Idempotently inserts
   A/B presentation hooks into the three hooked lifted files and verifies
   idempotency with `--check-idempotent`.

## Run the re-lift pipeline

Ensure `extracted/SCUS_972.11` exists and `build/ps2_recomp` is built before
re-lifting. Follow these steps from the repository root:

1. Build the AOT recompiler tool (if not already built):

   ```bash
   cmake -B build -G Ninja
   cmake --build build --target ps2_recomp
   ```

2. Regenerate the function map (`recomp/atv2_functions.csv`):

   ```bash
   poetry run python scripts/generate_func_map.py
   ```

3. Lift `extracted/SCUS_972.11` into `generated/ps2recomp/`:

   ```bash
   ./build/ps2_recomp recomp/atv2_scus_972_11.toml
   ```

4. Optional: Refresh the pinned non-code `skip` list in
   `recomp/atv2_scus_972_11.toml` and re-run `ps2_recomp` if section bounds or
   symbols changed:

   ```bash
   poetry run python scripts/pin_toml.py
   ./build/ps2_recomp recomp/atv2_scus_972_11.toml
   ```

5. Apply post-lift enhancement hooks and verify idempotency:

   ```bash
   poetry run python scripts/post_lift.py generated/ps2recomp --check-idempotent
   ```

6. Rebuild the native binaries:

   ```bash
   cmake -B build -G Ninja
   cmake --build build
   ```

## How function discovery works

`scripts/generate_func_map.py` handles compiler patterns in `SCUS_972.11`
(`MW MIPS C Compiler (2.4.1.01) PlayStation2`) that standard static analyzers
often miss:

- **Jump-table target preservation**: Collects branch targets from
  `[[jump_tables]]` in `recomp/atv2_scus_972_11.toml` so switch-case targets
  aren't split into standalone functions.
- **Vtable and function-pointer scanning**: Scans `.rodata`/`.data`
  (`0x003B5680` to `0x00460F80`) for 8-byte-aligned `.text` pointers. Beyond
  standard `$sp` prologues and post-`jr $ra` starts, it detects MetroWerks
  16-byte multiple-inheritance vtable `J`-thunks (`j target; addiu $a0, ...;
  nop; nop`) via `after_tail_jump`.
- **Code-materialized callbacks**: Scans `.text` for `lui rX, hi` followed by
  `addiu rX, rX, lo` pairs (used by functions like `sub_002DF430` to store
  object callbacks) and registers targets that begin with a `$sp` prologue or
  follow a `jr rs` or `j` block end.
- **Syscall stub discovery**: Finds `addiu $v1, $zero, imm; syscall; jr $ra`
  sequences in `.text`.
- **Static C++ constructors**: Scans constructor code in `.init_ctors`
  (`0x0044C000` to `0x00451670`) and its pointer table (`0x00451670` to
  `0x00451900`), which sit inside the `0x0044C000`–`0x00451FFF` section bounds.
- **Closure over `J` and `JAL`**: Iteratively adds all `JAL` targets and
  cross-function `J` tail-call targets within `.text` and `.init_ctors`.

## Post-lift hooks (`scripts/post_lift.py`)

`scripts/post_lift.py` injects `#include "enhancement_hooks.hpp"` and hook
calls at three exact locations in `generated/ps2recomp/`:

| Target file | Hook marker | Runtime call |
| --- | --- | --- |
| `sub_00152360_0x152360.cpp` | `POST_LIFT_HOOK:WIDESCREEN_HOR_PLUS` | `atv2_hook_widescreen_projection(ctx);` |
| `sub_0011A9B0_0x11a9b0.cpp` | `POST_LIFT_HOOK:SUBTICK_CAMERA` | `atv2_hook_subtick_render_snapshot(1u, ctx, rdram);` |
| `sub_001E5260_0x1e5260.cpp` | `POST_LIFT_HOOK:SUBTICK_VEHICLE` | `atv2_hook_subtick_render_snapshot(2u, ctx, rdram);` |

Running `scripts/post_lift.py` multiple times leaves the hooked files unchanged.
In `tests/python/test_parity_boot.py`,
`test_post_lift_idempotent_when_generated_present()` runs `--check-idempotent`
whenever `generated/ps2recomp/` is present.

## Pinned stubs and PS2Recomp behaviors

Keep these constraints in mind when updating `recomp/atv2_scus_972_11.toml`,
`tools/ps2recomp/`, `native/ps2_runtime/`, or `native/ps2_iop/`:

- **Pinned `sceCdDiskReady` stub**: `sub_00376408` binds SIF RPC `0x8000059A`
  (`CD_SERVER_DISKREADY`), which `ps2xIOP` doesn't serve natively. Keep
  `sceCdDiskReady@0x00376408` pinned in `stubs` so calls delegate to the HLE
  stub. Note that `sub_00376B78` is SCmd `0x21` (`sceCdPowerOff(int*)`), not
  `sceCdTrayReq`.
- **Guest PRNG state**: `rand@0x0036E7A0` and `srand@0x0036E788` remain lifted
  MIPS functions (not host stubs) so `_rand_next` at `0x00412270` in guest
  RDRAM updates identically to hardware.
- **R5900 `CVT.W.S` saturation**: On R5900 hardware, `fdiv` by `0.0f` produces
  `0x7FFFFFFF` (IEEE quiet `NaN` on `x86`). `ps2_cvt_w_s()` must saturate
  magnitudes `>= 0x4F000000` to `INT32_MAX` or `INT32_MIN` so guest loops like
  `sub_0015FE20`'s splash fade don't stall.
- **`INTC_GS` and `GS_CSR` write-1-to-clear**: Game VSync depends on `INTC_GS`
  (`GS_CSR.VSINT` bit 3 and `GS_IMR.VSMSK` bit 11) with bits `0..4` of
  `GS_CSR` acting as write-1-to-clear.
- **`SetupThread(stack=-1)` stack placement**: Main thread stack initialization
  must place `sp` above `0x01F80000` (`0x01FFFFF0`) so async callback stacks
  allocated downward from `0x01F80000` don't collide with the main stack.

## Integrated PS2Recomp runtime optimizations

All former standalone patches under `recomp/patches/` are now maintained
directly in the version-controlled `native/ps2_runtime/` and `native/ps2_iop/`
trees (see `THIRD_PARTY.md` for the full list):

- **GS menu performance (`native/ps2_runtime/src/lib/gs/`)**: Adds 512-bit
  `PageMask` bitmask tracking, `TargetSpanCache`/`TexSpanCache` reuse in
  `GSCpuBackend`, and cached `GSDrawState` in `GS` to reduce per-primitive
  overhead.
- **VIF1 linear unpack fast path
  (`native/ps2_runtime/src/lib/ps2_vif1_interpreter.cpp`)**: Adds an SSE4.1
  `unpackVif1LinearFast` fast path for common linear VIF1 `UNPACK` formats.
- **VU1 `JR`/`JALR` immediate VI read
  (`native/ps2_runtime/src/lib/vu/ps2_vu1_lower.cpp`)**: Reads the current
  `vi[is]` register directly rather than the 1-cycle conditional-branch VI
  delay backup.
- **Non-resident IRX cleanup
  (`native/ps2_iop/src/emulator/iop_emulator.cpp`)**: Terminates threads and
  removes RPC servers of non-resident modules such as `USBD.IRX`.
