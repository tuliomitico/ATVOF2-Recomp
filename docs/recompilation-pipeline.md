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
- **Pinned `sceMpegIsEnd` stub**: Keep `sceMpegIsEnd@0x003584B0` pinned in
  `recomp/atv2_scus_972_11.toml` `stubs` so `MPEG.cpp` reports stream EOF
  cleanly when ATV2 opens `.PSS` streams with `endLbn=0xFFFFFFFF`.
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
- **R5900 software `double` ABI (`$a0` -> `$v0`)**: Because R5900 COP1 is
  single-precision only, 64-bit `double` arguments pass in GPR `$a0` and return
  in GPR `$v0`. Don't re-add `cos@0x003684D0`, `fabs@0x003685F8`,
  `floor@0x00368650`, or `sin@0x00368D18` to `stubs` with FPU-register stubs;
  they remain lifted guest code (and
  `native/ps2_runtime/src/lib/Kernel/Stubs/LibC.cpp` uses `$a0` -> `$v0`) so the
  global `{cos, sin}` lookup table at `0x00498930` and camera FOV math stay
  exact.

## Integrated PS2Recomp runtime optimizations

All former standalone patches under `recomp/patches/` are now maintained
directly in the version-controlled `tools/ps2recomp/`, `native/ps2_runtime/`,
and `native/ps2_iop/` trees (see `THIRD_PARTY.md` for the full list):

- **GS GPU backends, menu performance, and Z precision
  (`native/ps2_runtime/src/lib/gs/`)**: Adds the `GSVulkanBackend` (Vulkan 1.3
  with embedded SPIR-V shaders and `pixel_interlock_ordered`) and
  `GSOpenGLBackend` (OpenGL 4.3 Core SSBO + compute shaders + attachmentless
  FBO fallback, with a `GlGSThread`-isolated context) hardware rasterizers
  sharing `SegmentHazardTracker` (`vulkan/gs_vk_types.h`), integrates
  `FastAsyncGSBackend` (`gs_fast_async_backend.cpp`), adds 512-bit `PageMask`
  bitmask tracking, `TargetSpanCache`/`TexSpanCache` reuse, SSE4.1
  `lerpTexels()`/`WriteSpanFor()`, Early-Z compaction, `CT16`/`CT16S`
  scanline-hoisted uploads, cached `GSDrawState` and a `PACKED`
  `ST+RGBAQ+XYZF2/XYZ2` triangle fast path in `GS`, honors `TEST.ZTE` bit 16
  in `MakePixelPipeline()` (`ZTE=0` maps to `ZTST=ALWAYS`), and uses
  double-precision barycentric `Z` deltas in `GSCpuBackend::DrawTriangle()` to
  prevent 1-LSB holes on constant-depth mirrored UI quads.
- **Integrated `FastVU1Interpreter` and `VU1BlockJit`
  (`native/ps2_runtime/src/lib/vu/vu1_fast.cpp`,
  `native/ps2_runtime/src/lib/vu/vu1_jit.cpp`,
  `native/ps2_runtime/include/runtime/ps2_vu1.h`)**: Built into `ps2_runtime`
  as the default VU1 backend (`PS2X_VU1_FAST=0` falls back to the reference
  `VU1Interpreter`). Includes `VU1Interpreter::kDefaultMaxCycles = 4194304u`
  (replacing the former `65536`-cycle cap that truncated long terrain clipping
  strips), active-XGKICK circular-range store guards and `cycle_credit = 1u`,
  sound `JR`/`JALR` flag-reachability dataflow, `ACC` register caching in
  `xmm9`, inline `DIV`/`WAITQ`/`CLIP`/`EFU` fast paths, 5-bit `vu_fs` decoding
  for EFU opcodes `0x70..0x7E`, chronological `m_flag_pipeline` commit sorting,
  and RZ product-saturation checks in `MADD`/`MSUB`/`OPMSUB`.
- **Aggressive logging disabled by default
  (`native/ps2_runtime/CMakeLists.txt`)**: Turns off
  `PS2X_ENABLE_AGRESSIVE_LOGS` by default to eliminate `PS_LOG_ENTRY` RAII
  guards from lifted EE functions and per-vertex atomics in `gs_frontend.cpp`.
- **MPEG synchronous PCM backpressure and `0xB9` EOF
  (`native/ps2_runtime/src/lib/Kernel/Stubs/MPEG.cpp`)**: Fixes
  `kMpegStrPCM = 2u` / `kMpegStrADPCM = 3u`, runs leaf audio callbacks
  synchronously on a scratch frame below `$sp` honoring `0` backpressure
  returns via `invokeSyncAudioCallback()`, and finalizes CD stream EOF on MPEG
  Program End (`0xB9`).
- **IOP `WaitEventFlag` and shared EE/IOP CD LBN map
  (`native/ps2_iop/src/emulator/core/iop_kernel.cpp`,
  `native/ps2_runtime/src/lib/iso_lbn_map.cpp`,
  `native/ps2_runtime/src/lib/Kernel/Stubs/Helpers/Support.h`)**: Returns
  `KE_EVF_ILPAT` (`-423`) immediately when `WaitEventFlag`/`PollEventFlag` is
  called with `bits == 0`, and resolves real ISO9660 or `IopCdvd` virtual-ISO
  LBNs in `registerCdFile()` (bumping fallback `kCdPseudoLbnStart` to
  `0x01000000`).
- **VIF1 linear unpack fast path
  (`native/ps2_runtime/src/lib/ps2_vif1_interpreter.cpp`)**: Adds an SSE4.1
  `unpackVif1LinearFast` fast path for common linear VIF1 `UNPACK` formats.
- **GS Local-to-Host reverse VIF1 DMA and pending `D_STAT` delivery
  (`native/ps2_runtime/src/lib/ps2_memory.cpp`,
  `native/ps2_runtime/src/lib/ps2_runtime.cpp`,
  `native/ps2_runtime/src/lib/Kernel/Syscalls/Interrupt.cpp`)**: Routes `DIR=0`
  reverse VIF1 DMA through `m_gs.consumeLocalToHostBytes()`, exposes
  `VIF1_STAT.FDR` (bit 23 of `0x10003C00`), and delivers already-pending
  `D_STAT.CIS` interrupts when `EnableDmac`/`iEnableDmac` enables a channel.
- **`IPU_CTRL.RST` quantizer reset and MMI multiply helpers
  (`native/ps2_runtime/src/lib/ps2_ipu.cpp`,
  `tools/ps2recomp/src/lib/mmi_translation_helpers.cpp`)**: Resets
  `m_intraMatrix` and `m_nonIntraMatrix` to default `16` on `IPU_CTRL.RST` so
  stale `SETIQ` matrices from boot videos do not corrupt later `CT16` skybox
  and terrain textures, and computes 8 independent signed 16x16->32 lanes in
  `translatePMULTH`, `translatePMADDH`, and `translatePMSUBH`.
- **Recursive guest-branch unwind tracking
  (`native/ps2_runtime/src/lib/ps2_runtime.cpp`)**: Tracks
  `g_guestBranchUnwindEpoch` across `dispatchGuestBranch()` checkpoint yields
  and non-fallthrough returns so outer frames unwind cleanly instead of
  mistaking recursive yields for implicit stub returns.
- **VU1 `JR`/`JALR` immediate VI read
  (`native/ps2_runtime/src/lib/vu/ps2_vu1_lower.cpp`)**: Reads the current
  `vi[is]` register directly rather than the 1-cycle conditional-branch VI
  delay backup.
- **Non-resident IRX cleanup
  (`native/ps2_iop/src/emulator/iop_emulator.cpp`)**: Terminates threads and
  removes RPC servers of non-resident modules such as `USBD.IRX`.
