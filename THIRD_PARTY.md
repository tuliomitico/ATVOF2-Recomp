# Third-Party Components

This repository vendors selected upstream components directly under `tools/` and
`native/` so fresh clones build deterministically with all ATV Offroad Fury 2
runtime fixes included. Each vendored or fetched component retains its own
upstream license.

## Vendored Components

### PS2Recomp (`ran-j/PS2Recomp`)

- **Upstream**: https://github.com/ran-j/PS2Recomp (`main` branch)
- **Pinned base commit**: [`d21b8ac6cdb50e76e9f5417619cc07d5b4b4dac9`](https://github.com/ran-j/PS2Recomp/commit/d21b8ac6cdb50e76e9f5417619cc07d5b4b4dac9)
  - **Date**: `2026-12-22 16:21:56 +0100`
  - **Subject**: `IOP kernel: ReleaseWaitThread makes the wait return KE_RELEASE_WAIT (#461)`
  - **Check newer upstream commits**: https://github.com/ran-j/PS2Recomp/compare/d21b8ac6cdb50e76e9f5417619cc07d5b4b4dac9...main
- **License**: GNU General Public License v3.0 — see
  [licenses/PS2Recomp-GPL-3.0.txt](licenses/PS2Recomp-GPL-3.0.txt)
- **Repository locations**:
  - `tools/ps2recomp/` — AOT MIPS R5900 static recompiler (`ps2_recomp`,
    from `ps2xRecomp`)
  - `native/ps2_runtime/` — EE runtime, GS frontend/CPU rasterizer, VIF1/VU1
    interpreters, EE kernel/syscalls, audio, IPU, VFS, and pad layer (from
    `ps2xRuntime`, trimmed to desktop library targets)
  - `native/ps2_iop/` — IOP emulator, module loader, and SIF RPC services
    (from `ps2xIOP`)
- **ATV2 modifications integrated directly into the vendored trees**:
  - `native/ps2_iop/src/emulator/core/iop_kernel.cpp`: return `KE_EVF_ILPAT`
    (`-423`) without blocking when `WaitEventFlag`/`PollEventFlag` is called
    with `bits == 0` (matching Sony `IOPRP255.IMG` `THREADMAN`; replaces the
    former `PS2SOUND.IRX` RAM patch).
  - `native/ps2_runtime/include/runtime/iso_lbn_map.h`,
    `native/ps2_runtime/src/lib/iso_lbn_map.cpp`, and
    `native/ps2_runtime/src/lib/Kernel/Stubs/Helpers/Support.h`: resolve real
    ISO9660 or `IopCdvd` virtual-ISO LBNs directly in `registerCdFile()` so EE
    and IOP agree on sector numbering without SIF RPC LBN translation.
  - `native/ps2_runtime/src/lib/Kernel/Stubs/MPEG.cpp`: fix `kMpegStrPCM` (`2`)
    / `kMpegStrADPCM` (`3`) constants, dispatch PCM/ADPCM stream callbacks
    synchronously on a scratch frame with packet-boundary backpressure (no
    `EeDispatcherTransfer` exceptions or byte drops), and finalize stream EOF
    on MPEG Program End (`0xB9`).
  - `native/ps2_runtime/include/runtime/gs/gs_fast_async_backend.h`,
    `native/ps2_runtime/src/lib/gs/gs_fast_async_backend.cpp`, and
    `native/ps2_runtime/src/lib/ps2_runtime.cpp`: integrate
    `FastAsyncGSBackend` directly into `PS2Runtime::run()` (no
    `setenv("PS2X_GS_ASYNC", "0", 1)` override).
  - `native/ps2_runtime/include/runtime/vu/vu1_{fast,fast_math,fast_usage,jit}.h`,
    `native/ps2_runtime/src/lib/vu/vu1_{fast,jit}.cpp`,
    `native/ps2_runtime/include/ps2_runtime.h`, and
    `native/ps2_runtime/src/lib/ps2_runtime.cpp`: integrate
    `FastVU1Interpreter` and SSE4.1 `VU1BlockJit` directly into `PS2Runtime`
    (`PS2X_VU1_FAST=0` falls back to reference `VU1Interpreter`).
  - `native/ps2_runtime/src/lib/gs/gs_cpu_backend.cpp`: respect `TEST.ZTE`
    (bit 16) in `MakePixelPipeline()` so `ZTE=0` disables depth testing (fixes
    `TEST_1=0x1001` `.PSS` movie frames without wrapping GIF emitters).
  - `native/ps2_iop/src/emulator/iop_emulator.cpp`: terminate threads and
    remove RPC servers belonging to non-resident IRX modules (prevents
    `USBD.IRX` busy-spin starvation of `KEYBD.IRX`).
  - `native/ps2_runtime/include/ps2_runtime_macros.h`: R5900 `ps2_cvt_w_s()`
    saturation for `CVT.W.S` / `TRUNC.W.S`.
  - `native/ps2_runtime/include/runtime/ee_scheduler.h` and
    `native/ps2_runtime/src/lib/Kernel/EeScheduler.cpp`: IRQ dispatch return
    reporting and scheduler fixes.
  - `native/ps2_runtime/src/lib/Kernel/Syscalls/Interrupt.cpp`: deliver
    already-pending `D_STAT.CIS` interrupts when `setCauseEnabled()` enables a
    DMAC channel (`EnableDmac`/`iEnableDmac`).
  - `native/ps2_runtime/src/lib/Kernel/Stubs/LibC.cpp`: use the R5900 software
    `double` GPR ABI (`$a0` -> `$v0`) in `ps2_stubs::{sin,cos,floor,fabs}`.
  - `native/ps2_runtime/src/lib/Kernel/Syscalls/System.cpp`:
    `SetupThread(stack=-1)` main/async stack separation and system syscall
    fixes.
  - `native/ps2_runtime/include/runtime/gs/gs_cpu_backend.h`,
    `native/ps2_runtime/src/lib/gs/gs_cpu_backend.cpp`,
    `native/ps2_runtime/include/runtime/gs/gs_frontend.h`, and
    `native/ps2_runtime/src/lib/gs/gs_frontend.cpp`: 512-bit `PageMask`,
    `TargetSpanCache`/`TexSpanCache`, cached `GSDrawState` optimizations
    (formerly `recomp/patches/gs_menu_perf.patch`), and double-precision
    barycentric `Z` interpolation in `DrawTriangle()`.
  - `native/ps2_runtime/src/lib/ps2_ipu.cpp`: reset `m_intraMatrix` and
    `m_nonIntraMatrix` to default `16` on `IPU_CTRL.RST` so stale `SETIQ`
    matrices do not corrupt subsequent `IDEC` `CT16` texture decodes.
  - `native/ps2_runtime/include/runtime/ps2_memory.h` and
    `native/ps2_runtime/src/lib/ps2_memory.cpp`: `INTC_GS` / W1C `GS_CSR`,
    `INTC_VIF1` + `VIF1_FBRST.STC` VRAM texture streaming, GS Local-to-Host
    reverse VIF1 DMA (`DIR=0`, `VIF1_STAT.FDR`), and DMA/MMIO fixes.
  - `native/ps2_runtime/src/lib/ps2_runtime.cpp`: `dispatchGuestBranch` unwind
    epoch tracking across recursive yields (covered by `atv2_runtime_tests`).
  - `native/ps2_runtime/src/lib/ps2_vif1_interpreter.cpp`: SSE4.1
    `unpackVif1LinearFast` fast path and VIF1 state/packet handling (formerly
    `recomp/patches/vif1_unpack_fast.patch`).
  - `native/ps2_runtime/src/lib/vu/ps2_vu1_lower.cpp`: read current `vi[is]`
    on `JR`/`JALR` instead of conditional-branch VI delay backup (formerly
    `recomp/patches/vu1_jr_jalr_vi.patch`).
  - `tools/ps2recomp/src/lib/mmi_translation_helpers.cpp`: compute 8
    independent signed 16x16->32 lanes in `translatePMULTH`, `translatePMADDH`,
    and `translatePMSUBH`.

## CMake FetchContent Dependencies (Downloaded into `build/_deps/`)

- **raylib** (`5.5`, zlib/libpng) — host windowing, OpenGL presentation, input,
  and audio stream backend (`native/ps2_runtime/CMakeLists.txt`).
- **ELFIO** (`Release_3.12`, MIT) — ELF parsing in `tools/ps2recomp`.
- **toml11** (`v4.4.0`, MIT) — TOML config parsing in `tools/ps2recomp`.
- **fmt** (`12.1.0`, MIT) — string formatting in `tools/ps2recomp`.
- **libdwarf** (`v2.2.0`, LGPL-2.1) — DWARF inspection in `tools/ps2recomp`.
- **rabbitizer** (`1.14.3`, MIT) — MIPS disassembly in `tools/ps2recomp`.
