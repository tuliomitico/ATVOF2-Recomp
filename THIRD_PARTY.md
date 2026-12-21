# Third-Party Components

This repository vendors selected upstream components directly under `tools/` and
`native/` so fresh clones build deterministically with all ATV Offroad Fury 2
runtime fixes included. Each vendored or fetched component retains its own
upstream license.

## Vendored Components

### PS2Recomp (`ran-j/PS2Recomp`)

- **Upstream**: https://github.com/ran-j/PS2Recomp (`main` branch)
- **Pinned base commit**: [`a25c97a4284aab547cbf6f50758238c8cf4ac827`](https://github.com/ran-j/PS2Recomp/commit/a25c97a4284aab547cbf6f50758238c8cf4ac827)
  - **Date**: `2026-12-11 01:37:51 -0300`
  - **Subject**: `Store packet DMA QWC once, in terminate (#378)`
  - **Check newer upstream commits**: https://github.com/ran-j/PS2Recomp/compare/a25c97a4284aab547cbf6f50758238c8cf4ac827...main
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
  - `native/ps2_iop/src/emulator/iop_emulator.cpp`: terminate threads and
    remove RPC servers belonging to non-resident IRX modules (prevents
    `USBD.IRX` busy-spin starvation of `KEYBD.IRX`).
  - `native/ps2_runtime/include/ps2_runtime_macros.h`: R5900 `ps2_cvt_w_s()`
    saturation for `CVT.W.S` / `TRUNC.W.S`.
  - `native/ps2_runtime/include/runtime/ee_scheduler.h` and
    `native/ps2_runtime/src/lib/Kernel/EeScheduler.cpp`: IRQ dispatch return
    reporting and scheduler fixes.
  - `native/ps2_runtime/src/lib/Kernel/Syscalls/System.cpp`:
    `SetupThread(stack=-1)` main/async stack separation and system syscall
    fixes.
  - `native/ps2_runtime/include/runtime/gs/gs_cpu_backend.h`,
    `native/ps2_runtime/src/lib/gs/gs_cpu_backend.cpp`,
    `native/ps2_runtime/include/runtime/gs/gs_frontend.h`, and
    `native/ps2_runtime/src/lib/gs/gs_frontend.cpp`: 512-bit `PageMask`,
    `TargetSpanCache`/`TexSpanCache`, and cached `GSDrawState` optimizations
    (formerly `recomp/patches/gs_menu_perf.patch`).
  - `native/ps2_runtime/include/runtime/ps2_memory.h` and
    `native/ps2_runtime/src/lib/ps2_memory.cpp`: `INTC_GS` / W1C `GS_CSR`,
    `INTC_VIF1` + `VIF1_FBRST.STC` VRAM texture streaming, and DMA/MMIO fixes.
  - `native/ps2_runtime/src/lib/ps2_runtime.cpp`: `dispatchGuestBranch` unwind
    epoch tracking across recursive yields (covered by `atv2_runtime_tests`).
  - `native/ps2_runtime/src/lib/ps2_vif1_interpreter.cpp`: SSE4.1
    `unpackVif1LinearFast` fast path and VIF1 state/packet handling (formerly
    `recomp/patches/vif1_unpack_fast.patch`).
  - `native/ps2_runtime/src/lib/vu/ps2_vu1_lower.cpp`: read current `vi[is]`
    on `JR`/`JALR` instead of conditional-branch VI delay backup (formerly
    `recomp/patches/vu1_jr_jalr_vi.patch`).

## CMake FetchContent Dependencies (Downloaded into `build/_deps/`)

- **raylib** (`5.5`, zlib/libpng) — host windowing, OpenGL presentation, input,
  and audio stream backend (`native/ps2_runtime/CMakeLists.txt`).
- **ELFIO** (`Release_3.12`, MIT) — ELF parsing in `tools/ps2recomp`.
- **toml11** (`v4.4.0`, MIT) — TOML config parsing in `tools/ps2recomp`.
- **fmt** (`12.1.0`, MIT) — string formatting in `tools/ps2recomp`.
- **libdwarf** (`v2.2.0`, LGPL-2.1) — DWARF inspection in `tools/ps2recomp`.
- **rabbitizer** (`1.14.3`, MIT) — MIPS disassembly in `tools/ps2recomp`.
