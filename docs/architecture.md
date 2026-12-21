# Architecture

**ATV Offroad Fury 2 Recomp** runs statically lifted MIPS R5900 C++ code
(`atv2_generated`) compiled natively for `x86-64` and links it against two
runtime layers:

1. **Interactive play runtime (`PS2Runtime`)**: Powers `--play` mode using
   the vendored `native/ps2_runtime/` and `native/ps2_iop/` libraries for
   windowing, display presentation, CPU GS rasterization (`FastAsyncGSBackend`
   over `GSCpuBackend`), audio, gamepad input, and ISO/Memory Card I/O.
2. **Deterministic native subsystems (`atv2_subsystems`)**: Provides isolated,
   wall-clock-free Emotion Engine HLE, GS/GIF decoding, standalone Vulkan
   shader rendering (`VulkanRenderer`), SPU2 DSP mixing, R5900 ISA operations,
   enhancement hooks, and lockstep verification used by `--verify` and
   `atv2_subsystem_tests`.

## Binary memory layout

The target executable `extracted/SCUS_972.11` (`ELF32`, `EM_MIPS`,
`EF_MIPS_MACH_5900`) maps into the PlayStation 2's 32 MiB main EE RAM
(`0x00000000` to `0x01FFFFFF`). See [RAM map](ram-map.json) for full section
bounds, global pointers, and struct layouts.

| Section | Virtual address range | Role |
| --- | --- | --- |
| `.text` | `0x00100000`–`0x003b5630` | Executable MIPS code (`_start` at `0x00100008`, `main` at `0x00156210`). |
| `.vutext_dma` | `0x003b5680`–`0x00404800` | VIF/GIF DMA packets and VU microcode payloads. |
| `.data_globals` | `0x00404800`–`0x00405370` | Static singleton pointers including `g_pGame` (`0x00404818`). |
| `.rodata` | `0x00405370`–`0x0044bfff` | Strings, RTTI tables, float constants, and Newlib `_impure_data` / `_impure_ptr`. |
| `.init_ctors` | `0x0044c000`–`0x00451fff` | Static C++ global constructor stubs and initialization tables. |
| `.data_vtables_sdata` | `0x00452000`–`0x00460f80` | C++ virtual method tables and `$gp`-relative data (`$gp = 0x00468ef0`). |
| `.sbss_bss` | `0x00460f80`–`0x00525900` | Zero-initialized small BSS and BSS cleared at startup by `crt0`. |

## Play mode boot and runtime flow

In `native/game_main.cpp`, `run_play_mode()` initializes `PS2Runtime`, loads
the guest ELF, applies `cdRoot`, `hostRoot`, `mcRoot`, and `cdImage` paths
immediately after `loadELF()`, and installs five runtime override layers:

- **Guest `malloc` guard (`atv2_play_malloc_hle` at `0x0036BD98`)**: Prevents
  large allocations (`size > 0x01000000`) from colliding with the
  `0x00080000`-byte libc headroom below the runtime heap limit.
- **MPEG movie audio and video overrides (`native/runtime/mpeg_audio_demux.cpp`)**:
  Replaces `sceMpegInit`, `sceMpegCreate`, `sceMpegAddStrCallback`,
  `sceMpegDemuxPssRing`, `sceMpegIsEnd`, and `sceMpegReset` so `private_stream_1`
  (`0xBD`) audio callbacks run synchronously with ring-buffer backpressure and
  MPEG Program End (`0xB9`) finalizes stream EOF. It also wraps GIF `A+D`
  `TEST_1`/`TEST_2` emission (`0x001874C0`) to normalize `ZTE=0` (`0x1001`) to
  `ZTE=1 | ZTST=ALWAYS` so `.PSS` movie frames render visibly.
- **`PS2SOUND.IRX` overrides (`native/runtime/ps2sound_overrides.cpp`)**:
  Patches all 13 `WaitEventFlag(gEventFlag, 0, 0, &res)` sites in IOP RAM to
  return `KE_EVF_ILPAT` (`-423`), preventing `SoundEntry`/`StreamEntry` thread
  deadlocks, and wraps EE RPC senders (`0x002F0150` Normal, `0x002F01F0` Batch)
  to translate EE pseudo-LBNs into `IopCdvd` virtual-ISO or ISO9660 sector LBNs.
- **Fast VU1 interpreter and JIT (`native/runtime/vu1_fast.cpp`,
  `native/runtime/vu1_jit.cpp`)**: Replaces `PS2Runtime`'s default VU1
  MSCAL/MSCNT callbacks with the cycle- and bit-exact `FastVU1Interpreter` and
  SSE4.1 `VU1BlockJit`, adding per-PC decode caching, dead-flag detection,
  direct block tail-chaining, and active-XGKICK batching.
- **GS menu optimizations (`native/runtime/gs_menu_opt.cpp`)**: Installs
  `FastAsyncGSBackend` over `GSCpuBackend` to unblock depth-free `AFAIL=FB_ONLY`
  Z-alias sprite draws, track dirty VRAM pages lazily across `TEXFLUSH` calls,
  cull degenerate or offscreen primitives, and hoist `PSMCT32`/`PSMT8`/`PSMT4`
  uploads. It reads `PS2X_GS_ASYNC` (`0` = synchronous, async by default), then
  forces `PS2X_GS_ASYNC=0` so `PS2Runtime::run()` keeps the custom backend.

During boot, the guest program performs the following sequence:

- **IOP and IRX initialization**: Loads emulated IOP modules (`SIO2MAN`,
  `PADMAN`, `MCMAN`, `MCSERV`, `MTAPMAN`, `LIBSD`, `USBD`, `KEYBD`, `DEV9`, and
  `PS2SOUND`).
- **Disc reads**: Issues raw logical block number (LBN) reads through
  `sceCdRead` (`sub_0033F5C0_0x33f5c0.cpp`), which requires `--iso` (or
  `extracted/ATV2.iso`).
- **Interrupt handlers**:
  - Registers `INTC_GS` (cause `0`) handler `sub_0015DA40_0x15da40.cpp` via
    `sub_0015DEE0_0x15dee0.cpp`, which increments the VSync counter at
    `0x00489008`.
  - Registers `INTC_TIM0` (cause `9`) handler `sub_00156590_0x156590.cpp`,
    which increments the 10 Hz (`0xE100` at 576 kHz) timer tick counter
    `g_TimerTickCount` at `0x00488f38`.
  - Registers `INTC_VIF1` (cause `5`) handler `sub_00174AE0` via `sub_00176D60`
    to drive the 3-slot VRAM texture streaming ring buffer (`tbp0` values
    `0x37F6`, `0x3AA4`, and `0x3D52`) via `VIF1_MARK` and `VIF1_FBRST.STC`.
- **Frame pacing and splash fade**: `sub_0015DA90_0x15da90.cpp` paces frames on
  the `0x00489008` VSync counter, and `sub_0015FE20_0x15fe20.cpp` advances the
  splash fade loop into double-buffered UI rendering (`displayFbp` `0` and
  `140`).

## Native subsystems (`native/`)

### HLE kernel, timers, and SIF/IOP (`native/hle/`)

- `EeKernel` (`ee_kernel.hpp` / `ee_kernel.cpp`): Emulates PS2 EE kernel
  syscalls for thread management (`SetupThread`, `CreateThread`, `StartThread`),
  semaphores (`CreateSema`, `SignalSema`, `PollSema`), INTC/DMAC handler lists,
  and heap bounds (`0x00525900` to `0x01F00000`).
- `EeTimers` (`ee_timers.hpp` / `ee_timers.cpp`): Models EE `Timer0` through
  `Timer3` and GS VBlank state driven strictly by emulated cycle counts and
  frame ticks (`step_cycles()` and `advance_vblank()`).
- `SifIopHle` (`sif_iop_hle.hpp` / `sif_iop_hle.cpp`): Handles deterministic SIF
  RPC calls for CDVD (`0x80000592`), DualShock 2 Pad (`0x80000100`), Memory
  Card (`0x80000400`), and SPU2 (`0x80000600`).

### Graphics (`native/gpu/`)

- `GsGifDecoder` (`gs_gif_decoder.hpp` / `gs_gif_decoder.cpp`): Decodes GIF
  streams and extracts embedded `DIRECT`, `DIRECTHL`, and `MSKPATH3` payloads
  from VIF1 packets. It maintains GS register state, 4 MiB of GS VRAM
  (`kGsVramBytes`), RGBA8 texture decoding (`decode_texture_rgba8()`), and
  batched vertex/draw lists (`GsVertex` and `GsDrawBatch`).
- `VulkanRenderer` (`vulkan_renderer.hpp` / `vulkan_renderer.cpp`): Loads
  SPIR-V shaders compiled from `native/gpu/shaders/gs_prim.vert` and
  `native/gpu/shaders/gs_prim.frag` by `glslc` (via the `atv2_shaders` CMake
  target) and pushes rendering constants (`GsPushConstants`) including
  `hor_plus_scale`, `tfx`, `alpha_test`, and `interp_alpha`.

### Audio (`native/audio/`)

- `Spu2Dsp` (`spu2_dsp.hpp` / `spu2_dsp.cpp`): Implements a 48-voice (2 cores
  by 24 voices) SPU2 hardware DSP with 2 MiB of SPU2 RAM (`kSpu2RamBytes`),
  16-byte PS-ADPCM (28-sample) block decoding, ADSR envelopes, 20.12
  fixed-point pitch cursors, and deterministic 48 kHz stereo PCM mixing.
- `AudioSink` (`audio_sink.hpp` / `audio_sink.cpp`): Outputs PCM samples and
  remains silent and capture-only in headless `--verify` mode.

### Runtime, R5900 ISA, and enhancement hooks (`native/runtime/`)

- `r5900_isa_ops` (`r5900_isa_ops.hpp` / `r5900_isa_ops.cpp`): Provides exact
  32-bit and 64-bit integer ALU, shift, multiply/divide, and memory load/store
  helpers, strict IEEE-754 single-precision FPU ops, and PS2 R5900 COP1 FPU ops
  (denormal flush-to-zero, exponent-255 finite semantics without `Inf`/`NaN`,
  and `+-0x7FFFFFFF` clamping).
- `R5900Interpreter` (`r5900_interpreter.hpp` / `r5900_interpreter.cpp`):
  Reference MIPS R5900 interpreter executing on an isolated `R5900Context`, 32
  MiB RDRAM buffer, `EeKernel`, and `EeTimers`.
- `lockstep_verify` (`lockstep_verify.hpp` / `lockstep_verify.cpp`): Executes
  the statically lifted `PS2Recomp` functions in lockstep against
  `R5900Interpreter` and compares register and full 32 MiB RAM hashes on every
  frame.
- `enhancement_hooks` (`enhancement_hooks.hpp` / `enhancement_hooks.cpp`):
  Implements A/B-toggleable host presentation enhancements injected via
  `scripts/post_lift.py`:
  - `atv2_hook_widescreen_projection`: When `--widescreen-hor-plus 1` is active,
    sets `hor_plus_aspect_scale` to `4.0f / 3.0f` at `0x00152360`.
  - `atv2_hook_subtick_render_snapshot`: When `--subtick-interp 1` is active,
    snapshots `PSXCamera` (`0x0011a9b0`, position `+0x180..+0x188` and previous
    position `+0x1B0..+0x1B8`) and `QuadzillaVehicle` (`0x001e5260`, position
    `+0x720..+0x728` and previous position `+0x730..+0x738`) for host-side
    interpolation without mutating guest RDRAM.

  When both flags are `0` (the default), both hooks return immediately with
  zero side effects.
