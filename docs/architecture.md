# Architecture

**ATV Offroad Fury 2 Recomp** runs statically lifted MIPS R5900 C++ code
(`atv2_generated`) compiled natively for `x86-64` and links it against two
runtime layers:

1. **Interactive play runtime (`PS2Runtime`)**: Powers `--play` mode using
   the vendored `native/ps2_runtime/` and `native/ps2_iop/` libraries for
   windowing, display presentation, GS rasterization (defaulting to Vulkan 1.3
   `GSVulkanBackend` -> OpenGL 4.3 Core `GSOpenGLBackend` -> CPU
   `FastAsyncGSBackend`), audio, gamepad input, and ISO/Memory Card I/O.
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
immediately after `loadELF()`, and installs one ATV2-specific guard:

- **Guest `malloc` guard (`atv2_play_malloc_hle` at `0x0036BD98`)**: Prevents
  large allocations (`size > 0x01000000`) from colliding with the
  `0x00080000`-byte libc headroom below the runtime heap limit.

The former pre-vendoring runtime overrides are now integrated directly into
`native/ps2_runtime/`, `native/ps2_iop/`, and `recomp/atv2_scus_972_11.toml`:

- **MPEG audio backpressure and EOF
  (`native/ps2_runtime/src/lib/Kernel/Stubs/MPEG.cpp`,
  `sceMpegIsEnd@0x003584B0` stub)**:
  Fixes `kMpegStrPCM`/`kMpegStrADPCM` constants (`2`/`3`), dispatches
  `private_stream_1` (`0xBD`) audio callbacks synchronously on a scratch frame
  below `$sp` with packet-boundary backpressure, and finalizes stream EOF on
  MPEG Program End (`0xB9`).
- **GS `TEST.ZTE` support
  (`native/ps2_runtime/src/lib/gs/gs_cpu_backend.cpp`)**:
  Honors `TEST.ZTE` (bit 16) in `MakePixelPipeline()` so `ZTE=0` (`0x1001`)
  disables depth testing and renders `.PSS` movie frames visibly.
- **IOP `WaitEventFlag` & shared EE/IOP LBN resolution
  (`native/ps2_iop/src/emulator/core/iop_kernel.cpp`,
  `native/ps2_runtime/src/lib/iso_lbn_map.cpp`, `Helpers/Support.h`)**:
  Returns `KE_EVF_ILPAT` (`-423`) without blocking when
  `WaitEventFlag`/`PollEventFlag` is called with `bits == 0`, and resolves real
  ISO9660 or `IopCdvd` virtual-ISO LBNs directly in `registerCdFile()`.
- **Async real-time IOP/SPU2 audio and WSOLA safety net
  (`native/ps2_runtime/src/lib/ps2_runtime.cpp`, `ps2_iop_host.{h,cpp}`,
  `ps2_audio_stream.{h,cpp}`, `EeScheduler.cpp`, `Stubs/SIF.cpp`)**:
  `PS2Runtime::run()` launches a dedicated `IopAudioThread` by default
  (`PS2X_AUDIO_ASYNC=0` falls back to EE-coupled stepping), pacing
  `IopSubsystem` at 36.864 MHz real time in 256-frame (~5.33 ms) slices with a
  40 ms catch-up cap and `IopSubsystem::cycles()` accounting so BGM and SFX
  stay at 48 kHz normal speed during EE or GS framerate drops. A single
  `std::recursive_mutex` in `PS2IopHostAdapter` guards all EE-to-IOP calls, and
  `dispatchSifCommand()` posts off-thread SIF callbacks through
  `EeScheduler::postInvocation()`. `Spu2FrameRing` locks to `1.0x` bit-exact
  output at 48 kHz and keeps pitch-preserving WSOLA plus a 64-frame linear
  underrun fade-in as a fallback (for example, during `.PSS` movies whose audio
  is demuxed on the EE or when `PS2X_AUDIO_ASYNC=0`).
- **Fast VU1 interpreter and JIT
  (`native/ps2_runtime/src/lib/vu/vu1_fast.cpp`, `vu1_jit.cpp`)**:
  Integrated into `PS2Runtime` as the default VU1 backend (`PS2X_VU1_FAST=0`
  falls back to the reference `VU1Interpreter`).
- **GS rasterizer backend chain (`native/ps2_runtime/src/lib/gs/`)**:
  `PS2Runtime::run()` selects **Vulkan 1.3 (`GSVulkanBackend`) -> OpenGL 4.3
  Core (`GSOpenGLBackend`) -> CPU (`FastAsyncGSBackend`)** (override via
  `PS2X_GS_BACKEND=vulkan|opengl|cpu`; `PS2X_GS_ASYNC=0` runs the CPU backend
  synchronously). Both GPU backends share `SegmentHazardTracker`
  (`vulkan/gs_vk_types.h`) to flush segments on WAR, unconditional RAW, target
  layout changes, and self-aliasing feedback draws.
  - `GSVulkanBackend` (`vulkan/gs_vk_context.{h,cpp}`): Uses a unified 4 MiB
    device-local swizzled VRAM SSBO, `VK_EXT_fragment_shader_interlock`
    (`pixel_interlock_ordered`) for exact read-modify-write blending/depth,
    3-phase hoisted segment batching (uploads -> batched `gs_clut_load.comp` ->
    render pass), async `VkGSThread` command staging, and 8 GLSL shaders (plus
    shared `gs_vram_common.glsl`) under `vulkan/shaders/` compiled via `glslc`
    and embedded by `native/ps2_runtime/cmake/SpirvToHeader.cmake`.
  - `GSOpenGLBackend` (`opengl/gs_gl_context.{h,cpp}`,
    `opengl/gs_gl_programs.cpp`, gated by `PS2X_ENABLE_OPENGL_GS=ON`): Uses
    OpenGL 4.3 Core SSBOs (`bindings 0..7`) with 4 MiB swizzled VRAM and 3-slot
    streaming rings, 6 GLSL 430 compute shaders (`upload`, batched `clutLoad`,
    `blitL2L`, `clear`, `present`, `readbackL2H`), an attachmentless 2048x2048
    FBO (with automatic `GL_R8` RBO fallback), a headless context created and
    destroyed exclusively inside `GlGSThread` (never touching raylib's GL 3.3 /
    GLFW context, rejecting software renderers), a 2-slot `GLsync` `Present()`
    readback ring, and automatic interlock probing (`ARB` -> `NV` -> `INTEL` ->
    disabled).
  - `FastAsyncGSBackend` (`gs_fast_async_backend.cpp`): CPU fallback with lazy
    512-page `TEXFLUSH` tracking, depth-free Z-alias unblocking,
    degenerate/offscreen primitive culling, and scanline-hoisted
    `PSMCT32`/`CT16`/`CT16S`/`PSMT8`/`PSMT4` uploads.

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
