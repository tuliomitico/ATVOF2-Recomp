#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>

#include "emulator/core/iop_kernel.h"
#include "emulator/core/iop_memory.h"
#include "ps2_runtime.h"
#include "ps2_runtime/src/lib/ps2_audio_stream.h"
#include "ps2_runtime_macros.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "runtime/ee_scheduler.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_opengl_backend.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/gs_vulkan_backend.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "runtime/iso_lbn_map.h"

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
  if (cond) return;
  std::fprintf(stderr, "FAIL: %s\n", msg);
  ++g_failures;
}

void expect_eq_u32(uint32_t actual, uint32_t expected, const char* msg) {
  if (actual == expected) return;
  std::fprintf(stderr, "FAIL: %s (got 0x%08X, expected 0x%08X)\n", msg, actual,
               expected);
  ++g_failures;
}

void expect_eq_i32(int32_t actual, int32_t expected, const char* msg) {
  if (actual == expected) return;
  std::fprintf(stderr, "FAIL: %s (got %d, expected %d)\n", msg, actual,
               expected);
  ++g_failures;
}

// Regression test ported from PS2Recomp's ps2_runtime_expansion_tests.cpp:
// recursive checkpoint yield must unwind outer callers without clobbering PC.
void test_recursive_branch_checkpoint_yield() {
  static int recursive_depth = 0;
  static bool outer_epilogue_ran = false;
  constexpr uint32_t kRecPc = 0x3500u;
  constexpr uint32_t kOuterRetPc = 0x2008u;
  constexpr uint32_t kInnerRetPc = 0x3540u;

  PS2Runtime runtime;
  runtime.registerFunction(
      kRecPc, [](uint8_t* rdram, R5900Context* ctx, PS2Runtime* rt) {
        ++recursive_depth;
        if (recursive_depth != 1) {
          ctx->pc = kInnerRetPc;
          return;
        }
        rt->postEeEvent(EeEvent{EeEventType::ExternalWake, 0u, 0u});
        const bool ok = rt->dispatchGuestBranch(
            rdram, ctx, kRecPc, 0x3538u, kInnerRetPc,
            PS2Runtime::GuestBranchKind::IndirectCall, "test-rec");
        if (!ok) return;
        outer_epilogue_ran = true;
        ctx->pc = kOuterRetPc;
      });

  recursive_depth = 0;
  outer_epilogue_ran = false;
  R5900Context ctx{};
  ctx.pc = 0x2000u;

  const bool continued = runtime.dispatchGuestBranch(
      nullptr, &ctx, kRecPc, 0x2000u, kOuterRetPc,
      PS2Runtime::GuestBranchKind::IndirectCall, "test-rec-outer");

  expect_true(!continued, "recursive checkpoint yield must unwind outer");
  expect_eq_u32(ctx.pc, kRecPc, "yielded recursive target PC preserved");
  expect_true(!outer_epilogue_ran, "outer epilogue skipped on yield");
  expect_eq_i32(recursive_depth, 1, "inner recursive call yielded early");
}

// Verify R5900 CVT.W.S saturation for denormals, overflows, and NaN/Inf.
void test_r5900_cvt_w_s_saturation() {
  const float pos_nan = std::bit_cast<float>(0x7FC00000u);
  const float neg_nan = std::bit_cast<float>(0xFFC00000u);
  const float pos_ovf = std::bit_cast<float>(0x4F000000u);
  const float neg_ovf = std::bit_cast<float>(0xCF000000u);
  const float pos_denorm = std::bit_cast<float>(0x00000001u);

  expect_eq_i32(ps2_cvt_w_s(pos_nan), std::numeric_limits<int32_t>::max(),
                "positive NaN saturates to INT32_MAX");
  expect_eq_i32(ps2_cvt_w_s(neg_nan), std::numeric_limits<int32_t>::min(),
                "negative NaN saturates to INT32_MIN");
  expect_eq_i32(ps2_cvt_w_s(pos_ovf), std::numeric_limits<int32_t>::max(),
                "+2^31 saturates to INT32_MAX");
  expect_eq_i32(ps2_cvt_w_s(neg_ovf), std::numeric_limits<int32_t>::min(),
                "-2^31 saturates to INT32_MIN");
  expect_eq_i32(ps2_cvt_w_s(pos_denorm), 0, "denormal flushes to 0");
  expect_eq_i32(ps2_cvt_w_s(-42.9f), -42, "negative float truncates toward 0");
}

void set_gpr_double(R5900Context* ctx, int reg, double value) {
  const uint64_t bits = std::bit_cast<uint64_t>(value);
  ctx->r[reg] = _mm_set_epi64x(0, static_cast<int64_t>(bits));
}

double get_gpr_double(const R5900Context* ctx, int reg) {
  uint64_t bits = 0u;
  std::memcpy(&bits, &ctx->r[reg], sizeof(bits));
  return std::bit_cast<double>(bits);
}

void expect_near_f64(double actual, double expected, double tol,
                     const char* msg) {
  if (std::fabs(actual - expected) <= tol) return;
  std::fprintf(stderr, "FAIL: %s (got %.15g, expected %.15g)\n", msg, actual,
               expected);
  ++g_failures;
}

// On R5900, COP1 is single-precision only; double libm stubs use $a0 -> $v0.
void test_r5900_double_libm_stub_abi() {
  R5900Context ctx{};
  ctx.f[12] = 999.0f;  // Must be ignored by double-precision stubs.

  constexpr double kAngle = 0.5;
  set_gpr_double(&ctx, 4, kAngle);
  ps2_stubs::sin(nullptr, &ctx, nullptr);
  expect_near_f64(get_gpr_double(&ctx, 2), std::sin(kAngle), 1e-15,
                  "ps2_stubs::sin reads $a0 and writes $v0");

  set_gpr_double(&ctx, 4, kAngle);
  ps2_stubs::cos(nullptr, &ctx, nullptr);
  expect_near_f64(get_gpr_double(&ctx, 2), std::cos(kAngle), 1e-15,
                  "ps2_stubs::cos reads $a0 and writes $v0");

  set_gpr_double(&ctx, 4, -3.25);
  ps2_stubs::floor(nullptr, &ctx, nullptr);
  expect_near_f64(get_gpr_double(&ctx, 2), -4.0, 0.0,
                  "ps2_stubs::floor reads $a0 and writes $v0");

  set_gpr_double(&ctx, 4, -7.5);
  ps2_stubs::fabs(nullptr, &ctx, nullptr);
  expect_near_f64(get_gpr_double(&ctx, 2), 7.5, 0.0,
                  "ps2_stubs::fabs reads $a0 and writes $v0");
}

// Verify reverse VIF1 DMA (DIR=0) consumes GS Local-to-Host bytes for
// PSMCT32 and PSMZ32 without feeding destination RAM into processVIF1Data().
void test_reverse_vif1_dma_local_to_host() {
  std::vector<uint8_t> vram(4u * 1024u * 1024u, 0u);

  PS2Memory mem;
  expect_true(mem.initialize(PS2_RAM_SIZE), "PS2Memory::initialize succeeded");
  uint8_t* const rdram = mem.getRDRAM();
  GSCpuBackend backend;
  backend.SetAsync(false);
  backend.Initialize(vram.data(), static_cast<uint32_t>(vram.size()));
  mem.setGsLocalToHostCallback(
      [&backend](uint8_t* dst, uint32_t max_bytes) -> uint32_t {
        return backend.ConsumeLocalToHostBytes(dst, max_bytes);
      });

  bool vif1_irq_fired = false;
  mem.setVif1IrqCallback([&vif1_irq_fired]() -> bool {
    vif1_irq_fired = true;
    return true;
  });

  // Seed destination EE RAM with bit-31-set words that would stall VIF1 if
  // mistakenly executed as forward VIF1 DMA commands.
  constexpr uint32_t kDstAddr = 0x00100000u;
  constexpr uint32_t kGarbage = 0x93000001u;
  for (uint32_t i = 0; i < 4u; ++i) {
    std::memcpy(rdram + kDstAddr + i * 4u, &kGarbage, sizeof(kGarbage));
  }

  auto run_case = [&](uint8_t psm, uint32_t seed, const char* label) {
    for (uint32_t x = 0; x < 4u; ++x) {
      backend.WriteVram(psm, 0u, 1u, x, 0u, seed + x);
    }
    GSTransferCommand cmd{};
    cmd.bitbltbuf.sbp = 0u;
    cmd.bitbltbuf.sbw = 1u;
    cmd.bitbltbuf.spsm = psm;
    cmd.trxpos.ssax = 0u;
    cmd.trxpos.ssay = 0u;
    cmd.trxreg.rrw = 4u;
    cmd.trxreg.rrh = 1u;
    cmd.direction = 1u;  // Local -> Host
    backend.BeginTransfer(cmd);

    mem.writeIORegister(0x10003C00u, 1u << 23);  // VIF1_STAT.FDR = 1
    expect_eq_u32(mem.readIORegister(0x10003C00u) & (1u << 23), 1u << 23,
                  "VIF1_STAT.FDR bit set");

    mem.writeIORegister(0x10009020u, 1u);        // D1_QWC = 1 (16 bytes)
    mem.writeIORegister(0x10009010u, kDstAddr);  // D1_MADR
    mem.writeIORegister(0x10009000u, 0x100u);  // D1_CHCR: DIR=0, Normal, STR=1

    expect_true(!vif1_irq_fired, "reverse VIF1 DMA must not stall on IRQ");
    expect_eq_u32(mem.readIORegister(0x10009000u) & 0x100u, 0u,
                  "D1_CHCR.STR cleared after reverse DMA");
    expect_eq_u32(mem.readIORegister(0x10009020u), 0u,
                  "D1_QWC zeroed after reverse DMA");
    for (uint32_t x = 0; x < 4u; ++x) {
      uint32_t got = 0u;
      std::memcpy(&got, rdram + kDstAddr + x * 4u, sizeof(got));
      expect_eq_u32(got, seed + x, label);
    }

    mem.writeIORegister(0x10003C00u, 0u);  // VIF1_STAT.FDR = 0
    expect_eq_u32(mem.readIORegister(0x10003C00u) & (1u << 23), 0u,
                  "VIF1_STAT.FDR bit cleared");
  };

  run_case(GS_PSM_CT32, 0x11223340u, "PSMCT32 readback pixel matches");
  run_case(GS_PSM_Z32, 0x0055AA10u, "PSMZ32 readback pixel matches");
}

// Verify that when DMAC1 completes while masked, iEnableDmac(1) dispatches the
// pending handler once and clears D_STAT.CIS1.
void test_pending_dmac1_delivered_on_enable() {
  static int handler_calls = 0;
  handler_calls = 0;
  constexpr uint32_t kDmacHandlerPc = 0x4100u;

  PS2Runtime runtime;
  std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
  runtime.registerFunction(kDmacHandlerPc,
                           [](uint8_t*, R5900Context* ctx, PS2Runtime*) {
                             ++handler_calls;
                             ctx->pc = 0u;
                           });

  R5900Context ctx{};
  ctx.r[4] = _mm_set_epi64x(0, 1);  // cause = 1 (VIF1)
  ctx.r[5] = _mm_set_epi64x(0, kDmacHandlerPc);
  ctx.r[6] = _mm_set_epi64x(0, 0);
  ctx.r[7] = _mm_set_epi64x(0, 0);
  ps2_syscalls::AddDmacHandler(rdram.data(), &ctx, &runtime);
  ps2_syscalls::DisableDmac(rdram.data(), &ctx, &runtime);

  // Complete DMAC1 while disabled -> CIS1 latched in D_STAT.
  runtime.memory().completeVif1DmaTransfer();
  expect_eq_u32(runtime.memory().readIORegister(0x1000E010u) & (1u << 1),
                1u << 1, "D_STAT.CIS1 latched while disabled");
  runtime.drainCompletedDmacHandlers(rdram.data());
  expect_eq_i32(handler_calls, 0, "DMAC1 handler deferred while disabled");
  expect_eq_u32(runtime.memory().readIORegister(0x1000E010u) & (1u << 1),
                1u << 1, "D_STAT.CIS1 remains latched while disabled");

  // Re-enabling DMAC1 must dispatch the pending handler and clear CIS1.
  ctx.r[4] = _mm_set_epi64x(0, 1);
  ps2_syscalls::iEnableDmac(rdram.data(), &ctx, &runtime);
  expect_eq_u32(runtime.memory().readIORegister(0x1000E010u) & (1u << 1), 0u,
                "D_STAT.CIS1 cleared on pending dispatch");
  expect_true(runtime.eeScheduler().checkpointDue(0u),
              "DMAC1 handler invocation queued on iEnableDmac(1)");
}

// Regression test from PS2Recomp #489 (5f8756a): guest fseek offset ($a1) is a
// signed 32-bit value and must be sign-extended before widening to host long.
void test_libc_fseek_sign_extends_negative_offset() {
  namespace fs = std::filesystem;
  const fs::path path = fs::temp_directory_path() / "atv2_fseek_sign_ext.bin";
  {
    std::ofstream out(path, std::ios::binary);
    out << "ABCD";
  }

  std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
  constexpr uint32_t kPathAddr = 0x00100000u;
  constexpr uint32_t kModeAddr = 0x00100400u;
  constexpr uint32_t kBufAddr = 0x00100800u;
  const std::string path_str = path.string();
  const std::string mode_str = "rb";
  std::memcpy(rdram.data() + kPathAddr, path_str.c_str(), path_str.size() + 1u);
  std::memcpy(rdram.data() + kModeAddr, mode_str.c_str(), mode_str.size() + 1u);

  PS2Runtime runtime;
  R5900Context ctx{};
  ctx.r[4] = _mm_set_epi64x(0, kPathAddr);
  ctx.r[5] = _mm_set_epi64x(0, kModeAddr);
  ps2_stubs::fopen(rdram.data(), &ctx, &runtime);
  const uint32_t handle = static_cast<uint32_t>(_mm_cvtsi128_si32(ctx.r[2]));
  expect_true(handle != 0u, "ps2_stubs::fopen opened temp file");
  if (handle == 0u) {
    std::error_code ec;
    fs::remove(path, ec);
    return;
  }

  ctx.r[4] = _mm_set_epi64x(0, handle);
  ctx.r[5] = _mm_set_epi64x(0, 0xFFFFFFFFu);  // Guest long: -1
  ctx.r[6] = _mm_set_epi64x(0, SEEK_END);
  ps2_stubs::fseek(rdram.data(), &ctx, &runtime);
  expect_eq_i32(_mm_cvtsi128_si32(ctx.r[2]), 0,
                "ps2_stubs::fseek(-1, SEEK_END) returned 0");

  ctx.r[4] = _mm_set_epi64x(0, kBufAddr);
  ctx.r[5] = _mm_set_epi64x(0, 1u);
  ctx.r[6] = _mm_set_epi64x(0, 1u);
  ctx.r[7] = _mm_set_epi64x(0, handle);
  ps2_stubs::fread(rdram.data(), &ctx, &runtime);
  expect_eq_u32(static_cast<uint32_t>(_mm_cvtsi128_si32(ctx.r[2])), 1u,
                "ps2_stubs::fread read one byte after negative SEEK_END");
  expect_eq_u32(rdram[kBufAddr], static_cast<uint32_t>('D'),
                "ps2_stubs::fseek(-1, SEEK_END) landed on last byte");

  ctx.r[4] = _mm_set_epi64x(0, handle);
  ps2_stubs::fclose(rdram.data(), &ctx, &runtime);
  std::error_code ec;
  fs::remove(path, ec);
}

// Regression test from PS2Recomp #400 (a4dabd4): EE LQ/SQ ignore the low 4 bits
// of the effective address instead of reading/writing unaligned bytes or
// throwing.
void test_ee_lq_sq_force_16byte_alignment() {
  PS2Memory mem;
  expect_true(mem.initialize(PS2_RAM_SIZE), "PS2Memory::initialize for LQ/SQ");
  uint8_t* const rdram = mem.getRDRAM();
  constexpr uint32_t kBase = 0x00120000u;
  constexpr uint32_t kNext = kBase + 16u;

  const __m128i orig_base =
      _mm_set_epi32(0x11111111, 0x22222222, 0x33333333, 0x44444444);
  const __m128i orig_next =
      _mm_set_epi32(0x55555555, 0x66666666, 0x77777777, 0x88888888);
  const __m128i new_val =
      _mm_set_epi32(0xAABBCCDD, 0x11223344, 0x55667788, 0x99AABBCC);

  auto check_eq128 = [](__m128i a, __m128i b, const char* msg) {
    expect_true(std::memcmp(&a, &b, sizeof(a)) == 0, msg);
  };

  std::memcpy(rdram + kBase, &orig_base, sizeof(orig_base));
  std::memcpy(rdram + kNext, &orig_next, sizeof(orig_next));
  check_eq128(Ps2FastRead128(rdram, kBase + 8u), orig_base,
              "Ps2FastRead128 forces 16-byte alignment");
  check_eq128(mem.read128(kBase + 8u), orig_base,
              "PS2Memory::read128 forces 16-byte alignment");

  Ps2FastWrite128(rdram, kBase + 8u, new_val);
  check_eq128(Ps2FastRead128(rdram, kBase), new_val,
              "Ps2FastWrite128 writes aligned base quadword");
  check_eq128(Ps2FastRead128(rdram, kNext), orig_next,
              "Ps2FastWrite128 leaves next quadword untouched");

  std::memcpy(rdram + kBase, &orig_base, sizeof(orig_base));
  mem.write128(kBase + 8u, new_val);
  check_eq128(mem.read128(kBase), new_val,
              "PS2Memory::write128 writes aligned base quadword");
  check_eq128(mem.read128(kNext), orig_next,
              "PS2Memory::write128 leaves next quadword untouched");
}

// Regression test from PS2Recomp #455 (f1c424c): FCR0/FCR31 reads and
// DIV.S / SQRT.S / RSQRT.S I/D/SI/SD flags match R5900 hardware.
void test_fpu_fcr_reads_and_flags() {
  expect_eq_u32(ps2_fcr_read(0u, 0xFFFFFFFFu), PS2_FCR0_REVISION,
                "CFC1 FCR0 returns R5900 revision 0x2E30");
  expect_eq_u32(ps2_fcr_read(15u, 0xFFFFFFFFu), PS2_FCR0_REVISION,
                "CFC1 FCR15 returns R5900 revision 0x2E30");
  expect_eq_u32(ps2_fcr_read(31u, 0u), PS2_FCR31_READ_ONES,
                "CFC1 FCR31 keeps fixed-one bits 0 and 24");
  expect_eq_u32(ps2_fcr_read(31u, 0xFFFFFFFFu),
                PS2_FCR31_WRITABLE | PS2_FCR31_READ_ONES,
                "CFC1 FCR31 masks to writable bits plus fixed-one bits");

  uint32_t fcr31 = 0u;
  ps2_fdiv_flags(fcr31, 0.0f, 0.0f);
  expect_eq_u32(fcr31, PS2_FCR31_I | PS2_FCR31_SI, "DIV.S 0/0 sets I and SI");
  ps2_fdiv_flags(fcr31, 1.0f, 0.0f);
  expect_eq_u32(fcr31, PS2_FCR31_SI | PS2_FCR31_D | PS2_FCR31_SD,
                "DIV.S x/0 clears I, sets D/SD, keeps SI");
  ps2_fdiv_flags(fcr31, 1.0f, 2.0f);
  expect_eq_u32(fcr31, PS2_FCR31_SI | PS2_FCR31_SD,
                "DIV.S normal clears I/D and keeps sticky flags");

  fcr31 = 0u;
  ps2_fsqrt_flags(fcr31, -1.0f);
  expect_eq_u32(fcr31, PS2_FCR31_I | PS2_FCR31_SI,
                "SQRT.S negative sets I and SI");

  fcr31 = 0u;
  ps2_frsqrt_flags(fcr31, 1.0f, 0.0f);
  expect_eq_u32(fcr31, PS2_FCR31_D | PS2_FCR31_SD, "RSQRT.S x/0 sets D and SD");
  ps2_frsqrt_flags(fcr31, 0.0f, -0.0f);
  expect_eq_u32(fcr31, PS2_FCR31_I | PS2_FCR31_SI | PS2_FCR31_SD,
                "RSQRT.S 0/-0 sets I/SI and keeps SD");
}

// WaitEventFlag/PollEventFlag with bits==0 must return KE_EVF_ILPAT (-423)
// immediately without blocking (matches Sony IOPRP255 THREADMAN).
void test_iop_wait_event_flag_zero_bits_returns_ilpat() {
  ps2x::iop::detail::IopMemory mem;
  ps2x::iop::detail::IopKernel kernel(mem);
  const int evf = kernel.createInternalEventFlag(0u, 0u, 0u);
  expect_true(evf > 0, "createInternalEventFlag returns positive ID");

  ps2x::iop::detail::IopCpuState cpu{};
  cpu.gpr[4] = static_cast<uint32_t>(evf);
  cpu.gpr[5] = 0u;  // bits = 0 (illegal wait pattern)
  cpu.gpr[6] = 0u;  // mode = 0
  cpu.gpr[7] = 0u;
  expect_true(kernel.dispatchEventImport(10u, cpu),
              "WaitEventFlag import handled");
  expect_eq_i32(static_cast<int32_t>(cpu.gpr[2]), -423,
                "WaitEventFlag(evf, 0, 0) returns KE_EVF_ILPAT (-423)");
  expect_true(!cpu.yielded, "WaitEventFlag(evf, 0, 0) must not yield/block");

  cpu.gpr[2] = 0u;
  cpu.yielded = false;
  expect_true(kernel.dispatchEventImport(11u, cpu),
              "PollEventFlag import handled");
  expect_eq_i32(static_cast<int32_t>(cpu.gpr[2]), -423,
                "PollEventFlag(evf, 0, 0) returns KE_EVF_ILPAT (-423)");
}

// TEST.ZTE (bit 16) == 0 disables depth testing (treated as ALWAYS) on PS2 GS.
// ATV2's movie sprite sets TEST_1 = 0x1001 (ATE=1, ATST=NEVER, AFAIL=FB_ONLY,
// ZTE=0, ZTST=NEVER); previously ZTST=NEVER dropped every pixel.
void test_gs_zte_zero_disables_depth_test() {
  std::vector<uint8_t> vram(4u * 1024u * 1024u, 0u);
  GSCpuBackend backend;
  backend.SetAsync(false);
  backend.Initialize(vram.data(), static_cast<uint32_t>(vram.size()));

  GSPrimitiveBatch batch{};
  batch.vertexCount = 2u;
  batch.state.prim.type = GS_PRIM_SPRITE;
  batch.state.context.frame.fbp = 0u;
  batch.state.context.frame.fbw = 1u;  // 64 px wide
  batch.state.context.frame.psm = GS_PSM_CT32;
  batch.state.context.zbuf.zbp = 1u;
  batch.state.context.zbuf.psm = GS_PSM_Z24;
  batch.state.context.zbuf.zmask = 1u;
  batch.state.context.scissor.x0 = 0u;
  batch.state.context.scissor.y0 = 0u;
  batch.state.context.scissor.x1 = 63u;
  batch.state.context.scissor.y1 = 63u;
  batch.state.context.test =
      0x1001ull;  // ATE=1, ATST=NEVER, AFAIL=FB_ONLY, ZTE=0, ZTST=NEVER

  batch.vertices[0].x = 0.0f;
  batch.vertices[0].y = 0.0f;
  batch.vertices[0].r = 0x12u;
  batch.vertices[0].g = 0x34u;
  batch.vertices[0].b = 0x56u;
  batch.vertices[0].a = 0x80u;
  batch.vertices[1].x = 2.0f;
  batch.vertices[1].y = 2.0f;
  batch.vertices[1].r = 0x12u;
  batch.vertices[1].g = 0x34u;
  batch.vertices[1].b = 0x56u;
  batch.vertices[1].a = 0x80u;

  backend.Submit(batch);
  backend.Flush();

  uint32_t pixel = 0u;
  std::memcpy(&pixel, vram.data(), sizeof(pixel));
  expect_eq_u32(pixel, 0x80563412u,
                "TEST_1=0x1001 (ZTE=0, ZTST=NEVER) draws sprite pixel");
}

// Shared EE/IOP LBN resolver must return the virtual ISO LBN (>= 20) instead of
// a high synthetic pseudo-LBN.
void test_shared_cd_lbn_matches_virtual_iso() {
  const std::filesystem::path tmp =
      std::filesystem::temp_directory_path() / "atv2_shared_lbn_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp, ec);
  std::filesystem::create_directories(tmp / "AUDIO", ec);
  {
    std::ofstream f1(tmp / "AUDIO" / "TEST.VAG", std::ios::binary);
    f1 << "VAGtest";
  }

  std::unordered_map<std::string, uint32_t> expected_map;
  expect_true(ps2_cd::buildIopVirtualIsoLbnMap(tmp, expected_map),
              "buildIopVirtualIsoLbnMap succeeds on temp dir");
  const auto it = expected_map.find("AUDIO/TEST.VAG");
  expect_true(it != expected_map.end() && it->second >= 20u,
              "virtual ISO assigns LBN >= 20 to AUDIO/TEST.VAG");

  uint32_t resolved = 0u;
  expect_true(ps2_cd::resolveSharedCdLbn(tmp, {}, tmp / "AUDIO" / "TEST.VAG",
                                         "AUDIO\\TEST.VAG;1", resolved),
              "resolveSharedCdLbn finds AUDIO/TEST.VAG");
  expect_eq_u32(resolved, it != expected_map.end() ? it->second : 0u,
                "resolveSharedCdLbn matches IOP virtual ISO LBN");
  std::filesystem::remove_all(tmp, ec);
}

// Synchronous PCM audio callbacks must honor return 0 (backpressure without
// dropping bytes) and MPEG Program End (0xB9) must finalize EOF for
// sceMpegIsEnd.
void test_mpeg_sync_audio_backpressure_and_eof() {
  static int s_cb_calls = 0;
  static uint32_t s_seen_type = 0u;
  static uint32_t s_seen_len = 0u;
  static uint8_t s_seen_first = 0u;
  static int s_next_ret = 0;
  constexpr uint32_t kCbFunc = 0x00004000u;
  constexpr uint32_t kMpegObj = 0x00120000u;
  constexpr uint32_t kWorkBuf = 0x00130000u;
  constexpr uint32_t kRingBuf = 0x00140000u;
  constexpr uint32_t kRingSize = 0x1000u;

  PS2Runtime runtime;
  std::vector<uint8_t> rdram(PS2_RAM_SIZE, 0u);
  runtime.registerFunction(
      kCbFunc, [](uint8_t* ram, R5900Context* ctx, PS2Runtime*) {
        ++s_cb_calls;
        const uint32_t cb_data = getRegU32(ctx, 5) & PS2_RAM_MASK;
        std::memcpy(&s_seen_type, ram + cb_data + 0x00u, sizeof(s_seen_type));
        uint32_t payload_ptr = 0u;
        std::memcpy(&payload_ptr, ram + cb_data + 0x08u, sizeof(payload_ptr));
        std::memcpy(&s_seen_len, ram + cb_data + 0x0Cu, sizeof(s_seen_len));
        s_seen_first = ram[payload_ptr & PS2_RAM_MASK];
        setReturnS32(ctx, s_next_ret);
        ctx->pc = getRegU32(ctx, 31);
      });

  s_cb_calls = 0;
  s_seen_type = 0u;
  s_seen_len = 0u;
  s_seen_first = 0u;
  s_next_ret = 0;

  R5900Context ctx{};
  SET_GPR_U32(&ctx, 29, 0x001F0000u);
  ps2_stubs::sceMpegInit(rdram.data(), &ctx, &runtime);

  SET_GPR_U32(&ctx, 4, kMpegObj);
  SET_GPR_U32(&ctx, 5, kWorkBuf);
  SET_GPR_U32(&ctx, 6, 0x1000u);
  ps2_stubs::sceMpegCreate(rdram.data(), &ctx, &runtime);

  SET_GPR_U32(&ctx, 4, kMpegObj);
  SET_GPR_U32(&ctx, 5, 2u);  // sceMpegStrPCM
  SET_GPR_U32(&ctx, 6, 0u);  // ch 0
  SET_GPR_U32(&ctx, 7, kCbFunc);
  SET_GPR_U32(&ctx, 8, 0u);
  ps2_stubs::sceMpegAddStrCallback(rdram.data(), &ctx, &runtime);

  // Build minimal PSS: private_stream_1 (0xBD) with 8-byte payload + Program
  // End (0xB9).
  const uint8_t pss[] = {
      0x00,
      0x00,
      0x01,
      0xBD,
      0x00,
      0x0B,  // pkt len = 11 (3B PES hdr + 8B
             // payload)
      0x80,
      0x00,
      0x00,  // MPEG-2 PES header, 0 optional bytes
      0xFF,
      0xA0,
      0x00,
      0x00,
      0x11,
      0x22,
      0x33,
      0x44,
      0x00,
      0x00,
      0x01,
      0xB9,  // Program End
  };
  std::memcpy(rdram.data() + kRingBuf, pss, sizeof(pss));

  // 1st call: callback returns 0 -> demux must stop at packet boundary (0
  // consumed).
  SET_GPR_U32(&ctx, 4, kMpegObj);
  SET_GPR_U32(&ctx, 5, kRingBuf);
  SET_GPR_U32(&ctx, 6, static_cast<uint32_t>(sizeof(pss)));
  SET_GPR_U32(&ctx, 7, kRingBuf);
  SET_GPR_U32(&ctx, 8, kRingSize);
  ps2_stubs::sceMpegDemuxPssRing(rdram.data(), &ctx, &runtime);
  expect_eq_i32(static_cast<int32_t>(getRegU32(&ctx, 2)), 0,
                "backpressured PCM callback returns 0 consumed");
  expect_eq_i32(s_cb_calls, 1, "PCM callback invoked once on first demux");
  expect_eq_u32(s_seen_type, 2u, "PCM callback receives stream type 2");
  expect_eq_u32(s_seen_len, 8u, "PCM callback receives 8-byte payload");
  expect_eq_u32(s_seen_first, 0xFFu, "PCM callback sees PS2 substream header");

  // 2nd call: callback accepts -> consumes full packet and hits 0xB9 Program
  // End.
  s_next_ret = 1;
  SET_GPR_U32(&ctx, 4, kMpegObj);
  SET_GPR_U32(&ctx, 5, kRingBuf);
  SET_GPR_U32(&ctx, 6, static_cast<uint32_t>(sizeof(pss)));
  SET_GPR_U32(&ctx, 7, kRingBuf);
  SET_GPR_U32(&ctx, 8, kRingSize);
  ps2_stubs::sceMpegDemuxPssRing(rdram.data(), &ctx, &runtime);
  expect_eq_i32(static_cast<int32_t>(getRegU32(&ctx, 2)),
                static_cast<int32_t>(sizeof(pss)),
                "accepted PCM callback consumes packet through 0xB9");
  expect_eq_i32(s_cb_calls, 2, "PCM callback retried cleanly");

  SET_GPR_U32(&ctx, 4, kMpegObj);
  ps2_stubs::sceMpegIsEnd(rdram.data(), &ctx, &runtime);
  expect_eq_i32(static_cast<int32_t>(getRegU32(&ctx, 2)), 1,
                "0xB9 Program End marks sceMpegIsEnd == 1");
}

#if (defined(PS2X_HAS_VULKAN_GS) && PS2X_HAS_VULKAN_GS) || \
    (defined(PS2X_HAS_OPENGL_GS) && PS2X_HAS_OPENGL_GS)
// Shared GPU-vs-CPU conformance test suite for GPU GSRasterBackends (Vulkan 1.3
// and OpenGL 4.2 Core): verifies byte-exact VRAM swizzle uploads, Local->Local
// (disjoint & overlapping), ClearFramebuffer, CLUT CSM1/CSM2 + T4/T8/T8H/CT16/
// CT32 textured sampling, bilinear filtering, pixel-interlock blending, AFAIL,
// DATE, Z-test, FBMSK, FOG, and Present.
void run_gs_gpu_conformance(GSRasterBackend* gpu, const char* backend_name) {
  constexpr uint32_t kVramSize = 4u * 1024u * 1024u;
  std::vector<uint8_t> cpu_vram(kVramSize, 0u);
  std::vector<uint8_t> gpu_vram(kVramSize, 0u);
  GSCpuBackend cpu;
  cpu.SetAsync(false);
  cpu.Initialize(cpu_vram.data(), kVramSize);
  gpu->Initialize(gpu_vram.data(), kVramSize);

  auto compare_vram = [&](const char* label) {
    cpu.Flush();
    gpu->Flush();
    std::vector<uint8_t> snap_cpu;
    std::vector<uint8_t> snap_gpu;
    cpu.SnapshotVram(snap_cpu);
    gpu->SnapshotVram(snap_gpu);
    expect_eq_u32(static_cast<uint32_t>(snap_gpu.size()), kVramSize, label);
    uint32_t mismatches = 0u;
    uint32_t first_off = 0u;
    for (uint32_t i = 0u; i < kVramSize; ++i) {
      if (snap_cpu[i] != snap_gpu[i]) {
        if (mismatches == 0u) first_off = i;
        ++mismatches;
      }
    }
    if (mismatches != 0u) {
      std::fprintf(stderr,
                   "FAIL [%s]: %s (%u VRAM byte mismatches, first at 0x%X: "
                   "gpu=0x%02X cpu=0x%02X)\n",
                   backend_name, label, mismatches, first_off,
                   snap_gpu[first_off], snap_cpu[first_off]);
      ++g_failures;
    }
  };

  auto upload_both = [&](uint32_t dbp, uint8_t dbw, uint8_t dpsm, uint16_t dsax,
                         uint16_t dsay, uint16_t rrw, uint16_t rrh,
                         const std::vector<uint8_t>& bytes,
                         size_t split_at = 0u) {
    GSTransferCommand cmd{};
    cmd.bitbltbuf.dbp = dbp;
    cmd.bitbltbuf.dbw = dbw;
    cmd.bitbltbuf.dpsm = dpsm;
    cmd.trxpos.dsax = dsax;
    cmd.trxpos.dsay = dsay;
    cmd.trxreg.rrw = rrw;
    cmd.trxreg.rrh = rrh;
    cmd.direction = 0u;
    cpu.BeginTransfer(cmd);
    gpu->BeginTransfer(cmd);
    if (split_at > 0u && split_at < bytes.size()) {
      cpu.UploadImage(bytes.data(), static_cast<uint32_t>(split_at));
      gpu->UploadImage(bytes.data(), static_cast<uint32_t>(split_at));
      cpu.UploadImage(bytes.data() + split_at,
                      static_cast<uint32_t>(bytes.size() - split_at));
      gpu->UploadImage(bytes.data() + split_at,
                       static_cast<uint32_t>(bytes.size() - split_at));
    } else {
      cpu.UploadImage(bytes.data(), static_cast<uint32_t>(bytes.size()));
      gpu->UploadImage(bytes.data(), static_cast<uint32_t>(bytes.size()));
    }
  };

  // 1. Host->Local uploads across CT32, CT24 (split odd carry), CT16, T8, T4.
  {
    std::vector<uint8_t> ct32(16u * 16u * 4u);
    for (size_t i = 0u; i < ct32.size(); ++i)
      ct32[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    upload_both(640u, 1u, GS_PSM_CT32, 0u, 0u, 16u, 16u, ct32, 17u);

    std::vector<uint8_t> ct24(8u * 8u * 3u);
    for (size_t i = 0u; i < ct24.size(); ++i)
      ct24[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);
    upload_both(672u, 1u, GS_PSM_CT24, 2u, 3u, 8u, 8u, ct24, 5u);

    std::vector<uint8_t> ct16(16u * 16u * 2u);
    for (size_t i = 0u; i < ct16.size(); ++i)
      ct16[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
    upload_both(704u, 1u, GS_PSM_CT16, 1u, 1u, 16u, 16u, ct16, 11u);

    std::vector<uint8_t> t8(32u * 16u);
    for (size_t i = 0u; i < t8.size(); ++i)
      t8[i] = static_cast<uint8_t>(i & 0xFFu);
    upload_both(768u, 2u, GS_PSM_T8, 0u, 0u, 32u, 16u, t8, 99u);

    std::vector<uint8_t> t4(32u * 16u / 2u);
    for (size_t i = 0u; i < t4.size(); ++i)
      t4[i] = static_cast<uint8_t>(((i * 19u) & 0xFu) |
                                   (((i * 7u + 3u) & 0xFu) << 4u));
    upload_both(832u, 2u, GS_PSM_T4, 0u, 0u, 32u, 16u, t4, 33u);

    compare_vram("Host->Local swizzled uploads (CT32/CT24/CT16/T8/T4)");
  }

  // 2. Local->Local (disjoint & overlapping) + Local->Host readback.
  {
    GSTransferCommand l2l{};
    l2l.bitbltbuf.sbp = 640u;
    l2l.bitbltbuf.sbw = 1u;
    l2l.bitbltbuf.spsm = GS_PSM_CT32;
    l2l.bitbltbuf.dbp = 640u;
    l2l.bitbltbuf.dbw = 1u;
    l2l.bitbltbuf.dpsm = GS_PSM_CT32;
    l2l.trxpos.ssax = 0u;
    l2l.trxpos.ssay = 0u;
    l2l.trxpos.dsax = 4u;
    l2l.trxpos.dsay = 4u;
    l2l.trxpos.dir = 3u;
    l2l.trxreg.rrw = 10u;
    l2l.trxreg.rrh = 10u;
    l2l.direction = 2u;
    cpu.BeginTransfer(l2l);
    gpu->BeginTransfer(l2l);
    compare_vram("Local->Local overlapping blit");

    GSTransferCommand l2h{};
    l2h.bitbltbuf.sbp = 640u;
    l2h.bitbltbuf.sbw = 1u;
    l2h.bitbltbuf.spsm = GS_PSM_CT32;
    l2h.trxpos.ssax = 4u;
    l2h.trxpos.ssay = 4u;
    l2h.trxreg.rrw = 8u;
    l2h.trxreg.rrh = 2u;
    l2h.direction = 1u;
    cpu.BeginTransfer(l2h);
    gpu->BeginTransfer(l2h);
    std::vector<uint8_t> b_cpu(64u, 0u);
    std::vector<uint8_t> b_gpu(64u, 0u);
    expect_eq_u32(gpu->ConsumeLocalToHostBytes(b_gpu.data(), 64u),
                  cpu.ConsumeLocalToHostBytes(b_cpu.data(), 64u),
                  "Local->Host byte count matches");
    expect_true(b_gpu == b_cpu, "Local->Host bytes match CPU");
  }

  // 3. ClearFramebuffer (CT32 with FBMSK + FBA) and textured CLUT CSM1 draw.
  {
    GSContext clear_ctx{};
    clear_ctx.frame.fbp = 0u;
    clear_ctx.frame.fbw = 2u;  // 128 px
    clear_ctx.frame.psm = GS_PSM_CT32;
    clear_ctx.frame.fbmsk = 0x00FF0000u;
    clear_ctx.scissor = {0u, 63u, 0u, 63u};
    clear_ctx.fba = 1ull;
    cpu.ClearFramebuffer(clear_ctx, 0x40332211u);
    gpu->ClearFramebuffer(clear_ctx, 0x40332211u);
    compare_vram("ClearFramebuffer CT32 with FBMSK+FBA");

    // Upload a 16x16 CT32 CLUT at block 960 and load via CSM1.
    std::vector<uint8_t> clut_bytes(256u * 4u);
    for (uint32_t i = 0u; i < 256u; ++i) {
      clut_bytes[i * 4u + 0u] = static_cast<uint8_t>(i);
      clut_bytes[i * 4u + 1u] = static_cast<uint8_t>(255u - i);
      clut_bytes[i * 4u + 2u] = static_cast<uint8_t>((i * 3u) & 0xFFu);
      clut_bytes[i * 4u + 3u] = static_cast<uint8_t>(0x80u);
    }
    upload_both(960u, 1u, GS_PSM_CT32, 0u, 0u, 16u, 16u, clut_bytes);

    GSTex0Reg tex0{};
    tex0.tbp0 = 768u;
    tex0.tbw = 2u;
    tex0.psm = GS_PSM_T8;
    tex0.tw = 5u;  // 32
    tex0.th = 4u;  // 16
    tex0.tcc = 1u;
    tex0.tfx = 0u;  // MODULATE
    tex0.cbp = 960u;
    tex0.cpsm = GS_PSM_CT32;
    tex0.csm = 0u;
    tex0.csa = 0u;
    tex0.cld = 1u;
    GSTexClutReg texclut{};
    cpu.LoadClut(tex0, texclut);
    gpu->LoadClut(tex0, texclut);

    // Draw T8 textured bilinear sprite with ZTE=0, ABE blend, and FOG.
    GSPrimitiveBatch sprite{};
    sprite.vertexCount = 2u;
    sprite.state.prim.type = GS_PRIM_SPRITE;
    sprite.state.prim.tme = true;
    sprite.state.prim.fst = true;
    sprite.state.prim.abe = true;
    sprite.state.prim.fge = true;
    sprite.state.linearFilter = true;
    sprite.state.textureWidth = 32u;
    sprite.state.textureHeight = 16u;
    sprite.state.fogR = 0x20u;
    sprite.state.fogG = 0x40u;
    sprite.state.fogB = 0x60u;
    sprite.state.context.frame = {0u, 2u, GS_PSM_CT32, 0u};
    sprite.state.context.zbuf = {4u, GS_PSM_Z24, false};
    sprite.state.context.scissor = {0u, 63u, 0u, 63u};
    sprite.state.context.tex0 = tex0;
    sprite.state.context.clamp = 0x5ull;  // CLAMP U/V
    // (Cs - Cd) * As >> 7 + Cd: A=0, B=1, C=0, D=1 -> 0x44
    sprite.state.context.alpha = 0x44ull;
    // ATE=1, ATST=NEVER, AFAIL=FB_ONLY, ZTE=0, ZTST=NEVER (0x1001)
    sprite.state.context.test = 0x1001ull;
    sprite.vertices[0] = {4.0f, 4.0f, 1000.0, 0x80u, 0x80u, 0x80u, 0x40u,
                          1.0f, 0.0f, 0.0f,   0u,    0u,    0xC0u};
    sprite.vertices[1] = {36.0f, 20.0f, 1000.0, 0x80u, 0x80u, 0x80u, 0x40u,
                          1.0f,  0.0f,  0.0f,   512u,  256u,  0xC0u};
    cpu.Submit(sprite);
    gpu->Submit(sprite);
    compare_vram("Textured T8 CLUT bilinear sprite + ABE + FOG + ZTE=0");

    // 4. Overlapping depth-tested + blended triangles (pixel interlock
    // ordering).
    GSPrimitiveBatch tri1{};
    tri1.vertexCount = 3u;
    tri1.state.prim.type = GS_PRIM_TRIANGLE;
    tri1.state.prim.iip = true;
    tri1.state.prim.abe = true;
    tri1.state.context.frame = {0u, 2u, GS_PSM_CT32, 0u};
    tri1.state.context.zbuf = {4u, GS_PSM_Z24, false};
    tri1.state.context.scissor = {0u, 63u, 0u, 63u};
    tri1.state.context.alpha = 0x44ull;
    // ZTE=1, ZTST=GEQUAL (2 << 17)
    tri1.state.context.test = (1ull << 16u) | (2ull << 17u);
    tri1.vertices[0] = {10.0f, 10.0f, 5000.0, 200u, 40u, 20u, 0x40u,
                        1.0f,  0.0f,  0.0f,   0u,   0u,  0u};
    tri1.vertices[1] = {50.0f, 10.0f, 5000.0, 40u, 200u, 20u, 0x40u,
                        1.0f,  0.0f,  0.0f,   0u,  0u,   0u};
    tri1.vertices[2] = {10.0f, 50.0f, 5000.0, 20u, 40u, 200u, 0x40u,
                        1.0f,  0.0f,  0.0f,   0u,  0u,  0u};

    GSPrimitiveBatch tri2 = tri1;
    tri2.vertices[0].z = 6000.0;
    tri2.vertices[1].z = 6000.0;
    tri2.vertices[2].z = 6000.0;
    tri2.vertices[0].r = 10u;
    tri2.vertices[0].g = 240u;
    tri2.vertices[0].b = 240u;
    tri2.vertices[1].r = 10u;
    tri2.vertices[1].g = 240u;
    tri2.vertices[1].b = 240u;
    tri2.vertices[2].r = 10u;
    tri2.vertices[2].g = 240u;
    tri2.vertices[2].b = 240u;

    // Third triangle with smaller Z must be rejected by Z-test.
    GSPrimitiveBatch tri3 = tri2;
    tri3.vertices[0].z = 1000.0;
    tri3.vertices[1].z = 1000.0;
    tri3.vertices[2].z = 1000.0;
    tri3.vertices[0].r = 255u;
    tri3.vertices[1].r = 255u;
    tri3.vertices[2].r = 255u;

    cpu.Submit(tri1);
    cpu.Submit(tri2);
    cpu.Submit(tri3);
    gpu->Submit(tri1);
    gpu->Submit(tri2);
    gpu->Submit(tri3);

    // Check interior pixels (excluding exact diagonal edge where HW top-left
    // rule and CPU epsilon can legitimately differ by 1 pixel; 2-pass Gouraud
    // blend allows +-3 LSB because GSCpuBackend truncates float barycentric
    // sums like 63.999996f -> 63 while GPU rounds flat channels cleanly to 64).
    cpu.Flush();
    gpu->Flush();
    std::vector<uint8_t> snap_cpu;
    std::vector<uint8_t> snap_gpu;
    cpu.SnapshotVram(snap_cpu);
    gpu->SnapshotVram(snap_gpu);
    uint32_t interior_diffs = 0u;
    for (uint32_t y = 12u; y <= 46u; ++y) {
      for (uint32_t x = 12u; x <= 46u; ++x) {
        if (x + y >= 58u) continue;  // stay strictly inside diagonal x+y=60
        const uint32_t pc = GSMem::ReadCT32(snap_cpu.data(), 0u, 2u, x, y);
        const uint32_t pv = GSMem::ReadCT32(snap_gpu.data(), 0u, 2u, x, y);
        const uint32_t zc = GSMem::ReadZ24(snap_cpu.data(), 128u, 2u, x, y);
        const uint32_t zv = GSMem::ReadZ24(snap_gpu.data(), 128u, 2u, x, y);
        const int dr = std::abs(static_cast<int>(pc & 0xFFu) -
                                static_cast<int>(pv & 0xFFu));
        const int dg = std::abs(static_cast<int>((pc >> 8u) & 0xFFu) -
                                static_cast<int>((pv >> 8u) & 0xFFu));
        const int db = std::abs(static_cast<int>((pc >> 16u) & 0xFFu) -
                                static_cast<int>((pv >> 16u) & 0xFFu));
        if (dr > 3 || dg > 3 || db > 3 || zc != zv) {
          ++interior_diffs;
        }
      }
    }
    expect_eq_u32(interior_diffs, 0u,
                  "Interlocked overlapping triangles match CPU color & Z24");

    // 5. DATE + AFAIL=RGB_ONLY + PABE + CT16 render target conformance.
    {
      GSPrimitiveBatch date_spr{};
      date_spr.vertexCount = 2u;
      date_spr.state.prim.type = GS_PRIM_SPRITE;
      date_spr.state.prim.abe = true;
      date_spr.state.pabe = true;
      date_spr.state.context.frame = {0u, 2u, GS_PSM_CT32, 0u};
      date_spr.state.context.zbuf = {4u, GS_PSM_Z24, false};
      date_spr.state.context.scissor = {0u, 63u, 0u, 63u};
      date_spr.state.context.alpha = 0x44ull;
      // ATE=1, ATST=NEVER, AFAIL=RGB_ONLY (3<<12), DATE=1 (1<<14), DATM=1
      // (1<<15), ZTE=1, ZTST=ALWAYS (1<<17)
      date_spr.state.context.test = 1ull | (3ull << 12u) | (1ull << 14u) |
                                    (1ull << 15u) | (1ull << 16u) |
                                    (1ull << 17u);
      date_spr.vertices[0] = {0.0f, 0.0f, 9000.0, 0xAAu, 0xBBu, 0xCCu, 0x20u,
                              1.0f, 0.0f, 0.0f,   0u,    0u,    0u};
      date_spr.vertices[1] = {32.0f, 32.0f, 9000.0, 0xAAu, 0xBBu, 0xCCu, 0x20u,
                              1.0f,  0.0f,  0.0f,   0u,    0u,    0u};
      cpu.Submit(date_spr);
      gpu->Submit(date_spr);

      // CT16 target write (tests atomic 16-bit VRAM writes for adjacent
      // pixels).
      GSPrimitiveBatch ct16_spr{};
      ct16_spr.vertexCount = 2u;
      ct16_spr.state.prim.type = GS_PRIM_SPRITE;
      ct16_spr.state.context.frame = {8u, 2u, GS_PSM_CT16, 0u};
      ct16_spr.state.context.zbuf = {12u, GS_PSM_Z16S, false};
      ct16_spr.state.context.scissor = {0u, 63u, 0u, 63u};
      ct16_spr.state.context.test =
          (1ull << 16u) | (1ull << 17u);  // ZTST=ALWAYS
      ct16_spr.vertices[0] = {1.0f, 1.0f, 1234.0, 0xF8u, 0x80u, 0x40u, 0x80u,
                              1.0f, 0.0f, 0.0f,   0u,    0u,    0u};
      ct16_spr.vertices[1] = {31.0f, 17.0f, 1234.0, 0xF8u, 0x80u, 0x40u, 0x80u,
                              1.0f,  0.0f,  0.0f,   0u,    0u,    0u};
      cpu.Submit(ct16_spr);
      gpu->Submit(ct16_spr);

      cpu.Flush();
      gpu->Flush();
      std::vector<uint8_t> s_cpu, s_gpu;
      cpu.SnapshotVram(s_cpu);
      gpu->SnapshotVram(s_gpu);
      uint32_t ct16_diffs = 0u;
      for (uint32_t y = 0u; y < 32u; ++y) {
        for (uint32_t x = 0u; x < 32u; ++x) {
          if (GSMem::ReadCT16(s_cpu.data(), 256u, 2u, x, y) !=
                  GSMem::ReadCT16(s_gpu.data(), 256u, 2u, x, y) ||
              GSMem::ReadZ16S(s_cpu.data(), 384u, 2u, x, y) !=
                  GSMem::ReadZ16S(s_gpu.data(), 384u, 2u, x, y)) {
            ++ct16_diffs;
          }
        }
      }
      expect_eq_u32(ct16_diffs, 0u, "CT16 + Z16S atomic writes match CPU");
    }

    // 6. Present single-CRT and dual-CRT verification.
    GSPresentationRequest req{};
    req.pmode = 1ull;  // CRT1 enabled
    req.dispfb1 =
        (0ull) | (2ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT32) << 15u);
    req.display1 = (63ull << 32u) | (63ull << 44u);  // 64x64
    const PresentationFrame p_cpu = cpu.Present(req);
    const PresentationFrame p_gpu = gpu->Present(req);
    expect_eq_u32(p_gpu.width, p_cpu.width, "Present width matches");
    expect_eq_u32(p_gpu.height, p_cpu.height, "Present height matches");
    uint32_t present_diffs = 0u;
    for (uint32_t y = 0u; y < p_cpu.height; ++y) {
      for (uint32_t x = 0u; x < p_cpu.width; ++x) {
        if (x + y >= 58u && x + y <= 62u && x >= 10u && y >= 10u) continue;
        const size_t off = (static_cast<size_t>(y) * 640u + x) * 4u;
        for (size_t c = 0u; c < 4u; ++c) {
          if (std::abs(static_cast<int>(p_gpu.pixels[off + c]) -
                       static_cast<int>(p_cpu.pixels[off + c])) > 3) {
            ++present_diffs;
          }
        }
      }
    }
    expect_eq_u32(present_diffs, 0u, "Present single-CRT RGBA8 matches CPU");

    // Dual-CRT PMODE blending (CRT1 CT32 over CRT2 CT16 with fixed alpha).
    req.pmode = 3ull | (1ull << 5u) | (0x60ull << 8u);  // EN1|EN2|MMOD|ALP=0x60
    req.dispfb2 =
        (8ull) | (2ull << 9u) | (static_cast<uint64_t>(GS_PSM_CT16) << 15u);
    req.display2 = (63ull << 32u) | (63ull << 44u);
    const PresentationFrame d_cpu = cpu.Present(req);
    const PresentationFrame d_gpu = gpu->Present(req);
    uint32_t dual_diffs = 0u;
    for (uint32_t y = 0u; y < d_cpu.height; ++y) {
      for (uint32_t x = 0u; x < d_cpu.width; ++x) {
        if (x + y >= 58u && x + y <= 62u && x >= 10u && y >= 10u) continue;
        const size_t off = (static_cast<size_t>(y) * 640u + x) * 4u;
        for (size_t c = 0u; c < 4u; ++c) {
          if (std::abs(static_cast<int>(d_gpu.pixels[off + c]) -
                       static_cast<int>(d_cpu.pixels[off + c])) > 3) {
            ++dual_diffs;
          }
        }
      }
    }
    expect_eq_u32(dual_diffs, 0u, "Present dual-CRT PMODE blend matches CPU");

    // 7. Same-segment hazard regressions (no Flush/TextureFlush between ops).
    {
      // Re-initialize both backends to zeroed VRAM so step 4's Z24 diagonal
      // edge pixel does not carry over into byte-exact comparisons below.
      std::vector<uint8_t> zero_vram(4u * 1024u * 1024u, 0u);
      cpu.Initialize(zero_vram.data(), static_cast<uint32_t>(zero_vram.size()));
      gpu->Initialize(zero_vram.data(),
                      static_cast<uint32_t>(zero_vram.size()));

      auto clear_both = [&](uint32_t fbp, uint32_t fbw, uint8_t psm,
                            uint32_t rgba) {
        GSContext ctx{};
        ctx.frame = {fbp, fbw, psm, 0u};
        ctx.scissor = {0u, 63u, 0u, 63u};
        cpu.ClearFramebuffer(ctx, rgba);
        gpu->ClearFramebuffer(ctx, rgba);
      };

      // (a) RAW without TEXFLUSH: draw into fbp=16, then sample it into fbp=0.
      clear_both(0u, 2u, GS_PSM_CT32, 0xFF102030u);
      clear_both(16u, 2u, GS_PSM_CT32, 0xFF204060u);
      GSPrimitiveBatch raw_src{};
      raw_src.vertexCount = 2u;
      raw_src.state.prim.type = GS_PRIM_SPRITE;
      raw_src.state.context.frame = {16u, 2u, GS_PSM_CT32, 0u};
      raw_src.state.context.zbuf = {20u, GS_PSM_Z24, true};
      raw_src.state.context.scissor = {0u, 63u, 0u, 63u};
      raw_src.state.context.test = (1ull << 16u) | (1ull << 17u);
      raw_src.vertices[0] = {0.0f, 0.0f, 0.0,  0xE0u, 0x30u, 0x50u, 0x80u,
                             1.0f, 0.0f, 0.0f, 0u,    0u,    0u};
      raw_src.vertices[1] = {32.0f, 32.0f, 0.0,  0xE0u, 0x30u, 0x50u, 0x80u,
                             1.0f,  0.0f,  0.0f, 0u,    0u,    0u};
      GSPrimitiveBatch raw_dst{};
      raw_dst.vertexCount = 2u;
      raw_dst.state.prim.type = GS_PRIM_SPRITE;
      raw_dst.state.prim.tme = true;
      raw_dst.state.prim.fst = true;
      raw_dst.state.textureWidth = 64u;
      raw_dst.state.textureHeight = 64u;
      raw_dst.state.context.frame = {0u, 2u, GS_PSM_CT32, 0u};
      raw_dst.state.context.zbuf = {20u, GS_PSM_Z24, true};
      raw_dst.state.context.scissor = {0u, 63u, 0u, 63u};
      raw_dst.state.context.test = (1ull << 16u) | (1ull << 17u);
      raw_dst.state.context.tex0.tbp0 = 16u * 32u;
      raw_dst.state.context.tex0.tbw = 2u;
      raw_dst.state.context.tex0.psm = GS_PSM_CT32;
      raw_dst.state.context.tex0.tcc = 1u;
      raw_dst.state.context.tex0.tfx = 1u;
      raw_dst.vertices[0] = {0.0f, 0.0f, 0.0,  0x80u, 0x80u, 0x80u, 0x80u,
                             1.0f, 0.0f, 0.0f, 0u,    0u,    0u};
      raw_dst.vertices[1] = {32.0f, 32.0f, 0.0,  0x80u, 0x80u, 0x80u, 0x80u,
                             1.0f,  0.0f,  0.0f, 512u,  512u,  0u};
      cpu.Submit(raw_src);
      cpu.Submit(raw_dst);
      gpu->Submit(raw_src);
      gpu->Submit(raw_dst);
      compare_vram("Same-segment RAW without TEXFLUSH matches CPU");

      // (b) WAR: read texture from fbp=16 (alias of Z-buffer), then write to
      // fbp=16 as render target in the same segment without Flush.
      clear_both(0u, 2u, GS_PSM_CT32, 0xFF000000u);
      clear_both(16u, 2u, GS_PSM_CT32, 0xFF4488CCu);
      // Flush CPU texture page cache after ClearFramebuffer before this test.
      cpu.TextureFlush();
      gpu->TextureFlush();
      GSPrimitiveBatch war_write{};
      war_write.vertexCount = 2u;
      war_write.state.prim.type = GS_PRIM_SPRITE;
      war_write.state.context.frame = {16u, 2u, GS_PSM_CT32, 0u};
      war_write.state.context.zbuf = {24u, GS_PSM_Z24, true};
      war_write.state.context.scissor = {0u, 63u, 0u, 63u};
      war_write.state.context.test = (1ull << 16u) | (1ull << 17u);
      war_write.vertices[0] = {0.0f, 0.0f, 0.0,  0x11u, 0x22u, 0x33u, 0x80u,
                               1.0f, 0.0f, 0.0f, 0u,    0u,    0u};
      war_write.vertices[1] = {32.0f, 32.0f, 0.0,  0x11u, 0x22u, 0x33u, 0x80u,
                               1.0f,  0.0f,  0.0f, 0u,    0u,    0u};
      cpu.Submit(raw_dst);
      cpu.Submit(war_write);
      gpu->Submit(raw_dst);
      gpu->Submit(war_write);
      compare_vram(
          "Same-segment WAR texture read then target write matches CPU");

      // (c) Self-aliasing feedback pass with bilinear filter across 2 strips.
      clear_both(0u, 2u, GS_PSM_CT32, 0xFF1080F0u);
      GSPrimitiveBatch fb_spr{};
      fb_spr.vertexCount = 2u;
      fb_spr.state.prim.type = GS_PRIM_SPRITE;
      fb_spr.state.prim.tme = true;
      fb_spr.state.prim.fst = true;
      fb_spr.state.linearFilter = true;
      fb_spr.state.textureWidth = 64u;
      fb_spr.state.textureHeight = 64u;
      fb_spr.state.context.frame = {0u, 2u, GS_PSM_CT32, 0u};
      fb_spr.state.context.zbuf = {24u, GS_PSM_Z24, true};
      fb_spr.state.context.scissor = {0u, 63u, 0u, 63u};
      fb_spr.state.context.test = (1ull << 16u) | (1ull << 17u);
      fb_spr.state.context.tex0.tbp0 = 0u;
      fb_spr.state.context.tex0.tbw = 2u;
      fb_spr.state.context.tex0.psm = GS_PSM_CT32;
      fb_spr.state.context.tex0.tcc = 1u;
      fb_spr.state.context.tex0.tfx = 1u;
      fb_spr.vertices[0] = {8.0f, 0.0f, 0.0,  0x80u, 0x80u, 0x80u, 0x80u,
                            1.0f, 0.0f, 0.0f, 0u,    0u,    0u};
      fb_spr.vertices[1] = {40.0f, 32.0f, 0.0,  0x80u, 0x80u, 0x80u, 0x80u,
                            1.0f,  0.0f,  0.0f, 512u,  512u,  0u};
      GSPrimitiveBatch fb_spr2 = fb_spr;
      fb_spr2.vertices[0].x = 16.0f;
      fb_spr2.vertices[1].x = 48.0f;
      cpu.Submit(fb_spr);
      cpu.Submit(fb_spr2);
      gpu->Submit(fb_spr);
      gpu->Submit(fb_spr2);
      compare_vram("Self-aliasing bilinear feedback strips match CPU");

      // (d) T8 texture with tbw=2 and height=128 (two vertical pages).
      std::vector<uint8_t> t8_img(128u * 128u);
      for (uint32_t y = 0u; y < 128u; ++y) {
        for (uint32_t x = 0u; x < 128u; ++x) {
          t8_img[y * 128u + x] = static_cast<uint8_t>((x + y) & 0xFFu);
        }
      }
      GSTransferCommand t8_up{};
      t8_up.direction = 0u;
      t8_up.bitbltbuf.dbp = 2048u;
      t8_up.bitbltbuf.dbw = 2u;
      t8_up.bitbltbuf.dpsm = GS_PSM_T8;
      t8_up.trxreg = {128u, 128u};
      cpu.BeginTransfer(t8_up);
      cpu.UploadImage(t8_img.data(), static_cast<uint32_t>(t8_img.size()));
      gpu->BeginTransfer(t8_up);
      gpu->UploadImage(t8_img.data(), static_cast<uint32_t>(t8_img.size()));
      compare_vram("T8 tbw=2 height=128 upload matches CPU");
    }
  }
}
#endif

#if defined(PS2X_HAS_VULKAN_GS) && PS2X_HAS_VULKAN_GS
void test_gs_vulkan_conformance() {
  auto vk = createVulkanGSBackend(nullptr);
  if (!vk) {
    std::printf("  [skip] Vulkan 1.3 + pixel interlock unavailable on host\n");
    return;
  }
  run_gs_gpu_conformance(vk.get(), "Vulkan");
}
#endif

#if defined(PS2X_HAS_OPENGL_GS) && PS2X_HAS_OPENGL_GS
void test_gs_opengl_conformance() {
  auto gl = createOpenGLGSBackend(nullptr);
  if (!gl) {
    std::printf("  [skip] OpenGL 4.3 headless context unavailable on host\n");
    return;
  }
  run_gs_gpu_conformance(gl.get(), "OpenGL4.3");
}
#endif

void test_spu2_frame_ring_wsola_half_and_full_speed() {
  constexpr size_t kRate = 48000u;
  constexpr size_t kCap = kRate / 4u;
  constexpr size_t kPre = kRate / 25u;
  constexpr size_t kTarget = kRate / 10u;
  constexpr size_t kMaxLat = kRate / 5u;

  auto run_rate_test = [](size_t inFramesPerTick, size_t outFramesPerTick,
                          const char* label) {
    Spu2FrameRing ring(kCap, kPre, kMaxLat, kTarget);
    std::vector<int16_t> inBuf(inFramesPerTick * 2u);
    std::vector<int16_t> outBuf(outFramesPerTick * 2u);
    double phase = 0.0;
    const double phaseStep = 2.0 * 3.14159265358979323846 * 440.0 / kRate;
    // Pre-fill slightly above prebuffer to simulate steady-state playback.
    for (int i = 0; i < 16; ++i) {
      for (size_t f = 0; f < inFramesPerTick; ++f) {
        const int16_t s = static_cast<int16_t>(std::sin(phase) * 16000.0);
        inBuf[f * 2u] = s;
        inBuf[f * 2u + 1u] = s;
        phase += phaseStep;
      }
      ring.push(inBuf.data(), inFramesPerTick);
    }

    size_t zeroRuns = 0u;
    size_t maxStep = 0u;
    int16_t prev = 0;
    bool havePrev = false;
    for (int tick = 0; tick < 200; ++tick) {
      for (size_t f = 0; f < inFramesPerTick; ++f) {
        const int16_t s = static_cast<int16_t>(std::sin(phase) * 16000.0);
        inBuf[f * 2u] = s;
        inBuf[f * 2u + 1u] = s;
        phase += phaseStep;
      }
      ring.push(inBuf.data(), inFramesPerTick);
      ring.pop(outBuf.data(), outFramesPerTick);
      if (tick >= 20) {
        size_t consecutiveZero = 0u;
        for (size_t f = 0; f < outFramesPerTick; ++f) {
          const int16_t s = outBuf[f * 2u];
          if (s == 0) {
            ++consecutiveZero;
            if (consecutiveZero > zeroRuns) zeroRuns = consecutiveZero;
          } else {
            consecutiveZero = 0u;
          }
          if (havePrev) {
            const size_t diff =
                static_cast<size_t>(std::abs(int(s) - int(prev)));
            if (diff > maxStep) maxStep = diff;
          }
          prev = s;
          havePrev = true;
        }
      }
    }
    expect_true(ring.underruns() == 0u,
                (std::string("WSOLA ") + label + " had underruns").c_str());
    expect_true(ring.latencyDroppedFrames() == 0u,
                (std::string("WSOLA ") + label + " dropped frames").c_str());
    expect_true(zeroRuns < 32u,
                (std::string("WSOLA ") + label + " had silence gap").c_str());
    expect_true(maxStep < 12000u,
                (std::string("WSOLA ") + label + " had hard click").c_str());
  };

  run_rate_test(512u, 512u, "60fps_48kHz");
  run_rate_test(256u, 512u, "30fps_24kHz");
}

void test_spu2_frame_ring_wsola_underrun_fade_in() {
  constexpr size_t kRate = 48000u;
  constexpr size_t kCap = kRate / 4u;
  constexpr size_t kPre = kRate / 25u;
  constexpr size_t kTarget = kRate / 10u;
  constexpr size_t kMaxLat = kRate / 5u;

  Spu2FrameRing ring(kCap, kPre, kMaxLat, kTarget);
  std::vector<int16_t> loud(kPre * 2u, 20000);
  ring.push(loud.data(), kPre);

  std::vector<int16_t> out(512u * 2u, 0);
  const size_t firstPop = ring.pop(out.data(), 512u);
  expect_true(firstPop == 512u, "fade-in test initial pop should fill buffer");
  expect_true(std::abs(out[0]) < 1000,
              "fade-in should attenuate first sample after prebuffer");
  expect_true(std::abs(out[127 * 2u]) >= 19000,
              "fade-in should reach full amplitude after 64 frames");
}

void test_async_iop_thread_advances_without_ee() {
  PS2Runtime runtime;
  runtime.resetIop();
  const uint64_t before = runtime.iopCycles();

  runtime.startAsyncIopThread();
  expect_true(runtime.eeScheduler().asyncIopMode(),
              "async IOP mode should be active while thread runs");

  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  const uint64_t after = runtime.iopCycles();

  // Verify concurrent IOP reads/queries remain safe while worker advances.
  const auto snap = runtime.iopDebugSnapshot();
  expect_true(snap.emulatorCycles >= after,
              "debug snapshot cycles should be monotonic");

  runtime.stopAsyncIopThread();
  expect_true(!runtime.eeScheduler().asyncIopMode(),
              "async IOP mode should clear on stop");
  expect_true(after > before + 368640ull,
              "async IOP thread should advance >10ms of IOP cycles without EE");
}

}  // namespace

int main() {
  test_recursive_branch_checkpoint_yield();
  test_r5900_cvt_w_s_saturation();
  test_r5900_double_libm_stub_abi();
  test_reverse_vif1_dma_local_to_host();
  test_pending_dmac1_delivered_on_enable();
  test_libc_fseek_sign_extends_negative_offset();
  test_ee_lq_sq_force_16byte_alignment();
  test_fpu_fcr_reads_and_flags();
  test_iop_wait_event_flag_zero_bits_returns_ilpat();
  test_gs_zte_zero_disables_depth_test();
  test_shared_cd_lbn_matches_virtual_iso();
  test_mpeg_sync_audio_backpressure_and_eof();
  test_spu2_frame_ring_wsola_half_and_full_speed();
  test_spu2_frame_ring_wsola_underrun_fade_in();
  test_async_iop_thread_advances_without_ee();
#if defined(PS2X_HAS_VULKAN_GS) && PS2X_HAS_VULKAN_GS
  test_gs_vulkan_conformance();
#endif
#if defined(PS2X_HAS_OPENGL_GS) && PS2X_HAS_OPENGL_GS
  test_gs_opengl_conformance();
#endif
  if (g_failures != 0) {
    std::fprintf(stderr, "atv2_runtime_tests: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("atv2_runtime_tests: all tests passed\n");
  return 0;
}
