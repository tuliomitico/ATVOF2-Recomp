#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "ps2_stubs.h"
#include "ps2_syscalls.h"
#include "runtime/ee_scheduler.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_types.h"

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
    mem.writeIORegister(0x10009000u, 0x100u);    // D1_CHCR: DIR=0, Normal, STR=1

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
  runtime.registerFunction(
      kDmacHandlerPc, [](uint8_t*, R5900Context* ctx, PS2Runtime*) {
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

}  // namespace

int main() {
  test_recursive_branch_checkpoint_yield();
  test_r5900_cvt_w_s_saturation();
  test_r5900_double_libm_stub_abi();
  test_reverse_vif1_dma_local_to_host();
  test_pending_dmac1_delivered_on_enable();
  test_libc_fseek_sign_extends_negative_offset();
  if (g_failures != 0) {
    std::fprintf(stderr, "atv2_runtime_tests: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("atv2_runtime_tests: all tests passed\n");
  return 0;
}
