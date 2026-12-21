#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "ps2_stubs.h"
#include "runtime/ee_scheduler.h"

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

}  // namespace

int main() {
  test_recursive_branch_checkpoint_yield();
  test_r5900_cvt_w_s_saturation();
  test_r5900_double_libm_stub_abi();
  if (g_failures != 0) {
    std::fprintf(stderr, "atv2_runtime_tests: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("atv2_runtime_tests: all tests passed\n");
  return 0;
}
