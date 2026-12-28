// Internal helpers for FastVU1Interpreter: operand/result normalization, SSE
// FMAC lane handling and the EFU polynomial approximations.
// Included ONLY by vu1_fast.cpp. Kept in an anonymous namespace (not `inline`)
// so codegen/inlining decisions stay identical to the pre-split single TU.
#pragma once

#include <smmintrin.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace ps2_vu1 {
namespace {

inline uint8_t vu_dest(uint32_t i) {
  return static_cast<uint8_t>((i >> 21) & 0xFu);
}
inline uint8_t vu_ft(uint32_t i) {
  return static_cast<uint8_t>((i >> 16) & 0x1Fu);
}
inline uint8_t vu_fs(uint32_t i) {
  return static_cast<uint8_t>((i >> 11) & 0x1Fu);
}
inline uint8_t vu_fd(uint32_t i) {
  return static_cast<uint8_t>((i >> 6) & 0x1Fu);
}
inline uint8_t vu_vit(uint32_t i) {
  return static_cast<uint8_t>((i >> 16) & 0xFu);
}
inline uint8_t vu_vis(uint32_t i) {
  return static_cast<uint8_t>((i >> 11) & 0xFu);
}
inline uint8_t vu_vid(uint32_t i) {
  return static_cast<uint8_t>((i >> 6) & 0xFu);
}
inline int16_t vu_imm11(uint32_t i) {
  return static_cast<int16_t>(static_cast<int32_t>(i << 21) >> 21);
}

constexpr uint8_t lane_for_component(uint32_t component) {
  return static_cast<uint8_t>(1u << (3u - component));
}

inline uint32_t ctz32(uint32_t mask) {
  return static_cast<uint32_t>(__builtin_ctz(mask));
}

inline float normalize_operand(float value) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  if (__builtin_expect((exponent - 1u) >= 0xFEu, 0)) {
    if (exponent == 0u) {
      bits &= 0x80000000u;
    } else {
      bits = (bits & 0x80000000u) | 0x7F7FFFFFu;
    }
    std::memcpy(&value, &bits, sizeof(value));
  }
  return value;
}

inline float normalize_result(float value, uint32_t& lane_flags) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = bits & 0x80000000u;
  const uint32_t magnitude = bits & 0x7FFFFFFFu;
  const uint32_t exponent = (bits >> 23) & 0xFFu;

  lane_flags = sign != 0u ? 0x2u : 0u;
  if (magnitude == 0u) {
    lane_flags |= 0x1u;
  } else if (exponent == 0u) {
    lane_flags |= 0x5u;
    bits = sign;
  } else if (exponent == 0xFFu) {
    lane_flags |= 0x8u;
    bits = sign | 0x7F7FFFFFu;
  }

  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

inline uint8_t normalize_fmac_exact(float& value, long double exact_result) {
  const bool negative = std::signbit(exact_result);
  const long double magnitude = std::fabs(exact_result);
  constexpr long double kMaximum =
      static_cast<long double>(std::numeric_limits<float>::max());
  constexpr long double kMinimum =
      static_cast<long double>(std::numeric_limits<float>::min());
  uint8_t flags = negative ? 0x2u : 0u;

  uint32_t bits = negative ? 0x80000000u : 0u;
  if (magnitude == 0.0L) {
    flags |= 0x1u;
    std::memcpy(&value, &bits, sizeof(value));
  } else if (magnitude > kMaximum) {
    flags |= 0x8u;
    bits |= 0x7F7FFFFFu;
    std::memcpy(&value, &bits, sizeof(value));
  } else if (magnitude < kMinimum) {
    flags |= 0x5u;
    std::memcpy(&value, &bits, sizeof(value));
  }
  return flags;
}

template <typename ExactFn>
inline void clamp_fmac_value_only(float& value, ExactFn&& exact_fn) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t exp = (bits >> 23) & 0xFFu;
  if (__builtin_expect((exp - 1u) >= 0xFEu, 0)) {
    (void)normalize_fmac_exact(value, exact_fn());
  }
}

inline uint8_t product_flags_exact_double(float a, float b) {
  const double prod = static_cast<double>(a) * static_cast<double>(b);
  uint64_t pbits = 0u;
  std::memcpy(&pbits, &prod, sizeof(pbits));
  const uint32_t pexp = static_cast<uint32_t>((pbits >> 52) & 0x7FFu);
  if (__builtin_expect((pexp - 897u) < 253u, 1)) {
    return static_cast<uint8_t>((pbits >> 62) & 0x2u);
  }
  const bool negative = (pbits >> 63) != 0u;
  const double mag = std::fabs(prod);
  constexpr double kFltMax =
      static_cast<double>(std::numeric_limits<float>::max());
  constexpr double kFltMin =
      static_cast<double>(std::numeric_limits<float>::min());
  uint8_t flags = negative ? 0x2u : 0u;
  if (mag == 0.0) {
    flags |= 0x1u;
  } else if (mag > kFltMax) {
    flags |= 0x8u;
  } else if (mag < kFltMin) {
    flags |= 0x5u;
  }
  return flags;
}

template <typename ExactFn>
inline uint8_t fmac_simple_lane(float& value, ExactFn&& exact_fn) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t exp = (bits >> 23) & 0xFFu;
  if (__builtin_expect((exp - 2u) < 252u, 1)) {
    return static_cast<uint8_t>((bits >> 30) & 0x2u);
  }
  return normalize_fmac_exact(value, exact_fn());
}

inline uint8_t fmac_madd_lane(float& value, uint32_t& extra_sticky, float acc,
                              float a, float b, bool subtract) {
  const uint8_t pflags = product_flags_exact_double(a, b);
  extra_sticky |= (pflags & 0xFu);
  uint32_t bits = 0u;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t exp = (bits >> 23) & 0xFFu;
  if (__builtin_expect(((exp - 3u) < 251u) && ((pflags & 0x8u) == 0u), 1)) {
    return static_cast<uint8_t>((bits >> 30) & 0x2u);
  }
  const long double prod =
      static_cast<long double>(a) * static_cast<long double>(b);
  const long double exact = subtract ? (static_cast<long double>(acc) - prod)
                                     : (static_cast<long double>(acc) + prod);
  return normalize_fmac_exact(value, exact);
}

inline void apply_dest(float* dst, const float* result, uint8_t dest) {
  if (dest == 0xFu) {
    std::memcpy(dst, result, 16u);
    return;
  }
  if (dest & 0x8u) dst[0] = result[0];
  if (dest & 0x4u) dst[1] = result[1];
  if (dest & 0x2u) dst[2] = result[2];
  if (dest & 0x1u) dst[3] = result[3];
}

alignas(16) constexpr uint32_t kSseDestMask[16][4] = {
    {0u, 0u, 0u, 0u},
    {0u, 0u, 0u, 0xFFFFFFFFu},
    {0u, 0u, 0xFFFFFFFFu, 0u},
    {0u, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu},
    {0u, 0xFFFFFFFFu, 0u, 0u},
    {0u, 0xFFFFFFFFu, 0u, 0xFFFFFFFFu},
    {0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u},
    {0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
    {0xFFFFFFFFu, 0u, 0u, 0u},
    {0xFFFFFFFFu, 0u, 0u, 0xFFFFFFFFu},
    {0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0u},
    {0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0xFFFFFFFFu},
    {0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u},
    {0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0xFFFFFFFFu},
    {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u},
    {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu},
};

// Branchless 4-lane VU operand/simple-result normalization:
//   exp == 0    -> flush subnormal to signed zero (exact +-0.0f unchanged)
//   exp == 0xFF -> clamp Inf/NaN to signed FLT_MAX
inline __m128 sse_normalize(__m128 v) {
  const __m128i bits = _mm_castps_si128(v);
  const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
  const __m128i exp = _mm_and_si128(bits, exp_mask);
  const __m128i is_zero = _mm_cmpeq_epi32(exp, _mm_setzero_si128());
  const __m128i is_inf = _mm_cmpeq_epi32(exp, exp_mask);
  const __m128i sign =
      _mm_and_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u)));
  const __m128i flt_max = _mm_or_si128(sign, _mm_set1_epi32(0x7F7FFFFF));
  __m128i out = _mm_blendv_epi8(bits, sign, is_zero);
  out = _mm_blendv_epi8(out, flt_max, is_inf);
  return _mm_castsi128_ps(out);
}

inline void sse_store_dest(float* dst, __m128 res, uint8_t dest) {
  if (__builtin_expect(dest == 0xFu, 1)) {
    _mm_storeu_ps(dst, res);
    return;
  }
  const __m128 oldv = _mm_loadu_ps(dst);
  const __m128 mask =
      _mm_load_ps(reinterpret_cast<const float*>(kSseDestMask[dest]));
  _mm_storeu_ps(dst, _mm_blendv_ps(oldv, res, mask));
}

__attribute__((noinline)) void slow_binop_noflags(float* dst,
                                                  const float* raw_vs,
                                                  const float* raw_vt_or_scalar,
                                                  bool is_scalar, int kind,
                                                  uint8_t dest) {
  float res[4];
  for (uint32_t c = 0u; c < 4u; ++c) {
    if ((dest & lane_for_component(c)) == 0u) continue;
    const float a = normalize_operand(raw_vs[c]);
    const float b = is_scalar ? normalize_operand(*raw_vt_or_scalar)
                              : normalize_operand(raw_vt_or_scalar[c]);
    if (kind == 0) {
      res[c] = a + b;
      clamp_fmac_value_only(res[c], [&]() {
        return static_cast<long double>(a) + static_cast<long double>(b);
      });
    } else if (kind == 1) {
      res[c] = a - b;
      clamp_fmac_value_only(res[c], [&]() {
        return static_cast<long double>(a) - static_cast<long double>(b);
      });
    } else {
      res[c] = a * b;
      clamp_fmac_value_only(res[c], [&]() {
        return static_cast<long double>(a) * static_cast<long double>(b);
      });
    }
  }
  apply_dest(dst, res, dest);
}

__attribute__((noinline)) void slow_madd_noflags(float* dst,
                                                 const float* raw_acc,
                                                 const float* raw_vs,
                                                 const float* raw_vt_or_scalar,
                                                 bool is_scalar, bool subtract,
                                                 uint8_t dest) {
  float res[4];
  for (uint32_t c = 0u; c < 4u; ++c) {
    if ((dest & lane_for_component(c)) == 0u) continue;
    const float a = normalize_operand(raw_vs[c]);
    const float b = is_scalar ? normalize_operand(*raw_vt_or_scalar)
                              : normalize_operand(raw_vt_or_scalar[c]);
    const float ac = normalize_operand(raw_acc[c]);
    res[c] = subtract ? (ac - a * b) : (ac + a * b);
    const long double p =
        static_cast<long double>(a) * static_cast<long double>(b);
    const long double exact = subtract ? (static_cast<long double>(ac) - p)
                                       : (static_cast<long double>(ac) + p);
    (void)normalize_fmac_exact(res[c], exact);
  }
  apply_dest(dst, res, dest);
}

// Fast 6-instruction hardware FTZ+DAZ+RZ SSE path:
// Since Inf and NaN are absorbing under +, -, *, if any input or intermediate
// has exp==0xFF then res also has exp==0xFF, caught by a single ptest.
inline bool sse_has_active_inf(__m128 res, uint8_t dest) {
  const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
  __m128i inf =
      _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(res), exp_mask), exp_mask);
  if (dest != 0xFu) {
    inf = _mm_and_si128(
        inf,
        _mm_load_si128(reinterpret_cast<const __m128i*>(kSseDestMask[dest])));
  }
  return _mm_testz_si128(inf, inf) == 0;
}

// Under RZ, finite overflow in prod = a * b saturates to +-FLT_MAX (exp==0xFE)
// rather than +-Inf (exp==0xFF), so check prod exp>=0xFE alongside res
// exp==0xFF to match VU1Interpreter's exact long-double MADD/MSUB semantics.
inline bool sse_has_active_madd_overflow(__m128 prod, __m128 res,
                                         uint8_t dest) {
  const __m128i exp_ff = _mm_set1_epi32(0x7F800000);
  const __m128i exp_fe = _mm_set1_epi32(0x7F000000);
  __m128i bad = _mm_or_si128(
      _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(res), exp_ff), exp_ff),
      _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(prod), exp_fe), exp_fe));
  if (dest != 0xFu) {
    bad = _mm_and_si128(
        bad,
        _mm_load_si128(reinterpret_cast<const __m128i*>(kSseDestMask[dest])));
  }
  return _mm_testz_si128(bad, bad) == 0;
}

inline __m128 sse_madd_noflags(__m128 acc, __m128 a, __m128 b, bool subtract,
                               uint8_t dest) {
  const __m128 prod = _mm_mul_ps(a, b);
  const __m128 res = subtract ? _mm_sub_ps(acc, prod) : _mm_add_ps(acc, prod);
  const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
  const __m128i p_inf = _mm_cmpeq_epi32(
      _mm_and_si128(_mm_castps_si128(prod), exp_mask), exp_mask);
  const __m128i r_exp = _mm_and_si128(_mm_castps_si128(res), exp_mask);
  const __m128i r_inf = _mm_cmpeq_epi32(r_exp, exp_mask);
  const __m128i dmask =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kSseDestMask[dest]));
  const __m128i any_inf = _mm_and_si128(_mm_or_si128(p_inf, r_inf), dmask);
  if (__builtin_expect(_mm_testz_si128(any_inf, any_inf), 1)) {
    const __m128i is_zero = _mm_cmpeq_epi32(r_exp, _mm_setzero_si128());
    const __m128i bits = _mm_castps_si128(res);
    const __m128i sign =
        _mm_and_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u)));
    return _mm_castsi128_ps(_mm_blendv_epi8(bits, sign, is_zero));
  }
  alignas(16) float fa[4], fb[4], facc[4], fres[4];
  _mm_store_ps(fa, a);
  _mm_store_ps(fb, b);
  _mm_store_ps(facc, acc);
  _mm_store_ps(fres, res);
  for (uint32_t c = 0u; c < 4u; ++c) {
    if ((dest & lane_for_component(c)) == 0u) continue;
    clamp_fmac_value_only(fres[c], [&]() {
      const long double p =
          static_cast<long double>(fa[c]) * static_cast<long double>(fb[c]);
      return subtract ? (static_cast<long double>(facc[c]) - p)
                      : (static_cast<long double>(facc[c]) + p);
    });
  }
  return _mm_load_ps(fres);
}

inline int32_t vu_float_to_int(float value, float scale) {
  const double scaled = static_cast<double>(value) * static_cast<double>(scale);
  if (scaled >= static_cast<double>(std::numeric_limits<int32_t>::max()))
    return std::numeric_limits<int32_t>::max();
  if (scaled <= static_cast<double>(std::numeric_limits<int32_t>::min()))
    return std::numeric_limits<int32_t>::min();
  return static_cast<int32_t>(scaled);
}

float vu_eatan(float value) {
  constexpr float kCoefficients[] = {0.999999344348907f, -0.333298563957214f,
                                     0.199465364217758f, -0.13085337519646f,
                                     0.096420042216778f, -0.055909886956215f,
                                     0.021861229091883f, -0.004054057877511f};
  constexpr float kQuarterPi = 0.785398185253143f;
  const float squared = value * value;
  float polynomial = kCoefficients[7];
  for (int index = 6; index >= 0; --index)
    polynomial = kCoefficients[index] + squared * polynomial;
  return kQuarterPi + value * polynomial;
}

float vu_esin(float value) {
  constexpr float kCoefficients[] = {1.0f, -0.166666567325592f,
                                     0.008333025500178f, -0.000198074136279f,
                                     0.000002601886990f};
  const float squared = value * value;
  float polynomial = kCoefficients[4];
  for (int index = 3; index >= 0; --index)
    polynomial = kCoefficients[index] + squared * polynomial;
  return value * polynomial;
}

float vu_eexp(float value) {
  constexpr float kCoefficients[] = {0.249998688697815f, 0.031257584691048f,
                                     0.002591371303424f, 0.000171562001924f,
                                     0.000005430199963f, 0.000000690600018f};
  float polynomial = kCoefficients[5];
  for (int index = 4; index >= 0; --index)
    polynomial = kCoefficients[index] + value * polynomial;
  polynomial = 1.0f + value * polynomial;
  polynomial *= polynomial;
  polynomial *= polynomial;
  return polynomial != 0.0f ? 1.0f / polynomial
                            : std::numeric_limits<float>::max();
}

}  // namespace
}  // namespace ps2_vu1
