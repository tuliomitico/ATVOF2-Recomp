#include "runtime/vu1_fast.hpp"
#include "runtime/vu1_jit.hpp"

#include "ps2_runtime.h"
#include "runtime/ee_scheduler.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/ps2_memory.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <smmintrin.h>

namespace atv2::runtime {

namespace {

inline uint8_t vu_dest(uint32_t i) { return static_cast<uint8_t>((i >> 21) & 0xFu); }
inline uint8_t vu_ft(uint32_t i) { return static_cast<uint8_t>((i >> 16) & 0x1Fu); }
inline uint8_t vu_fs(uint32_t i) { return static_cast<uint8_t>((i >> 11) & 0x1Fu); }
inline uint8_t vu_fd(uint32_t i) { return static_cast<uint8_t>((i >> 6) & 0x1Fu); }
inline uint8_t vu_vit(uint32_t i) { return static_cast<uint8_t>((i >> 16) & 0xFu); }
inline uint8_t vu_vis(uint32_t i) { return static_cast<uint8_t>((i >> 11) & 0xFu); }
inline uint8_t vu_vid(uint32_t i) { return static_cast<uint8_t>((i >> 6) & 0xFu); }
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
    constexpr long double kMaximum = static_cast<long double>(std::numeric_limits<float>::max());
    constexpr long double kMinimum = static_cast<long double>(std::numeric_limits<float>::min());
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
    constexpr double kFltMax = static_cast<double>(std::numeric_limits<float>::max());
    constexpr double kFltMin = static_cast<double>(std::numeric_limits<float>::min());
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

inline uint8_t fmac_madd_lane(float& value, uint32_t& extra_sticky,
                              float acc, float a, float b, bool subtract) {
    const uint8_t pflags = product_flags_exact_double(a, b);
    extra_sticky |= (pflags & 0xFu);
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    if (__builtin_expect(((exp - 3u) < 251u) && ((pflags & 0x8u) == 0u), 1)) {
        return static_cast<uint8_t>((bits >> 30) & 0x2u);
    }
    const long double prod = static_cast<long double>(a) * static_cast<long double>(b);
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
    const __m128i sign = _mm_and_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u)));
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
    const __m128 mask = _mm_load_ps(reinterpret_cast<const float*>(kSseDestMask[dest]));
    _mm_storeu_ps(dst, _mm_blendv_ps(oldv, res, mask));
}

__attribute__((noinline)) void slow_binop_noflags(float* dst, const float* raw_vs, const float* raw_vt_or_scalar,
                                                  bool is_scalar, int kind, uint8_t dest) {
    float res[4];
    for (uint32_t c = 0u; c < 4u; ++c) {
        if ((dest & lane_for_component(c)) == 0u) continue;
        const float a = normalize_operand(raw_vs[c]);
        const float b = is_scalar ? normalize_operand(*raw_vt_or_scalar) : normalize_operand(raw_vt_or_scalar[c]);
        if (kind == 0) {
            res[c] = a + b;
            clamp_fmac_value_only(res[c], [&]() { return static_cast<long double>(a) + static_cast<long double>(b); });
        } else if (kind == 1) {
            res[c] = a - b;
            clamp_fmac_value_only(res[c], [&]() { return static_cast<long double>(a) - static_cast<long double>(b); });
        } else {
            res[c] = a * b;
            clamp_fmac_value_only(res[c], [&]() { return static_cast<long double>(a) * static_cast<long double>(b); });
        }
    }
    apply_dest(dst, res, dest);
}

__attribute__((noinline)) void slow_madd_noflags(float* dst, const float* raw_acc, const float* raw_vs,
                                                 const float* raw_vt_or_scalar, bool is_scalar,
                                                 bool subtract, uint8_t dest) {
    float res[4];
    for (uint32_t c = 0u; c < 4u; ++c) {
        if ((dest & lane_for_component(c)) == 0u) continue;
        const float a = normalize_operand(raw_vs[c]);
        const float b = is_scalar ? normalize_operand(*raw_vt_or_scalar) : normalize_operand(raw_vt_or_scalar[c]);
        const float ac = normalize_operand(raw_acc[c]);
        res[c] = subtract ? (ac - a * b) : (ac + a * b);
        clamp_fmac_value_only(res[c], [&]() {
            const long double p = static_cast<long double>(a) * static_cast<long double>(b);
            return subtract ? (static_cast<long double>(ac) - p) : (static_cast<long double>(ac) + p);
        });
    }
    apply_dest(dst, res, dest);
}

// Fast 6-instruction hardware FTZ+DAZ+RZ SSE path:
// Since Inf and NaN are absorbing under +, -, *, if any input or intermediate
// has exp==0xFF then res also has exp==0xFF, caught by a single ptest.
inline bool sse_has_active_inf(__m128 res, uint8_t dest) {
    const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
    __m128i inf = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(res), exp_mask), exp_mask);
    if (dest != 0xFu) {
        inf = _mm_and_si128(inf, _mm_load_si128(reinterpret_cast<const __m128i*>(kSseDestMask[dest])));
    }
    return _mm_testz_si128(inf, inf) == 0;
}

inline __m128 sse_madd_noflags(__m128 acc, __m128 a, __m128 b, bool subtract, uint8_t dest) {
    const __m128 prod = _mm_mul_ps(a, b);
    const __m128 res = subtract ? _mm_sub_ps(acc, prod) : _mm_add_ps(acc, prod);
    const __m128i exp_mask = _mm_set1_epi32(0x7F800000);
    const __m128i p_inf = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(prod), exp_mask), exp_mask);
    const __m128i r_exp = _mm_and_si128(_mm_castps_si128(res), exp_mask);
    const __m128i r_inf = _mm_cmpeq_epi32(r_exp, exp_mask);
    const __m128i dmask = _mm_load_si128(reinterpret_cast<const __m128i*>(kSseDestMask[dest]));
    const __m128i any_inf = _mm_and_si128(_mm_or_si128(p_inf, r_inf), dmask);
    if (__builtin_expect(_mm_testz_si128(any_inf, any_inf), 1)) {
        const __m128i is_zero = _mm_cmpeq_epi32(r_exp, _mm_setzero_si128());
        const __m128i bits = _mm_castps_si128(res);
        const __m128i sign = _mm_and_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u)));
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
            const long double p = static_cast<long double>(fa[c]) * static_cast<long double>(fb[c]);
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
    constexpr float kCoefficients[] = {
        0.999999344348907f, -0.333298563957214f, 0.199465364217758f, -0.13085337519646f,
        0.096420042216778f, -0.055909886956215f, 0.021861229091883f, -0.004054057877511f};
    constexpr float kQuarterPi = 0.785398185253143f;
    const float squared = value * value;
    float polynomial = kCoefficients[7];
    for (int index = 6; index >= 0; --index)
        polynomial = kCoefficients[index] + squared * polynomial;
    return kQuarterPi + value * polynomial;
}

float vu_esin(float value) {
    constexpr float kCoefficients[] = {
        1.0f, -0.166666567325592f, 0.008333025500178f,
        -0.000198074136279f, 0.000002601886990f};
    const float squared = value * value;
    float polynomial = kCoefficients[4];
    for (int index = 3; index >= 0; --index)
        polynomial = kCoefficients[index] + squared * polynomial;
    return value * polynomial;
}

float vu_eexp(float value) {
    constexpr float kCoefficients[] = {
        0.249998688697815f, 0.031257584691048f, 0.002591371303424f,
        0.000171562001924f, 0.000005430199963f, 0.000000690600018f};
    float polynomial = kCoefficients[5];
    for (int index = 4; index >= 0; --index)
        polynomial = kCoefficients[index] + value * polynomial;
    polynomial = 1.0f + value * polynomial;
    polynomial *= polynomial;
    polynomial *= polynomial;
    return polynomial != 0.0f ? 1.0f / polynomial : std::numeric_limits<float>::max();
}

struct TempUsage {
    struct VfAccess {
        uint8_t reg = 0;
        uint8_t lanes = 0;
    };
    VfAccess vf_read[2]{};
    VfAccess vf_write{};
    uint8_t vf_read_count = 0;
    uint16_t vi_read = 0;
    uint16_t vi_write = 0;
    uint8_t latency = 0;
    uint8_t vf_latency = 0;
    uint8_t vi_latency = 0;
    uint8_t pipeline = 0;
    bool wait_q = false;
    bool wait_p = false;
    bool delays_next_branch_read = false;
    bool reserved = false;
    bool is_nop = false;
};

void add_vf_read(TempUsage& usage, uint8_t reg, uint8_t lanes) {
    if (lanes == 0u) return;
    for (uint32_t i = 0; i < usage.vf_read_count; ++i) {
        if (usage.vf_read[i].reg == reg) {
            usage.vf_read[i].lanes |= lanes;
            return;
        }
    }
    if (usage.vf_read_count < 2u) {
        usage.vf_read[usage.vf_read_count++] = {reg, lanes};
    }
}

void add_vf_write(TempUsage& usage, uint8_t reg, uint8_t lanes) {
    if (reg == 0u || lanes == 0u) return;
    if (usage.vf_write.reg == 0u)
        usage.vf_write = {reg, lanes};
    else if (usage.vf_write.reg == reg)
        usage.vf_write.lanes |= lanes;
}

uint8_t vf_read_lanes(const TempUsage& usage, uint8_t reg) {
    for (uint32_t i = 0; i < usage.vf_read_count; ++i) {
        if (usage.vf_read[i].reg == reg)
            return usage.vf_read[i].lanes;
    }
    return 0u;
}

TempUsage decode_upper_usage(uint32_t upper) {
    TempUsage usage{};
    usage.pipeline = 1;
    usage.latency = 4u;

    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t dest = vu_dest(upper);
    const uint8_t fs = vu_fs(upper);
    const uint8_t ft = vu_ft(upper);
    const uint8_t fd = vu_fd(upper);

    if (op <= 0x2Fu) {
        add_vf_read(usage, fs, dest);
        add_vf_write(usage, fd, dest);
        if (op <= 0x1Bu)
            add_vf_read(usage, ft, lane_for_component(op & 3u));
        else if (op >= 0x28u)
            add_vf_read(usage, ft, op == 0x2Eu ? 0xEu : dest);
        return usage;
    }

    if (op >= 0x3Cu) {
        const uint8_t special = static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu));
        const bool writes_acc =
            special <= 0x0Fu ||
            (special >= 0x18u && special <= 0x1Cu) ||
            special == 0x1Eu ||
            (special >= 0x20u && special <= 0x2Au) ||
            (special >= 0x2Cu && special <= 0x2Eu);
        if (writes_acc) {
            add_vf_read(usage, fs, dest);
            if (special <= 0x1Bu)
                add_vf_read(usage, ft, lane_for_component(special & 3u));
            else if (special >= 0x28u && special <= 0x2Eu)
                add_vf_read(usage, ft, special == 0x2Eu ? 0xEu : dest);
        } else if (special >= 0x10u && special <= 0x17u) {
            add_vf_read(usage, fs, dest);
            add_vf_write(usage, ft, dest);
        } else if (special == 0x1Du) {
            add_vf_read(usage, fs, dest);
            add_vf_write(usage, ft, dest);
        } else if (special == 0x1Fu) {
            add_vf_read(usage, fs, 0xEu);
            add_vf_read(usage, ft, 0x1u);
        } else if (special == 0x2Fu || special == 0x30u) {
            usage.is_nop = true;
        } else {
            usage.reserved = true;
        }
        return usage;
    }

    usage.reserved = true;
    return usage;
}

TempUsage decode_lower_usage(uint32_t lower) {
    TempUsage usage{};
    if (lower == 0u || lower == 0x8000033Cu) {
        usage.is_nop = true;
        return usage;
    }

    const uint8_t op_hi = static_cast<uint8_t>((lower >> 25) & 0x7Fu);
    const uint8_t vf_t = vu_ft(lower);
    const uint8_t vf_s = vu_fs(lower);
    const uint8_t vi_t = vu_vit(lower);
    const uint8_t vi_s = vu_vis(lower);
    const uint8_t vi_d = vu_vid(lower);
    const uint8_t dest = vu_dest(lower);
    auto read_vi = [&](uint8_t reg) {
        if (reg != 0u) usage.vi_read |= static_cast<uint16_t>(1u << reg);
    };
    auto write_vi = [&](uint8_t reg) {
        if (reg != 0u) usage.vi_write |= static_cast<uint16_t>(1u << reg);
    };

    switch (op_hi) {
    case 0x00:
        usage.pipeline = 2;
        usage.latency = 4u;
        read_vi(vi_s);
        add_vf_write(usage, vf_t, dest);
        return usage;
    case 0x01:
        usage.pipeline = 2;
        usage.latency = 1u;
        read_vi(vi_t);
        add_vf_read(usage, vf_s, dest);
        return usage;
    case 0x04:
        usage.pipeline = 2;
        usage.latency = 4u;
        read_vi(vi_s);
        write_vi(vi_t);
        return usage;
    case 0x05:
        usage.pipeline = 2;
        usage.latency = 1u;
        read_vi(vi_s);
        read_vi(vi_t);
        return usage;
    case 0x08:
    case 0x09:
        usage.pipeline = 5;
        usage.latency = 1u;
        usage.delays_next_branch_read = true;
        read_vi(vi_s);
        write_vi(vi_t);
        return usage;
    case 0x10:
    case 0x12:
    case 0x13:
        usage.pipeline = 5;
        usage.latency = 1u;
        write_vi(1u);
        return usage;
    case 0x11:
        usage.pipeline = 1;
        usage.latency = 4u;
        return usage;
    case 0x14:
    case 0x16:
    case 0x17:
        usage.pipeline = 5;
        usage.latency = 1u;
        write_vi(vi_t);
        return usage;
    case 0x15:
        usage.pipeline = 1;
        usage.latency = 4u;
        return usage;
    case 0x18:
    case 0x1A:
    case 0x1B:
        usage.pipeline = 5;
        usage.latency = 1u;
        read_vi(vi_s);
        write_vi(vi_t);
        return usage;
    case 0x1C:
        usage.pipeline = 5;
        usage.latency = 1u;
        write_vi(vi_t);
        return usage;
    case 0x20:
        usage.pipeline = 6;
        return usage;
    case 0x21:
        usage.pipeline = 6;
        usage.latency = 1u;
        write_vi(vi_t);
        return usage;
    case 0x24:
        usage.pipeline = 6;
        read_vi(vi_s);
        return usage;
    case 0x25:
        usage.pipeline = 6;
        usage.latency = 1u;
        read_vi(vi_s);
        write_vi(vi_t);
        return usage;
    case 0x28:
    case 0x29:
        usage.pipeline = 6;
        read_vi(vi_s);
        read_vi(vi_t);
        return usage;
    case 0x2C:
    case 0x2D:
    case 0x2E:
    case 0x2F:
        usage.pipeline = 6;
        read_vi(vi_s);
        return usage;
    case 0x40:
        break;
    default:
        usage.reserved = true;
        return usage;
    }

    const uint8_t direct = static_cast<uint8_t>(lower & 0x3Fu);
    if (direct == 0x30u || direct == 0x31u || direct == 0x34u || direct == 0x35u) {
        usage.pipeline = 5;
        usage.latency = 1u;
        usage.delays_next_branch_read = true;
        read_vi(vi_s);
        read_vi(vi_t);
        write_vi(vi_d);
        return usage;
    }
    if (direct == 0x32u) {
        usage.pipeline = 5;
        usage.latency = 1u;
        usage.delays_next_branch_read = true;
        read_vi(vi_s);
        write_vi(vi_t);
        return usage;
    }
    if (direct < 0x3Cu) {
        usage.reserved = true;
        return usage;
    }

    const uint8_t special = static_cast<uint8_t>((lower & 3u) | ((lower >> 4) & 0x7Cu));
    switch (special) {
    case 0x30:
    case 0x31:
        usage.pipeline = 1;
        usage.latency = 4u;
        add_vf_read(usage, vf_s, special == 0x31u ? 0xFu : dest);
        add_vf_write(usage, vf_t, dest);
        break;
    case 0x34:
    case 0x36:
        usage.pipeline = 2;
        usage.latency = 4u;
        usage.vi_latency = 1u;
        usage.delays_next_branch_read = true;
        read_vi(vi_s);
        write_vi(vi_s);
        add_vf_write(usage, vf_t, dest);
        break;
    case 0x35:
    case 0x37:
        usage.pipeline = 2;
        usage.latency = 1u;
        usage.delays_next_branch_read = true;
        read_vi(vi_t);
        write_vi(vi_t);
        add_vf_read(usage, vf_s, dest);
        break;
    case 0x38:
        usage.pipeline = 3;
        usage.latency = 7u;
        add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
        add_vf_read(usage, vf_t, lane_for_component((lower >> 23) & 3u));
        break;
    case 0x39:
        usage.pipeline = 3;
        usage.latency = 7u;
        add_vf_read(usage, vf_t, lane_for_component((lower >> 23) & 3u));
        break;
    case 0x3A:
        usage.pipeline = 3;
        usage.latency = 13u;
        add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
        add_vf_read(usage, vf_t, lane_for_component((lower >> 23) & 3u));
        break;
    case 0x3B:
        usage.pipeline = 3;
        usage.wait_q = true;
        break;
    case 0x3C:
        usage.pipeline = 5;
        usage.latency = 1u;
        usage.delays_next_branch_read = true;
        add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
        write_vi(vi_t);
        break;
    case 0x3D:
        usage.pipeline = 1;
        usage.latency = 4u;
        read_vi(vi_s);
        add_vf_write(usage, vf_t, dest);
        break;
    case 0x3E:
        usage.pipeline = 2;
        usage.latency = 4u;
        read_vi(vi_s);
        write_vi(vi_t);
        break;
    case 0x3F:
        usage.pipeline = 2;
        usage.latency = 1u;
        read_vi(vi_s);
        read_vi(vi_t);
        break;
    case 0x40:
    case 0x41:
        usage.pipeline = 1;
        usage.latency = 4u;
        add_vf_write(usage, vf_t, dest);
        break;
    case 0x42:
    case 0x43:
        usage.pipeline = 5;
        usage.latency = 1u;
        add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
        break;
    case 0x64:
        usage.pipeline = 1;
        usage.latency = 4u;
        add_vf_write(usage, vf_t, dest);
        break;
    case 0x68:
    case 0x69:
        usage.pipeline = 5;
        usage.latency = 1u;
        write_vi(vi_t);
        break;
    case 0x6C:
        usage.pipeline = 7;
        usage.latency = 2u;
        read_vi(vi_s);
        break;
    case 0x70:
    case 0x71:
    case 0x72:
    case 0x73:
    case 0x74:
    case 0x75:
    case 0x76:
    case 0x78:
    case 0x79:
    case 0x7A:
    case 0x7C:
    case 0x7D:
    case 0x7E:
        usage.pipeline = 4;
        switch (special) {
        case 0x70: usage.latency = 11u; break;
        case 0x71:
        case 0x72:
        case 0x79: usage.latency = 18u; break;
        case 0x73: usage.latency = 24u; break;
        case 0x74:
        case 0x75:
        case 0x7D: usage.latency = 54u; break;
        case 0x76:
        case 0x78:
        case 0x7A: usage.latency = 12u; break;
        case 0x7C: usage.latency = 29u; break;
        case 0x7E: usage.latency = 44u; break;
        default: break;
        }
        if (special >= 0x70u && special <= 0x73u)
            add_vf_read(usage, vf_s, 0xEu);
        else if (special == 0x74u)
            add_vf_read(usage, vf_s, 0xCu);
        else if (special == 0x75u)
            add_vf_read(usage, vf_s, 0xAu);
        else if (special == 0x76u)
            add_vf_read(usage, vf_s, 0xFu);
        else
            add_vf_read(usage, vf_s, lane_for_component((lower >> 21) & 3u));
        break;
    case 0x7B:
        usage.pipeline = 4;
        usage.wait_p = true;
        break;
    default:
        usage.reserved = true;
        break;
    }
    return usage;
}

}  // namespace

FastVU1Interpreter::FastVU1Interpreter() {
    m_jit = new VU1BlockJit();
    const uint8_t* base = reinterpret_cast<const uint8_t*>(this);
    VU1BlockJit::HostOffsets offs{};
    offs.next_commit_cycle = static_cast<int32_t>(
        reinterpret_cast<const uint8_t*>(&m_next_commit_cycle) - base);
    offs.xgkick_active = static_cast<int32_t>(
        reinterpret_cast<const uint8_t*>(&m_xgkick.active) - base);
    offs.last_jit_block = static_cast<int32_t>(
        reinterpret_cast<const uint8_t*>(&m_last_jit_block) - base);
    m_jit->set_host_offsets(offs);
    reset();
}

FastVU1Interpreter::~FastVU1Interpreter() {
    delete m_jit;
    m_jit = nullptr;
}

void FastVU1Interpreter::reset_scheduler() {
    m_flag_mask = 0u;
    m_fdiv_valid = false;
    m_efu_mask = 0u;
    m_store_mask = 0u;
    m_next_commit_cycle = UINT64_MAX;
    m_xgkick.reset_header();
    if (m_max_ready_cycle > m_cycle) {
        std::memset(m_vf_ready.data(), 0, sizeof(m_vf_ready));
        std::memset(m_vf_ready_max.data(), 0, sizeof(m_vf_ready_max));
        std::memset(m_vi_ready.data(), 0, sizeof(m_vi_ready));
        m_max_ready_cycle = 0u;
    }
    m_efu_resource_ready = 0u;
    m_working_clip = m_state.clip;
    m_vi_branch_backup_value = 0;
    m_vi_branch_backup_reg = 0u;
    m_vi_branch_backup_valid = false;
    m_stop_requested = false;
    m_pending_halt_d = false;
    m_pending_halt_t = false;
}

void FastVU1Interpreter::reset() {
    std::memset(&m_state, 0, sizeof(m_state));
    m_state.vf[0][3] = 1.0f;
    m_state.q = 1.0f;
    m_state.r = 0x3F800000u;
    m_cycle = 0u;
    m_max_ready_cycle = 1u;  // Force clearing ready arrays on reset
    reset_scheduler();
    if (m_jit) m_jit->invalidate_all();
}

int32_t FastVU1Interpreter::read_branch_vi(uint8_t reg) const {
    if (reg == 0u) return 0;
    if (m_vi_branch_backup_valid && m_vi_branch_backup_reg == reg)
        return m_vi_branch_backup_value;
    return m_state.vi[reg];
}

void FastVU1Interpreter::record_vi_write_for_branch(uint8_t reg, int32_t old_value) {
    if (reg == 0u) return;
    m_vi_branch_backup_value = old_value;
    m_vi_branch_backup_reg = reg;
    m_vi_branch_backup_valid = true;
}

void FastVU1Interpreter::report_reserved(bool upper, uint32_t instruction) {
    std::cerr << "[VU1 fast reserved " << (upper ? "upper" : "lower")
              << "] cycle=" << m_cycle
              << " pc=0x" << std::hex << m_state.pc
              << " instruction=0x" << instruction << std::dec << '\n';
    m_stop_requested = true;
}

void FastVU1Interpreter::update_fmac_flags(const uint8_t lane_flags[4], uint8_t dest,
                                           uint32_t extra_sticky) {
    if (dest == 0u) return;

    uint32_t mac = 0u;
    uint32_t status = 0u;
    for (uint32_t component = 0u; component < 4u; ++component) {
        const uint8_t lane = lane_for_component(component);
        if ((dest & lane) == 0u) continue;
        const uint32_t flags = lane_flags[component];
        if (flags & 0x1u) mac |= lane;
        if (flags & 0x2u) mac |= static_cast<uint32_t>(lane) << 4;
        if (flags & 0x4u) mac |= static_cast<uint32_t>(lane) << 8;
        if (flags & 0x8u) mac |= static_cast<uint32_t>(lane) << 12;
        status |= flags;
    }

    const uint32_t free_bits = static_cast<uint32_t>(~m_flag_mask) & 0xFFu;
    if (__builtin_expect(free_bits == 0u, 0)) {
        report_reserved(true, 0xFFFFFFFFu);
        return;
    }
    const uint32_t idx = ctz32(free_bits);
    m_flag_mask |= static_cast<uint8_t>(1u << idx);

    FlagPipelineEntry& entry = m_flag_pipeline[idx];
    const uint64_t ready = m_cycle + kFmacLatency;
    entry.issue_cycle = m_cycle;
    entry.ready_cycle = ready;
    entry.mac = mac;
    entry.status = status;
    entry.extra_sticky = extra_sticky;
    entry.clip = 0u;
    entry.writes_mac = true;
    entry.writes_status = true;
    entry.writes_sticky = false;
    entry.writes_clip = false;
    if (ready < m_next_commit_cycle) m_next_commit_cycle = ready;
}

void FastVU1Interpreter::queue_fsset(uint16_t immediate) {
    uint32_t m = m_flag_mask;
    while (m) {
        const uint32_t idx = ctz32(m);
        m &= m - 1u;
        if (m_flag_pipeline[idx].issue_cycle == m_cycle)
            m_flag_pipeline[idx].writes_status = false;
    }

    const uint32_t free_bits = static_cast<uint32_t>(~m_flag_mask) & 0xFFu;
    if (__builtin_expect(free_bits == 0u, 0)) {
        report_reserved(false, 0xFFFFFFFEu);
        return;
    }
    const uint32_t idx = ctz32(free_bits);
    m_flag_mask |= static_cast<uint8_t>(1u << idx);

    FlagPipelineEntry& entry = m_flag_pipeline[idx];
    const uint64_t ready = m_cycle + kFmacLatency;
    entry.issue_cycle = m_cycle;
    entry.ready_cycle = ready;
    entry.mac = 0u;
    entry.status = static_cast<uint32_t>(immediate) & 0xFC0u;
    entry.extra_sticky = 0u;
    entry.clip = 0u;
    entry.writes_mac = false;
    entry.writes_status = false;
    entry.writes_sticky = true;
    entry.writes_clip = false;
    if (ready < m_next_commit_cycle) m_next_commit_cycle = ready;
}

void FastVU1Interpreter::queue_clip(uint32_t clip) {
    m_working_clip = ((m_working_clip << 6) | (clip & 0x3Fu)) & 0xFFFFFFu;
    const uint32_t free_bits = static_cast<uint32_t>(~m_flag_mask) & 0xFFu;
    if (__builtin_expect(free_bits == 0u, 0)) {
        report_reserved(true, 0xFFFFFFFDu);
        return;
    }
    const uint32_t idx = ctz32(free_bits);
    m_flag_mask |= static_cast<uint8_t>(1u << idx);

    FlagPipelineEntry& entry = m_flag_pipeline[idx];
    const uint64_t ready = m_cycle + kFmacLatency;
    entry.issue_cycle = m_cycle;
    entry.ready_cycle = ready;
    entry.mac = 0u;
    entry.status = 0u;
    entry.extra_sticky = 0u;
    entry.clip = m_working_clip;
    entry.writes_mac = false;
    entry.writes_status = false;
    entry.writes_sticky = false;
    entry.writes_clip = true;
    if (ready < m_next_commit_cycle) m_next_commit_cycle = ready;
}

void FastVU1Interpreter::queue_fcset(uint32_t clip) {
    m_working_clip = clip & 0xFFFFFFu;
    uint32_t m = m_flag_mask;
    while (m) {
        const uint32_t idx = ctz32(m);
        m &= m - 1u;
        if (m_flag_pipeline[idx].issue_cycle == m_cycle)
            m_flag_pipeline[idx].writes_clip = false;
    }
    const uint32_t free_bits = static_cast<uint32_t>(~m_flag_mask) & 0xFFu;
    if (__builtin_expect(free_bits == 0u, 0)) {
        report_reserved(false, 0xFFFFFFFAu);
        return;
    }
    const uint32_t idx = ctz32(free_bits);
    m_flag_mask |= static_cast<uint8_t>(1u << idx);

    FlagPipelineEntry& entry = m_flag_pipeline[idx];
    const uint64_t ready = m_cycle + kFmacLatency;
    entry.issue_cycle = m_cycle;
    entry.ready_cycle = ready;
    entry.mac = 0u;
    entry.status = 0u;
    entry.extra_sticky = 0u;
    entry.clip = m_working_clip;
    entry.writes_mac = false;
    entry.writes_status = false;
    entry.writes_sticky = false;
    entry.writes_clip = true;
    if (ready < m_next_commit_cycle) m_next_commit_cycle = ready;
}

void FastVU1Interpreter::queue_q(float value, uint32_t latency, uint32_t status_di) {
    uint32_t ignored_flags = 0u;
    value = normalize_result(value, ignored_flags);
    const uint64_t ready = m_cycle + latency;
    m_fdiv_valid = true;
    m_fdiv.ready_cycle = ready;
    m_fdiv.value = value;
    m_fdiv.status_di = status_di & 0x30u;
    if (ready < m_next_commit_cycle) m_next_commit_cycle = ready;
}

void FastVU1Interpreter::queue_p(float value, uint32_t latency) {
    uint32_t ignored_flags = 0u;
    value = normalize_result(value, ignored_flags);
    const uint32_t free_bits = static_cast<uint32_t>(~m_efu_mask) & 0x3u;
    if (__builtin_expect(free_bits == 0u, 0)) {
        report_reserved(false, 0xFFFFFFF9u);
        return;
    }
    const uint32_t idx = ctz32(free_bits);
    m_efu_mask |= static_cast<uint8_t>(1u << idx);
    const uint64_t ready = m_cycle + latency;
    m_efu[idx].ready_cycle = ready;
    m_efu[idx].value = value;
    m_efu_resource_ready = m_cycle + (latency > 0u ? latency - 1u : 0u);
    if (ready < m_next_commit_cycle) m_next_commit_cycle = ready;
}

void FastVU1Interpreter::write_or_queue_store(uint32_t address, const uint32_t words[4], uint8_t lane_mask) {
    if (__builtin_expect(!m_xgkick.active, 1)) {
        if (m_active_vu_data && address + 16u <= m_active_vu_data_size) {
            uint8_t* dst = m_active_vu_data + address;
            if (lane_mask == 0xFu) {
                std::memcpy(dst, words, 16u);
            } else {
                uint32_t old_words[4];
                std::memcpy(old_words, dst, 16u);
                if (lane_mask & 0x8u) old_words[0] = words[0];
                if (lane_mask & 0x4u) old_words[1] = words[1];
                if (lane_mask & 0x2u) old_words[2] = words[2];
                if (lane_mask & 0x1u) old_words[3] = words[3];
                std::memcpy(dst, old_words, 16u);
            }
        }
        return;
    }
    const uint32_t free_bits = static_cast<uint32_t>(~m_store_mask) & 0xFFu;
    if (__builtin_expect(free_bits == 0u, 0)) {
        report_reserved(false, 0xFFFFFFFCu);
        return;
    }
    const uint32_t idx = ctz32(free_bits);
    m_store_mask |= static_cast<uint8_t>(1u << idx);
    PendingStore& store = m_store_pipeline[idx];
    const uint64_t ready = m_cycle + 1u;
    store.ready_cycle = ready;
    store.address = address;
    store.lane_mask = lane_mask;
    std::memcpy(store.words, words, sizeof(store.words));
    if (ready < m_next_commit_cycle) m_next_commit_cycle = ready;
}

void FastVU1Interpreter::commit_ready_pipelines() {
    if (m_cycle < m_next_commit_cycle) return;

    uint64_t next_min = UINT64_MAX;
    const uint64_t cur = m_cycle;

    if (m_flag_mask != 0u) {
        uint32_t m = m_flag_mask;
        while (m) {
            const uint32_t idx = ctz32(m);
            m &= m - 1u;
            const FlagPipelineEntry& entry = m_flag_pipeline[idx];
            if (entry.ready_cycle > cur) {
                if (entry.ready_cycle < next_min) next_min = entry.ready_cycle;
                continue;
            }
            if (entry.writes_mac) m_state.mac = entry.mac;
            if (entry.writes_status) {
                const uint32_t current = entry.status & 0xFu;
                m_state.status = (m_state.status & 0xFF0u) | current | ((current | entry.extra_sticky) << 6);
            }
            if (entry.writes_sticky) {
                m_state.status = (m_state.status & 0x03Fu) | (entry.status & 0xFC0u);
            }
            if (entry.writes_clip) m_state.clip = entry.clip;
            m_flag_mask &= static_cast<uint8_t>(~(1u << idx));
        }
    }

    if (m_fdiv_valid) {
        if (m_fdiv.ready_cycle <= cur) {
            m_state.q = m_fdiv.value;
            const uint32_t current_di = m_fdiv.status_di & 0x30u;
            m_state.status = (m_state.status & 0xFCFu) | current_di | (current_di << 6);
            m_fdiv_valid = false;
        } else if (m_fdiv.ready_cycle < next_min) {
            next_min = m_fdiv.ready_cycle;
        }
    }

    if (m_efu_mask != 0u) {
        uint32_t m = m_efu_mask;
        while (m) {
            const uint32_t idx = ctz32(m);
            m &= m - 1u;
            if (m_efu[idx].ready_cycle <= cur) {
                m_state.p = m_efu[idx].value;
                m_efu_mask &= static_cast<uint8_t>(~(1u << idx));
            } else if (m_efu[idx].ready_cycle < next_min) {
                next_min = m_efu[idx].ready_cycle;
            }
        }
    }

    if (m_store_mask != 0u) {
        uint32_t m = m_store_mask;
        while (m) {
            const uint32_t idx = ctz32(m);
            m &= m - 1u;
            const PendingStore& store = m_store_pipeline[idx];
            if (store.ready_cycle > cur) {
                if (store.ready_cycle < next_min) next_min = store.ready_cycle;
                continue;
            }
            if (m_active_vu_data && store.address + 16u <= m_active_vu_data_size) {
                uint8_t* dst = m_active_vu_data + store.address;
                if (store.lane_mask == 0xFu) {
                    std::memcpy(dst, store.words, 16u);
                } else {
                    uint32_t old_words[4];
                    std::memcpy(old_words, dst, 16u);
                    if (store.lane_mask & 0x8u) old_words[0] = store.words[0];
                    if (store.lane_mask & 0x4u) old_words[1] = store.words[1];
                    if (store.lane_mask & 0x2u) old_words[2] = store.words[2];
                    if (store.lane_mask & 0x1u) old_words[3] = store.words[3];
                    std::memcpy(dst, old_words, 16u);
                }
            }
            m_store_mask &= static_cast<uint8_t>(~(1u << idx));
        }
    }

    m_next_commit_cycle = next_min;
}

void FastVU1Interpreter::progress_xgkick() {
    progress_xgkick_cycles(1u);
}

void FastVU1Interpreter::progress_xgkick_cycles(uint64_t cycles) {
    if (!m_xgkick.active || cycles == 0u || !m_active_vu_data || m_active_vu_data_size == 0u)
        return;

    const uint64_t total_credit = static_cast<uint64_t>(m_xgkick.cycle_credit) + cycles;
    m_xgkick.cycle_credit = static_cast<uint32_t>(std::min<uint64_t>(total_credit, 0x1000000ull));
    const bool fast_wrap =
        ((m_active_vu_data_size & (m_active_vu_data_size - 1u)) == 0u) &&
        ((m_xgkick.source_address & 15u) == 0u);
    const uint32_t size_mask = m_active_vu_data_size - 1u;

    while (m_xgkick.active && m_xgkick.cycle_credit >= 2u) {
        m_xgkick.cycle_credit -= 2u;
        if (m_xgkick.copied_bytes > XgkickPipeline::kBufferSize - 16u) {
            m_xgkick.active = false;
            return;
        }

        const uint32_t qword_offset = m_xgkick.copied_bytes;
        uint8_t* dst = m_xgkick.packet.data() + qword_offset;
        if (__builtin_expect(fast_wrap, 1)) {
            const uint32_t src = (m_xgkick.source_address + qword_offset) & size_mask;
            std::memcpy(dst, m_active_vu_data + src, 16u);
        } else {
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t src = (m_xgkick.source_address + qword_offset + i) % m_active_vu_data_size;
                dst[i] = m_active_vu_data[src];
            }
        }
        m_xgkick.copied_bytes += 16u;

        if (m_xgkick.current_tag_end == 0u) {
            uint64_t tag_lo = 0u;
            std::memcpy(&tag_lo, dst, sizeof(tag_lo));
            const uint32_t nloop = static_cast<uint32_t>(tag_lo & 0x7FFFu);
            const uint8_t flg = static_cast<uint8_t>((tag_lo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tag_lo >> 60) & 0xFu);
            if (nreg == 0u) nreg = 16u;

            uint64_t payload_bytes = 0u;
            if (flg == 0u) {
                payload_bytes = static_cast<uint64_t>(nloop) * nreg * 16ull;
            } else if (flg == 1u) {
                payload_bytes = (static_cast<uint64_t>(nloop) * nreg * 8ull + 15ull) & ~15ull;
            } else if (flg == 2u || flg == 3u) {
                payload_bytes = static_cast<uint64_t>(nloop) * 16ull;
            } else {
                m_xgkick.active = false;
                return;
            }

            const uint64_t tag_bytes = 16ull + payload_bytes;
            if (tag_bytes > XgkickPipeline::kBufferSize - qword_offset) {
                m_xgkick.active = false;
                return;
            }

            m_xgkick.current_tag_end = qword_offset + static_cast<uint32_t>(tag_bytes);
            m_xgkick.current_tag_eop = ((tag_lo >> 15) & 1u) != 0u;
            if (m_xgkick.current_tag_eop)
                m_xgkick.total_bytes = m_xgkick.current_tag_end;
        }

        if (m_xgkick.copied_bytes >= m_xgkick.current_tag_end) {
            if (m_xgkick.current_tag_eop) {
                finish_xgkick();
            } else {
                m_xgkick.current_tag_end = 0u;
                m_xgkick.current_tag_eop = false;
            }
        }
    }
}

void FastVU1Interpreter::finish_xgkick() {
    if (!m_xgkick.active) return;
    if (m_mxcsr_active) _mm_setcsr(m_saved_mxcsr);
    if (m_active_memory) {
        m_active_memory->submitGifPacket(GifPathId::Path1, m_xgkick.packet.data(), m_xgkick.total_bytes);
    } else if (m_active_gs) {
        m_active_gs->processGIFPacket(m_xgkick.packet.data(), m_xgkick.total_bytes);
    }
    if (m_mxcsr_active) _mm_setcsr(m_active_mxcsr);
    m_xgkick.active = false;
}

void FastVU1Interpreter::start_xgkick(uint32_t qword_address) {
    if (!m_active_vu_data || m_active_vu_data_size == 0u) return;
    const uint32_t source_address = (qword_address * 16u) % m_active_vu_data_size;
    m_xgkick.reset_header();
    m_xgkick.active = true;
    m_xgkick.source_address = source_address;
    m_xgkick.issue_cycle = m_cycle;
}

void FastVU1Interpreter::advance_one_cycle() {
    ++m_cycle;
    m_state.cycles = m_cycle;
    if (__builtin_expect(m_cycle >= m_next_commit_cycle, 0))
        commit_ready_pipelines();
    if (__builtin_expect(m_xgkick.active, 0))
        progress_xgkick();
}

void FastVU1Interpreter::advance_to(uint64_t target_cycle) {
    if (!m_xgkick.active) {
        while (m_cycle < target_cycle) {
            const uint64_t step = (m_next_commit_cycle < target_cycle) ? m_next_commit_cycle : target_cycle;
            m_cycle = step;
            m_state.cycles = m_cycle;
            commit_ready_pipelines();
        }
        return;
    }
    while (m_cycle < target_cycle) {
        advance_one_cycle();
    }
}

bool FastVU1Interpreter::pipelines_pending() const {
    return m_xgkick.active || m_fdiv_valid ||
           (m_flag_mask | m_efu_mask | m_store_mask) != 0u ||
           m_cycle < m_max_ready_cycle;
}

void FastVU1Interpreter::flush_pipelines() {
    while (pipelines_pending()) {
        if (!m_xgkick.active) {
            uint64_t target = m_max_ready_cycle > m_cycle ? m_max_ready_cycle : m_cycle;
            if (m_next_commit_cycle != UINT64_MAX && m_next_commit_cycle > m_cycle) {
                target = (target > m_cycle && target < m_next_commit_cycle) ? target : m_next_commit_cycle;
            }
            if (target <= m_cycle) target = m_cycle + 1u;
            m_cycle = target;
            m_state.cycles = m_cycle;
            commit_ready_pipelines();
        } else {
            advance_one_cycle();
        }
    }
}

uint64_t FastVU1Interpreter::calculate_pair_ready_cycle(const DecodedPair& decoded) const {
    uint64_t ready = m_cycle;

    if (m_cycle < m_max_ready_cycle) {
        for (uint32_t i = 0u; i < decoded.vf_read_count; ++i) {
            const VfAccess& access = decoded.vf_read[i];
            if (__builtin_expect(m_vf_ready_max[access.reg] <= ready, 1)) continue;
            const auto& reg_ready = m_vf_ready[access.reg];
            const uint8_t lanes = access.lanes;
            if ((lanes & 0x8u) && reg_ready[0] > ready) ready = reg_ready[0];
            if ((lanes & 0x4u) && reg_ready[1] > ready) ready = reg_ready[1];
            if ((lanes & 0x2u) && reg_ready[2] > ready) ready = reg_ready[2];
            if ((lanes & 0x1u) && reg_ready[3] > ready) ready = reg_ready[3];
        }

        for (uint32_t i = 0u; i < decoded.vi_read_count; ++i) {
            const uint64_t r = m_vi_ready[decoded.vi_read[i]];
            if (r > ready) ready = r;
        }
    }

    if (decoded.lower_pipeline == PipelineFdiv && m_fdiv_valid && m_fdiv.ready_cycle > ready)
        ready = m_fdiv.ready_cycle;
    if (decoded.lower_pipeline == PipelineEfu && m_efu_resource_ready > ready)
        ready = m_efu_resource_ready;
    if (decoded.wait_q && m_fdiv_valid && m_fdiv.ready_cycle > ready)
        ready = m_fdiv.ready_cycle;
    if (decoded.wait_p && m_efu_mask != 0u) {
        uint32_t m = m_efu_mask;
        while (m) {
            const uint32_t idx = ctz32(m);
            m &= m - 1u;
            if (m_efu[idx].ready_cycle > ready) ready = m_efu[idx].ready_cycle;
        }
    }
    if (decoded.lower_pipeline == PipelineXgkick && m_xgkick.active && m_cycle + 1u > ready)
        ready = m_cycle + 1u;

    return ready;
}

void FastVU1Interpreter::mark_pair_writes(const DecodedPair& decoded) {
    if (decoded.lower_vf_write.reg != 0u && decoded.suppressed_lower_vf != decoded.lower_vf_write.reg) {
        const uint8_t reg = decoded.lower_vf_write.reg;
        const uint64_t ready = m_cycle + decoded.lower_vf_latency;
        auto& reg_ready = m_vf_ready[reg];
        const uint8_t lanes = decoded.lower_vf_write.lanes;
        if (lanes & 0x8u) reg_ready[0] = ready;
        if (lanes & 0x4u) reg_ready[1] = ready;
        if (lanes & 0x2u) reg_ready[2] = ready;
        if (lanes & 0x1u) reg_ready[3] = ready;
        if (ready > m_vf_ready_max[reg]) m_vf_ready_max[reg] = ready;
        if (ready > m_max_ready_cycle) m_max_ready_cycle = ready;
    }

    if (decoded.upper_vf_write.reg != 0u) {
        const uint8_t reg = decoded.upper_vf_write.reg;
        const uint64_t ready = m_cycle + decoded.upper_vf_latency;
        auto& reg_ready = m_vf_ready[reg];
        const uint8_t lanes = decoded.upper_vf_write.lanes;
        if (lanes & 0x8u) reg_ready[0] = ready;
        if (lanes & 0x4u) reg_ready[1] = ready;
        if (lanes & 0x2u) reg_ready[2] = ready;
        if (lanes & 0x1u) reg_ready[3] = ready;
        if (ready > m_vf_ready_max[reg]) m_vf_ready_max[reg] = ready;
        if (ready > m_max_ready_cycle) m_max_ready_cycle = ready;
    }

    if (decoded.vi_write_reg != 0u && decoded.vi_write_latency > 1u) {
        const uint64_t ready = m_cycle + decoded.vi_write_latency;
        m_vi_ready[decoded.vi_write_reg] = ready;
        if (ready > m_max_ready_cycle) m_max_ready_cycle = ready;
    }
}

FastVU1Interpreter::DecodedPair FastVU1Interpreter::decode_pair(uint64_t raw) {
    DecodedPair decoded{};
    decoded.raw = raw;
    decoded.lower = static_cast<uint32_t>(raw & 0xFFFFFFFFull);
    decoded.upper = static_cast<uint32_t>(raw >> 32);

    decoded.i_bit = (decoded.upper & 0x80000000u) != 0u;
    decoded.e_bit = (decoded.upper & 0x40000000u) != 0u;
    decoded.d_bit = (decoded.upper & 0x10000000u) != 0u;
    decoded.t_bit = (decoded.upper & 0x08000000u) != 0u;

    const TempUsage upper_usage = decode_upper_usage(decoded.upper);
    const TempUsage lower_usage = decoded.i_bit ? TempUsage{} : decode_lower_usage(decoded.lower);

    decoded.reserved_upper = upper_usage.reserved;
    decoded.reserved_lower = !decoded.i_bit && lower_usage.reserved;
    decoded.upper_is_nop = upper_usage.is_nop;
    decoded.lower_is_nop = decoded.i_bit || lower_usage.is_nop;

    auto merge_vf_read = [&](uint8_t reg, uint8_t lanes) {
        if (lanes == 0u) return;
        for (uint32_t i = 0u; i < decoded.vf_read_count; ++i) {
            if (decoded.vf_read[i].reg == reg) {
                decoded.vf_read[i].lanes |= lanes;
                return;
            }
        }
        if (decoded.vf_read_count < 4u) {
            decoded.vf_read[decoded.vf_read_count++] = {reg, lanes};
        }
    };
    for (uint32_t i = 0u; i < upper_usage.vf_read_count; ++i)
        merge_vf_read(upper_usage.vf_read[i].reg, upper_usage.vf_read[i].lanes);
    for (uint32_t i = 0u; i < lower_usage.vf_read_count; ++i)
        merge_vf_read(lower_usage.vf_read[i].reg, lower_usage.vf_read[i].lanes);

    const uint16_t vi_read_mask = static_cast<uint16_t>(upper_usage.vi_read | lower_usage.vi_read);
    for (uint32_t reg = 1u; reg < 16u; ++reg) {
        if ((vi_read_mask & (1u << reg)) != 0u && decoded.vi_read_count < 2u) {
            decoded.vi_read[decoded.vi_read_count++] = static_cast<uint8_t>(reg);
        }
    }

    for (uint32_t reg = 1u; reg < 16u; ++reg) {
        if ((lower_usage.vi_write & (1u << reg)) != 0u) {
            decoded.vi_write_reg = static_cast<uint8_t>(reg);
            decoded.vi_write_latency =
                lower_usage.vi_latency != 0u ? lower_usage.vi_latency : lower_usage.latency;
            break;
        }
    }

    decoded.upper_vf_write = {upper_usage.vf_write.reg, upper_usage.vf_write.lanes};
    decoded.upper_vf_latency =
        upper_usage.vf_latency != 0u ? upper_usage.vf_latency : upper_usage.latency;

    decoded.lower_vf_write = {lower_usage.vf_write.reg, lower_usage.vf_write.lanes};
    decoded.lower_vf_latency =
        lower_usage.vf_latency != 0u ? lower_usage.vf_latency : lower_usage.latency;

    decoded.lower_pipeline = static_cast<Pipeline>(lower_usage.pipeline);
    decoded.wait_q = lower_usage.wait_q;
    decoded.wait_p = lower_usage.wait_p;
    decoded.has_resource_stall =
        decoded.lower_pipeline == PipelineFdiv ||
        decoded.lower_pipeline == PipelineEfu ||
        decoded.lower_pipeline == PipelineXgkick ||
        decoded.wait_q || decoded.wait_p;
    decoded.delays_next_branch_read = lower_usage.delays_next_branch_read;

    const uint8_t upper_write_reg = upper_usage.vf_write.reg;
    if (upper_write_reg != 0u &&
        (vf_read_lanes(lower_usage, upper_write_reg) != 0u ||
         lower_usage.vf_write.reg == upper_write_reg)) {
        decoded.upper_vf_shadow_reg = upper_write_reg;
        if (lower_usage.vf_write.reg == upper_write_reg) {
            decoded.suppressed_lower_vf = upper_write_reg;
            decoded.lower_vf_write.reg = 0u;
        }
    }

    decoded.has_latency_write =
        decoded.upper_vf_write.reg != 0u ||
        decoded.lower_vf_write.reg != 0u ||
        (decoded.vi_write_reg != 0u && decoded.vi_write_latency > 1u);

    // Pre-decode lower instruction for direct fast-path dispatch.
    if (decoded.lower_is_nop) {
        decoded.lower_kind = LowerNop;
    } else {
        const uint32_t linstr = decoded.lower;
        const uint8_t op_hi = static_cast<uint8_t>((linstr >> 25) & 0x7Fu);
        decoded.l_dest = vu_dest(linstr);
        decoded.lower_kind = LowerFallback;
        switch (op_hi) {
        case 0x00:
            decoded.lower_kind = LowerLq;
            decoded.l_ft = vu_ft(linstr);
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x01:
            decoded.lower_kind = LowerSq;
            decoded.l_fs = vu_fs(linstr);
            decoded.l_ft = vu_vit(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x04:
            decoded.lower_kind = LowerIlw;
            decoded.l_ft = vu_vit(linstr);
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x05:
            decoded.lower_kind = LowerIsw;
            decoded.l_ft = vu_vit(linstr);
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x08:
            decoded.lower_kind = LowerIaddiu;
            decoded.l_ft = vu_vit(linstr);
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = static_cast<int16_t>((linstr & 0x7FFu) | ((linstr >> 10) & 0x7800u));
            break;
        case 0x09:
            decoded.lower_kind = LowerIsubiu;
            decoded.l_ft = vu_vit(linstr);
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = static_cast<int16_t>((linstr & 0x7FFu) | ((linstr >> 10) & 0x7800u));
            break;
        case 0x1C:
            decoded.lower_kind = LowerFcget;
            decoded.l_ft = vu_vit(linstr);
            break;
        case 0x20:
            decoded.lower_kind = LowerB;
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x21:
            decoded.lower_kind = LowerBal;
            decoded.l_ft = vu_vit(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x24:
            decoded.lower_kind = LowerJr;
            decoded.l_fs = vu_vis(linstr);
            break;
        case 0x25:
            decoded.lower_kind = LowerJalr;
            decoded.l_ft = vu_vit(linstr);
            decoded.l_fs = vu_vis(linstr);
            break;
        case 0x28:
            decoded.lower_kind = LowerIbeq;
            decoded.l_ft = vu_vit(linstr);
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x29:
            decoded.lower_kind = LowerIbne;
            decoded.l_ft = vu_vit(linstr);
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x2C:
            decoded.lower_kind = LowerIbltz;
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x2D:
            decoded.lower_kind = LowerIbgtz;
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x2E:
            decoded.lower_kind = LowerIblez;
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x2F:
            decoded.lower_kind = LowerIbgez;
            decoded.l_fs = vu_vis(linstr);
            decoded.l_imm = vu_imm11(linstr);
            break;
        case 0x40: {
            const uint8_t funct = static_cast<uint8_t>(linstr & 0x3Fu);
            decoded.l_fs = vu_vis(linstr);
            decoded.l_ft = vu_vit(linstr);
            decoded.l_fd = vu_vid(linstr);
            switch (funct) {
            case 0x30: decoded.lower_kind = LowerIadd; break;
            case 0x31: decoded.lower_kind = LowerIsub; break;
            case 0x32:
                decoded.lower_kind = LowerIaddi;
                decoded.l_imm = static_cast<int16_t>(static_cast<int32_t>((linstr >> 6) & 0x1Fu) << 27 >> 27);
                break;
            case 0x34: decoded.lower_kind = LowerIand; break;
            case 0x35: decoded.lower_kind = LowerIor; break;
            case 0x3C: case 0x3D: case 0x3E: case 0x3F: {
                const uint8_t funct2 = static_cast<uint8_t>((linstr & 0x3u) | ((linstr >> 4) & 0x7Cu));
                switch (funct2) {
                case 0x30:
                    decoded.lower_kind = LowerMove;
                    decoded.l_fs = vu_fs(linstr);
                    decoded.l_ft = vu_ft(linstr);
                    break;
                case 0x31:
                    decoded.lower_kind = LowerMr32;
                    decoded.l_fs = vu_fs(linstr);
                    decoded.l_ft = vu_ft(linstr);
                    break;
                case 0x34:
                    decoded.lower_kind = LowerLqi;
                    decoded.l_ft = vu_ft(linstr);
                    decoded.l_fs = vu_vis(linstr);
                    break;
                case 0x35:
                    decoded.lower_kind = LowerSqi;
                    decoded.l_fs = vu_fs(linstr);
                    decoded.l_ft = vu_vit(linstr);
                    break;
                case 0x38:
                    decoded.lower_kind = LowerDiv;
                    decoded.l_fs = vu_fs(linstr);
                    decoded.l_ft = vu_ft(linstr);
                    decoded.l_fd = static_cast<uint8_t>((linstr >> 21) & 0xFu);  // fsf | (ftf << 2)
                    break;
                case 0x3B:
                    decoded.lower_kind = LowerWaitq;
                    break;
                case 0x3C:
                    decoded.lower_kind = LowerMtir;
                    decoded.l_fs = vu_fs(linstr);
                    decoded.l_ft = vu_vit(linstr);
                    decoded.l_fd = static_cast<uint8_t>((linstr >> 21) & 0x3u);
                    break;
                case 0x3D:
                    decoded.lower_kind = LowerMfir;
                    decoded.l_fs = vu_vis(linstr);
                    decoded.l_ft = vu_ft(linstr);
                    break;
                case 0x68:
                    decoded.lower_kind = LowerXtop;
                    decoded.l_ft = vu_vit(linstr);
                    break;
                case 0x69:
                    decoded.lower_kind = LowerXitop;
                    decoded.l_ft = vu_vit(linstr);
                    break;
                case 0x6C:
                    decoded.lower_kind = LowerXgkick;
                    decoded.l_fs = vu_vis(linstr);
                    break;
                case 0x7B:
                    decoded.lower_kind = LowerWaitp;
                    break;
                default:
                    break;
                }
                break;
            }
            default:
                break;
            }
            break;
        }
        default:
            break;
        }
    }

    uint8_t ctrl = 0u;
    if (decoded.i_bit) ctrl |= kCtrlIBit;
    if (decoded.e_bit) ctrl |= kCtrlEBit;
    if (decoded.d_bit) ctrl |= kCtrlDBit;
    if (decoded.t_bit) ctrl |= kCtrlTBit;
    if (decoded.reserved_upper || decoded.reserved_lower) ctrl |= kCtrlReserved;
    if (decoded.upper_vf_shadow_reg != 0u) ctrl |= kCtrlShadow;
    if (decoded.vi_write_reg != 0u && decoded.delays_next_branch_read) ctrl |= kCtrlDelayBranchVi;
    // Detect instructions that may write to VF0 so we only restore VF0 when needed.
    if (!decoded.upper_is_nop &&
        (vu_fd(decoded.upper) == 0u || ((decoded.upper & 0x3Cu) == 0x3Cu && vu_ft(decoded.upper) == 0u))) {
        ctrl |= kCtrlWritesVf0;
    }
    if (!decoded.lower_is_nop && decoded.lower_vf_write.reg == 0u &&
        (decoded.lower_kind == LowerLq || decoded.lower_kind == LowerLqi ||
         decoded.lower_kind == LowerMove || decoded.lower_kind == LowerMr32 ||
         decoded.lower_kind == LowerMfir || decoded.lower_kind == LowerFallback)) {
        ctrl |= kCtrlWritesVf0;
    }
    decoded.ctrl_flags = ctrl;

    return decoded;
}

void FastVU1Interpreter::scan_code_flag_usage(const uint8_t* vu_code, uint32_t code_size,
                                              const PS2Memory* memory) {
    const bool tracked = (memory != nullptr && vu_code == memory->getVU1Code());
    const uint64_t generation = tracked ? memory->getVU1CodeGeneration() : UINT64_MAX;
    if (tracked &&
        m_scanned_vu_code == vu_code &&
        m_scanned_memory == memory &&
        m_scanned_code_size == code_size &&
        m_scanned_generation == generation) {
        return;
    }

    bool reads_flags = false;
    const uint32_t pair_count = code_size / 8u;
    for (uint32_t i = 0u; i < pair_count; ++i) {
        uint64_t raw = 0u;
        std::memcpy(&raw, vu_code + i * 8u, 8u);
        if ((raw >> 63) != 0u) continue;  // I-bit: lower word is float immediate
        const uint32_t lo = static_cast<uint32_t>(raw);
        const uint32_t op_hi = (lo >> 25) & 0x7Fu;
        if (op_hi >= 0x14u && op_hi <= 0x1Bu) {
            reads_flags = true;
            break;
        }
    }

    m_code_reads_mac_or_status = reads_flags;
    m_scanned_vu_code = vu_code;
    m_scanned_memory = memory;
    m_scanned_code_size = code_size;
    m_scanned_generation = tracked ? generation : UINT64_MAX;
}

template <bool TrackFlags>
void FastVU1Interpreter::exec_upper_impl(uint32_t instr) {
    const uint8_t dest = vu_dest(instr);
    const uint8_t ft = vu_ft(instr);
    const uint8_t fs = vu_fs(instr);
    const uint8_t fd = vu_fd(instr);
    const uint8_t op = static_cast<uint8_t>(instr & 0x3Fu);

    const float* raw_vs = m_state.vf[fs];
    const float* raw_vt = m_state.vf[ft];
    const float* raw_acc = m_state.acc;
    float* vd = m_state.vf[fd];

    auto run_add_scalar = [&](float* dst, const float* rhs_ptr) {
        if constexpr (!TrackFlags) {
            const __m128 res = _mm_add_ps(_mm_loadu_ps(raw_vs), _mm_set1_ps(*rhs_ptr));
            if (__builtin_expect(!sse_has_active_inf(res, dest), 1)) {
                sse_store_dest(dst, res, dest);
                return;
            }
            slow_binop_noflags(dst, raw_vs, rhs_ptr, true, 0, dest);
            return;
        } else {
            const float rhs = normalize_operand(*rhs_ptr);
            float res[4];
            uint8_t flags[4]{};
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((dest & lane_for_component(c)) == 0u) continue;
                const float a = normalize_operand(raw_vs[c]);
                res[c] = a + rhs;
                flags[c] = fmac_simple_lane(res[c], [&]() {
                    return static_cast<long double>(a) + static_cast<long double>(rhs);
                });
            }
            update_fmac_flags(flags, dest, 0u);
            apply_dest(dst, res, dest);
        }
    };

    auto run_sub_scalar = [&](float* dst, const float* rhs_ptr) {
        if constexpr (!TrackFlags) {
            const __m128 res = _mm_sub_ps(_mm_loadu_ps(raw_vs), _mm_set1_ps(*rhs_ptr));
            if (__builtin_expect(!sse_has_active_inf(res, dest), 1)) {
                sse_store_dest(dst, res, dest);
                return;
            }
            slow_binop_noflags(dst, raw_vs, rhs_ptr, true, 1, dest);
            return;
        } else {
            const float rhs = normalize_operand(*rhs_ptr);
            float res[4];
            uint8_t flags[4]{};
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((dest & lane_for_component(c)) == 0u) continue;
                const float a = normalize_operand(raw_vs[c]);
                res[c] = a - rhs;
                flags[c] = fmac_simple_lane(res[c], [&]() {
                    return static_cast<long double>(a) - static_cast<long double>(rhs);
                });
            }
            update_fmac_flags(flags, dest, 0u);
            apply_dest(dst, res, dest);
        }
    };

    auto run_mul_scalar = [&](float* dst, const float* rhs_ptr) {
        if constexpr (!TrackFlags) {
            const __m128 res = _mm_mul_ps(_mm_loadu_ps(raw_vs), _mm_set1_ps(*rhs_ptr));
            if (__builtin_expect(!sse_has_active_inf(res, dest), 1)) {
                sse_store_dest(dst, res, dest);
                return;
            }
            slow_binop_noflags(dst, raw_vs, rhs_ptr, true, 2, dest);
            return;
        } else {
            const float rhs = normalize_operand(*rhs_ptr);
            float res[4];
            uint8_t flags[4]{};
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((dest & lane_for_component(c)) == 0u) continue;
                const float a = normalize_operand(raw_vs[c]);
                res[c] = a * rhs;
                flags[c] = fmac_simple_lane(res[c], [&]() {
                    return static_cast<long double>(a) * static_cast<long double>(rhs);
                });
            }
            update_fmac_flags(flags, dest, 0u);
            apply_dest(dst, res, dest);
        }
    };

    auto run_madd_scalar = [&](float* dst, const float* rhs_ptr, bool subtract) {
        if constexpr (!TrackFlags) {
            const __m128 prod = _mm_mul_ps(_mm_loadu_ps(raw_vs), _mm_set1_ps(*rhs_ptr));
            const __m128 ac = _mm_loadu_ps(raw_acc);
            const __m128 res = subtract ? _mm_sub_ps(ac, prod) : _mm_add_ps(ac, prod);
            if (__builtin_expect(!sse_has_active_inf(res, dest), 1)) {
                sse_store_dest(dst, res, dest);
                return;
            }
            slow_madd_noflags(dst, raw_acc, raw_vs, rhs_ptr, true, subtract, dest);
            return;
        } else {
            const float rhs = normalize_operand(*rhs_ptr);
            float res[4];
            uint8_t flags[4]{};
            uint32_t extra_sticky = 0u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((dest & lane_for_component(c)) == 0u) continue;
                const float a = normalize_operand(raw_vs[c]);
                const float ac = normalize_operand(raw_acc[c]);
                res[c] = subtract ? (ac - a * rhs) : (ac + a * rhs);
                flags[c] = fmac_madd_lane(res[c], extra_sticky, ac, a, rhs, subtract);
            }
            update_fmac_flags(flags, dest, extra_sticky);
            apply_dest(dst, res, dest);
        }
    };

    auto run_vec_binop = [&](float* dst, int kind) {
        if constexpr (!TrackFlags) {
            const __m128 a = _mm_loadu_ps(raw_vs);
            const __m128 b = _mm_loadu_ps(raw_vt);
            __m128 res;
            if (kind == 0) {
                res = _mm_add_ps(a, b);
            } else if (kind == 1) {
                res = _mm_sub_ps(a, b);
            } else if (kind == 2) {
                res = _mm_mul_ps(a, b);
            } else {
                const __m128 prod = _mm_mul_ps(a, b);
                const __m128 ac = _mm_loadu_ps(raw_acc);
                res = (kind == 4) ? _mm_sub_ps(ac, prod) : _mm_add_ps(ac, prod);
            }
            if (__builtin_expect(!sse_has_active_inf(res, dest), 1)) {
                sse_store_dest(dst, res, dest);
                return;
            }
            if (kind <= 2) {
                slow_binop_noflags(dst, raw_vs, raw_vt, false, kind, dest);
            } else {
                slow_madd_noflags(dst, raw_acc, raw_vs, raw_vt, false, kind == 4, dest);
            }
            return;
        } else {
            float res[4];
            uint8_t flags[4]{};
            uint32_t extra_sticky = 0u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((dest & lane_for_component(c)) == 0u) continue;
                const float a = normalize_operand(raw_vs[c]);
                const float b = normalize_operand(raw_vt[c]);
                if (kind == 0) {
                    res[c] = a + b;
                    flags[c] = fmac_simple_lane(res[c], [&]() {
                        return static_cast<long double>(a) + static_cast<long double>(b);
                    });
                } else if (kind == 1) {
                    res[c] = a - b;
                    flags[c] = fmac_simple_lane(res[c], [&]() {
                        return static_cast<long double>(a) - static_cast<long double>(b);
                    });
                } else if (kind == 2) {
                    res[c] = a * b;
                    flags[c] = fmac_simple_lane(res[c], [&]() {
                        return static_cast<long double>(a) * static_cast<long double>(b);
                    });
                } else {
                    const float ac = normalize_operand(raw_acc[c]);
                    const bool sub = (kind == 4);
                    res[c] = sub ? (ac - a * b) : (ac + a * b);
                    flags[c] = fmac_madd_lane(res[c], extra_sticky, ac, a, b, sub);
                }
            }
            update_fmac_flags(flags, dest, extra_sticky);
            apply_dest(dst, res, dest);
        }
    };

    switch (op) {
    case 0x00: case 0x01: case 0x02: case 0x03:
        run_add_scalar(vd, &raw_vt[op & 3u]);
        return;
    case 0x04: case 0x05: case 0x06: case 0x07:
        run_sub_scalar(vd, &raw_vt[op & 3u]);
        return;
    case 0x08: case 0x09: case 0x0A: case 0x0B:
        run_madd_scalar(vd, &raw_vt[op & 3u], false);
        return;
    case 0x0C: case 0x0D: case 0x0E: case 0x0F:
        run_madd_scalar(vd, &raw_vt[op & 3u], true);
        return;
    case 0x10: case 0x11: case 0x12: case 0x13: {
        const float bc = normalize_operand(raw_vt[op & 3u]);
        float res[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            if ((dest & lane_for_component(c)) == 0u) continue;
            const float a = normalize_operand(raw_vs[c]);
            res[c] = (a > bc) ? a : bc;
        }
        apply_dest(vd, res, dest);
        return;
    }
    case 0x14: case 0x15: case 0x16: case 0x17: {
        const float bc = normalize_operand(raw_vt[op & 3u]);
        float res[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            if ((dest & lane_for_component(c)) == 0u) continue;
            const float a = normalize_operand(raw_vs[c]);
            res[c] = (a < bc) ? a : bc;
        }
        apply_dest(vd, res, dest);
        return;
    }
    case 0x18: case 0x19: case 0x1A: case 0x1B:
        run_mul_scalar(vd, &raw_vt[op & 3u]);
        return;
    case 0x1C:
        run_mul_scalar(vd, &m_state.q);
        return;
    case 0x1D: {
        const float iv = normalize_operand(m_state.i);
        float res[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            if ((dest & lane_for_component(c)) == 0u) continue;
            const float a = normalize_operand(raw_vs[c]);
            res[c] = (a > iv) ? a : iv;
        }
        apply_dest(vd, res, dest);
        return;
    }
    case 0x1E:
        run_mul_scalar(vd, &m_state.i);
        return;
    case 0x1F: {
        const float iv = normalize_operand(m_state.i);
        float res[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            if ((dest & lane_for_component(c)) == 0u) continue;
            const float a = normalize_operand(raw_vs[c]);
            res[c] = (a < iv) ? a : iv;
        }
        apply_dest(vd, res, dest);
        return;
    }
    case 0x20: run_add_scalar(vd, &m_state.q); return;
    case 0x21: run_madd_scalar(vd, &m_state.q, false); return;
    case 0x22: run_add_scalar(vd, &m_state.i); return;
    case 0x23: run_madd_scalar(vd, &m_state.i, false); return;
    case 0x24: run_sub_scalar(vd, &m_state.q); return;
    case 0x25: run_madd_scalar(vd, &m_state.q, true); return;
    case 0x26: run_sub_scalar(vd, &m_state.i); return;
    case 0x27: run_madd_scalar(vd, &m_state.i, true); return;
    case 0x28: run_vec_binop(vd, 0); return;
    case 0x29: run_vec_binop(vd, 3); return;
    case 0x2A: run_vec_binop(vd, 2); return;
    case 0x2B: {
        float res[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            if ((dest & lane_for_component(c)) == 0u) continue;
            const float a = normalize_operand(raw_vs[c]);
            const float b = normalize_operand(raw_vt[c]);
            res[c] = (a > b) ? a : b;
        }
        apply_dest(vd, res, dest);
        return;
    }
    case 0x2C: run_vec_binop(vd, 1); return;
    case 0x2D: run_vec_binop(vd, 4); return;
    case 0x2E: {
        static constexpr uint8_t kLeft[4] = {1u, 2u, 0u, 3u};
        static constexpr uint8_t kRight[4] = {2u, 0u, 1u, 3u};
        float res[4];
        uint8_t flags[4]{};
        uint32_t extra_sticky = 0u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            if ((dest & lane_for_component(c)) == 0u) continue;
            const float a = normalize_operand(raw_vs[kLeft[c]]);
            const float b = normalize_operand(raw_vt[kRight[c]]);
            if (c == 3u) {
                res[3] = 0.0f;
                flags[3] = 0x1u;
                if constexpr (TrackFlags) extra_sticky |= (product_flags_exact_double(a, b) & 0xFu);
            } else {
                const float ac = normalize_operand(raw_acc[c]);
                res[c] = ac - a * b;
                if constexpr (TrackFlags) {
                    flags[c] = fmac_madd_lane(res[c], extra_sticky, ac, a, b, true);
                } else {
                    clamp_fmac_value_only(res[c], [&]() {
                        return static_cast<long double>(ac) -
                               static_cast<long double>(a) * static_cast<long double>(b);
                    });
                }
            }
        }
        if constexpr (TrackFlags) update_fmac_flags(flags, dest, extra_sticky);
        apply_dest(vd, res, dest);
        return;
    }
    case 0x2F: {
        float res[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            if ((dest & lane_for_component(c)) == 0u) continue;
            const float a = normalize_operand(raw_vs[c]);
            const float b = normalize_operand(raw_vt[c]);
            res[c] = (a < b) ? a : b;
        }
        apply_dest(vd, res, dest);
        return;
    }
    case 0x3C: case 0x3D: case 0x3E: case 0x3F: {
        const uint8_t special = static_cast<uint8_t>((instr & 0x3u) | ((instr >> 4) & 0x7Cu));
        float* vt_dest = m_state.vf[ft];

        switch (special) {
        case 0x00: case 0x01: case 0x02: case 0x03:
            run_add_scalar(m_state.acc, &raw_vt[special & 3u]);
            return;
        case 0x04: case 0x05: case 0x06: case 0x07:
            run_sub_scalar(m_state.acc, &raw_vt[special & 3u]);
            return;
        case 0x08: case 0x09: case 0x0A: case 0x0B:
            run_madd_scalar(m_state.acc, &raw_vt[special & 3u], false);
            return;
        case 0x0C: case 0x0D: case 0x0E: case 0x0F:
            run_madd_scalar(m_state.acc, &raw_vt[special & 3u], true);
            return;
        case 0x10: case 0x11: case 0x12: case 0x13: {
            static constexpr float kInvScales[4] = {1.0f, 1.0f / 16.0f, 1.0f / 4096.0f, 1.0f / 32768.0f};
            const __m128i iv = _mm_loadu_si128(reinterpret_cast<const __m128i*>(raw_vs));
            __m128 fv = _mm_cvtepi32_ps(iv);
            if (special != 0x10u) {
                fv = _mm_mul_ps(fv, _mm_set1_ps(kInvScales[special - 0x10u]));
            }
            sse_store_dest(vt_dest, fv, dest);
            return;
        }
        case 0x14: case 0x15: case 0x16: case 0x17: {
            static constexpr float kScales[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
            const float sc = kScales[special - 0x14u];
            float res[4];
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((dest & lane_for_component(c)) == 0u) continue;
                const int32_t iv = vu_float_to_int(normalize_operand(raw_vs[c]), sc);
                std::memcpy(&res[c], &iv, 4u);
            }
            apply_dest(vt_dest, res, dest);
            return;
        }
        case 0x18: case 0x19: case 0x1A: case 0x1B:
            run_mul_scalar(m_state.acc, &raw_vt[special & 3u]);
            return;
        case 0x1C:
            run_mul_scalar(m_state.acc, &m_state.q);
            return;
        case 0x1D: {
            float res[4];
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((dest & lane_for_component(c)) == 0u) continue;
                res[c] = std::fabs(normalize_operand(raw_vs[c]));
            }
            apply_dest(vt_dest, res, dest);
            return;
        }
        case 0x1E:
            run_mul_scalar(m_state.acc, &m_state.i);
            return;
        case 0x1F: {  // CLIP
            uint32_t w_bits = 0u;
            std::memcpy(&w_bits, &raw_vt[3], sizeof(w_bits));
            const int32_t limit = (w_bits & 0x7F800000u) != 0u
                                      ? static_cast<int32_t>(w_bits & 0x7FFFFFFFu)
                                      : 0x007FFFFF;
            auto exceeds = [limit](float value, uint32_t sign_mask) -> bool {
                uint32_t bits = 0u;
                std::memcpy(&bits, &value, sizeof(bits));
                bits ^= sign_mask;
                int32_t ordered = 0;
                std::memcpy(&ordered, &bits, sizeof(ordered));
                return ordered > limit;
            };
            uint32_t flags = 0u;
            if (exceeds(raw_vs[0], 0x00000000u)) flags |= 0x01u;
            if (exceeds(raw_vs[0], 0x80000000u)) flags |= 0x02u;
            if (exceeds(raw_vs[1], 0x00000000u)) flags |= 0x04u;
            if (exceeds(raw_vs[1], 0x80000000u)) flags |= 0x08u;
            if (exceeds(raw_vs[2], 0x00000000u)) flags |= 0x10u;
            if (exceeds(raw_vs[2], 0x80000000u)) flags |= 0x20u;
            queue_clip(flags);
            return;
        }
        case 0x20: run_add_scalar(m_state.acc, &m_state.q); return;
        case 0x21: run_madd_scalar(m_state.acc, &m_state.q, false); return;
        case 0x22: run_add_scalar(m_state.acc, &m_state.i); return;
        case 0x23: run_madd_scalar(m_state.acc, &m_state.i, false); return;
        case 0x24: run_sub_scalar(m_state.acc, &m_state.q); return;
        case 0x25: run_madd_scalar(m_state.acc, &m_state.q, true); return;
        case 0x26: run_sub_scalar(m_state.acc, &m_state.i); return;
        case 0x27: run_madd_scalar(m_state.acc, &m_state.i, true); return;
        case 0x28: run_vec_binop(m_state.acc, 0); return;
        case 0x29: run_vec_binop(m_state.acc, 3); return;
        case 0x2A: run_vec_binop(m_state.acc, 2); return;
        case 0x2C: run_vec_binop(m_state.acc, 1); return;
        case 0x2D: run_vec_binop(m_state.acc, 4); return;
        case 0x2E: {
            static constexpr uint8_t kLeft[4] = {1u, 2u, 0u, 3u};
            static constexpr uint8_t kRight[4] = {2u, 0u, 1u, 3u};
            float res[4];
            uint8_t flags[4]{};
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((dest & lane_for_component(c)) == 0u) continue;
                if (c == 3u) {
                    res[3] = 0.0f;
                    flags[3] = 0x1u;
                } else {
                    const float a = normalize_operand(raw_vs[kLeft[c]]);
                    const float b = normalize_operand(raw_vt[kRight[c]]);
                    res[c] = a * b;
                    if constexpr (TrackFlags) {
                        flags[c] = fmac_simple_lane(res[c], [&]() {
                            return static_cast<long double>(a) * static_cast<long double>(b);
                        });
                    } else {
                        clamp_fmac_value_only(res[c], [&]() {
                            return static_cast<long double>(a) * static_cast<long double>(b);
                        });
                    }
                }
            }
            if constexpr (TrackFlags) update_fmac_flags(flags, dest, 0u);
            apply_dest(m_state.acc, res, dest);
            return;
        }
        case 0x2F:
        case 0x30:
            return;
        default:
            report_reserved(true, instr);
            return;
        }
    }
    default:
        report_reserved(true, instr);
        return;
    }
}

void FastVU1Interpreter::exec_upper(uint32_t instr) {
    if (__builtin_expect(!m_code_reads_mac_or_status, 1)) {
        exec_upper_impl<false>(instr);
    } else {
        exec_upper_impl<true>(instr);
    }
}

void FastVU1Interpreter::exec_lower(uint32_t instr, uint8_t* vu_data, uint32_t data_size) {
    if (instr == 0u || instr == 0x8000033Cu) return;

    const uint8_t op_hi = static_cast<uint8_t>((instr >> 25) & 0x7Fu);
    constexpr uint32_t kPcMask = 0x3FFFu;
    const uint32_t data_mask = data_size - 1u;

    switch (op_hi) {
    case 0x00: {  // LQ
        const uint8_t it = vu_ft(instr);
        const uint8_t is = vu_vis(instr);
        const uint8_t dest = vu_dest(instr);
        const int16_t imm = vu_imm11(instr);
        const uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(m_state.vi[is] + imm)) * 16u) & data_mask;
        if (__builtin_expect(addr + 16u <= data_size, 1)) {
            if (dest == 0xFu) {
                std::memcpy(m_state.vf[it], vu_data + addr, 16u);
            } else {
                float tmp[4];
                std::memcpy(tmp, vu_data + addr, 16u);
                apply_dest(m_state.vf[it], tmp, dest);
            }
        }
        return;
    }
    case 0x01: {  // SQ
        const uint8_t is = vu_fs(instr);
        const uint8_t it = vu_vit(instr);
        const uint8_t dest = vu_dest(instr);
        const int16_t imm = vu_imm11(instr);
        const uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(m_state.vi[it] + imm)) * 16u) & data_mask;
        if (__builtin_expect(addr + 16u <= data_size, 1)) {
            uint32_t words[4];
            std::memcpy(words, m_state.vf[is], 16u);
            write_or_queue_store(addr, words, dest);
        }
        return;
    }
    case 0x04: {  // ILW
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        const uint8_t dest = vu_dest(instr);
        const int16_t imm = vu_imm11(instr);
        const uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(m_state.vi[is] + imm)) * 16u) & data_mask;
        if (addr + 16u <= data_size) {
            const int comp = (dest & 0x8u) ? 0 : (dest & 0x4u) ? 1 : (dest & 0x2u) ? 2 : 3;
            uint32_t v = 0u;
            std::memcpy(&v, vu_data + addr + comp * 4, 4u);
            if (it != 0u)
                m_state.vi[it] = static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
        }
        return;
    }
    case 0x05: {  // ISW
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        const uint8_t dest = vu_dest(instr);
        const int16_t imm = vu_imm11(instr);
        const uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(m_state.vi[is] + imm)) * 16u) & data_mask;
        if (addr + 16u <= data_size) {
            const uint32_t val = static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[it] & 0xFFFF));
            const uint32_t words[4] = {val, val, val, val};
            write_or_queue_store(addr, words, dest);
        }
        return;
    }
    case 0x08: {  // IADDIU
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        const int16_t imm = static_cast<int16_t>((instr & 0x7FFu) | ((instr >> 10) & 0x7800u));
        if (it != 0u) m_state.vi[it] = static_cast<int16_t>(m_state.vi[is] + imm);
        return;
    }
    case 0x09: {  // ISUBIU
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        const int16_t imm = static_cast<int16_t>((instr & 0x7FFu) | ((instr >> 10) & 0x7800u));
        if (it != 0u) m_state.vi[it] = static_cast<int16_t>(m_state.vi[is] - imm);
        return;
    }
    case 0x10:
        m_state.vi[1] = ((m_state.clip & 0xFFFFFFu) == (instr & 0xFFFFFFu)) ? 1 : 0;
        return;
    case 0x11:
        queue_fcset(instr & 0xFFFFFFu);
        return;
    case 0x12:
        m_state.vi[1] = ((m_state.clip & (instr & 0xFFFFFFu)) != 0u) ? 1 : 0;
        return;
    case 0x13:
        m_state.vi[1] = ((m_state.clip | (instr & 0xFFFFFFu)) == 0xFFFFFFu) ? 1 : 0;
        return;
    case 0x14: {
        const uint8_t it = vu_vit(instr);
        const uint16_t imm12 = static_cast<uint16_t>((((instr >> 21) & 0x1u) << 11) | (instr & 0x7FFu));
        if (it != 0u) m_state.vi[it] = ((m_state.status & 0xFFFu) == imm12) ? 1 : 0;
        return;
    }
    case 0x15: {
        const uint16_t imm12 = static_cast<uint16_t>((((instr >> 21) & 0x1u) << 11) | (instr & 0x7FFu));
        queue_fsset(imm12);
        return;
    }
    case 0x16: {
        const uint8_t it = vu_vit(instr);
        const uint16_t imm12 = static_cast<uint16_t>((((instr >> 21) & 0x1u) << 11) | (instr & 0x7FFu));
        if (it != 0u) m_state.vi[it] = static_cast<int32_t>((m_state.status & 0xFFFu) & imm12);
        return;
    }
    case 0x17: {
        const uint8_t it = vu_vit(instr);
        const uint16_t imm12 = static_cast<uint16_t>((((instr >> 21) & 0x1u) << 11) | (instr & 0x7FFu));
        if (it != 0u) m_state.vi[it] = static_cast<int32_t>((m_state.status & 0xFFFu) | imm12);
        return;
    }
    case 0x18: {
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        if (it != 0u)
            m_state.vi[it] = ((m_state.mac & 0xFFFFu) == static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[is]))) ? 1 : 0;
        return;
    }
    case 0x1A: {
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        if (it != 0u)
            m_state.vi[it] = static_cast<int32_t>(m_state.mac & static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[is])));
        return;
    }
    case 0x1B: {
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        if (it != 0u)
            m_state.vi[it] = static_cast<int32_t>(m_state.mac | static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[is])));
        return;
    }
    case 0x1C: {  // FCGET
        const uint8_t it = vu_vit(instr);
        if (it != 0u) m_state.vi[it] = static_cast<int32_t>(m_state.clip & 0x0FFFu);
        return;
    }
    case 0x20: {  // B
        const int16_t imm = vu_imm11(instr);
        m_state.branchPending = true;
        m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(imm * 8)) & kPcMask;
        m_state.branchDelay = 1u;
        return;
    }
    case 0x21: {  // BAL
        const uint8_t it = vu_vit(instr);
        const int16_t imm = vu_imm11(instr);
        if (it != 0u) m_state.vi[it] = static_cast<int32_t>((m_state.pc + 16u) / 8u);
        m_state.branchPending = true;
        m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(imm * 8)) & kPcMask;
        m_state.branchDelay = 1u;
        return;
    }
    case 0x24: {  // JR
        const uint8_t is = vu_vis(instr);
        m_state.branchPending = true;
        m_state.branchTarget = (static_cast<uint32_t>(static_cast<uint16_t>(read_branch_vi(is))) * 8u) & kPcMask;
        m_state.branchDelay = 1u;
        return;
    }
    case 0x25: {  // JALR
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        const uint32_t target = (static_cast<uint32_t>(static_cast<uint16_t>(read_branch_vi(is))) * 8u) & kPcMask;
        if (it != 0u) m_state.vi[it] = static_cast<int32_t>((m_state.pc + 16u) / 8u);
        m_state.branchPending = true;
        m_state.branchTarget = target;
        m_state.branchDelay = 1u;
        return;
    }
    case 0x28: {  // IBEQ
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        if (static_cast<int16_t>(read_branch_vi(is)) == static_cast<int16_t>(read_branch_vi(it))) {
            const int16_t imm = vu_imm11(instr);
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    }
    case 0x29: {  // IBNE
        const uint8_t it = vu_vit(instr);
        const uint8_t is = vu_vis(instr);
        if (static_cast<int16_t>(read_branch_vi(is)) != static_cast<int16_t>(read_branch_vi(it))) {
            const int16_t imm = vu_imm11(instr);
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    }
    case 0x2C: {  // IBLTZ
        const uint8_t is = vu_vis(instr);
        if (static_cast<int16_t>(read_branch_vi(is)) < 0) {
            const int16_t imm = vu_imm11(instr);
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    }
    case 0x2D: {  // IBGTZ
        const uint8_t is = vu_vis(instr);
        if (static_cast<int16_t>(read_branch_vi(is)) > 0) {
            const int16_t imm = vu_imm11(instr);
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    }
    case 0x2E: {  // IBLEZ
        const uint8_t is = vu_vis(instr);
        if (static_cast<int16_t>(read_branch_vi(is)) <= 0) {
            const int16_t imm = vu_imm11(instr);
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    }
    case 0x2F: {  // IBGEZ
        const uint8_t is = vu_vis(instr);
        if (static_cast<int16_t>(read_branch_vi(is)) >= 0) {
            const int16_t imm = vu_imm11(instr);
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    }
    case 0x40: {
        const uint8_t funct = static_cast<uint8_t>(instr & 0x3Fu);
        const uint8_t vf_t = vu_ft(instr);
        const uint8_t vf_s = vu_fs(instr);
        const uint8_t vi_t = vu_vit(instr);
        const uint8_t vi_s = vu_vis(instr);
        const uint8_t vi_d = vu_vid(instr);
        const uint8_t dest = vu_dest(instr);

        switch (funct) {
        case 0x30:
            if (vi_d != 0u) m_state.vi[vi_d] = static_cast<int16_t>(m_state.vi[vi_s] + m_state.vi[vi_t]);
            return;
        case 0x31:
            if (vi_d != 0u) m_state.vi[vi_d] = static_cast<int16_t>(m_state.vi[vi_s] - m_state.vi[vi_t]);
            return;
        case 0x32: {
            const int16_t imm5 = static_cast<int16_t>(static_cast<int32_t>((instr >> 6) & 0x1Fu) << 27 >> 27);
            if (vi_t != 0u) m_state.vi[vi_t] = static_cast<int16_t>(m_state.vi[vi_s] + imm5);
            return;
        }
        case 0x34:
            if (vi_d != 0u) m_state.vi[vi_d] = static_cast<int16_t>(m_state.vi[vi_s] & m_state.vi[vi_t]);
            return;
        case 0x35:
            if (vi_d != 0u) m_state.vi[vi_d] = static_cast<int16_t>(m_state.vi[vi_s] | m_state.vi[vi_t]);
            return;
        case 0x3C: case 0x3D: case 0x3E: case 0x3F: {
            const uint8_t funct2 = static_cast<uint8_t>((instr & 0x3u) | ((instr >> 4) & 0x7Cu));
            switch (funct2) {
            case 0x30: {  // MOVE
                float tmp[4];
                std::memcpy(tmp, m_state.vf[vf_s], 16u);
                apply_dest(m_state.vf[vf_t], tmp, dest);
                return;
            }
            case 0x31: {  // MR32
                const float tmp[4] = {m_state.vf[vf_s][1], m_state.vf[vf_s][2], m_state.vf[vf_s][3], m_state.vf[vf_s][0]};
                apply_dest(m_state.vf[vf_t], tmp, dest);
                return;
            }
            case 0x34: {  // LQI
                const uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[vi_s])) * 16u) & data_mask;
                if (addr + 16u <= data_size) {
                    if (dest == 0xFu) {
                        std::memcpy(m_state.vf[vf_t], vu_data + addr, 16u);
                    } else {
                        float tmp[4];
                        std::memcpy(tmp, vu_data + addr, 16u);
                        apply_dest(m_state.vf[vf_t], tmp, dest);
                    }
                }
                if (vi_s != 0u) m_state.vi[vi_s] = static_cast<int16_t>(m_state.vi[vi_s] + 1);
                return;
            }
            case 0x35: {  // SQI
                const uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[vi_t])) * 16u) & data_mask;
                if (addr + 16u <= data_size) {
                    uint32_t words[4];
                    std::memcpy(words, m_state.vf[vf_s], 16u);
                    write_or_queue_store(addr, words, dest);
                }
                if (vi_t != 0u) m_state.vi[vi_t] = static_cast<int16_t>(m_state.vi[vi_t] + 1);
                return;
            }
            case 0x36: {  // LQD
                if (vi_s != 0u) m_state.vi[vi_s] = static_cast<int16_t>(m_state.vi[vi_s] - 1);
                const uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[vi_s])) * 16u) & data_mask;
                if (addr + 16u <= data_size) {
                    float tmp[4];
                    std::memcpy(tmp, vu_data + addr, 16u);
                    apply_dest(m_state.vf[vf_t], tmp, dest);
                }
                return;
            }
            case 0x37: {  // SQD
                if (vi_t != 0u) m_state.vi[vi_t] = static_cast<int16_t>(m_state.vi[vi_t] - 1);
                const uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[vi_t])) * 16u) & data_mask;
                if (addr + 16u <= data_size) {
                    uint32_t words[4];
                    std::memcpy(words, m_state.vf[vf_s], 16u);
                    write_or_queue_store(addr, words, dest);
                }
                return;
            }
            case 0x38: {  // DIV
                const int fsf = static_cast<int>((instr >> 21) & 0x3u);
                const int ftf = static_cast<int>((instr >> 23) & 0x3u);
                const float num = normalize_operand(m_state.vf[vf_s][fsf]);
                const float den = normalize_operand(m_state.vf[vf_t][ftf]);
                uint32_t status_di = 0u;
                float result = 0.0f;
                if (den == 0.0f) {
                    status_di = num == 0.0f ? 0x10u : 0x20u;
                    result = std::signbit(num) != std::signbit(den)
                                 ? -std::numeric_limits<float>::max()
                                 : std::numeric_limits<float>::max();
                } else {
                    result = num / den;
                }
                uint32_t ignored = 0u;
                result = normalize_result(result, ignored);
                queue_q(result, 7u, status_di);
                return;
            }
            case 0x39: {  // SQRT
                const int ftf = static_cast<int>((instr >> 23) & 0x3u);
                const float val = normalize_operand(m_state.vf[vf_t][ftf]);
                queue_q(std::sqrt(std::fabs(val)), 7u, val < 0.0f ? 0x10u : 0u);
                return;
            }
            case 0x3A: {  // RSQRT
                const int fsf = static_cast<int>((instr >> 21) & 0x3u);
                const int ftf = static_cast<int>((instr >> 23) & 0x3u);
                const float num = normalize_operand(m_state.vf[vf_s][fsf]);
                const float radicand = normalize_operand(m_state.vf[vf_t][ftf]);
                const float den = std::sqrt(std::fabs(radicand));
                uint32_t status_di = radicand < 0.0f ? 0x10u : 0u;
                float result = 0.0f;
                if (den != 0.0f) {
                    result = num / den;
                } else {
                    status_di = num == 0.0f ? 0x10u : 0x20u;
                    result = std::signbit(num)
                                 ? -std::numeric_limits<float>::max()
                                 : std::numeric_limits<float>::max();
                }
                uint32_t ignored = 0u;
                result = normalize_result(result, ignored);
                queue_q(result, 13u, status_di);
                return;
            }
            case 0x3B:  // WAITQ
                return;
            case 0x3C: {  // MTIR
                const uint32_t comp = (instr >> 21) & 0x3u;
                uint32_t fval = 0u;
                std::memcpy(&fval, &m_state.vf[vf_s][comp], 4u);
                if (vi_t != 0u)
                    m_state.vi[vi_t] = static_cast<int32_t>(static_cast<int16_t>(fval & 0xFFFFu));
                return;
            }
            case 0x3D: {  // MFIR
                const int32_t val = static_cast<int32_t>(static_cast<int16_t>(m_state.vi[vi_s] & 0xFFFF));
                float v = 0.0f;
                std::memcpy(&v, &val, 4u);
                const float res[4] = {v, v, v, v};
                apply_dest(m_state.vf[vf_t], res, dest);
                return;
            }
            case 0x3E: {  // ILWR
                const uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[vi_s])) * 16u) & data_mask;
                if (addr + 16u <= data_size) {
                    const int comp = (dest & 0x8u) ? 0 : (dest & 0x4u) ? 1 : (dest & 0x2u) ? 2 : 3;
                    uint32_t v = 0u;
                    std::memcpy(&v, vu_data + addr + comp * 4, 4u);
                    if (vi_t != 0u)
                        m_state.vi[vi_t] = static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
                }
                return;
            }
            case 0x3F: {  // ISWR
                const uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[vi_s])) * 16u) & data_mask;
                if (addr + 16u <= data_size) {
                    const uint32_t val = static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[vi_t] & 0xFFFF));
                    const uint32_t words[4] = {val, val, val, val};
                    write_or_queue_store(addr, words, dest);
                }
                return;
            }
            case 0x40: {  // RNEXT
                const uint32_t x = (m_state.r >> 4) & 1u;
                const uint32_t y = (m_state.r >> 22) & 1u;
                m_state.r = (((m_state.r << 1) ^ x ^ y) & 0x007FFFFFu) | 0x3F800000u;
                float value = 0.0f;
                std::memcpy(&value, &m_state.r, sizeof(value));
                const float res[4] = {value, value, value, value};
                apply_dest(m_state.vf[vf_t], res, dest);
                return;
            }
            case 0x41: {  // RGET
                float value = 0.0f;
                std::memcpy(&value, &m_state.r, sizeof(value));
                const float res[4] = {value, value, value, value};
                apply_dest(m_state.vf[vf_t], res, dest);
                return;
            }
            case 0x42: {  // RINIT
                const uint32_t comp = (instr >> 21) & 3u;
                uint32_t bits = 0u;
                std::memcpy(&bits, &m_state.vf[vf_s][comp], sizeof(bits));
                m_state.r = 0x3F800000u | (bits & 0x007FFFFFu);
                return;
            }
            case 0x43: {  // RXOR
                const uint32_t comp = (instr >> 21) & 3u;
                uint32_t bits = 0u;
                std::memcpy(&bits, &m_state.vf[vf_s][comp], sizeof(bits));
                m_state.r = 0x3F800000u | ((m_state.r ^ bits) & 0x007FFFFFu);
                return;
            }
            case 0x64: {  // MFP
                const float res[4] = {m_state.p, m_state.p, m_state.p, m_state.p};
                apply_dest(m_state.vf[vf_t], res, dest);
                return;
            }
            case 0x68:
                if (vi_t != 0u) m_state.vi[vi_t] = static_cast<int32_t>(m_state.top & 0x3FFu);
                return;
            case 0x69:
                if (vi_t != 0u) m_state.vi[vi_t] = static_cast<int32_t>(m_state.itop & 0x3FFu);
                return;
            case 0x6C:
                start_xgkick(static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[vi_s])));
                return;
            case 0x70: {
                const float x = normalize_operand(m_state.vf[vf_s][0]);
                const float y = normalize_operand(m_state.vf[vf_s][1]);
                const float z = normalize_operand(m_state.vf[vf_s][2]);
                queue_p(x * x + y * y + z * z, 11u);
                return;
            }
            case 0x71: {
                const float x = normalize_operand(m_state.vf[vf_s][0]);
                const float y = normalize_operand(m_state.vf[vf_s][1]);
                const float z = normalize_operand(m_state.vf[vf_s][2]);
                const float sum = x * x + y * y + z * z;
                queue_p(sum != 0.0f ? 1.0f / sum : sum, 18u);
                return;
            }
            case 0x72: {
                const float x = normalize_operand(m_state.vf[vf_s][0]);
                const float y = normalize_operand(m_state.vf[vf_s][1]);
                const float z = normalize_operand(m_state.vf[vf_s][2]);
                queue_p(std::sqrt(x * x + y * y + z * z), 18u);
                return;
            }
            case 0x73: {
                const float x = normalize_operand(m_state.vf[vf_s][0]);
                const float y = normalize_operand(m_state.vf[vf_s][1]);
                const float z = normalize_operand(m_state.vf[vf_s][2]);
                const float len = std::sqrt(x * x + y * y + z * z);
                queue_p(len != 0.0f ? 1.0f / len : len, 24u);
                return;
            }
            case 0x74: {
                const float x = normalize_operand(m_state.vf[vf_s][0]);
                const float y = normalize_operand(m_state.vf[vf_s][1]);
                queue_p(x != 0.0f ? vu_eatan(y / x) : 0.0f, 54u);
                return;
            }
            case 0x75: {
                const float x = normalize_operand(m_state.vf[vf_s][0]);
                const float z = normalize_operand(m_state.vf[vf_s][2]);
                queue_p(x != 0.0f ? vu_eatan(z / x) : 0.0f, 54u);
                return;
            }
            case 0x76: {
                float sum = 0.0f;
                for (uint32_t c = 0u; c < 4u; ++c)
                    sum += normalize_operand(m_state.vf[vf_s][c]);
                queue_p(sum, 12u);
                return;
            }
            case 0x78: {
                const uint32_t comp = (instr >> 21) & 3u;
                const float value = normalize_operand(m_state.vf[vf_s][comp]);
                queue_p(value >= 0.0f ? std::sqrt(value) : value, 12u);
                return;
            }
            case 0x79: {
                const uint32_t comp = (instr >> 21) & 3u;
                float result = normalize_operand(m_state.vf[vf_s][comp]);
                if (result >= 0.0f) {
                    result = std::sqrt(result);
                    if (result != 0.0f) result = 1.0f / result;
                }
                queue_p(result, 18u);
                return;
            }
            case 0x7A: {
                const uint32_t comp = (instr >> 21) & 3u;
                const float value = normalize_operand(m_state.vf[vf_s][comp]);
                queue_p(value != 0.0f ? 1.0f / value : value, 12u);
                return;
            }
            case 0x7B:
                return;
            case 0x7C: {
                const uint32_t comp = (instr >> 21) & 3u;
                queue_p(vu_esin(normalize_operand(m_state.vf[vf_s][comp])), 29u);
                return;
            }
            case 0x7D: {
                const uint32_t comp = (instr >> 21) & 3u;
                queue_p(vu_eatan(normalize_operand(m_state.vf[vf_s][comp])), 54u);
                return;
            }
            case 0x7E: {
                const uint32_t comp = (instr >> 21) & 3u;
                queue_p(vu_eexp(normalize_operand(m_state.vf[vf_s][comp])), 44u);
                return;
            }
            default:
                report_reserved(false, instr);
                return;
            }
        }
        default:
            report_reserved(false, instr);
            return;
        }
    }
    default:
        report_reserved(false, instr);
        return;
    }
}

void FastVU1Interpreter::execute(uint8_t* vu_code, uint32_t code_size,
                                 uint8_t* vu_data, uint32_t data_size,
                                 GS& gs, PS2Memory* memory,
                                 uint32_t start_pc, uint32_t top, uint32_t itop,
                                 uint32_t max_cycles) {
    reset_scheduler();
    m_state.pc = start_pc & 0x3FFFu;
    m_state.ebit = false;
    m_state.haltAfterDelaySlot = false;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_state.top = top;
    m_state.itop = itop;
    m_state.branchPending = false;
    m_state.branchTarget = 0u;
    m_state.branchDelay = 0u;
    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    run(vu_code, code_size, vu_data, data_size, gs, memory, max_cycles);
}

void FastVU1Interpreter::resume(uint8_t* vu_code, uint32_t code_size,
                                uint8_t* vu_data, uint32_t data_size,
                                GS& gs, PS2Memory* memory,
                                uint32_t top, uint32_t itop, uint32_t max_cycles) {
    m_state.top = top;
    m_state.itop = itop;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    run(vu_code, code_size, vu_data, data_size, gs, memory, max_cycles);
}

inline void FastVU1Interpreter::exec_lower_fast(const DecodedPair& decoded, uint8_t* vu_data, uint32_t data_size) {
    constexpr uint32_t kPcMask = 0x3FFFu;
    const uint32_t data_mask = data_size - 1u;
    switch (decoded.lower_kind) {
    case LowerNop:
    case LowerWaitq:
    case LowerWaitp:
        return;
    case LowerLq: {
        const uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(m_state.vi[decoded.l_fs] + decoded.l_imm)) * 16u) & data_mask;
        if (__builtin_expect(addr + 16u <= data_size, 1)) {
            if (__builtin_expect(decoded.l_dest == 0xFu, 1)) {
                std::memcpy(m_state.vf[decoded.l_ft], vu_data + addr, 16u);
            } else {
                float tmp[4];
                std::memcpy(tmp, vu_data + addr, 16u);
                apply_dest(m_state.vf[decoded.l_ft], tmp, decoded.l_dest);
            }
        }
        return;
    }
    case LowerSq: {
        const uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(m_state.vi[decoded.l_ft] + decoded.l_imm)) * 16u) & data_mask;
        if (__builtin_expect(addr + 16u <= data_size, 1)) {
            if (__builtin_expect(!m_xgkick.active && decoded.l_dest == 0xFu, 1)) {
                std::memcpy(vu_data + addr, m_state.vf[decoded.l_fs], 16u);
            } else {
                uint32_t words[4];
                std::memcpy(words, m_state.vf[decoded.l_fs], 16u);
                write_or_queue_store(addr, words, decoded.l_dest);
            }
        }
        return;
    }
    case LowerIaddiu:
        if (decoded.l_ft != 0u)
            m_state.vi[decoded.l_ft] = static_cast<int16_t>(m_state.vi[decoded.l_fs] + decoded.l_imm);
        return;
    case LowerIsubiu:
        if (decoded.l_ft != 0u)
            m_state.vi[decoded.l_ft] = static_cast<int16_t>(m_state.vi[decoded.l_fs] - decoded.l_imm);
        return;
    case LowerIand:
        if (decoded.l_fd != 0u)
            m_state.vi[decoded.l_fd] = static_cast<int16_t>(m_state.vi[decoded.l_fs] & m_state.vi[decoded.l_ft]);
        return;
    case LowerIor:
        if (decoded.l_fd != 0u)
            m_state.vi[decoded.l_fd] = static_cast<int16_t>(m_state.vi[decoded.l_fs] | m_state.vi[decoded.l_ft]);
        return;
    case LowerIadd:
        if (decoded.l_fd != 0u)
            m_state.vi[decoded.l_fd] = static_cast<int16_t>(m_state.vi[decoded.l_fs] + m_state.vi[decoded.l_ft]);
        return;
    case LowerIsub:
        if (decoded.l_fd != 0u)
            m_state.vi[decoded.l_fd] = static_cast<int16_t>(m_state.vi[decoded.l_fs] - m_state.vi[decoded.l_ft]);
        return;
    case LowerIaddi:
        if (decoded.l_ft != 0u)
            m_state.vi[decoded.l_ft] = static_cast<int16_t>(m_state.vi[decoded.l_fs] + decoded.l_imm);
        return;
    case LowerIsw: {
        const uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(m_state.vi[decoded.l_fs] + decoded.l_imm)) * 16u) & data_mask;
        if (__builtin_expect(addr + 16u <= data_size, 1)) {
            const uint32_t val = static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[decoded.l_ft] & 0xFFFF));
            const uint32_t words[4] = {val, val, val, val};
            write_or_queue_store(addr, words, decoded.l_dest);
        }
        return;
    }
    case LowerIlw: {
        const uint32_t addr = (static_cast<uint32_t>(static_cast<int32_t>(m_state.vi[decoded.l_fs] + decoded.l_imm)) * 16u) & data_mask;
        if (__builtin_expect(addr + 16u <= data_size, 1)) {
            const uint8_t d = decoded.l_dest;
            const int comp = (d & 0x8u) ? 0 : (d & 0x4u) ? 1 : (d & 0x2u) ? 2 : 3;
            uint32_t v = 0u;
            std::memcpy(&v, vu_data + addr + comp * 4, 4u);
            if (decoded.l_ft != 0u)
                m_state.vi[decoded.l_ft] = static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFFu));
        }
        return;
    }
    case LowerLqi: {
        const uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[decoded.l_fs])) * 16u) & data_mask;
        if (__builtin_expect(addr + 16u <= data_size, 1)) {
            if (decoded.l_dest == 0xFu) {
                std::memcpy(m_state.vf[decoded.l_ft], vu_data + addr, 16u);
            } else {
                float tmp[4];
                std::memcpy(tmp, vu_data + addr, 16u);
                apply_dest(m_state.vf[decoded.l_ft], tmp, decoded.l_dest);
            }
        }
        if (decoded.l_fs != 0u) m_state.vi[decoded.l_fs] = static_cast<int16_t>(m_state.vi[decoded.l_fs] + 1);
        return;
    }
    case LowerSqi: {
        const uint32_t addr = (static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[decoded.l_ft])) * 16u) & data_mask;
        if (__builtin_expect(addr + 16u <= data_size, 1)) {
            if (__builtin_expect(!m_xgkick.active && decoded.l_dest == 0xFu, 1)) {
                std::memcpy(vu_data + addr, m_state.vf[decoded.l_fs], 16u);
            } else {
                uint32_t words[4];
                std::memcpy(words, m_state.vf[decoded.l_fs], 16u);
                write_or_queue_store(addr, words, decoded.l_dest);
            }
        }
        if (decoded.l_ft != 0u) m_state.vi[decoded.l_ft] = static_cast<int16_t>(m_state.vi[decoded.l_ft] + 1);
        return;
    }
    case LowerFcget:
        if (decoded.l_ft != 0u) m_state.vi[decoded.l_ft] = static_cast<int32_t>(m_state.clip & 0x0FFFu);
        return;
    case LowerMtir: {
        uint32_t fval = 0u;
        std::memcpy(&fval, &m_state.vf[decoded.l_fs][decoded.l_fd], 4u);
        if (decoded.l_ft != 0u)
            m_state.vi[decoded.l_ft] = static_cast<int32_t>(static_cast<int16_t>(fval & 0xFFFFu));
        return;
    }
    case LowerMfir: {
        const int32_t val = static_cast<int32_t>(static_cast<int16_t>(m_state.vi[decoded.l_fs] & 0xFFFF));
        float v = 0.0f;
        std::memcpy(&v, &val, 4u);
        const float tmp[4] = {v, v, v, v};
        apply_dest(m_state.vf[decoded.l_ft], tmp, decoded.l_dest);
        return;
    }
    case LowerMove: {
        if (decoded.l_dest == 0xFu) {
            std::memcpy(m_state.vf[decoded.l_ft], m_state.vf[decoded.l_fs], 16u);
        } else {
            float tmp[4];
            std::memcpy(tmp, m_state.vf[decoded.l_fs], 16u);
            apply_dest(m_state.vf[decoded.l_ft], tmp, decoded.l_dest);
        }
        return;
    }
    case LowerMr32: {
        const float* s = m_state.vf[decoded.l_fs];
        const float tmp[4] = {s[1], s[2], s[3], s[0]};
        apply_dest(m_state.vf[decoded.l_ft], tmp, decoded.l_dest);
        return;
    }
    case LowerIbne:
        if (static_cast<int16_t>(read_branch_vi(decoded.l_fs)) != static_cast<int16_t>(read_branch_vi(decoded.l_ft))) {
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(decoded.l_imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    case LowerIbeq:
        if (static_cast<int16_t>(read_branch_vi(decoded.l_fs)) == static_cast<int16_t>(read_branch_vi(decoded.l_ft))) {
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(decoded.l_imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    case LowerIbgtz:
        if (static_cast<int16_t>(read_branch_vi(decoded.l_fs)) > 0) {
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(decoded.l_imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    case LowerIbltz:
        if (static_cast<int16_t>(read_branch_vi(decoded.l_fs)) < 0) {
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(decoded.l_imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    case LowerIblez:
        if (static_cast<int16_t>(read_branch_vi(decoded.l_fs)) <= 0) {
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(decoded.l_imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    case LowerIbgez:
        if (static_cast<int16_t>(read_branch_vi(decoded.l_fs)) >= 0) {
            m_state.branchPending = true;
            m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(decoded.l_imm * 8)) & kPcMask;
            m_state.branchDelay = 1u;
        }
        return;
    case LowerB:
        m_state.branchPending = true;
        m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(decoded.l_imm * 8)) & kPcMask;
        m_state.branchDelay = 1u;
        return;
    case LowerBal:
        if (decoded.l_ft != 0u) m_state.vi[decoded.l_ft] = static_cast<int32_t>((m_state.pc + 16u) / 8u);
        m_state.branchPending = true;
        m_state.branchTarget = (m_state.pc + 8u + static_cast<uint32_t>(decoded.l_imm * 8)) & kPcMask;
        m_state.branchDelay = 1u;
        return;
    case LowerJr:
        m_state.branchPending = true;
        m_state.branchTarget = (static_cast<uint32_t>(static_cast<uint16_t>(read_branch_vi(decoded.l_fs))) * 8u) & kPcMask;
        m_state.branchDelay = 1u;
        return;
    case LowerJalr: {
        const uint32_t target =
            (static_cast<uint32_t>(static_cast<uint16_t>(read_branch_vi(decoded.l_fs))) * 8u) & kPcMask;
        if (decoded.l_ft != 0u) m_state.vi[decoded.l_ft] = static_cast<int32_t>((m_state.pc + 16u) / 8u);
        m_state.branchPending = true;
        m_state.branchTarget = target;
        m_state.branchDelay = 1u;
        return;
    }
    case LowerDiv: {
        const float num = normalize_operand(m_state.vf[decoded.l_fs][decoded.l_fd & 3u]);
        const float den = normalize_operand(m_state.vf[decoded.l_ft][(decoded.l_fd >> 2) & 3u]);
        uint32_t status_di = 0u;
        float result = 0.0f;
        if (__builtin_expect(den == 0.0f, 0)) {
            status_di = num == 0.0f ? 0x10u : 0x20u;
            result = std::signbit(num) != std::signbit(den)
                         ? -std::numeric_limits<float>::max()
                         : std::numeric_limits<float>::max();
        } else {
            result = num / den;
        }
        uint32_t ignored = 0u;
        result = normalize_result(result, ignored);
        queue_q(result, 7u, status_di);
        return;
    }
    case LowerXtop:
        if (decoded.l_ft != 0u) m_state.vi[decoded.l_ft] = static_cast<int32_t>(m_state.top & 0x3FFu);
        return;
    case LowerXitop:
        if (decoded.l_ft != 0u) m_state.vi[decoded.l_ft] = static_cast<int32_t>(m_state.itop & 0x3FFu);
        return;
    case LowerXgkick:
        start_xgkick(static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[decoded.l_fs])));
        return;
    default:
        exec_lower(decoded.lower, vu_data, data_size);
        return;
    }
}

void FastVU1Interpreter::jit_upper_slow(FastVU1Interpreter* self, uint32_t raw_upper) {
    self->exec_upper_impl<false>(raw_upper);
    self->m_state.vf[0][0] = 0.0f;
    self->m_state.vf[0][1] = 0.0f;
    self->m_state.vf[0][2] = 0.0f;
    self->m_state.vf[0][3] = 1.0f;
}

void FastVU1Interpreter::jit_clip(FastVU1Interpreter* self, uint32_t raw_upper, uint64_t cycle) {
    self->m_cycle = cycle;
    if (cycle >= self->m_next_commit_cycle) {
        self->commit_ready_pipelines();
    }
    self->exec_upper_impl<false>(raw_upper);
}

uint64_t FastVU1Interpreter::jit_div(FastVU1Interpreter* self, uint32_t raw_lower, uint64_t cycle) {
    if (self->m_fdiv_valid && self->m_fdiv.ready_cycle > cycle) {
        cycle = self->m_fdiv.ready_cycle;
    }
    self->m_cycle = cycle;
    if (cycle >= self->m_next_commit_cycle) {
        self->commit_ready_pipelines();
    }
    const uint8_t vf_s = vu_fs(raw_lower);
    const uint8_t vf_t = vu_ft(raw_lower);
    const uint32_t fsf = (raw_lower >> 21) & 3u;
    const uint32_t ftf = (raw_lower >> 23) & 3u;
    const float num = normalize_operand(self->m_state.vf[vf_s][fsf]);
    const float den = normalize_operand(self->m_state.vf[vf_t][ftf]);
    uint32_t status_di = 0u;
    float result = 0.0f;
    if (__builtin_expect(den == 0.0f, 0)) {
        status_di = (num == 0.0f) ? 0x10u : 0x20u;
        result = std::signbit(num) != std::signbit(den)
                     ? -std::numeric_limits<float>::max()
                     : std::numeric_limits<float>::max();
    } else {
        result = num / den;
    }
    uint32_t ignored = 0u;
    result = normalize_result(result, ignored);
    self->queue_q(result, 7u, status_di);
    return cycle;
}

uint64_t FastVU1Interpreter::jit_waitq(FastVU1Interpreter* self, uint64_t cycle) {
    if (self->m_fdiv_valid && self->m_fdiv.ready_cycle > cycle) {
        cycle = self->m_fdiv.ready_cycle;
    }
    self->m_cycle = cycle;
    if (cycle >= self->m_next_commit_cycle) {
        self->commit_ready_pipelines();
    }
    return cycle;
}

uint64_t FastVU1Interpreter::jit_waitp(FastVU1Interpreter* self, uint64_t cycle) {
    if (self->m_efu_resource_ready > cycle) {
        cycle = self->m_efu_resource_ready;
    }
    uint32_t m = self->m_efu_mask;
    while (m) {
        const uint32_t idx = static_cast<uint32_t>(__builtin_ctz(m));
        m &= m - 1u;
        if (self->m_efu[idx].ready_cycle > cycle) {
            cycle = self->m_efu[idx].ready_cycle;
        }
    }
    self->m_cycle = cycle;
    if (cycle >= self->m_next_commit_cycle) {
        self->commit_ready_pipelines();
    }
    return cycle;
}

uint64_t FastVU1Interpreter::jit_stall_efu(FastVU1Interpreter* self, uint64_t cycle) {
    if (self->m_efu_resource_ready > cycle) {
        cycle = self->m_efu_resource_ready;
    }
    self->m_cycle = cycle;
    if (cycle >= self->m_next_commit_cycle) {
        self->commit_ready_pipelines();
    }
    return cycle;
}

uint64_t FastVU1Interpreter::jit_lower_slow(FastVU1Interpreter* self, uint32_t raw_lower, uint64_t cycle) {
    // Handle FDIV/EFU resource stalls.
    const uint8_t op_hi = static_cast<uint8_t>((raw_lower >> 25) & 0x7Fu);
    if (op_hi == 0x40u && (raw_lower & 0x3Cu) == 0x3Cu) {
        const uint8_t funct2 = static_cast<uint8_t>((raw_lower & 0x3u) | ((raw_lower >> 4) & 0x7Cu));
        if ((funct2 == 0x38u || funct2 == 0x39u || funct2 == 0x3Au) &&
            self->m_fdiv_valid && self->m_fdiv.ready_cycle > cycle) {
            cycle = self->m_fdiv.ready_cycle;
        } else if (funct2 == 0x7Bu) {
            if (self->m_efu_resource_ready > cycle) {
                cycle = self->m_efu_resource_ready;
            }
            uint32_t m = self->m_efu_mask;
            while (m) {
                const uint32_t idx = static_cast<uint32_t>(__builtin_ctz(m));
                m &= m - 1u;
                if (self->m_efu[idx].ready_cycle > cycle) {
                    cycle = self->m_efu[idx].ready_cycle;
                }
            }
        } else if (funct2 >= 0x70u && funct2 <= 0x7Eu && funct2 != 0x77u) {
            if (self->m_efu_resource_ready > cycle) {
                cycle = self->m_efu_resource_ready;
            }
        }
    }
    self->m_cycle = cycle;
    if (cycle >= self->m_next_commit_cycle) {
        self->commit_ready_pipelines();
    }
    self->exec_lower(raw_lower, self->m_active_vu_data, self->m_active_vu_data_size);
    self->m_state.vf[0][0] = 0.0f;
    self->m_state.vf[0][1] = 0.0f;
    self->m_state.vf[0][2] = 0.0f;
    self->m_state.vf[0][3] = 1.0f;
    self->m_state.vi[0] = 0;
    return cycle;
}

void FastVU1Interpreter::jit_commit_if_ready(FastVU1Interpreter* self, uint64_t cycle) {
    self->m_cycle = cycle;
    if (cycle >= self->m_next_commit_cycle) {
        self->commit_ready_pipelines();
    }
}

void FastVU1Interpreter::jit_xgkick(FastVU1Interpreter* self, uint32_t qword_address, uint64_t cycle) {
    self->m_cycle = cycle;
    if (cycle >= self->m_next_commit_cycle) {
        self->commit_ready_pipelines();
    }
    self->start_xgkick(qword_address);
}

void FastVU1Interpreter::jit_record_branch_vi(FastVU1Interpreter* self, uint8_t reg, int32_t old_val) {
    self->record_vi_write_for_branch(reg, old_val);
}

void FastVU1Interpreter::run(uint8_t* vu_code, uint32_t code_size,
                             uint8_t* vu_data, uint32_t data_size,
                             GS& gs, PS2Memory* memory, uint32_t max_cycles) {
    m_active_vu_data = vu_data;
    m_active_vu_data_size = data_size;
    m_active_gs = &gs;
    m_active_memory = memory;

    scan_code_flag_usage(vu_code, code_size, memory);
    const bool no_flags = !m_code_reads_mac_or_status;
    DecodedPair* const cache = m_decoded_cache.data();
    const bool use_cache = (code_size <= kMaxDecodedPairs * 8u);
    const bool jit_ok = no_flags && m_jit != nullptr && m_jit->available() &&
                        use_cache && data_size >= 16u && ((data_size & (data_size - 1u)) == 0u);
    const uint64_t jit_gen =
        (memory != nullptr && vu_code == memory->getVU1Code()) ? memory->getVU1CodeGeneration() : UINT64_MAX;
    const uint32_t data_mask = data_size - 1u;

    const uint32_t saved_mxcsr = _mm_getcsr();
    // RZ (round toward zero, 0x6000) always; FTZ (0x8000) + DAZ (0x0040) when not tracking FMAC flags.
    const uint32_t vu_mxcsr = (saved_mxcsr & ~0x6000u) | 0x6000u | (no_flags ? 0x8040u : 0x0000u);
    m_saved_mxcsr = saved_mxcsr;
    m_active_mxcsr = vu_mxcsr;
    m_mxcsr_active = true;
    _mm_setcsr(vu_mxcsr);

    const uint64_t budget_end = m_cycle + max_cycles;
    bool program_ended = false;
    const VU1BlockJit::CompiledBlock* pending_chain_from = nullptr;
    uint32_t pending_chain_to_pc = 0u;

    while (m_cycle < budget_end && !m_stop_requested) {
        if (__builtin_expect(m_cycle >= m_next_commit_cycle, 0))
            commit_ready_pipelines();

        const uint32_t pc = m_state.pc;
        if (__builtin_expect(pc + 8u > code_size, 0)) break;

        if (__builtin_expect(jit_ok && !m_state.branchPending &&
                             !m_state.ebit && !m_state.haltAfterDelaySlot, 1)) {
            const VU1BlockJit::CompiledBlock* blk = m_jit->fast_get_or_compile(pc, vu_code, code_size, jit_gen);
            if (__builtin_expect(pending_chain_from != nullptr, 0)) {
                if (pc == pending_chain_to_pc && blk != nullptr) {
                    m_jit->try_chain(pending_chain_from, pc, blk, jit_gen);
                }
                pending_chain_from = nullptr;
            }
            const bool xgkick_safe =
                !m_xgkick.active ||
                (blk != nullptr && !blk->writes_vu_data && !blk->ends_with_xgkick && m_store_mask == 0u);
            if (__builtin_expect(blk != nullptr && xgkick_safe &&
                                 (!m_vi_branch_backup_valid || !blk->starts_with_branch), 1)) {
                bool entry_hazard = false;
                if (__builtin_expect(m_cycle < m_max_ready_cycle, 0)) {
                    if (__builtin_expect(blk->entry_overflow, 0)) {
                        uint32_t vf_mask = blk->entry_vf_read_mask;
                        while (vf_mask) {
                            const uint32_t r = static_cast<uint32_t>(__builtin_ctz(vf_mask));
                            vf_mask &= vf_mask - 1u;
                            if (m_vf_ready_max[r] > m_cycle) {
                                entry_hazard = true;
                                break;
                            }
                        }
                        if (!entry_hazard) {
                            uint32_t vi_mask = blk->entry_vi_read_mask;
                            while (vi_mask) {
                                const uint32_t r = static_cast<uint32_t>(__builtin_ctz(vi_mask));
                                vi_mask &= vi_mask - 1u;
                                if (m_vi_ready[r] > m_cycle) {
                                    entry_hazard = true;
                                    break;
                                }
                            }
                        }
                    } else {
                        // Resolve exact cycle-0 stalls in place so JIT enters immediately.
                        uint64_t stall_c0 = m_cycle;
                        for (uint32_t i = 0u; i < blk->entry_vf_count; ++i) {
                            const auto& er = blk->entry_vf[i];
                            if (er.cycle != 0u) break;
                            if (m_vf_ready_max[er.reg] > stall_c0) {
                                const auto& rr = m_vf_ready[er.reg];
                                if ((er.lanes & 0x8u) && rr[0] > stall_c0) stall_c0 = rr[0];
                                if ((er.lanes & 0x4u) && rr[1] > stall_c0) stall_c0 = rr[1];
                                if ((er.lanes & 0x2u) && rr[2] > stall_c0) stall_c0 = rr[2];
                                if ((er.lanes & 0x1u) && rr[3] > stall_c0) stall_c0 = rr[3];
                            }
                        }
                        for (uint32_t i = 0u; i < blk->entry_vi_count; ++i) {
                            const auto& er = blk->entry_vi[i];
                            if (er.cycle != 0u) break;
                            if (m_vi_ready[er.reg] > stall_c0) stall_c0 = m_vi_ready[er.reg];
                        }
                        if (__builtin_expect(stall_c0 > m_cycle, 0)) {
                            if (stall_c0 >= budget_end) {
                                advance_to(budget_end);
                                break;
                            }
                            advance_to(stall_c0);
                        }
                        if (__builtin_expect(m_cycle < m_max_ready_cycle, 0)) {
                            const uint64_t cyc = m_cycle;
                            for (uint32_t i = 0u; i < blk->entry_vf_count; ++i) {
                                const auto& er = blk->entry_vf[i];
                                if (er.cycle == 0u) continue;
                                const uint64_t rc = cyc + er.cycle;
                                if (m_vf_ready_max[er.reg] > rc) {
                                    const auto& rr = m_vf_ready[er.reg];
                                    if (((er.lanes & 0x8u) && rr[0] > rc) ||
                                        ((er.lanes & 0x4u) && rr[1] > rc) ||
                                        ((er.lanes & 0x2u) && rr[2] > rc) ||
                                        ((er.lanes & 0x1u) && rr[3] > rc)) {
                                        entry_hazard = true;
                                        break;
                                    }
                                }
                            }
                            if (!entry_hazard) {
                                for (uint32_t i = 0u; i < blk->entry_vi_count; ++i) {
                                    const auto& er = blk->entry_vi[i];
                                    if (er.cycle == 0u) continue;
                                    if (m_vi_ready[er.reg] > cyc + er.cycle) {
                                        entry_hazard = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if (__builtin_expect(!entry_hazard, 1)) {
                    m_vi_branch_backup_valid = false;
                    m_last_jit_block = blk;
                    const bool pre_xgkick_active = m_xgkick.active;
                    const uint64_t pre_cycle = m_cycle;
                    m_cycle = blk->fn(this, &m_state, vu_data, data_mask, pre_cycle, budget_end);
                    const VU1BlockJit::CompiledBlock* exited_blk =
                        static_cast<const VU1BlockJit::CompiledBlock*>(m_last_jit_block);
                    if (__builtin_expect(m_xgkick.active, 0)) {
                        if (exited_blk->ends_with_xgkick) {
                            progress_xgkick_cycles(1u);
                        } else if (m_cycle > pre_cycle) {
                            progress_xgkick_cycles(m_cycle - pre_cycle);
                        }
                    }
                    if (__builtin_expect(!pre_xgkick_active && exited_blk->can_chain_out &&
                                         !m_xgkick.active && !m_vi_branch_backup_valid &&
                                         jit_gen != UINT64_MAX && m_cycle < budget_end &&
                                         m_cycle < m_next_commit_cycle, 0)) {
                        pending_chain_from = exited_blk;
                        pending_chain_to_pc = m_state.pc;
                    }
                    for (uint32_t i = 0u; i < exited_blk->exit_vf_count; ++i) {
                        const auto& w = exited_blk->exit_vf[i];
                        if (w.latency > w.cycles_before_end) {
                            const uint64_t ready = m_cycle + (w.latency - w.cycles_before_end);
                            auto& rr = m_vf_ready[w.reg];
                            if (w.lanes & 0x8u) rr[0] = ready;
                            if (w.lanes & 0x4u) rr[1] = ready;
                            if (w.lanes & 0x2u) rr[2] = ready;
                            if (w.lanes & 0x1u) rr[3] = ready;
                            if (ready > m_vf_ready_max[w.reg]) m_vf_ready_max[w.reg] = ready;
                            if (ready > m_max_ready_cycle) m_max_ready_cycle = ready;
                        }
                    }
                    for (uint32_t i = 0u; i < exited_blk->exit_vi_count; ++i) {
                        const auto& w = exited_blk->exit_vi[i];
                        if (w.latency > w.cycles_before_end) {
                            const uint64_t ready = m_cycle + (w.latency - w.cycles_before_end);
                            m_vi_ready[w.reg] = ready;
                            if (ready > m_max_ready_cycle) m_max_ready_cycle = ready;
                        }
                    }
                    continue;
                }
            }
        } else {
            pending_chain_from = nullptr;
        }

        uint64_t raw = 0u;
        std::memcpy(&raw, vu_code + pc, 8u);

        DecodedPair unaligned_decoded{};
        const DecodedPair* decoded_ptr = nullptr;
        if (__builtin_expect(use_cache && ((pc & 7u) == 0u), 1)) {
            DecodedPair& slot = cache[pc >> 3];
            if (__builtin_expect(slot.raw != raw, 0)) {
                slot = decode_pair(raw);
            }
            decoded_ptr = &slot;
        } else {
            unaligned_decoded = decode_pair(raw);
            decoded_ptr = &unaligned_decoded;
        }
        const DecodedPair& decoded = *decoded_ptr;

        // Unrolled zero-stall fast check: >99.8% of pairs do not stall.
        if (m_cycle < m_max_ready_cycle || decoded.has_resource_stall) {
            bool might_stall = decoded.has_resource_stall;
            if (!might_stall) {
                const uint64_t cyc = m_cycle;
                const uint32_t nvf = decoded.vf_read_count;
                if (nvf > 0u) {
                    if (__builtin_expect(m_vf_ready_max[decoded.vf_read[0].reg] > cyc, 0)) {
                        might_stall = true;
                    } else if (nvf > 1u) {
                        if (__builtin_expect(m_vf_ready_max[decoded.vf_read[1].reg] > cyc, 0)) {
                            might_stall = true;
                        } else if (nvf > 2u) {
                            for (uint32_t i = 2u; i < nvf; ++i) {
                                if (__builtin_expect(m_vf_ready_max[decoded.vf_read[i].reg] > cyc, 0)) {
                                    might_stall = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (!might_stall && decoded.vi_read_count > 0u) {
                    if (__builtin_expect(m_vi_ready[decoded.vi_read[0]] > cyc, 0)) {
                        might_stall = true;
                    } else if (decoded.vi_read_count > 1u &&
                               __builtin_expect(m_vi_ready[decoded.vi_read[1]] > cyc, 0)) {
                        might_stall = true;
                    }
                }
            }
            if (__builtin_expect(might_stall, 0)) {
                uint64_t ready_cycle = calculate_pair_ready_cycle(decoded);
                while (__builtin_expect(ready_cycle > m_cycle, 0)) {
                    if (ready_cycle >= budget_end) {
                        advance_to(budget_end);
                        break;
                    }
                    advance_to(ready_cycle);
                    ready_cycle = calculate_pair_ready_cycle(decoded);
                }
                if (__builtin_expect(m_cycle >= budget_end, 0)) break;
            }
        }

        if (__builtin_expect(decoded.ctrl_flags == 0u, 1)) {
            if (!decoded.upper_is_nop) {
                if (__builtin_expect(no_flags, 1)) {
                    exec_upper_impl<false>(decoded.upper);
                } else {
                    exec_upper_impl<true>(decoded.upper);
                }
            }
            if (!decoded.lower_is_nop) {
                exec_lower_fast(decoded, vu_data, data_size);
            }
            m_vi_branch_backup_valid = false;
        } else {
            if (__builtin_expect((decoded.ctrl_flags & kCtrlReserved) != 0u, 0)) {
                report_reserved(decoded.reserved_upper,
                                decoded.reserved_upper ? decoded.upper : decoded.lower);
                break;
            }

            const uint8_t written_vi = decoded.vi_write_reg;
            const bool delay_vi = (decoded.ctrl_flags & kCtrlDelayBranchVi) != 0u;
            const int32_t old_vi = delay_vi ? m_state.vi[written_vi] : 0;

            if (decoded.i_bit) {
                if (!decoded.upper_is_nop) {
                    if (__builtin_expect(no_flags, 1)) exec_upper_impl<false>(decoded.upper);
                    else exec_upper_impl<true>(decoded.upper);
                }
                float immediate = 0.0f;
                std::memcpy(&immediate, &decoded.lower, sizeof(immediate));
                m_state.i = normalize_operand(immediate);
            } else if (__builtin_expect(decoded.upper_vf_shadow_reg != 0u, 0)) {
                const uint8_t shadow = decoded.upper_vf_shadow_reg;
                float old_vf[4];
                float upper_vf[4];
                std::memcpy(old_vf, m_state.vf[shadow], 16u);
                if (!decoded.upper_is_nop) {
                    if (__builtin_expect(no_flags, 1)) exec_upper_impl<false>(decoded.upper);
                    else exec_upper_impl<true>(decoded.upper);
                }
                std::memcpy(upper_vf, m_state.vf[shadow], 16u);
                std::memcpy(m_state.vf[shadow], old_vf, 16u);
                if (!decoded.lower_is_nop) exec_lower_fast(decoded, vu_data, data_size);
                std::memcpy(m_state.vf[shadow], upper_vf, 16u);
            } else {
                if (!decoded.upper_is_nop) {
                    if (__builtin_expect(no_flags, 1)) exec_upper_impl<false>(decoded.upper);
                    else exec_upper_impl<true>(decoded.upper);
                    if (decoded.ctrl_flags & kCtrlWritesVf0) {
                        m_state.vf[0][0] = 0.0f;
                        m_state.vf[0][1] = 0.0f;
                        m_state.vf[0][2] = 0.0f;
                        m_state.vf[0][3] = 1.0f;
                    }
                }
                if (!decoded.lower_is_nop) {
                    exec_lower_fast(decoded, vu_data, data_size);
                }
            }

            m_vi_branch_backup_valid = false;
            if (delay_vi) record_vi_write_for_branch(written_vi, old_vi);

            if (decoded.ctrl_flags & kCtrlWritesVf0) {
                m_state.vf[0][0] = 0.0f;
                m_state.vf[0][1] = 0.0f;
                m_state.vf[0][2] = 0.0f;
                m_state.vf[0][3] = 1.0f;
            }
        }

        // Inlined mark_pair_writes
        if (decoded.has_latency_write) {
            const uint64_t cyc = m_cycle;
            if (decoded.lower_vf_write.reg != 0u) {
                const uint8_t reg = decoded.lower_vf_write.reg;
                const uint64_t ready = cyc + decoded.lower_vf_latency;
                auto& reg_ready = m_vf_ready[reg];
                const uint8_t lanes = decoded.lower_vf_write.lanes;
                if (__builtin_expect(lanes == 0xFu, 1)) {
                    reg_ready[0] = ready;
                    reg_ready[1] = ready;
                    reg_ready[2] = ready;
                    reg_ready[3] = ready;
                } else {
                    if (lanes & 0x8u) reg_ready[0] = ready;
                    if (lanes & 0x4u) reg_ready[1] = ready;
                    if (lanes & 0x2u) reg_ready[2] = ready;
                    if (lanes & 0x1u) reg_ready[3] = ready;
                }
                if (ready > m_vf_ready_max[reg]) m_vf_ready_max[reg] = ready;
                if (ready > m_max_ready_cycle) m_max_ready_cycle = ready;
            }
            if (decoded.upper_vf_write.reg != 0u) {
                const uint8_t reg = decoded.upper_vf_write.reg;
                const uint64_t ready = cyc + decoded.upper_vf_latency;
                auto& reg_ready = m_vf_ready[reg];
                const uint8_t lanes = decoded.upper_vf_write.lanes;
                if (__builtin_expect(lanes == 0xFu, 1)) {
                    reg_ready[0] = ready;
                    reg_ready[1] = ready;
                    reg_ready[2] = ready;
                    reg_ready[3] = ready;
                } else {
                    if (lanes & 0x8u) reg_ready[0] = ready;
                    if (lanes & 0x4u) reg_ready[1] = ready;
                    if (lanes & 0x2u) reg_ready[2] = ready;
                    if (lanes & 0x1u) reg_ready[3] = ready;
                }
                if (ready > m_vf_ready_max[reg]) m_vf_ready_max[reg] = ready;
                if (ready > m_max_ready_cycle) m_max_ready_cycle = ready;
            }
            if (__builtin_expect(decoded.vi_write_reg != 0u && decoded.vi_write_latency > 1u, 0)) {
                const uint64_t ready = cyc + decoded.vi_write_latency;
                m_vi_ready[decoded.vi_write_reg] = ready;
                if (ready > m_max_ready_cycle) m_max_ready_cycle = ready;
            }
        }

        uint32_t next_pc = pc + 8u;
        if (__builtin_expect(next_pc >= code_size, 0)) next_pc = 0u;
        m_state.pc = next_pc;

        if (__builtin_expect(m_state.branchPending, 0)) {
            if (m_state.branchDelay == 0u) {
                m_state.pc = m_state.branchTarget & 0x3FFFu;
                m_state.branchPending = false;
            } else {
                --m_state.branchDelay;
            }
        }

        if (__builtin_expect((decoded.ctrl_flags & (kCtrlEBit | kCtrlDBit | kCtrlTBit)) != 0u ||
                             m_state.ebit || m_state.haltAfterDelaySlot, 0)) {
            const bool d_halt = decoded.d_bit && m_state.dBitEnabled;
            const bool t_halt = decoded.t_bit && m_state.tBitEnabled;
            const bool halt_bit = d_halt || t_halt;
            const bool halt_branch = halt_bit && decoded.lower_pipeline == PipelineBranch;

            if (m_state.haltAfterDelaySlot) {
                m_state.stoppedByD = m_pending_halt_d;
                m_state.stoppedByT = m_pending_halt_t;
                program_ended = true;
            } else if (m_state.ebit) {
                program_ended = true;
            } else if (halt_bit && !halt_branch) {
                m_state.stoppedByD = d_halt;
                m_state.stoppedByT = t_halt;
                program_ended = true;
            } else if (decoded.e_bit) {
                m_state.ebit = true;
            } else if (halt_branch) {
                m_state.haltAfterDelaySlot = true;
                m_pending_halt_d = d_halt;
                m_pending_halt_t = t_halt;
            }
        }

        ++m_cycle;
        if (__builtin_expect(m_cycle >= m_next_commit_cycle, 0))
            commit_ready_pipelines();
        if (__builtin_expect(m_xgkick.active, 0))
            progress_xgkick();
        if (__builtin_expect(program_ended, 0)) break;
    }

    if (program_ended) {
        flush_pipelines();
        m_state.ebit = false;
        m_state.haltAfterDelaySlot = false;
        m_pending_halt_d = false;
        m_pending_halt_t = false;
    }
    m_state.cycles = m_cycle;
    m_mxcsr_active = false;
    _mm_setcsr(saved_mxcsr);
}

void install_fast_vu1_override(PS2Runtime& runtime) {
    auto fast_vu1 = std::make_shared<FastVU1Interpreter>();
    PS2Memory& memory = runtime.memory();

    memory.setVu1MscalCallback([&runtime, fast_vu1](uint32_t start_pc, uint32_t top, uint32_t itop) {
        R5900Context* cpu_ctx = runtime.eeScheduler().currentContext();
        if (!cpu_ctx) cpu_ctx = &runtime.cpu();
        fast_vu1->state().dBitEnabled = (cpu_ctx->vu0_fbrst & (1u << 10)) != 0u;
        fast_vu1->state().tBitEnabled = (cpu_ctx->vu0_fbrst & (1u << 11)) != 0u;
        fast_vu1->execute(runtime.memory().getVU1Code(), PS2_VU1_CODE_SIZE,
                          runtime.memory().getVU1Data(), PS2_VU1_DATA_SIZE,
                          runtime.gs(), &runtime.memory(), start_pc, top, itop, 65536u);
        cpu_ctx->vu0_vpu_stat =
            (cpu_ctx->vu0_vpu_stat & ~0x0600u) |
            (fast_vu1->state().stoppedByD ? 0x0200u : 0u) |
            (fast_vu1->state().stoppedByT ? 0x0400u : 0u);
    });

    memory.setVu1MscntCallback([&runtime, fast_vu1](uint32_t top, uint32_t itop) {
        R5900Context* cpu_ctx = runtime.eeScheduler().currentContext();
        if (!cpu_ctx) cpu_ctx = &runtime.cpu();
        fast_vu1->state().dBitEnabled = (cpu_ctx->vu0_fbrst & (1u << 10)) != 0u;
        fast_vu1->state().tBitEnabled = (cpu_ctx->vu0_fbrst & (1u << 11)) != 0u;
        fast_vu1->resume(runtime.memory().getVU1Code(), PS2_VU1_CODE_SIZE,
                         runtime.memory().getVU1Data(), PS2_VU1_DATA_SIZE,
                         runtime.gs(), &runtime.memory(), top, itop, 65536u);
        cpu_ctx->vu0_vpu_stat =
            (cpu_ctx->vu0_vpu_stat & ~0x0600u) |
            (fast_vu1->state().stoppedByD ? 0x0200u : 0u) |
            (fast_vu1->state().stoppedByT ? 0x0400u : 0u);
    });
}

}  // namespace atv2::runtime
