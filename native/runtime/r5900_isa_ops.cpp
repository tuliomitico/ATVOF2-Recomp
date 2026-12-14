#include "r5900_isa_ops.hpp"

#include <bit>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <limits>

namespace atv2::isa {

namespace {

inline uint64_t sext32(uint32_t v) {
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
}

inline float bits_to_f32(uint32_t b) {
    return std::bit_cast<float>(b);
}

inline uint32_t f32_to_bits(float f) {
    return std::bit_cast<uint32_t>(f);
}

inline bool is_nan_bits(uint32_t bits) {
    return (bits & 0x7FFFFFFFU) > 0x7F800000U;
}

inline uint32_t mips_propagate_nan_1(uint32_t a_bits) {
    // Legacy MIPS (NAN2008=0): bit 22 == 1 is sNaN, bit 22 == 0 is qNaN.
    if ((a_bits & 0x00400000U) != 0U) {
        return 0x7FBFFFFFU;
    }
    return a_bits;
}

inline uint32_t mips_propagate_nan_2(uint32_t a_bits, uint32_t b_bits) {
    if (is_nan_bits(a_bits)) {
        return mips_propagate_nan_1(a_bits);
    }
    if (is_nan_bits(b_bits)) {
        return mips_propagate_nan_1(b_bits);
    }
    return 0x7FBFFFFFU;
}

inline uint32_t canonicalize_ieee_nan(uint32_t bits) {
    if (is_nan_bits(bits)) {
        return 0x7FBFFFFFU;
    }
    return bits;
}

constexpr uint32_t kPs2MaxBits = 0x7FFFFFFFU;
constexpr uint32_t kPs2ExpMask = 0x7F800000U;
constexpr uint32_t kPs2SignMask = 0x80000000U;

inline double ps2_to_double(uint32_t b) {
    const uint32_t exp = b & kPs2ExpMask;
    if (exp == 0U) {
        return static_cast<double>(bits_to_f32(b & kPs2SignMask));
    }
    if (exp == kPs2ExpMask) {
        return static_cast<double>(bits_to_f32(b - 0x00800000U)) * 2.0;
    }
    return static_cast<double>(bits_to_f32(b));
}

inline uint32_t ps2_from_double(double d) {
    const double mag = std::fabs(d);
    const uint32_t sign = std::signbit(d) ? kPs2SignMask : 0U;
    if (mag >= 0x1p129) {
        return sign | kPs2MaxBits;
    }
    if (mag < 0x1p-126) {
        return sign;
    }
    if (mag >= 0x1p128) {
        const uint32_t b = f32_to_bits(static_cast<float>(d * 0.5));
        if ((b & kPs2ExpMask) == kPs2ExpMask) {
            return sign | kPs2MaxBits;
        }
        return b + 0x00800000U;
    }
    return f32_to_bits(static_cast<float>(d));
}

}  // namespace

AluResult64 add32(uint64_t rs, uint64_t rt) {
    const int32_t a = static_cast<int32_t>(static_cast<uint32_t>(rs));
    const int32_t b = static_cast<int32_t>(static_cast<uint32_t>(rt));
    const uint32_t r = static_cast<uint32_t>(a) + static_cast<uint32_t>(b);
    const int32_t sr = static_cast<int32_t>(r);
    const bool ov = (((a ^ b) >= 0) && ((a ^ sr) < 0));
    return {sext32(r), ov};
}

AluResult64 addu32(uint64_t rs, uint64_t rt) {
    const uint32_t r = static_cast<uint32_t>(rs) + static_cast<uint32_t>(rt);
    return {sext32(r), false};
}

AluResult64 sub32(uint64_t rs, uint64_t rt) {
    const int32_t a = static_cast<int32_t>(static_cast<uint32_t>(rs));
    const int32_t b = static_cast<int32_t>(static_cast<uint32_t>(rt));
    const uint32_t r = static_cast<uint32_t>(a) - static_cast<uint32_t>(b);
    const int32_t sr = static_cast<int32_t>(r);
    const bool ov = (((a ^ b) < 0) && ((a ^ sr) < 0));
    return {sext32(r), ov};
}

AluResult64 subu32(uint64_t rs, uint64_t rt) {
    const uint32_t r = static_cast<uint32_t>(rs) - static_cast<uint32_t>(rt);
    return {sext32(r), false};
}

AluResult64 dadd64(uint64_t rs, uint64_t rt) {
    const int64_t a = static_cast<int64_t>(rs);
    const int64_t b = static_cast<int64_t>(rt);
    const uint64_t r = rs + rt;
    const int64_t sr = static_cast<int64_t>(r);
    const bool ov = (((a ^ b) >= 0) && ((a ^ sr) < 0));
    return {r, ov};
}

AluResult64 daddu64(uint64_t rs, uint64_t rt) {
    return {rs + rt, false};
}

AluResult64 dsub64(uint64_t rs, uint64_t rt) {
    const int64_t a = static_cast<int64_t>(rs);
    const int64_t b = static_cast<int64_t>(rt);
    const uint64_t r = rs - rt;
    const int64_t sr = static_cast<int64_t>(r);
    const bool ov = (((a ^ b) < 0) && ((a ^ sr) < 0));
    return {r, ov};
}

AluResult64 dsubu64(uint64_t rs, uint64_t rt) {
    return {rs - rt, false};
}

uint64_t slt64(uint64_t rs, uint64_t rt) {
    return static_cast<int64_t>(rs) < static_cast<int64_t>(rt) ? 1ULL : 0ULL;
}

uint64_t sltu64(uint64_t rs, uint64_t rt) {
    return rs < rt ? 1ULL : 0ULL;
}

uint64_t and64(uint64_t rs, uint64_t rt) {
    return rs & rt;
}

uint64_t or64(uint64_t rs, uint64_t rt) {
    return rs | rt;
}

uint64_t xor64(uint64_t rs, uint64_t rt) {
    return rs ^ rt;
}

uint64_t nor64(uint64_t rs, uint64_t rt) {
    return ~(rs | rt);
}

uint64_t lui64(uint16_t imm) {
    return sext32(static_cast<uint32_t>(imm) << 16);
}

uint64_t sll32(uint64_t rt, uint32_t sa) {
    return sext32(static_cast<uint32_t>(rt) << (sa & 31U));
}

uint64_t srl32(uint64_t rt, uint32_t sa) {
    return sext32(static_cast<uint32_t>(rt) >> (sa & 31U));
}

uint64_t sra32(uint64_t rt, uint32_t sa) {
    return sext32(static_cast<uint32_t>(static_cast<int32_t>(static_cast<uint32_t>(rt)) >> (sa & 31U)));
}

uint64_t dsll64(uint64_t rt, uint32_t sa) {
    return rt << (sa & 63U);
}

uint64_t dsrl64(uint64_t rt, uint32_t sa) {
    return rt >> (sa & 63U);
}

uint64_t dsra64(uint64_t rt, uint32_t sa) {
    return static_cast<uint64_t>(static_cast<int64_t>(rt) >> (sa & 63U));
}

MulDivResult mult32(uint64_t rs, uint64_t rt) {
    const int64_t prod = static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(rs))) *
                         static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(rt)));
    const uint64_t uprod = static_cast<uint64_t>(prod);
    return {sext32(static_cast<uint32_t>(uprod >> 32)), sext32(static_cast<uint32_t>(uprod)), true};
}

MulDivResult multu32(uint64_t rs, uint64_t rt) {
    const uint64_t uprod = static_cast<uint64_t>(static_cast<uint32_t>(rs)) *
                           static_cast<uint64_t>(static_cast<uint32_t>(rt));
    return {sext32(static_cast<uint32_t>(uprod >> 32)), sext32(static_cast<uint32_t>(uprod)), true};
}

MulDivResult div32(uint64_t rs, uint64_t rt) {
    const int32_t a = static_cast<int32_t>(static_cast<uint32_t>(rs));
    const int32_t b = static_cast<int32_t>(static_cast<uint32_t>(rt));
    if (b == 0) {
        return {sext32(static_cast<uint32_t>(a)), sext32(a < 0 ? 1U : 0xFFFFFFFFU), false};
    }
    if (a == std::numeric_limits<int32_t>::min() && b == -1) {
        return {0ULL, sext32(static_cast<uint32_t>(a)), true};
    }
    const int32_t q = a / b;
    const int32_t r = a % b;
    return {sext32(static_cast<uint32_t>(r)), sext32(static_cast<uint32_t>(q)), true};
}

MulDivResult divu32(uint64_t rs, uint64_t rt) {
    const uint32_t a = static_cast<uint32_t>(rs);
    const uint32_t b = static_cast<uint32_t>(rt);
    if (b == 0) {
        return {sext32(a), sext32(0xFFFFFFFFU), false};
    }
    return {sext32(a % b), sext32(a / b), true};
}

MulDivResult dmult64(uint64_t rs, uint64_t rt) {
    const __int128 prod = static_cast<__int128>(static_cast<int64_t>(rs)) *
                          static_cast<__int128>(static_cast<int64_t>(rt));
    const unsigned __int128 uprod = static_cast<unsigned __int128>(prod);
    return {static_cast<uint64_t>(uprod >> 64), static_cast<uint64_t>(uprod), true};
}

MulDivResult dmultu64(uint64_t rs, uint64_t rt) {
    const unsigned __int128 uprod = static_cast<unsigned __int128>(rs) *
                                    static_cast<unsigned __int128>(rt);
    return {static_cast<uint64_t>(uprod >> 64), static_cast<uint64_t>(uprod), true};
}

MulDivResult ddiv64(uint64_t rs, uint64_t rt) {
    const int64_t a = static_cast<int64_t>(rs);
    const int64_t b = static_cast<int64_t>(rt);
    if (b == 0) {
        return {rs, a < 0 ? 1ULL : ~0ULL, false};
    }
    if (a == std::numeric_limits<int64_t>::min() && b == -1) {
        return {0ULL, static_cast<uint64_t>(a), true};
    }
    return {static_cast<uint64_t>(a % b), static_cast<uint64_t>(a / b), true};
}

MulDivResult ddivu64(uint64_t rs, uint64_t rt) {
    if (rt == 0) {
        return {rs, ~0ULL, false};
    }
    return {rs % rt, rs / rt, true};
}

uint64_t load_s8(const uint8_t* mem) {
    return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(mem[0])));
}

uint64_t load_u8(const uint8_t* mem) {
    return static_cast<uint64_t>(mem[0]);
}

uint64_t load_s16(const uint8_t* mem) {
    int16_t v = 0;
    std::memcpy(&v, mem, sizeof(v));
    return static_cast<uint64_t>(static_cast<int64_t>(v));
}

uint64_t load_u16(const uint8_t* mem) {
    uint16_t v = 0;
    std::memcpy(&v, mem, sizeof(v));
    return static_cast<uint64_t>(v);
}

uint64_t load_s32(const uint8_t* mem) {
    int32_t v = 0;
    std::memcpy(&v, mem, sizeof(v));
    return static_cast<uint64_t>(static_cast<int64_t>(v));
}

uint64_t load_u32(const uint8_t* mem) {
    uint32_t v = 0;
    std::memcpy(&v, mem, sizeof(v));
    return static_cast<uint64_t>(v);
}

uint64_t load_u64(const uint8_t* mem) {
    uint64_t v = 0;
    std::memcpy(&v, mem, sizeof(v));
    return v;
}

void store_8(uint8_t* mem, uint64_t val) {
    mem[0] = static_cast<uint8_t>(val);
}

void store_16(uint8_t* mem, uint64_t val) {
    const uint16_t v = static_cast<uint16_t>(val);
    std::memcpy(mem, &v, sizeof(v));
}

void store_32(uint8_t* mem, uint64_t val) {
    const uint32_t v = static_cast<uint32_t>(val);
    std::memcpy(mem, &v, sizeof(v));
}

void store_64(uint8_t* mem, uint64_t val) {
    std::memcpy(mem, &val, sizeof(val));
}

uint32_t ieee_fadd_s(uint32_t a_bits, uint32_t b_bits) {
    if (is_nan_bits(a_bits) || is_nan_bits(b_bits)) {
        return mips_propagate_nan_2(a_bits, b_bits);
    }
    const float r = bits_to_f32(a_bits) + bits_to_f32(b_bits);
    return canonicalize_ieee_nan(f32_to_bits(r));
}

uint32_t ieee_fsub_s(uint32_t a_bits, uint32_t b_bits) {
    if (is_nan_bits(a_bits) || is_nan_bits(b_bits)) {
        return mips_propagate_nan_2(a_bits, b_bits);
    }
    const float r = bits_to_f32(a_bits) - bits_to_f32(b_bits);
    return canonicalize_ieee_nan(f32_to_bits(r));
}

uint32_t ieee_fmul_s(uint32_t a_bits, uint32_t b_bits) {
    if (is_nan_bits(a_bits) || is_nan_bits(b_bits)) {
        return mips_propagate_nan_2(a_bits, b_bits);
    }
    const float r = bits_to_f32(a_bits) * bits_to_f32(b_bits);
    return canonicalize_ieee_nan(f32_to_bits(r));
}

uint32_t ieee_fdiv_s(uint32_t a_bits, uint32_t b_bits) {
    if (is_nan_bits(a_bits) || is_nan_bits(b_bits)) {
        return mips_propagate_nan_2(a_bits, b_bits);
    }
    const float r = bits_to_f32(a_bits) / bits_to_f32(b_bits);
    return canonicalize_ieee_nan(f32_to_bits(r));
}

uint32_t ieee_fsqrt_s(uint32_t a_bits) {
    if (is_nan_bits(a_bits)) {
        return mips_propagate_nan_1(a_bits);
    }
    const float a = bits_to_f32(a_bits);
    if (a == 0.0f) {
        return a_bits;  // Preserve -0.0
    }
    const float r = std::sqrt(a);
    return canonicalize_ieee_nan(f32_to_bits(r));
}

uint32_t ieee_fabs_s(uint32_t a_bits) {
    return a_bits & 0x7FFFFFFFU;
}

uint32_t ieee_fneg_s(uint32_t a_bits) {
    return a_bits ^ 0x80000000U;
}

uint32_t ieee_cvt_w_s(uint32_t a_bits) {
    const float a = bits_to_f32(a_bits);
    if (std::isnan(a) || a >= 2147483648.0f || a < -2147483648.0f) {
        return 0x7FFFFFFFU;
    }
    std::fesetround(FE_TONEAREST);
    return static_cast<uint32_t>(static_cast<int32_t>(std::nearbyintf(a)));
}

uint32_t ieee_cvt_s_w(uint32_t w_bits) {
    const float r = static_cast<float>(static_cast<int32_t>(w_bits));
    return f32_to_bits(r);
}

bool ieee_c_eq_s(uint32_t a_bits, uint32_t b_bits) {
    const float a = bits_to_f32(a_bits);
    const float b = bits_to_f32(b_bits);
    return !std::isnan(a) && !std::isnan(b) && (a == b);
}

bool ieee_c_lt_s(uint32_t a_bits, uint32_t b_bits) {
    const float a = bits_to_f32(a_bits);
    const float b = bits_to_f32(b_bits);
    return !std::isnan(a) && !std::isnan(b) && (a < b);
}

bool ieee_c_le_s(uint32_t a_bits, uint32_t b_bits) {
    const float a = bits_to_f32(a_bits);
    const float b = bits_to_f32(b_bits);
    return !std::isnan(a) && !std::isnan(b) && (a <= b);
}

uint32_t r5900_fadd_s(uint32_t a_bits, uint32_t b_bits) {
    return ps2_from_double(ps2_to_double(a_bits) + ps2_to_double(b_bits));
}

uint32_t r5900_fsub_s(uint32_t a_bits, uint32_t b_bits) {
    return ps2_from_double(ps2_to_double(a_bits) - ps2_to_double(b_bits));
}

uint32_t r5900_fmul_s(uint32_t a_bits, uint32_t b_bits) {
    return ps2_from_double(ps2_to_double(a_bits) * ps2_to_double(b_bits));
}

uint32_t r5900_fdiv_s(uint32_t a_bits, uint32_t b_bits) {
    if ((b_bits & kPs2ExpMask) == 0U) {
        return ((a_bits ^ b_bits) & kPs2SignMask) | kPs2MaxBits;
    }
    return ps2_from_double(ps2_to_double(a_bits) / ps2_to_double(b_bits));
}

uint32_t r5900_fsqrt_s(uint32_t a_bits) {
    if ((a_bits & kPs2ExpMask) == 0U) {
        return 0U;
    }
    return ps2_from_double(std::sqrt(std::fabs(ps2_to_double(a_bits))));
}

uint32_t r5900_frsqrt_s(uint32_t a_bits, uint32_t b_bits) {
    if ((b_bits & kPs2ExpMask) == 0U) {
        return (a_bits & kPs2SignMask) | kPs2MaxBits;
    }
    const uint32_t root_bits = ps2_from_double(std::sqrt(std::fabs(ps2_to_double(b_bits))));
    return ps2_from_double(ps2_to_double(a_bits) / ps2_to_double(root_bits));
}

uint32_t r5900_cvt_w_s(uint32_t a_bits) {
    if ((a_bits & kPs2ExpMask) == 0U) {
        return 0U;
    }
    const double d = ps2_to_double(a_bits);
    if (d >= 2147483648.0) {
        return 0x7FFFFFFFU;
    }
    if (d < -2147483648.0) {
        return 0x80000000U;
    }
    return static_cast<uint32_t>(static_cast<int32_t>(std::trunc(d)));
}

uint32_t r5900_cvt_s_w(uint32_t w_bits) {
    return f32_to_bits(static_cast<float>(static_cast<int32_t>(w_bits)));
}

}  // namespace atv2::isa
