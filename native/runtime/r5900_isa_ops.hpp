#ifndef ATV2_R5900_ISA_OPS_HPP
#define ATV2_R5900_ISA_OPS_HPP

#include <cstdint>

namespace atv2::isa {

struct AluResult64 {
    uint64_t value;
    bool overflow;
};

struct MulDivResult {
    uint64_t hi;
    uint64_t lo;
    bool valid;
};

// 32-bit arithmetic (MIPS sign-extends 32-bit results to 64 bits)
AluResult64 add32(uint64_t rs, uint64_t rt);
AluResult64 addu32(uint64_t rs, uint64_t rt);
AluResult64 sub32(uint64_t rs, uint64_t rt);
AluResult64 subu32(uint64_t rs, uint64_t rt);

// 64-bit arithmetic
AluResult64 dadd64(uint64_t rs, uint64_t rt);
AluResult64 daddu64(uint64_t rs, uint64_t rt);
AluResult64 dsub64(uint64_t rs, uint64_t rt);
AluResult64 dsubu64(uint64_t rs, uint64_t rt);

// Comparisons & bitwise
uint64_t slt64(uint64_t rs, uint64_t rt);
uint64_t sltu64(uint64_t rs, uint64_t rt);
uint64_t and64(uint64_t rs, uint64_t rt);
uint64_t or64(uint64_t rs, uint64_t rt);
uint64_t xor64(uint64_t rs, uint64_t rt);
uint64_t nor64(uint64_t rs, uint64_t rt);
uint64_t lui64(uint16_t imm);

// Shifts (32-bit shifts sign-extend bit 31 to 64 bits)
uint64_t sll32(uint64_t rt, uint32_t sa);
uint64_t srl32(uint64_t rt, uint32_t sa);
uint64_t sra32(uint64_t rt, uint32_t sa);
uint64_t dsll64(uint64_t rt, uint32_t sa);
uint64_t dsrl64(uint64_t rt, uint32_t sa);
uint64_t dsra64(uint64_t rt, uint32_t sa);

// Multiply & Divide
MulDivResult mult32(uint64_t rs, uint64_t rt);
MulDivResult multu32(uint64_t rs, uint64_t rt);
MulDivResult div32(uint64_t rs, uint64_t rt);
MulDivResult divu32(uint64_t rs, uint64_t rt);
MulDivResult dmult64(uint64_t rs, uint64_t rt);
MulDivResult dmultu64(uint64_t rs, uint64_t rt);
MulDivResult ddiv64(uint64_t rs, uint64_t rt);
MulDivResult ddivu64(uint64_t rs, uint64_t rt);

// Memory load sign/zero extension
uint64_t load_s8(const uint8_t* mem);
uint64_t load_u8(const uint8_t* mem);
uint64_t load_s16(const uint8_t* mem);
uint64_t load_u16(const uint8_t* mem);
uint64_t load_s32(const uint8_t* mem);
uint64_t load_u32(const uint8_t* mem);
uint64_t load_u64(const uint8_t* mem);
void store_8(uint8_t* mem, uint64_t val);
void store_16(uint8_t* mem, uint64_t val);
void store_32(uint8_t* mem, uint64_t val);
void store_64(uint8_t* mem, uint64_t val);

// Strict IEEE-754 single-precision FPU ops (for Unicorn IEEE-754 conformance)
uint32_t ieee_fadd_s(uint32_t a_bits, uint32_t b_bits);
uint32_t ieee_fsub_s(uint32_t a_bits, uint32_t b_bits);
uint32_t ieee_fmul_s(uint32_t a_bits, uint32_t b_bits);
uint32_t ieee_fdiv_s(uint32_t a_bits, uint32_t b_bits);
uint32_t ieee_fsqrt_s(uint32_t a_bits);
uint32_t ieee_fabs_s(uint32_t a_bits);
uint32_t ieee_fneg_s(uint32_t a_bits);
uint32_t ieee_cvt_w_s(uint32_t a_bits);
uint32_t ieee_cvt_s_w(uint32_t w_bits);
bool ieee_c_eq_s(uint32_t a_bits, uint32_t b_bits);
bool ieee_c_lt_s(uint32_t a_bits, uint32_t b_bits);
bool ieee_c_le_s(uint32_t a_bits, uint32_t b_bits);

// PS2 R5900 COP1 FPU ops (FTZ, no Inf/NaN, +-0x7fffffff clamp)
uint32_t r5900_fadd_s(uint32_t a_bits, uint32_t b_bits);
uint32_t r5900_fsub_s(uint32_t a_bits, uint32_t b_bits);
uint32_t r5900_fmul_s(uint32_t a_bits, uint32_t b_bits);
uint32_t r5900_fdiv_s(uint32_t a_bits, uint32_t b_bits);
uint32_t r5900_fsqrt_s(uint32_t a_bits);
uint32_t r5900_frsqrt_s(uint32_t a_bits, uint32_t b_bits);
uint32_t r5900_cvt_w_s(uint32_t a_bits);
uint32_t r5900_cvt_s_w(uint32_t w_bits);

}  // namespace atv2::isa

#endif
