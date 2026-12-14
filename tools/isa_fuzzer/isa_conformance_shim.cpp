#include "r5900_isa_ops.hpp"

#include <cstdint>

extern "C" {

struct CAluResult {
    uint64_t value;
    uint8_t overflow;
};

struct CMulDivResult {
    uint64_t hi;
    uint64_t lo;
    uint8_t valid;
};

CAluResult c_add32(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::add32(rs, rt);
    return {r.value, static_cast<uint8_t>(r.overflow ? 1 : 0)};
}

CAluResult c_addu32(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::addu32(rs, rt);
    return {r.value, static_cast<uint8_t>(r.overflow ? 1 : 0)};
}

CAluResult c_sub32(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::sub32(rs, rt);
    return {r.value, static_cast<uint8_t>(r.overflow ? 1 : 0)};
}

CAluResult c_subu32(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::subu32(rs, rt);
    return {r.value, static_cast<uint8_t>(r.overflow ? 1 : 0)};
}

CAluResult c_dadd64(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::dadd64(rs, rt);
    return {r.value, static_cast<uint8_t>(r.overflow ? 1 : 0)};
}

CAluResult c_daddu64(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::daddu64(rs, rt);
    return {r.value, static_cast<uint8_t>(r.overflow ? 1 : 0)};
}

CAluResult c_dsub64(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::dsub64(rs, rt);
    return {r.value, static_cast<uint8_t>(r.overflow ? 1 : 0)};
}

CAluResult c_dsubu64(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::dsubu64(rs, rt);
    return {r.value, static_cast<uint8_t>(r.overflow ? 1 : 0)};
}

uint64_t c_slt64(uint64_t rs, uint64_t rt) { return atv2::isa::slt64(rs, rt); }
uint64_t c_sltu64(uint64_t rs, uint64_t rt) { return atv2::isa::sltu64(rs, rt); }
uint64_t c_and64(uint64_t rs, uint64_t rt) { return atv2::isa::and64(rs, rt); }
uint64_t c_or64(uint64_t rs, uint64_t rt) { return atv2::isa::or64(rs, rt); }
uint64_t c_xor64(uint64_t rs, uint64_t rt) { return atv2::isa::xor64(rs, rt); }
uint64_t c_nor64(uint64_t rs, uint64_t rt) { return atv2::isa::nor64(rs, rt); }
uint64_t c_lui64(uint16_t imm) { return atv2::isa::lui64(imm); }

uint64_t c_sll32(uint64_t rt, uint32_t sa) { return atv2::isa::sll32(rt, sa); }
uint64_t c_srl32(uint64_t rt, uint32_t sa) { return atv2::isa::srl32(rt, sa); }
uint64_t c_sra32(uint64_t rt, uint32_t sa) { return atv2::isa::sra32(rt, sa); }
uint64_t c_dsll64(uint64_t rt, uint32_t sa) { return atv2::isa::dsll64(rt, sa); }
uint64_t c_dsrl64(uint64_t rt, uint32_t sa) { return atv2::isa::dsrl64(rt, sa); }
uint64_t c_dsra64(uint64_t rt, uint32_t sa) { return atv2::isa::dsra64(rt, sa); }

CMulDivResult c_mult32(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::mult32(rs, rt);
    return {r.hi, r.lo, static_cast<uint8_t>(r.valid ? 1 : 0)};
}
CMulDivResult c_multu32(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::multu32(rs, rt);
    return {r.hi, r.lo, static_cast<uint8_t>(r.valid ? 1 : 0)};
}
CMulDivResult c_div32(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::div32(rs, rt);
    return {r.hi, r.lo, static_cast<uint8_t>(r.valid ? 1 : 0)};
}
CMulDivResult c_divu32(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::divu32(rs, rt);
    return {r.hi, r.lo, static_cast<uint8_t>(r.valid ? 1 : 0)};
}
CMulDivResult c_dmult64(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::dmult64(rs, rt);
    return {r.hi, r.lo, static_cast<uint8_t>(r.valid ? 1 : 0)};
}
CMulDivResult c_dmultu64(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::dmultu64(rs, rt);
    return {r.hi, r.lo, static_cast<uint8_t>(r.valid ? 1 : 0)};
}
CMulDivResult c_ddiv64(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::ddiv64(rs, rt);
    return {r.hi, r.lo, static_cast<uint8_t>(r.valid ? 1 : 0)};
}
CMulDivResult c_ddivu64(uint64_t rs, uint64_t rt) {
    auto r = atv2::isa::ddivu64(rs, rt);
    return {r.hi, r.lo, static_cast<uint8_t>(r.valid ? 1 : 0)};
}

uint64_t c_load_s8(const uint8_t* mem) { return atv2::isa::load_s8(mem); }
uint64_t c_load_u8(const uint8_t* mem) { return atv2::isa::load_u8(mem); }
uint64_t c_load_s16(const uint8_t* mem) { return atv2::isa::load_s16(mem); }
uint64_t c_load_u16(const uint8_t* mem) { return atv2::isa::load_u16(mem); }
uint64_t c_load_s32(const uint8_t* mem) { return atv2::isa::load_s32(mem); }
uint64_t c_load_u32(const uint8_t* mem) { return atv2::isa::load_u32(mem); }
uint64_t c_load_u64(const uint8_t* mem) { return atv2::isa::load_u64(mem); }
void c_store_8(uint8_t* mem, uint64_t val) { atv2::isa::store_8(mem, val); }
void c_store_16(uint8_t* mem, uint64_t val) { atv2::isa::store_16(mem, val); }
void c_store_32(uint8_t* mem, uint64_t val) { atv2::isa::store_32(mem, val); }
void c_store_64(uint8_t* mem, uint64_t val) { atv2::isa::store_64(mem, val); }

uint32_t c_ieee_fadd_s(uint32_t a, uint32_t b) { return atv2::isa::ieee_fadd_s(a, b); }
uint32_t c_ieee_fsub_s(uint32_t a, uint32_t b) { return atv2::isa::ieee_fsub_s(a, b); }
uint32_t c_ieee_fmul_s(uint32_t a, uint32_t b) { return atv2::isa::ieee_fmul_s(a, b); }
uint32_t c_ieee_fdiv_s(uint32_t a, uint32_t b) { return atv2::isa::ieee_fdiv_s(a, b); }
uint32_t c_ieee_fsqrt_s(uint32_t a) { return atv2::isa::ieee_fsqrt_s(a); }
uint32_t c_ieee_fabs_s(uint32_t a) { return atv2::isa::ieee_fabs_s(a); }
uint32_t c_ieee_fneg_s(uint32_t a) { return atv2::isa::ieee_fneg_s(a); }
uint32_t c_ieee_cvt_w_s(uint32_t a) { return atv2::isa::ieee_cvt_w_s(a); }
uint32_t c_ieee_cvt_s_w(uint32_t w) { return atv2::isa::ieee_cvt_s_w(w); }
uint8_t c_ieee_c_eq_s(uint32_t a, uint32_t b) { return atv2::isa::ieee_c_eq_s(a, b) ? 1 : 0; }
uint8_t c_ieee_c_lt_s(uint32_t a, uint32_t b) { return atv2::isa::ieee_c_lt_s(a, b) ? 1 : 0; }
uint8_t c_ieee_c_le_s(uint32_t a, uint32_t b) { return atv2::isa::ieee_c_le_s(a, b) ? 1 : 0; }

uint32_t c_r5900_fadd_s(uint32_t a, uint32_t b) { return atv2::isa::r5900_fadd_s(a, b); }
uint32_t c_r5900_fsub_s(uint32_t a, uint32_t b) { return atv2::isa::r5900_fsub_s(a, b); }
uint32_t c_r5900_fmul_s(uint32_t a, uint32_t b) { return atv2::isa::r5900_fmul_s(a, b); }
uint32_t c_r5900_fdiv_s(uint32_t a, uint32_t b) { return atv2::isa::r5900_fdiv_s(a, b); }
uint32_t c_r5900_fsqrt_s(uint32_t a) { return atv2::isa::r5900_fsqrt_s(a); }
uint32_t c_r5900_frsqrt_s(uint32_t a, uint32_t b) { return atv2::isa::r5900_frsqrt_s(a, b); }
uint32_t c_r5900_cvt_w_s(uint32_t a) { return atv2::isa::r5900_cvt_w_s(a); }
uint32_t c_r5900_cvt_s_w(uint32_t w) { return atv2::isa::r5900_cvt_s_w(w); }

}  // extern "C"
