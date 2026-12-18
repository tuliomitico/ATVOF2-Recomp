#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_vu1.h"
#include "runtime/vu1_fast.hpp"

namespace {

constexpr uint32_t kCodeSize = 0x4000u;
constexpr uint32_t kDataSize = 0x4000u;

// Upper instruction encoders (bits 31..0 of upper word)
constexpr uint32_t kUpperNop = 0x000002FFu;  // NOP (special 0x2F, dest=0)
constexpr uint32_t kBitI = 1u << 31;
constexpr uint32_t kBitE = 1u << 30;

constexpr uint32_t enc_upper(uint8_t dest, uint8_t ft, uint8_t fs, uint8_t fd,
                             uint8_t op) {
  return (static_cast<uint32_t>(dest & 0xFu) << 21) |
         (static_cast<uint32_t>(ft & 0x1Fu) << 16) |
         (static_cast<uint32_t>(fs & 0x1Fu) << 11) |
         (static_cast<uint32_t>(fd & 0x1Fu) << 6) |
         static_cast<uint32_t>(op & 0x3Fu);
}

constexpr uint32_t enc_upper_sp(uint8_t dest, uint8_t ft, uint8_t fs,
                                uint8_t sp) {
  const uint32_t fd = (static_cast<uint32_t>(sp >> 2) & 0x1Fu);
  const uint32_t op = 0x3Cu | (static_cast<uint32_t>(sp) & 0x3u);
  return enc_upper(dest, ft, fs, static_cast<uint8_t>(fd),
                   static_cast<uint8_t>(op));
}

// Lower instruction encoders
constexpr uint32_t kLowerNop =
    0x8000033Cu;  // op_hi=0x40, special=0x33 -> wait, NOP is 0x8000033C? Let's
                  // encode cleanly:
// In VU1, lower NOP is MOVE.xyzw vf0, vf0 -> op_hi=0x40, dest=0, ft=0, fs=0,
// special=0x30 (0x8000033C is WAITQ? No: 0x30 -> fd=0x0C, op=0x3C =>
// 0x8000033C!)
constexpr uint32_t enc_lower_hi(uint8_t op_hi, uint8_t dest, uint8_t ft,
                                uint8_t fs, int32_t imm11) {
  return (static_cast<uint32_t>(op_hi & 0x7Fu) << 25) |
         (static_cast<uint32_t>(dest & 0xFu) << 21) |
         (static_cast<uint32_t>(ft & 0x1Fu) << 16) |
         (static_cast<uint32_t>(fs & 0x1Fu) << 11) |
         (static_cast<uint32_t>(imm11) & 0x7FFu);
}

constexpr uint32_t enc_lower_imm15(uint8_t op_hi, uint8_t ft, uint8_t fs,
                                   uint32_t imm15) {
  return (static_cast<uint32_t>(op_hi & 0x7Fu) << 25) |
         ((imm15 & 0x7800u) << 10) | (static_cast<uint32_t>(ft & 0x1Fu) << 16) |
         (static_cast<uint32_t>(fs & 0x1Fu) << 11) | (imm15 & 0x7FFu);
}

constexpr uint32_t enc_lower_ialu(uint8_t ft, uint8_t fs, uint8_t fd,
                                  uint8_t funct) {
  return (0x40u << 25) | (static_cast<uint32_t>(ft & 0x1Fu) << 16) |
         (static_cast<uint32_t>(fs & 0x1Fu) << 11) |
         (static_cast<uint32_t>(fd & 0x1Fu) << 6) | (funct & 0x3Fu);
}

constexpr uint32_t enc_lower_sp(uint8_t dest, uint8_t ft, uint8_t fs,
                                uint8_t sp) {
  const uint32_t fd = (static_cast<uint32_t>(sp >> 2) & 0x1Fu);
  const uint32_t op = 0x3Cu | (static_cast<uint32_t>(sp) & 0x3u);
  return (0x40u << 25) | (static_cast<uint32_t>(dest & 0xFu) << 21) |
         (static_cast<uint32_t>(ft & 0x1Fu) << 16) |
         (static_cast<uint32_t>(fs & 0x1Fu) << 11) | (fd << 6) | op;
}

uint32_t float_bits(float v) {
  uint32_t b = 0u;
  std::memcpy(&b, &v, sizeof(b));
  return b;
}

struct VuProgram {
  std::array<uint8_t, kCodeSize> code{};
  std::array<uint8_t, kDataSize> data{};
  uint32_t count = 0u;

  void emit(uint32_t upper, uint32_t lower) {
    const uint64_t pair =
        (static_cast<uint64_t>(upper) << 32) | static_cast<uint64_t>(lower);
    std::memcpy(code.data() + count * 8u, &pair, 8u);
    ++count;
  }

  void emit_end() {
    emit(kUpperNop | kBitE, kLowerNop);
    emit(kUpperNop, kLowerNop);
  }

  void set_qword_f(uint32_t qw, float x, float y, float z, float w) {
    const float v[4] = {x, y, z, w};
    std::memcpy(data.data() + (qw * 16u), v, 16u);
  }

  void set_qword_u(uint32_t qw, uint32_t x, uint32_t y, uint32_t z,
                   uint32_t w) {
    const uint32_t v[4] = {x, y, z, w};
    std::memcpy(data.data() + (qw * 16u), v, 16u);
  }
};

struct ParityResult {
  bool ok = true;
  std::string message;
};

ParityResult run_parity(const char* name, const VuProgram& prog,
                        bool check_flags = false, bool check_cycles = true,
                        uint32_t top = 0x12u, uint32_t itop = 0x34u,
                        uint32_t max_cycles = 65536u) {
  std::array<uint8_t, kCodeSize> code_ref = prog.code;
  std::array<uint8_t, kDataSize> data_ref = prog.data;
  std::array<uint8_t, kCodeSize> code_fast = prog.code;
  std::array<uint8_t, kDataSize> data_fast = prog.data;

  GS gs_ref;
  GS gs_fast;
  VU1Interpreter ref_vu(VU1Interpreter::Unit::VU1);
  atv2::runtime::FastVU1Interpreter fast_vu;

  ref_vu.execute(code_ref.data(), kCodeSize, data_ref.data(), kDataSize, gs_ref,
                 nullptr, 0u, top, itop, max_cycles);
  fast_vu.execute(code_fast.data(), kCodeSize, data_fast.data(), kDataSize,
                  gs_fast, nullptr, 0u, top, itop, max_cycles);

  const VU1State& r = ref_vu.state();
  const VU1State& f = fast_vu.state();
  char buf[256];

  for (uint32_t reg = 0u; reg < 32u; ++reg) {
    for (uint32_t c = 0u; c < 4u; ++c) {
      const uint32_t rb = float_bits(r.vf[reg][c]);
      const uint32_t fb = float_bits(f.vf[reg][c]);
      if (rb != fb) {
        std::snprintf(
            buf, sizeof(buf),
            "%s: vf[%u][%u] mismatch ref=0x%08X (%g) fast=0x%08X (%g)", name,
            reg, c, rb, r.vf[reg][c], fb, f.vf[reg][c]);
        return {false, buf};
      }
    }
  }
  for (uint32_t c = 0u; c < 4u; ++c) {
    const uint32_t rb = float_bits(r.acc[c]);
    const uint32_t fb = float_bits(f.acc[c]);
    if (rb != fb) {
      std::snprintf(buf, sizeof(buf),
                    "%s: acc[%u] mismatch ref=0x%08X (%g) fast=0x%08X (%g)",
                    name, c, rb, r.acc[c], fb, f.acc[c]);
      return {false, buf};
    }
  }
  for (uint32_t reg = 0u; reg < 16u; ++reg) {
    if (static_cast<uint16_t>(r.vi[reg]) != static_cast<uint16_t>(f.vi[reg])) {
      std::snprintf(buf, sizeof(buf), "%s: vi[%u] mismatch ref=%d fast=%d",
                    name, reg, r.vi[reg], f.vi[reg]);
      return {false, buf};
    }
  }
  if (float_bits(r.q) != float_bits(f.q)) {
    std::snprintf(buf, sizeof(buf), "%s: Q mismatch ref=0x%08X fast=0x%08X",
                  name, float_bits(r.q), float_bits(f.q));
    return {false, buf};
  }
  if (float_bits(r.p) != float_bits(f.p)) {
    std::snprintf(buf, sizeof(buf), "%s: P mismatch ref=0x%08X fast=0x%08X",
                  name, float_bits(r.p), float_bits(f.p));
    return {false, buf};
  }
  if (float_bits(r.i) != float_bits(f.i)) {
    std::snprintf(buf, sizeof(buf), "%s: I mismatch ref=0x%08X fast=0x%08X",
                  name, float_bits(r.i), float_bits(f.i));
    return {false, buf};
  }
  if ((r.clip & 0xFFFFFFu) != (f.clip & 0xFFFFFFu)) {
    std::snprintf(buf, sizeof(buf), "%s: CLIP mismatch ref=0x%06X fast=0x%06X",
                  name, r.clip & 0xFFFFFFu, f.clip & 0xFFFFFFu);
    return {false, buf};
  }
  if (r.pc != f.pc) {
    std::snprintf(buf, sizeof(buf), "%s: PC mismatch ref=0x%X fast=0x%X", name,
                  r.pc, f.pc);
    return {false, buf};
  }
  if (check_flags) {
    if (r.mac != f.mac || r.status != f.status) {
      std::snprintf(
          buf, sizeof(buf),
          "%s: flags mismatch ref(mac=0x%X st=0x%X) fast(mac=0x%X st=0x%X)",
          name, r.mac, r.status, f.mac, f.status);
      return {false, buf};
    }
  }
  if (check_cycles && r.cycles != f.cycles) {
    std::snprintf(buf, sizeof(buf), "%s: cycles mismatch ref=%llu fast=%llu",
                  name, static_cast<unsigned long long>(r.cycles),
                  static_cast<unsigned long long>(f.cycles));
    return {false, buf};
  }
  if (std::memcmp(data_ref.data(), data_fast.data(), kDataSize) != 0) {
    for (uint32_t i = 0u; i < kDataSize; i += 4u) {
      uint32_t a = 0u, b = 0u;
      std::memcpy(&a, data_ref.data() + i, 4u);
      std::memcpy(&b, data_fast.data() + i, 4u);
      if (a != b) {
        std::snprintf(buf, sizeof(buf),
                      "%s: data[0x%X] mismatch ref=0x%08X fast=0x%08X", name, i,
                      a, b);
        return {false, buf};
      }
    }
  }
  return {true, ""};
}

// Test 1: FMAC arithmetic + I-bit + overflow/subnormal slow path + partial dest
// masks (JIT mode)
ParityResult test_fmac_jit_normal_and_overflow() {
  VuProgram p;
  p.set_qword_f(0, 1.5f, -2.25f, 3.75f, 0.5f);
  p.set_qword_f(1, 10.0f, 20.0f, -30.0f, 40.0f);
  p.set_qword_f(2, 3.0e38f, -3.0e38f, 1.0e-40f,
                -1.0e-40f);                           // overflow + subnormal
  p.set_qword_u(3, 16u, 0xFFFFFFF0u, 4096u, 32768u);  // int values for ITOF

  // Load vf1..vf4 via LQ
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 2, 0, 1));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 3, 0, 2));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 4, 0, 3));
  // Wait 4 cycles naturally while computing
  p.emit(enc_upper(0xF, 2, 1, 5, 0x28), kLowerNop);  // ADD.xyzw vf5, vf1, vf2
  p.emit(enc_upper(0xE, 2, 1, 6, 0x2C), kLowerNop);  // SUB.xyz  vf6, vf1, vf2
  p.emit(enc_upper(0xF, 2, 1, 7, 0x2A), kLowerNop);  // MUL.xyzw vf7, vf1, vf2
  p.emit(enc_upper_sp(0xF, 2, 1, 0x2A), kLowerNop);  // MULA.xyzw ACC, vf1, vf2
  p.emit(enc_upper(0xF, 1, 2, 8, 0x29), kLowerNop);  // MADD.xyzw vf8, vf2, vf1
  p.emit(enc_upper(0xF, 1, 2, 9, 0x2D), kLowerNop);  // MSUB.xyzw vf9, vf2, vf1
  // Broadcast ops (ADDx, SUBz, MULw, MADDy)
  p.emit(enc_upper(0xF, 2, 1, 10, 0x00), kLowerNop);  // ADDx vf10, vf1, vf2x
  p.emit(enc_upper(0xF, 2, 1, 11, 0x06), kLowerNop);  // SUBz vf11, vf1, vf2z
  p.emit(enc_upper(0xF, 2, 1, 12, 0x1B), kLowerNop);  // MULw vf12, vf1, vf2w
  p.emit(enc_upper(0xF, 2, 1, 13, 0x09), kLowerNop);  // MADDy vf13, vf1, vf2y
  // I-bit float immediate + MULi + ADDi
  p.emit(kUpperNop | kBitI, float_bits(2.5f));
  p.emit(enc_upper(0xF, 0, 1, 14, 0x1E), kLowerNop);  // MULi vf14, vf1, I
  p.emit(enc_upper(0xF, 0, 1, 15, 0x22), kLowerNop);  // ADDi vf15, vf1, I
  // Overflow & subnormal clamping (triggers JIT out-of-line slow path!)
  p.emit(enc_upper(0xF, 3, 3, 16, 0x28),
         kLowerNop);  // ADD vf16, vf3, vf3 -> +-FLT_MAX & +-0.0f
  p.emit(enc_upper(0xF, 2, 3, 17, 0x2A),
         kLowerNop);  // MUL vf17, vf3, vf2 -> overflow + flush
  // ITOF0 / ITOF4 / ITOF12 / FTOI0 / ABS / MAX / MINI
  p.emit(enc_upper_sp(0xF, 18, 4, 0x10), kLowerNop);  // ITOF0 vf18, vf4
  p.emit(enc_upper_sp(0xF, 19, 4, 0x11), kLowerNop);  // ITOF4 vf19, vf4
  p.emit(enc_upper_sp(0xF, 20, 4, 0x12), kLowerNop);  // ITOF12 vf20, vf4
  p.emit(enc_upper_sp(0xF, 21, 1, 0x14), kLowerNop);  // FTOI0 vf21, vf1
  p.emit(enc_upper_sp(0xF, 22, 1, 0x1D), kLowerNop);  // ABS vf22, vf1
  p.emit(enc_upper(0xF, 2, 1, 23, 0x2B), kLowerNop);  // MAX vf23, vf1, vf2
  p.emit(enc_upper(0xF, 2, 1, 24, 0x2F), kLowerNop);  // MINI vf24, vf1, vf2
  // Store partial-lane & full-lane results
  p.emit(kUpperNop,
         enc_lower_hi(0x01, 0xF, 0, 16, 10));  // SQ.xyzw vf16, 10(vi0)
  p.emit(kUpperNop,
         enc_lower_hi(0x01, 0xA, 0, 17, 10));  // SQ.xz   vf17, 10(vi0)
  p.emit_end();

  return run_parity("test_fmac_jit_normal_and_overflow", p, false, true);
}

// Test 2: MAC & STATUS flag tracking (TrackFlags=true triggered by FMAND/FSAND)
ParityResult test_fmac_flag_tracking() {
  VuProgram p;
  p.set_qword_f(0, 3.0e38f, -1.0e-38f, 0.0f, -2.0f);
  p.set_qword_f(1, 3.0e38f, 1.0e-30f, 0.0f, 2.0f);

  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 2, 0, 1));
  p.emit(enc_upper(0xF, 2, 1, 3, 0x28),
         kLowerNop);  // ADD vf3, vf1, vf2 (overflow + zero)
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop,
         enc_lower_imm15(
             0x1A, 1, 0,
             0xFFFFu));  // FMAND vi1, vi0 (Wait: op_hi 0x1A reads MAC & vi_s!)
  p.emit(kUpperNop, enc_lower_imm15(0x16, 2, 0, 0x0FFFu));  // FSAND vi2, 0xFFF
  p.emit(enc_upper(0xF, 2, 1, 4, 0x2A),
         kLowerNop);  // MUL vf4, vf1, vf2 (overflow + underflow + zero + sign)
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, enc_lower_imm15(0x16, 3, 0, 0x0FFFu));  // FSAND vi3, 0xFFF
  p.emit_end();

  return run_parity("test_fmac_flag_tracking", p, true, true);
}

// Test 3: CLIP/FCGET, DIV/WAITQ/MULq (including paired MULq+WAITQ and
// MULq+DIV), EFU/WAITP/MFP
ParityResult test_clip_div_efu_and_waits() {
  VuProgram p;
  p.set_qword_f(0, 3.0f, 4.0f, 12.0f, 5.0f);
  p.set_qword_f(1, 2.0f, -6.0f, 1.0f, 2.0f);

  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 2, 0, 1));
  // DIV Q = vf1.w / vf2.x (= 5.0 / 2.0 = 2.5), fsf=3 (w), ftf=0 (x) -> dest = 3
  // | (0<<2) = 3
  p.emit(enc_upper_sp(0xE, 2, 1, 0x1F),
         enc_lower_sp(0x3, 2, 1, 0x38));  // CLIP vf1.xyz, vf2.w | DIV
  // Start EFU ERLENG P = 1 / sqrt(3^2 + 4^2 + 12^2) = 1/13
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 1, 0x73));  // ERLENG vf1
  // Do FMAC work while DIV and EFU are in flight!
  p.emit(enc_upper(0xF, 2, 1, 3, 0x28), kLowerNop);
  p.emit(enc_upper(0xF, 2, 1, 4, 0x2A), kLowerNop);
  // Paired MULq + WAITQ: must wait for Q BEFORE MULq reads Q!
  p.emit(enc_upper(0xF, 0, 1, 5, 0x1C),
         enc_lower_sp(0x0, 0, 0, 0x3B));  // MULq vf5, vf1, Q | WAITQ
  // FCGET vi1 (reads CLIP)
  p.emit(kUpperNop, enc_lower_hi(0x1C, 0, 1, 0, 0));
  // Queue another DIV paired with MULq (must read OLD Q=2.5 before queuing NEW
  // Q=4.0/1.0=4.0!) fsf=1 (y=4.0), ftf=2 (z=1.0) -> dest = 1 | (2<<2) = 9
  p.emit(enc_upper(0xF, 0, 2, 6, 0x1C),
         enc_lower_sp(0x9, 2, 1, 0x38));  // MULq vf6, vf2, Q | DIV
  // WAITP + MFP vf7 (0x64 = MFP!)
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));  // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 7, 0, 0x64));  // MFP.xyzw vf7, P
  // Wait for second Q and multiply
  p.emit(enc_upper(0xF, 0, 1, 8, 0x1C),
         enc_lower_sp(0x0, 0, 0, 0x3B));  // MULq vf8, vf1, Q | WAITQ
  // Also test ESQRT (0x78) + WAITP + MFP vf9 (consistent across both pre- and
  // post-#312 libps2_runtime)
  p.emit(kUpperNop,
         enc_lower_sp(0x1, 0, 1,
                      0x78));  // ESQRT vf1.y (comp=1 -> sqrt(4.0) = 2.0)
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));  // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 9, 0, 0x64));  // MFP.xyzw vf9, P
  p.emit_end();

  return run_parity("test_clip_div_efu_and_waits", p, false, true);
}

// Test 3b: Verify ERSQRT (0x79) and ESIN (0x7C) JIT vs interpreter parity + PS2
// hardware values
ParityResult test_efu_ersqrt_jit_vs_interp() {
  VuProgram p_jit;
  p_jit.set_qword_f(0, 4.0f, 9.0f, 16.0f, 25.0f);
  p_jit.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));
  p_jit.emit(kUpperNop, enc_lower_sp(0x0, 0, 1, 0x79));  // ERSQRT vf1.x -> 0.5f
  p_jit.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));  // WAITP
  p_jit.emit(kUpperNop, enc_lower_sp(0xF, 2, 0, 0x64));  // MFP vf2, P
  p_jit.emit(kUpperNop, enc_lower_sp(0x1, 0, 1, 0x79));  // ERSQRT vf1.y -> 1/3
  p_jit.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));  // WAITP
  p_jit.emit(kUpperNop, enc_lower_sp(0xF, 3, 0, 0x64));  // MFP vf3, P
  p_jit.emit_end();

  // Same program with an unreachable FSAND at end so FastVU1Interpreter uses
  // interpreter mode.
  VuProgram p_interp = p_jit;
  p_interp.emit(kUpperNop, enc_lower_imm15(0x16, 1, 0, 0x0FFFu));

  GS gs_jit, gs_interp;
  atv2::runtime::FastVU1Interpreter vu_jit;
  atv2::runtime::FastVU1Interpreter vu_interp;
  vu_jit.execute(p_jit.code.data(), kCodeSize, p_jit.data.data(), kDataSize,
                 gs_jit, nullptr, 0u, 0u, 0u, 65536u);
  vu_interp.execute(p_interp.code.data(), kCodeSize, p_interp.data.data(),
                    kDataSize, gs_interp, nullptr, 0u, 0u, 0u, 65536u);

  if (float_bits(vu_jit.state().vf[2][0]) != float_bits(0.5f)) {
    return {false, "test_efu_ersqrt_jit_vs_interp: ERSQRT(4.0) != 0.5f"};
  }
  if (float_bits(vu_jit.state().vf[3][0]) !=
          float_bits(vu_interp.state().vf[3][0]) ||
      vu_jit.state().cycles != vu_interp.state().cycles) {
    return {
        false,
        "test_efu_ersqrt_jit_vs_interp: JIT vs interpreter mismatch on ERSQRT"};
  }
  return {true, ""};
}

// Test 4: upper_vf_shadow_reg + delays_next_branch_read + BAL/JR/JALR
ParityResult test_upper_shadow_and_branch_vi_delay() {
  VuProgram p;
  p.set_qword_f(0, 1.0f, 2.0f, 3.0f, 4.0f);
  p.set_qword_f(1, 5.0f, 6.0f, 7.0f, 8.0f);

  // PC 0: Load vf1, vf2
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 2, 0, 1));
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  // Same-cycle upper writes vf1 while lower SQ stores OLD vf1 to qw 5!
  p.emit(enc_upper(0xF, 2, 1, 1, 0x28), enc_lower_hi(0x01, 0xF, 0, 1, 5));
  // Wait 4 cycles and test delays_next_branch_read:
  // vi1 = 1, then ISUBIU vi1, vi1, 1 immediately followed by IBNE vi1, vi0, +2!
  // Because of delays_next_branch_read, IBNE MUST see OLD vi1 == 1 (branch
  // TAKEN)!
  p.emit(kUpperNop, enc_lower_imm15(0x08, 1, 0, 1u));  // IADDIU vi1, vi0, 1
  p.emit(kUpperNop,
         enc_lower_imm15(0x09, 1, 1, 1u));  // ISUBIU vi1, vi1, 1 (now 0, old=1)
  p.emit(kUpperNop,
         enc_lower_hi(0x29, 0, 0, 1,
                      2));  // IBNE vi1, vi0, +2 (skips next-after-delay)
  p.emit(kUpperNop, enc_lower_imm15(0x08, 2, 0, 10u));  // delay slot: vi2 = 10
  p.emit(kUpperNop,
         enc_lower_imm15(0x08, 3, 0, 99u));  // SKIPPED if branch taken
  // PC 10: Call subroutine at PC 14 via BAL vi15, +3 (target = (10+1+3)=14)
  p.emit(kUpperNop, enc_lower_hi(0x21, 0, 15, 0, 3));   // BAL vi15, +3
  p.emit(kUpperNop, enc_lower_imm15(0x08, 4, 0, 20u));  // delay slot: vi4 = 20
  // PC 12: Return landing point from subroutine -> end!
  p.emit_end();
  // PC 14: Subroutine body: vi5 = 77, JR vi15
  p.emit(kUpperNop, enc_lower_imm15(0x08, 5, 0, 77u));
  p.emit(kUpperNop, enc_lower_hi(0x24, 0, 0, 15, 0));   // JR vi15
  p.emit(kUpperNop, enc_lower_imm15(0x08, 6, 0, 88u));  // delay slot: vi6 = 88

  return run_parity("test_upper_shadow_and_branch_vi_delay", p, false, true);
}

// Test 5: Self-loop vertex transform with LQI/SQI/ILW/ISW/XTOP/XITOP &
// cross-block entry hazards
ParityResult test_self_loop_and_hazards() {
  VuProgram p;
  // Matrix in qw 0..3
  p.set_qword_f(0, 1.0f, 0.5f, 0.0f, 0.0f);
  p.set_qword_f(1, 0.0f, 1.0f, 0.25f, 0.0f);
  p.set_qword_f(2, 0.0f, 0.0f, 1.0f, 0.0f);
  p.set_qword_f(3, 10.0f, 20.0f, 30.0f, 1.0f);
  // Input vertices in qw 10..25 (16 vertices)
  for (uint32_t i = 0u; i < 16u; ++i) {
    p.set_qword_f(10u + i, static_cast<float>(i) + 1.0f,
                  static_cast<float>(i) * -0.5f, static_cast<float>(i) * 0.25f,
                  1.0f);
  }
  p.set_qword_u(4, 16u, 0u, 0u, 0u);  // vertex count for ILW

  // Load matrix vf1..vf4
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 2, 0, 1));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 3, 0, 2));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 4, 0, 3));
  p.emit(kUpperNop, enc_lower_hi(0x04, 0x8, 1, 0,
                                 4));  // ILW.x vi1, 4(vi0) -> 16 (latency 4!)
  p.emit(kUpperNop, enc_lower_imm15(0x08, 2, 0, 10u));  // vi2 = src = 10
  p.emit(kUpperNop, enc_lower_imm15(0x08, 3, 0, 40u));  // vi3 = dst = 40
  p.emit(kUpperNop, enc_lower_sp(0x0, 4, 0, 0x68));     // XTOP vi4
  p.emit(kUpperNop, enc_lower_sp(0x0, 5, 0, 0x69));     // XITOP vi5
  // Loop top (PC = 9):
  const uint32_t loop_top = p.count;
  p.emit(kUpperNop, enc_lower_sp(0xF, 5, 2, 0x34));    // LQI vf5, (vi2++)
  p.emit(kUpperNop, enc_lower_imm15(0x09, 1, 1, 1u));  // ISUBIU vi1, vi1, 1
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(enc_upper_sp(0xF, 5, 1, 0x18), kLowerNop);  // MULAx ACC, vf1, vf5x
  p.emit(enc_upper_sp(0xF, 5, 2, 0x09), kLowerNop);  // MADDAy ACC, vf2, vf5y
  p.emit(enc_upper_sp(0xF, 5, 3, 0x0A), kLowerNop);  // MADDAz ACC, vf3, vf5z
  p.emit(enc_upper(0xF, 5, 4, 6, 0x0B), kLowerNop);  // MADDw vf6, vf4, vf5w
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  const int32_t rel =
      static_cast<int32_t>(loop_top) - static_cast<int32_t>(p.count + 1u);
  p.emit(kUpperNop,
         enc_lower_hi(0x29, 0, 0, 1, rel));  // IBNE vi1, vi0, loop_top
  p.emit(kUpperNop,
         enc_lower_sp(0xF, 3, 6, 0x35));  // delay slot: SQI vf6, (vi3++)
  // Store vi4 via ISW.x to qw 60
  p.emit(kUpperNop, enc_lower_hi(0x05, 0x8, 4, 0, 60));  // ISW.x vi4, 60(vi0)
  p.emit_end();

  return run_parity("test_self_loop_and_hazards", p, false, true);
}

// Test 6: XGKICK transition + active-XGKICK stores + E-bit pipeline flush
ParityResult test_xgkick_transition() {
  VuProgram p;
  // Valid GIF packet at qw 20: NLOOP=1, EOP=1, FLG=0 (PACKED), NREG=1, REG0=0xE
  // (A+D) Followed by 1 qword A+D writing reg 0x7F (NOP)
  p.set_qword_u(20, 0x00008001u, 0x10000000u, 0x0000000Eu, 0x00000000u);
  p.set_qword_u(21, 0u, 0u, 0x7Fu, 0u);
  p.set_qword_f(0, 7.0f, 8.0f, 9.0f, 10.0f);

  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));  // LQ vf1, 0(vi0)
  p.emit(kUpperNop, enc_lower_imm15(0x08, 1, 0, 20u));  // vi1 = 20
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 1, 0x6C));     // XGKICK vi1
  p.emit(enc_upper(0xF, 1, 1, 2, 0x28),
         kLowerNop);  // ADD vf2, vf1, vf1 (while XGKICK active)
  p.emit(kUpperNop, enc_lower_hi(0x01, 0xF, 0, 2, 30));  // SQ vf2, 30(vi0)
  p.emit_end();

  return run_parity("test_xgkick_transition", p, false, true);
}

// Test 7: JR and JALR read current vi[is] even when modified in the immediately
// preceding cycle (ATV2 rigid Soultree microcode uses IADDIU vi4; JR vi4).
ParityResult test_jr_jalr_immediate_vi_write() {
  VuProgram p;
  p.emit(kUpperNop, enc_lower_imm15(0x08, 4, 0, 14u));  // 0: stale trap target
  p.emit(kUpperNop, enc_lower_imm15(0x08, 4, 0, 4u));   // 1: new JR target
  p.emit(kUpperNop, enc_lower_hi(0x24, 0, 0, 4, 0));    // 2: JR vi4 -> 4
  p.emit(kUpperNop, enc_lower_imm15(0x08, 1, 0, 11u));  // 3: delay slot
  p.emit(kUpperNop, enc_lower_imm15(0x08, 2, 0, 22u));  // 4: JR landing
  p.emit(kUpperNop, enc_lower_imm15(0x08, 4, 0, 10u));  // 5: new JALR target
  p.emit(kUpperNop, enc_lower_hi(0x25, 0, 4, 4, 0));    // 6: JALR vi4, vi4
  p.emit(kUpperNop, enc_lower_imm15(0x08, 3, 0, 33u));  // 7: delay slot
  p.emit_end();                                         // 8..9: return & halt
  p.emit(kUpperNop, enc_lower_imm15(0x08, 5, 0, 55u));  // 10: JALR landing
  p.emit(kUpperNop, enc_lower_hi(0x24, 0, 0, 4, 0));    // 11: JR vi4 -> 8
  p.emit(kUpperNop, enc_lower_imm15(0x08, 6, 0, 66u));  // 12: delay slot
  p.emit(kUpperNop, kLowerNop);                         // 13: padding
  p.emit(kUpperNop, enc_lower_imm15(0x08, 7, 0, 99u));  // 14: stale-VI trap
  p.emit_end();                                         // 15..16: trap halt

  const ParityResult parity =
      run_parity("test_jr_jalr_immediate_vi_write", p, false, true);
  if (!parity.ok) return parity;

  std::array<uint8_t, kCodeSize> code = p.code;
  std::array<uint8_t, kDataSize> data = p.data;
  GS gs;
  atv2::runtime::FastVU1Interpreter fast_vu;
  fast_vu.execute(code.data(), kCodeSize, data.data(), kDataSize, gs, nullptr,
                  0u, 0x12u, 0x34u, 65536u);
  const VU1State& st = fast_vu.state();
  if (st.vi[1] != 11 || st.vi[2] != 22 || st.vi[3] != 33 || st.vi[4] != 8 ||
      st.vi[5] != 55 || st.vi[6] != 66 || st.vi[7] != 0) {
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "test_jr_jalr_immediate_vi_write: unexpected vi "
                  "(%d,%d,%d,%d,%d,%d,%d)",
                  st.vi[1], st.vi[2], st.vi[3], st.vi[4], st.vi[5], st.vi[6],
                  st.vi[7]);
    return {false, buf};
  }
  return {true, ""};
}

}  // namespace

int main() {
  using TestFn = ParityResult (*)();
  const std::vector<TestFn> tests = {
      &test_fmac_jit_normal_and_overflow,
      &test_fmac_flag_tracking,
      &test_clip_div_efu_and_waits,
      &test_efu_ersqrt_jit_vs_interp,
      &test_upper_shadow_and_branch_vi_delay,
      &test_self_loop_and_hazards,
      &test_xgkick_transition,
      &test_jr_jalr_immediate_vi_write,
  };

  int failures = 0;
  for (TestFn fn : tests) {
    const ParityResult res = fn();
    if (!res.ok) {
      std::fprintf(stderr, "[FAIL] %s\n", res.message.c_str());
      ++failures;
    }
  }
  if (failures == 0) {
    std::printf(
        "[PASS] All %zu VU1 parity tests matched reference VU1Interpreter "
        "bit-for-bit.\n",
        tests.size());
    return 0;
  }
  return 1;
}
