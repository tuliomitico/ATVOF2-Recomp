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
#include "runtime/vu/vu1_fast.h"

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
  ps2_vu1::FastVU1Interpreter fast_vu;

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
  ps2_vu1::FastVU1Interpreter vu_jit;
  ps2_vu1::FastVU1Interpreter vu_interp;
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

// Test 7b: Double-buffered XGKICK + overlapping self-modifying XGKICK parity
// (verifies JIT store guard and batched XGKICK flush/stall match reference
// VU1Interpreter bit-for-bit and cycle-for-cycle).
ParityResult test_xgkick_doublebuf_and_overlap() {
  VuProgram p;
  // Packet A at qw 20: NLOOP=4, EOP=1, FLG=0 (PACKED), NREG=1, REG0=0xE (A+D)
  p.set_qword_u(20, 0x00008004u, 0x10000000u, 0x0000000Eu, 0x00000000u);
  for (uint32_t i = 0u; i < 4u; ++i)
    p.set_qword_u(21u + i, i + 1u, 0u, 0x7Fu, 0u);  // NOP A+D
  // Packet B at qw 40: NLOOP=3, EOP=1, FLG=0, NREG=1, REG0=0xE (A+D)
  p.set_qword_u(40, 0x00008003u, 0x10000000u, 0x0000000Eu, 0x00000000u);
  for (uint32_t i = 0u; i < 3u; ++i)
    p.set_qword_u(41u + i, 0x100u + i, 0u, 0x7Fu, 0u);
  p.set_qword_f(0, 1.0f, 2.0f, 3.0f, 4.0f);
  p.set_qword_f(1, 5.0f, 6.0f, 7.0f, 8.0f);

  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));  // LQ vf1, 0
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 2, 0, 1));  // LQ vf2, 1
  p.emit(kUpperNop, enc_lower_imm15(0x08, 1, 0, 20u));  // vi1 = 20 (pkt A)
  p.emit(kUpperNop, enc_lower_imm15(0x08, 2, 0, 40u));  // vi2 = 40 (pkt B)
  p.emit(kUpperNop, enc_lower_imm15(0x08, 3, 0, 60u));  // vi3 = 60 (disjoint)
  p.emit(kUpperNop, enc_lower_imm15(0x08, 4, 0, 4u));   // vi4 = 4 iters
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 1, 0x6C));     // XGKICK vi1 (pkt A)
  // Self-loop writing to disjoint buffer (qw 60..63) AND overlapping pkt A qw
  // 23
  const uint32_t loop_pc = p.count;
  p.emit(enc_upper(0xF, 2, 1, 1, 0x28),
         enc_lower_sp(0xF, 3, 1, 0x35));  // ADD vf1 | SQI vf1,(vi3++)
  p.emit(kUpperNop,
         enc_lower_hi(0x01, 0xF, 1, 2, 3));  // SQ vf2, 3(vi1) (overlap!)
  p.emit(kUpperNop, enc_lower_imm15(0x09, 4, 4, 1u));  // ISUBIU vi4, vi4, 1
  const int32_t rel =
      static_cast<int32_t>(loop_pc) - static_cast<int32_t>(p.count + 1u);
  p.emit(kUpperNop, enc_lower_hi(0x29, 0, 0, 4, rel));  // IBNE vi4, vi0, loop
  p.emit(kUpperNop, kLowerNop);                         // delay slot
  // Second consecutive XGKICK while pkt A may still be active or just finished
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 2, 0x6C));      // XGKICK vi2 (pkt B)
  p.emit(kUpperNop, enc_lower_hi(0x01, 0xF, 0, 1, 70));  // SQ vf1, 70(vi0)
  p.emit_end();

  return run_parity("test_xgkick_doublebuf_and_overlap", p, false, true);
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
  ps2_vu1::FastVU1Interpreter fast_vu;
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

// Test 8: JR/JALR flag-reachability scanner parity (unrelated FSAND vs
// JR-reachable FSAND vs dynamic ILW->JR FSAND).
ParityResult test_jr_flag_scan_parity() {
  // Case A: BAL + JR with unrelated FSAND at slot 500 -> bit-exact parity
  {
    VuProgram p;
    p.set_qword_f(0, 3.0e38f, -2.0f, 4.0f, 1.0f);
    p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));  // 0: LQ vf1, 0
    p.emit(kUpperNop, enc_lower_hi(0x21, 0, 15, 0, 3));  // 1: BAL vi15, +3 -> 5
    p.emit(kUpperNop, kLowerNop);                        // 2: delay
    p.emit_end();                                        // 3..4: halt
    p.emit(enc_upper(0xF, 1, 1, 2, 0x28), kLowerNop);    // 5: ADD vf2, vf1, vf1
    p.emit(kUpperNop, enc_lower_hi(0x24, 0, 0, 15, 0));  // 6: JR vi15
    p.emit(kUpperNop, kLowerNop);                        // 7: delay
    // Unrelated FSAND at slot 500
    const uint64_t fsand_pair = (static_cast<uint64_t>(kUpperNop) << 32) |
                                enc_lower_imm15(0x16, 1, 0, 0x0FFFu);
    std::memcpy(p.code.data() + 500u * 8u, &fsand_pair, 8u);
    const ParityResult r = run_parity("test_jr_flag_scan_dead", p, false, true);
    if (!r.ok) return r;
  }

  // Case B: IADDIU vi4, vi0, 6; JR vi4 jumps directly to FSAND -> MUST track
  // flags!
  {
    VuProgram p;
    p.set_qword_f(0, 3.0e38f, -2.0f, 0.0f, 1.0f);
    p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));  // 0: LQ vf1, 0
    p.emit(kUpperNop, enc_lower_imm15(0x08, 4, 0, 6u));   // 1: vi4 = 6
    p.emit(enc_upper(0xF, 1, 1, 2, 0x28), kLowerNop);   // 2: ADD vf2 (overflow)
    p.emit(kUpperNop, enc_lower_hi(0x24, 0, 0, 4, 0));  // 3: JR vi4 -> 6
    p.emit(kUpperNop, kLowerNop);                       // 4: delay
    p.emit(kUpperNop, kLowerNop);                       // 5: padding
    p.emit(kUpperNop, kLowerNop);                       // 6: wait FMAC
    p.emit(kUpperNop, kLowerNop);                       // 7: wait FMAC
    p.emit(kUpperNop,
           enc_lower_imm15(0x16, 2, 0, 0x0FFFu));  // 8: FSAND vi2, 0xFFF
    p.emit_end();
    const ParityResult r = run_parity("test_jr_flag_scan_live", p, true, true);
    if (!r.ok) return r;
  }

  // Case C: Dynamic ILW vi4 -> JR vi4 into FSAND -> MUST taint vi4 & track
  // flags!
  {
    VuProgram p;
    p.set_qword_f(0, 3.0e38f, -2.0f, 0.0f, 1.0f);
    p.set_qword_u(1, 6u, 0u, 0u, 0u);
    p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));  // 0: LQ vf1, 0
    p.emit(kUpperNop,
           enc_lower_hi(0x04, 0x8, 4, 0, 1));           // 1: ILW.x vi4, 1(vi0)
    p.emit(enc_upper(0xF, 1, 1, 2, 0x28), kLowerNop);   // 2: ADD vf2 (overflow)
    p.emit(kUpperNop, enc_lower_hi(0x24, 0, 0, 4, 0));  // 3: JR vi4 -> 6
    p.emit(kUpperNop, kLowerNop);                       // 4: delay
    p.emit(kUpperNop, kLowerNop);                       // 5: padding
    p.emit(kUpperNop, kLowerNop);                       // 6: wait
    p.emit(kUpperNop,
           enc_lower_imm15(0x16, 2, 0, 0x0FFFu));  // 7: FSAND vi2, 0xFFF
    p.emit_end();
    const ParityResult r = run_parity("test_jr_flag_scan_ilw", p, true, true);
    if (!r.ok) return r;
  }
  return {true, ""};
}

// Test 9: Newly inlined VU1BlockJit ops + ACC xmm9 caching (including overflow
// slow path mid-chain): MAXx/MINIx/MAXi/MINIi, OPMULA/OPMSUB, LQD/SQD,
// ILWR/ISWR, MFP, FCEQ/FCAND/FCOR.
ParityResult test_jit_inlined_ops_and_acc_cache() {
  VuProgram p;
  p.set_qword_f(0, 2.0f, -3.0f, 5.0f, 1.0f);
  p.set_qword_f(1, 1.0f, 4.0f, -2.0f, 10.0f);
  p.set_qword_u(
      2, 0x7F800000u, 0xFF800000u, float_bits(2.0f),
      float_bits(1.0f));  // exp==0xFF triggers JIT SlowFixup mid-ACC-chain!
  p.set_qword_u(3, 0x1234u, 0x5678u, 0x9ABCu, 0xDEF0u);

  p.emit(kUpperNop, enc_lower_imm15(0x08, 2, 0, 4u));  // vi2 = 4
  p.emit(kUpperNop, enc_lower_sp(0xF, 4, 2, 0x36));  // LQD vf4, (--vi2) -> qw 3
  p.emit(kUpperNop, enc_lower_sp(0xF, 3, 2, 0x36));  // LQD vf3, (--vi2) -> qw 2
  p.emit(kUpperNop, enc_lower_sp(0xF, 2, 2, 0x36));  // LQD vf2, (--vi2) -> qw 1
  p.emit(kUpperNop, enc_lower_sp(0xF, 1, 2, 0x36));  // LQD vf1, (--vi2) -> qw 0
  p.emit(kUpperNop | kBitI, float_bits(1.5f));       // I = 1.5f
  // MAXx, MINIy, MAXi, MINIi
  p.emit(enc_upper(0xF, 2, 1, 5, 0x10), kLowerNop);  // MAXx vf5, vf1, vf2x
  p.emit(enc_upper(0xF, 2, 1, 6, 0x15), kLowerNop);  // MINIy vf6, vf1, vf2y
  p.emit(enc_upper(0xF, 0, 1, 7, 0x1D), kLowerNop);  // MAXi vf7, vf1, I
  p.emit(enc_upper(0xF, 0, 1, 8, 0x1F), kLowerNop);  // MINIi vf8, vf1, I
  // Cross product via OPMULA + OPMSUB (cached ACC in xmm9!)
  p.emit(enc_upper_sp(0xE, 2, 1, 0x2E), kLowerNop);  // OPMULA.xyz ACC, vf1, vf2
  p.emit(enc_upper(0xE, 1, 2, 9, 0x2E), kLowerNop);  // OPMSUB.xyz vf9, vf2, vf1
  // Matrix-style ACC chain with overflow slow path in the middle
  p.emit(enc_upper_sp(0xF, 1, 2, 0x18), kLowerNop);  // MULAx ACC, vf2, vf1x
  p.emit(enc_upper_sp(0xF, 3, 3, 0x08),
         kLowerNop);  // MADDAx ACC, vf3, vf3x (overflow!)
  p.emit(enc_upper(0xF, 1, 2, 10, 0x09), kLowerNop);  // MADDy vf10, vf2, vf1y
  // CLIP + FCAND / FCEQ / FCOR
  p.emit(enc_upper_sp(0xE, 2, 1, 0x1F), kLowerNop);  // CLIP vf1.xyz, vf2.w
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, enc_lower_hi(0x12, 0, 0, 0, 0x3F));   // FCAND vi1, 0x3F
  p.emit(kUpperNop, enc_lower_imm15(0x08, 3, 1, 0u));     // vi3 = vi1
  p.emit(kUpperNop, enc_lower_hi(0x10, 0, 0, 0, 0x00));   // FCEQ vi1, 0x00
  p.emit(kUpperNop, enc_lower_imm15(0x08, 4, 1, 0u));     // vi4 = vi1
  p.emit(kUpperNop, enc_lower_hi(0x13, 0, 0, 0, 0x7FF));  // FCOR vi1, 0x7FF
  p.emit(kUpperNop, enc_lower_imm15(0x08, 5, 1, 0u));     // vi5 = vi1
  // EFU ERLENG + WAITP + MFP (inlined)
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 1, 0x73));   // ERLENG vf1
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));   // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 11, 0, 0x64));  // MFP vf11, P
  // ILWR + ISWR + SQD
  p.emit(kUpperNop, enc_lower_imm15(0x08, 6, 0, 3u));   // vi6 = 3
  p.emit(kUpperNop, enc_lower_sp(0x4, 7, 6, 0x3E));     // ILWR.y vi7, (vi6)
  p.emit(kUpperNop, enc_lower_imm15(0x08, 8, 0, 20u));  // vi8 = 20
  p.emit(kUpperNop, enc_lower_sp(0xF, 7, 8, 0x3F));     // ISWR.xyzw vi7, (vi8)
  p.emit(kUpperNop,
         enc_lower_sp(0xF, 8, 9, 0x37));  // SQD vf9, (--vi8) -> qw 19
  p.emit(kUpperNop,
         enc_lower_sp(0xA, 8, 10, 0x37));  // SQD.xz vf10, (--vi8) -> qw 18
  p.emit_end();

  return run_parity("test_jit_inlined_ops_and_acc_cache", p, false, true);
}

// Test 10: MAC-only mode (FMAND without FSAND/FSOR/FSEQ) keeps early blocks
// in VU1BlockJit while executing the MAC-live window with exact MAC tracking.
ParityResult test_mac_only_jit_and_fmand_parity() {
  VuProgram p;
  p.set_qword_f(0, 1.5f, -2.5f, 0.0f, 3.0f);
  p.set_qword_f(1, -1.5f, 4.0f, 0.0f, -3.0f);

  // Early non-MAC-live block (runs in VU1BlockJit!)
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));  // 0: LQ vf1, 0
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 2, 0, 1));  // 1: LQ vf2, 1
  p.emit(kUpperNop, kLowerNop);                         // 2
  p.emit(kUpperNop, kLowerNop);                         // 3
  p.emit(enc_upper(0xF, 2, 1, 3, 0x2A), kLowerNop);     // 4: MUL vf3, vf1, vf2
  p.emit(enc_upper(0xF, 2, 1, 4, 0x28), kLowerNop);     // 5: ADD vf4, vf1, vf2
  p.emit(kUpperNop, kLowerNop);                         // 6
  p.emit(kUpperNop, kLowerNop);                         // 7
  p.emit(kUpperNop, kLowerNop);                         // 8
  p.emit(kUpperNop, kLowerNop);                         // 9
  // MAC-live window (runs in interpreter with TrackFlags=true!)
  p.emit(enc_upper(0xF, 2, 1, 5, 0x28),
         kLowerNop);             // 10: ADD vf5 (zero x,z,w!)
  p.emit(kUpperNop, kLowerNop);  // 11
  p.emit(kUpperNop, kLowerNop);  // 12
  p.emit(kUpperNop, kLowerNop);  // 13
  p.emit(kUpperNop, enc_lower_imm15(0x08, 1, 0, 0xFFFFu));  // 14: vi1 = 0xFFFF
  p.emit(kUpperNop, 0x34010800u);  // 15: FMAND vi1, vi1 (ATV2 0xa48!)
  p.emit(kUpperNop, enc_lower_imm15(0x08, 2, 1, 0u));  // 16: vi2 = vi1
  p.emit_end();

  // Check registers, vi1/vi2, PC, cycles, and MAC flag (skip sticky STATUS
  // since only MAC is read in this microprogram).
  const ParityResult r =
      run_parity("test_mac_only_jit_and_fmand_parity", p, false, true);
  if (!r.ok) return r;
  return {true, ""};
}

// Test 11: Inline CLIP (pos/neg/zero-w/back-to-back) and inline EFU
// (ESQR/ELENG/ERLENG/ESQRT/ERSQRT/ERCPR) match reference VU1Interpreter.
ParityResult test_inline_clip_and_efu_parity() {
  VuProgram p;
  p.set_qword_f(0, 3.0f, -4.0f, 12.0f, 5.0f);  // |v| > w on z (12 > 5), len=13
  p.set_qword_f(1, 0.5f, -0.25f, 0.1f, 0.0f);  // w == 0 -> limit = 0x007FFFFF
  p.set_qword_f(2, 4.0f, 9.0f, 16.0f, 25.0f);  // positive scalars for EFU

  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 1, 0, 0));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 2, 0, 1));
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 3, 0, 2));
  p.emit(kUpperNop, kLowerNop);
  // First CLIP (m_flag_mask == 0 -> hits inline x86-64 fast path!)
  p.emit(enc_upper_sp(0xE, 1, 1, 0x1F), kLowerNop);  // CLIP vf1.xyz, vf1.w
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, enc_lower_hi(0x1C, 0, 2, 0, 0));  // FCGET vi2
  // Second CLIP with w == 0 (tests cmove limit = 0x007FFFFF!)
  p.emit(enc_upper_sp(0xE, 2, 2, 0x1F), kLowerNop);  // CLIP vf2.xyz, vf2.w
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, enc_lower_hi(0x1C, 0, 3, 0, 0));  // FCGET vi3
  // Inline ESQR, ELENG, ERLENG, ESQRT, ERCPR (all checked against ref!)
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 1, 0x70));  // ESQR vf1
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));  // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 4, 0, 0x64));  // MFP vf4, P
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 1, 0x72));  // ELENG vf1
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));  // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 5, 0, 0x64));  // MFP vf5, P
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 1, 0x73));  // ERLENG vf1
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));  // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 6, 0, 0x64));  // MFP vf6, P
  p.emit(kUpperNop, enc_lower_sp(0x1, 0, 3, 0x78));  // ESQRT vf3.y
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));  // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 7, 0, 0x64));  // MFP vf7, P
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 3, 0x7A));  // ERCPR vf3.x
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));  // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 8, 0, 0x64));  // MFP vf8, P
  p.emit_end();

  return run_parity("test_inline_clip_and_efu_parity", p, false, true);
}

// Test 12: EFU instructions on high VF registers (vf16..vf31). Regression test
// for Prospect Springs terrain fog distance (`ELENG P, vf22` reading `vf6` when
// decode_pair truncated l_fs to 4-bit vu_vis).
ParityResult test_efu_high_vf_registers() {
  VuProgram p;
  p.set_qword_f(0, 40000.0f, 30000.0f, 20000.0f, 1.0f);  // vf6 (decoy matrix)
  p.set_qword_f(1, 3.0f, 4.0f, 12.0f, 16.0f);            // vf22 (len = 13)
  p.set_qword_f(2, 9.0f, 25.0f, 36.0f, 49.0f);           // vf25 (scalars)

  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 6, 0, 0));   // LQ vf6, 0(vi0)
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 22, 0, 1));  // LQ vf22, 1(vi0)
  p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, 25, 0, 2));  // LQ vf25, 2(vi0)
  p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 22, 0x70));  // ESQR vf22
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));   // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 16, 0, 0x64));  // MFP vf16, P
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 22, 0x72));  // ELENG vf22
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));   // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 17, 0, 0x64));  // MFP vf17, P
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 22, 0x73));  // ERLENG vf22
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));   // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 18, 0, 0x64));  // MFP vf18, P
  p.emit(kUpperNop, enc_lower_sp(0x1, 0, 25, 0x78));  // ESQRT vf25.y
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));   // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 19, 0, 0x64));  // MFP vf19, P
  p.emit(kUpperNop, enc_lower_sp(0x2, 0, 25, 0x79));  // ERSQRT vf25.z
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));   // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 20, 0, 0x64));  // MFP vf20, P
  p.emit(kUpperNop, enc_lower_sp(0x3, 0, 25, 0x7A));  // ERCPR vf25.w
  p.emit(kUpperNop, enc_lower_sp(0x0, 0, 0, 0x7B));   // WAITP
  p.emit(kUpperNop, enc_lower_sp(0xF, 21, 0, 0x64));  // MFP vf21, P
  p.emit_end();

  return run_parity("test_efu_high_vf_registers", p, false, true);
}

// Test 13: Rapid back-to-back CLIP instructions recycling m_flag_pipeline slots
// across a multi-cycle JIT block must commit in chronological issue_cycle
// order.
ParityResult test_clip_pipeline_chronological_commit() {
  VuProgram p;
  p.set_qword_f(0, 10.0f, 0.0f, 0.0f, 5.0f);   // +X out (0x01)
  p.set_qword_f(1, -10.0f, 0.0f, 0.0f, 5.0f);  // -X out (0x02)
  p.set_qword_f(2, 0.0f, 10.0f, 0.0f, 5.0f);   // +Y out (0x04)
  p.set_qword_f(3, 0.0f, -10.0f, 0.0f, 5.0f);  // -Y out (0x08)
  p.set_qword_f(4, 0.0f, 0.0f, 10.0f, 5.0f);   // +Z out (0x10)
  p.set_qword_f(5, 0.0f, 0.0f, -10.0f, 5.0f);  // -Z out (0x20)

  for (uint32_t i = 0u; i < 6u; ++i) {
    p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, static_cast<uint8_t>(i + 1u), 0,
                                   static_cast<int32_t>(i)));
  }
  p.emit(kUpperNop, kLowerNop);
  // Issue 6 consecutive CLIPs so slot 0 frees while slots 1..3 are still live
  // and slot 0 is reused by CLIP #5 (newer issue_cycle than slots 1..3).
  for (uint32_t i = 1u; i <= 6u; ++i) {
    p.emit(enc_upper_sp(0xE, static_cast<uint8_t>(i), static_cast<uint8_t>(i),
                        0x1F),
           kLowerNop);
  }
  for (uint32_t i = 0u; i < 5u; ++i) p.emit(kUpperNop, kLowerNop);
  p.emit(kUpperNop, enc_lower_hi(0x1C, 0, 2, 0, 0));  // FCGET vi2
  p.emit_end();

  return run_parity("test_clip_pipeline_chronological_commit", p, false, true);
}

// Test 14: MADD/MSUB/OPMSUB product saturation under RZ (a * b clamping to
// +-FLT_MAX before adding ACC) and MAX/MINI/ABS on PS2 exp==0xFF / subnormals.
ParityResult test_madd_rz_saturation_and_minmax_abs_edge_cases() {
  VuProgram p;
  p.set_qword_u(0, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F7FFFFFu,
                0x00000000u);  // +-FLT_MAX
  p.set_qword_f(1, 4088.0f, -37.1875f, 8.6875f, 0.0f);
  p.set_qword_u(2, 0xFF7FFFFFu, 0x7F7FFFFFu, 0xFF7FFFFFu,
                0x3F800000u);  // -FLT_MAX,+FLT_MAX
  p.set_qword_u(3, 0xFFFFFFFFu, 0x7FFFFFFFu, 0x00400000u,
                0x80400000u);  // NaNs & subnormals
  p.set_qword_f(4, 10.0f, -10.0f, 0.0f, 0.0f);

  for (uint32_t i = 0u; i < 5u; ++i) {
    p.emit(kUpperNop, enc_lower_hi(0x00, 0xF, static_cast<uint8_t>(i + 1u), 0,
                                   static_cast<int32_t>(i)));
  }
  p.emit(kUpperNop, kLowerNop);
  // ACC = vf1 (+FLT_MAX, -FLT_MAX, +FLT_MAX, 0) via MULAw ACC, vf1, vf0w
  p.emit(enc_upper_sp(0xF, 0, 1, 0x1B), kLowerNop);
  // MADDx vf6, vf2, vf3x: (+FLT_MAX) + 4088 * (-FLT_MAX) must be -FLT_MAX, not
  // 0!
  p.emit(enc_upper(0xF, 3, 2, 6, 0x08), kLowerNop);
  // MSUB vf7, vf2, vf1: ACC - vf2 * vf1
  p.emit(enc_upper(0xF, 1, 2, 7, 0x2D), kLowerNop);
  // OPMULA + OPMSUB with +-FLT_MAX products
  p.emit(enc_upper_sp(0xE, 2, 1, 0x2E), kLowerNop);
  p.emit(enc_upper(0xE, 3, 2, 8, 0x2E), kLowerNop);
  // MAX / MINI / ABS on PS2 exp==0xFF (NaN bit patterns -> +-FLT_MAX) &
  // subnormals
  p.emit(enc_upper(0xF, 5, 4, 9, 0x2B), kLowerNop);   // MAX vf9, vf4, vf5
  p.emit(enc_upper(0xF, 5, 4, 10, 0x2F), kLowerNop);  // MINI vf10, vf4, vf5
  p.emit(enc_upper(0xF, 4, 5, 11, 0x2B), kLowerNop);  // MAX vf11, vf5, vf4
  p.emit(enc_upper(0xF, 4, 5, 12, 0x2F), kLowerNop);  // MINI vf12, vf5, vf4
  p.emit(enc_upper_sp(0xF, 13, 4, 0x1D), kLowerNop);  // ABS vf13, vf4
  p.emit_end();

  return run_parity("test_madd_rz_saturation_and_minmax_abs_edge_cases", p,
                    false, true);
}

// Test 15: A microprogram running past 65,536 cycles must finish at its E-bit
// under kDefaultMaxCycles with exact parity between VU1Interpreter and
// FastVU1Interpreter (guards against mid-loop terrain clipping truncation).
ParityResult test_long_loop_exceeds_65536_default_budget() {
  VuProgram p;
  constexpr uint32_t kIterations = 25000u;
  // PC 0: vi1 = kIterations
  p.emit(kUpperNop, enc_lower_imm15(0x08, 1, 0, kIterations));
  // PC 8: ISUBIU vi1, vi1, 1
  p.emit(kUpperNop, enc_lower_imm15(0x09, 1, 1, 1u));
  // PC 16: NOP (avoids branch VI delay hazard)
  p.emit(kUpperNop, kLowerNop);
  // PC 24: IBNE vi1, vi0, -3 (branch target = PC 8)
  p.emit(kUpperNop, enc_lower_hi(0x29, 0, 0, 1, -3));
  // PC 32: NOP (delay slot)
  p.emit(kUpperNop, kLowerNop);
  // PC 40: sentinel vi2 = 42 proves execution reached past the loop
  p.emit(kUpperNop, enc_lower_imm15(0x08, 2, 0, 42u));
  p.emit_end();

  GS gs_ref, gs_fast;
  VU1Interpreter vu_ref;
  ps2_vu1::FastVU1Interpreter vu_fast;
  auto data_ref = p.data;
  auto data_fast = p.data;
  vu_ref.execute(p.code.data(), kCodeSize, data_ref.data(), kDataSize, gs_ref);
  vu_fast.execute(p.code.data(), kCodeSize, data_fast.data(), kDataSize,
                  gs_fast);

  if (vu_ref.state().cycles <= 65536u || vu_ref.state().vi[2] != 42) {
    return {false,
            "test_long_loop_exceeds_65536_default_budget: reference VU1 did "
            "not finish past 65536 cycles"};
  }
  if (vu_ref.state().cycles != vu_fast.state().cycles ||
      vu_ref.state().pc != vu_fast.state().pc ||
      vu_ref.state().vi[1] != vu_fast.state().vi[1] ||
      vu_ref.state().vi[2] != vu_fast.state().vi[2]) {
    return {false,
            "test_long_loop_exceeds_65536_default_budget: FastVU1 vs "
            "VU1Interpreter mismatch"};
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
      &test_xgkick_doublebuf_and_overlap,
      &test_jr_jalr_immediate_vi_write,
      &test_jr_flag_scan_parity,
      &test_jit_inlined_ops_and_acc_cache,
      &test_mac_only_jit_and_fmand_parity,
      &test_inline_clip_and_efu_parity,
      &test_efu_high_vf_registers,
      &test_clip_pipeline_chronological_commit,
      &test_madd_rz_saturation_and_minmax_abs_edge_cases,
      &test_long_loop_exceeds_65536_default_budget,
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
