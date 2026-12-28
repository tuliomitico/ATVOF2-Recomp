#include "runtime/vu/vu1_jit.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

#include "runtime/vu/vu1_fast.h"

#if defined(__x86_64__) && defined(__linux__)
#include <sys/mman.h>
#endif

namespace ps2_vu1 {
namespace {

alignas(16) constexpr uint32_t kJitExpMask[4] = {0x7F800000u, 0x7F800000u,
                                                 0x7F800000u, 0x7F800000u};

alignas(16) constexpr uint32_t kJitDestMask[16][4] = {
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

alignas(16) constexpr float kJitItofInvScale[4][4] = {
    {1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f / 16.0f, 1.0f / 16.0f, 1.0f / 16.0f, 1.0f / 16.0f},
    {1.0f / 4096.0f, 1.0f / 4096.0f, 1.0f / 4096.0f, 1.0f / 4096.0f},
    {1.0f / 32768.0f, 1.0f / 32768.0f, 1.0f / 32768.0f, 1.0f / 32768.0f},
};

alignas(16) constexpr float kJitFtoiScale[4][4] = {
    {1.0f, 1.0f, 1.0f, 1.0f},
    {16.0f, 16.0f, 16.0f, 16.0f},
    {4096.0f, 4096.0f, 4096.0f, 4096.0f},
    {32768.0f, 32768.0f, 32768.0f, 32768.0f},
};

alignas(16) constexpr uint32_t kJitAbsMask[4] = {
    0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu, 0x7FFFFFFFu};

alignas(16) constexpr uint32_t kJitSignBit[4] = {
    0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};

inline uint64_t fnv1a_64(const uint8_t* data, uint32_t len) {
  uint64_t h = 14695981039346656037ull;
  for (uint32_t i = 0u; i < len; ++i) {
    h ^= data[i];
    h *= 1099511628211ull;
  }
  return h;
}

inline uint32_t normalize_imm_bits(uint32_t bits) {
  const uint32_t exp = (bits >> 23) & 0xFFu;
  if (exp == 0u) return bits & 0x80000000u;
  if (exp == 0xFFu) return (bits & 0x80000000u) | 0x7F7FFFFFu;
  return bits;
}

constexpr int32_t off_vf(uint8_t r) {
  return static_cast<int32_t>(offsetof(VU1State, vf)) +
         static_cast<int32_t>(r) * 16;
}
constexpr int32_t off_vi(uint8_t r) {
  return static_cast<int32_t>(offsetof(VU1State, vi)) +
         static_cast<int32_t>(r) * 4;
}
constexpr int32_t off_acc() {
  return static_cast<int32_t>(offsetof(VU1State, acc));
}
constexpr int32_t off_q() {
  return static_cast<int32_t>(offsetof(VU1State, q));
}
constexpr int32_t off_i() {
  return static_cast<int32_t>(offsetof(VU1State, i));
}
constexpr int32_t off_pc() {
  return static_cast<int32_t>(offsetof(VU1State, pc));
}
constexpr int32_t off_clip() {
  return static_cast<int32_t>(offsetof(VU1State, clip));
}
constexpr int32_t off_top() {
  return static_cast<int32_t>(offsetof(VU1State, top));
}
constexpr int32_t off_itop() {
  return static_cast<int32_t>(offsetof(VU1State, itop));
}

inline uint8_t vu_dest(uint32_t instr) {
  return static_cast<uint8_t>((instr >> 21) & 0xFu);
}
inline uint8_t vu_ft(uint32_t instr) {
  return static_cast<uint8_t>((instr >> 16) & 0x1Fu);
}
inline uint8_t vu_fs(uint32_t instr) {
  return static_cast<uint8_t>((instr >> 11) & 0x1Fu);
}
inline uint8_t vu_fd(uint32_t instr) {
  return static_cast<uint8_t>((instr >> 6) & 0x1Fu);
}

#if defined(__x86_64__) && defined(__linux__)

// Minimal x86-64 + SSE4.1 emitter.
// Register map during compiled block:
//   rbp = FastVU1Interpreter* self
//   rbx = VU1State* state
//   r12 = uint8_t* vu_data
//   r13d = uint32_t data_mask
//   r14 = uint64_t cycle
//   r15 = uint64_t budget_end
//   r10d = saved old VI value for delays_next_branch_read (preserved across 1
//   insn) r11b = branch taken flag (preserved across delay slot) rax, rcx, rdx,
//   rsi, rdi, r8, r9 = scratch xmm0..xmm7 = scratch (xmm6/xmm7 used for
//   upper_vf_shadow_reg save/restore)
struct X64Emit {
  uint8_t* base = nullptr;
  size_t pos = 0;
  size_t cap = 0;
  bool overflow = false;

  void u8(uint8_t v) {
    if (pos + 1u > cap) {
      overflow = true;
      return;
    }
    base[pos++] = v;
  }
  void u32(uint32_t v) {
    if (pos + 4u > cap) {
      overflow = true;
      return;
    }
    std::memcpy(base + pos, &v, 4u);
    pos += 4u;
  }
  void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
  void u64(uint64_t v) {
    if (pos + 8u > cap) {
      overflow = true;
      return;
    }
    std::memcpy(base + pos, &v, 8u);
    pos += 8u;
  }

  size_t emit_jcc_rel32(uint8_t cc) {
    u8(0x0F);
    u8(cc);
    const size_t patch = pos;
    i32(0);
    return patch;
  }
  size_t emit_jmp_rel32() {
    u8(0xE9);
    const size_t patch = pos;
    i32(0);
    return patch;
  }
  void patch_rel32(size_t patch_pos, size_t target_pos) {
    if (overflow) return;
    const int32_t rel =
        static_cast<int32_t>(static_cast<int64_t>(target_pos) -
                             static_cast<int64_t>(patch_pos + 4u));
    std::memcpy(base + patch_pos, &rel, 4u);
  }

  void prologue() {
    u8(0x53);  // push rbx
    u8(0x55);  // push rbp
    u8(0x41);
    u8(0x54);  // push r12
    u8(0x41);
    u8(0x55);  // push r13
    u8(0x41);
    u8(0x56);  // push r14
    u8(0x41);
    u8(0x57);  // push r15
    // 6 pushes (48B) + ret (8B) + 56B = 112B (16-byte aligned).
    // [rsp+0]=r11, [rsp+8]=old_vi, [rsp+16]=shadow_old_vf,
    // [rsp+32]=shadow_upper_vf
    u8(0x48);
    u8(0x83);
    u8(0xEC);
    u8(0x38);  // sub rsp, 56
    u8(0x48);
    u8(0x89);
    u8(0xFD);  // mov rbp, rdi (self)
    u8(0x48);
    u8(0x89);
    u8(0xF3);  // mov rbx, rsi (state)
    u8(0x49);
    u8(0x89);
    u8(0xD4);  // mov r12, rdx (vu_data)
    u8(0x41);
    u8(0x89);
    u8(0xCD);  // mov r13d, ecx (data_mask)
    u8(0x4D);
    u8(0x89);
    u8(0xC6);  // mov r14, r8 (cycle)
    u8(0x4D);
    u8(0x89);
    u8(0xCF);  // mov r15, r9 (budget_end)
  }

  void epilogue() {
    u8(0x4C);
    u8(0x89);
    u8(0xF0);  // mov rax, r14
    u8(0x48);
    u8(0x83);
    u8(0xC4);
    u8(0x38);  // add rsp, 56
    u8(0x41);
    u8(0x5F);  // pop r15
    u8(0x41);
    u8(0x5E);  // pop r14
    u8(0x41);
    u8(0x5D);  // pop r13
    u8(0x41);
    u8(0x5C);  // pop r12
    u8(0x5D);  // pop rbp
    u8(0x5B);  // pop rbx
    u8(0xC3);  // ret
  }

  // GPR helpers
  void mov_eax_state(int32_t disp) {
    u8(0x8B);
    u8(0x83);
    i32(disp);
  }  // mov eax, [rbx+disp]
  void mov_ecx_state(int32_t disp) {
    u8(0x8B);
    u8(0x8B);
    i32(disp);
  }  // mov ecx, [rbx+disp]
  void mov_state_eax(int32_t disp) {
    u8(0x89);
    u8(0x83);
    i32(disp);
  }  // mov [rbx+disp], eax
  void mov_state_imm32(int32_t disp, uint32_t imm) {
    u8(0xC7);
    u8(0x83);
    i32(disp);
    u32(imm);
  }
  void movsx_eax_state16(int32_t disp) {
    u8(0x0F);
    u8(0xBF);
    u8(0x83);
    i32(disp);
  }  // movsx eax, word [rbx+disp]
  void movsx_ecx_state16(int32_t disp) {
    u8(0x0F);
    u8(0xBF);
    u8(0x8B);
    i32(disp);
  }  // movsx ecx, word [rbx+disp]
  void movzx_eax_state16(int32_t disp) {
    u8(0x0F);
    u8(0xB7);
    u8(0x83);
    i32(disp);
  }  // movzx eax, word [rbx+disp]
  void movsx_eax_ax() {
    u8(0x0F);
    u8(0xBF);
    u8(0xC0);
  }
  void mov_slot_oldvi_from_state(int32_t disp) {
    mov_eax_state(disp);
    u8(0x89);
    u8(0x44);
    u8(0x24);
    u8(0x08);  // mov [rsp+8], eax
  }
  void movsx_eax_slot_oldvi16() {
    u8(0x0F);
    u8(0xBF);
    u8(0x44);
    u8(0x24);
    u8(0x08);
  }
  void movzx_eax_slot_oldvi16() {
    u8(0x0F);
    u8(0xB7);
    u8(0x44);
    u8(0x24);
    u8(0x08);
  }
  void movsx_ecx_slot_oldvi16() {
    u8(0x0F);
    u8(0xBF);
    u8(0x4C);
    u8(0x24);
    u8(0x08);
  }
  void mov_edx_slot_oldvi() {
    u8(0x8B);
    u8(0x54);
    u8(0x24);
    u8(0x08);
  }
  void save_r11_slot() {
    u8(0x4C);
    u8(0x89);
    u8(0x1C);
    u8(0x24);
  }  // mov [rsp], r11
  void load_r11_slot() {
    u8(0x4C);
    u8(0x8B);
    u8(0x1C);
    u8(0x24);
  }  // mov r11, [rsp]
  void mov_r11d_eax() {
    u8(0x41);
    u8(0x89);
    u8(0xC3);
  }  // mov r11d, eax
  void mov_state_r11d(int32_t disp) {
    u8(0x44);
    u8(0x89);
    u8(0x9B);
    i32(disp);
  }  // mov [rbx+disp], r11d
  void shl_eax_3() {
    u8(0xC1);
    u8(0xE0);
    u8(0x03);
  }
  void add_r14_imm(uint32_t v) {
    if (v == 0u) return;
    if (v < 128u) {
      u8(0x49);
      u8(0x83);
      u8(0xC6);
      u8(static_cast<uint8_t>(v));
    } else {
      u8(0x49);
      u8(0x81);
      u8(0xC6);
      u32(v);
    }
  }
  void add_eax_imm32(int32_t imm) {
    u8(0x05);
    i32(imm);
  }
  void sub_eax_imm32(int32_t imm) {
    u8(0x2D);
    i32(imm);
  }
  void and_eax_imm32(uint32_t imm) {
    u8(0x25);
    u32(imm);
  }
  void add_eax_ecx() {
    u8(0x01);
    u8(0xC8);
  }
  void sub_eax_ecx() {
    u8(0x29);
    u8(0xC8);
  }
  void and_eax_ecx() {
    u8(0x21);
    u8(0xC8);
  }
  void or_eax_ecx() {
    u8(0x09);
    u8(0xC8);
  }
  void shl_eax_4() {
    u8(0xC1);
    u8(0xE0);
    u8(0x04);
  }
  void and_eax_r13d() {
    u8(0x44);
    u8(0x21);
    u8(0xE8);
  }
  void cmp_eax_ecx() {
    u8(0x39);
    u8(0xC8);
  }
  void test_eax_eax() {
    u8(0x85);
    u8(0xC0);
  }
  void setcc_r11b(uint8_t cc) {
    u8(0x41);
    u8(0x0F);
    u8(cc);
    u8(0xC3);
  }  // setcc r11b
  void mov_r11b_imm(uint8_t v) {
    u8(0x41);
    u8(0xB3);
    u8(v);
  }
  void test_r11b() {
    u8(0x45);
    u8(0x84);
    u8(0xDB);
  }
  void cmp_r14_r15() {
    u8(0x4D);
    u8(0x39);
    u8(0xFE);
  }
  void cmp_r14_rbp_disp32(int32_t disp) {
    u8(0x4C);
    u8(0x3B);
    u8(0xB5);
    i32(disp);
  }
  void test_byte_rbp_disp32_1(int32_t disp) {
    u8(0xF6);
    u8(0x85);
    i32(disp);
    u8(0x01);
  }
  void lea_rax_r14_disp8(uint8_t d) {
    u8(0x49);
    u8(0x8D);
    u8(0x46);
    u8(d);
  }
  void cmp_rax_r15() {
    u8(0x4C);
    u8(0x39);
    u8(0xF8);
  }
  void mov_rbp_disp32_imm64(int32_t disp, uint64_t ptr) {
    u8(0x48);
    u8(0xB8);
    u64(ptr);  // mov rax, ptr
    u8(0x48);
    u8(0x89);
    u8(0x85);
    i32(disp);  // mov [rbp + disp], rax
  }

  // VU1 memory [r12 + rax (+ disp8)]
  void mov_ecx_vudata_disp8(uint8_t d) {
    u8(0x41);
    u8(0x8B);
    u8(0x4C);
    u8(0x04);
    u8(d);
  }
  void movsx_eax_vudata16_disp8(uint8_t d) {
    u8(0x41);
    u8(0x0F);
    u8(0xBF);
    u8(0x44);
    u8(0x04);
    u8(d);
  }
  void mov_vudata_disp8_ecx(uint8_t d) {
    u8(0x41);
    u8(0x89);
    u8(0x4C);
    u8(0x04);
    u8(d);
  }
  void movups_xmm_vudata(uint8_t xmm) {
    u8(0x41);
    u8(0x0F);
    u8(0x10);
    u8(static_cast<uint8_t>((xmm << 3) | 0x04u));
    u8(0x04);
  }
  void movups_vudata_xmm(uint8_t xmm) {
    u8(0x41);
    u8(0x0F);
    u8(0x11);
    u8(static_cast<uint8_t>((xmm << 3) | 0x04u));
    u8(0x04);
  }

  // SSE [rbx + disp32] & [rax]
  void movups_xmm_state(uint8_t xmm, int32_t disp) {
    u8(0x0F);
    u8(0x10);
    u8(static_cast<uint8_t>(0x83u | (xmm << 3)));
    i32(disp);
  }
  void movups_state_xmm(int32_t disp, uint8_t xmm) {
    u8(0x0F);
    u8(0x11);
    u8(static_cast<uint8_t>(0x83u | (xmm << 3)));
    i32(disp);
  }
  void movdqu_xmm_state(uint8_t xmm, int32_t disp) {
    u8(0xF3);
    u8(0x0F);
    u8(0x6F);
    u8(static_cast<uint8_t>(0x83u | (xmm << 3)));
    i32(disp);
  }
  void movss_xmm_state(uint8_t xmm, int32_t disp) {
    u8(0xF3);
    u8(0x0F);
    u8(0x10);
    u8(static_cast<uint8_t>(0x83u | (xmm << 3)));
    i32(disp);
  }
  void movups_xmm_abs(uint8_t xmm, const void* ptr) {
    // Uses r8 so rax/rcx/rdx (VU1 memory offset / ALU scratch) stay intact.
    u8(0x49);
    u8(0xB8);
    u64(reinterpret_cast<uint64_t>(ptr));  // mov r8, ptr
    u8(0x41);
    u8(0x0F);
    u8(0x10);
    u8(static_cast<uint8_t>(xmm << 3));  // movups xmm, [r8]
  }
  void movups_rsp_xmm1(uint8_t disp8) {
    u8(0x0F);
    u8(0x11);
    u8(0x4C);
    u8(0x24);
    u8(disp8);
  }
  void movups_xmm1_rsp(uint8_t disp8) {
    u8(0x0F);
    u8(0x10);
    u8(0x4C);
    u8(0x24);
    u8(disp8);
  }
  void movaps(uint8_t dst, uint8_t src) {
    u8(0x0F);
    u8(0x28);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void shufps(uint8_t dst, uint8_t src, uint8_t imm) {
    u8(0x0F);
    u8(0xC6);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
    u8(imm);
  }
  void addps(uint8_t dst, uint8_t src) {
    u8(0x0F);
    u8(0x58);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void subps(uint8_t dst, uint8_t src) {
    u8(0x0F);
    u8(0x5C);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void mulps(uint8_t dst, uint8_t src) {
    u8(0x0F);
    u8(0x59);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void cvtdq2ps(uint8_t dst, uint8_t src) {
    u8(0x0F);
    u8(0x5B);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void cvttps2dq(uint8_t dst, uint8_t src) {
    u8(0xF3);
    u8(0x0F);
    u8(0x5B);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void maxps(uint8_t dst, uint8_t src) {
    u8(0x0F);
    u8(0x5F);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void minps(uint8_t dst, uint8_t src) {
    u8(0x0F);
    u8(0x5D);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void movd_xmm_eax(uint8_t xmm) {
    u8(0x66);
    u8(0x0F);
    u8(0x6E);
    u8(static_cast<uint8_t>(0xC0u | (xmm << 3)));
  }
  void pand(uint8_t dst, uint8_t src) {
    u8(0x66);
    u8(0x0F);
    u8(0xDB);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void pcmpeqd(uint8_t dst, uint8_t src) {
    u8(0x66);
    u8(0x0F);
    u8(0x76);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  void ptest(uint8_t dst, uint8_t src) {
    u8(0x66);
    u8(0x0F);
    u8(0x38);
    u8(0x17);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }
  // blendvps dst, src, <xmm0>: selects src lanes where xmm0 MSB is 1.
  void blendvps(uint8_t dst, uint8_t src) {
    u8(0x66);
    u8(0x0F);
    u8(0x38);
    u8(0x14);
    u8(static_cast<uint8_t>(0xC0u | (dst << 3) | src));
  }

  // Store xmm_val (must NOT be xmm0 or xmm3) into [rbx + disp] using dest mask.
  void store_state_dest(int32_t disp, uint8_t xmm_val, uint8_t dest) {
    if (dest == 0u) return;
    if (dest == 0xFu) {
      movups_state_xmm(disp, xmm_val);
      return;
    }
    movups_xmm_state(3, disp);
    movups_xmm_abs(0, kJitDestMask[dest]);
    blendvps(3, xmm_val);
    movups_state_xmm(disp, 3);
  }

  // Call C helper fn(rbp, ...) with preserved r10d/r11b if needed.
  void call_ptr(const void* fn) {
    u8(0x48);
    u8(0xB8);
    u64(reinterpret_cast<uint64_t>(fn));  // mov rax, fn
    u8(0xFF);
    u8(0xD0);  // call rax
  }
  void mov_rdi_rbp() {
    u8(0x48);
    u8(0x89);
    u8(0xEF);
  }
  void mov_esi_imm32(uint32_t v) {
    u8(0xBE);
    u32(v);
  }
  void mov_esi_eax() {
    u8(0x89);
    u8(0xC6);
  }
  void mov_rsi_r14() {
    u8(0x4C);
    u8(0x89);
    u8(0xF6);
  }
  void mov_rdx_r14() {
    u8(0x4C);
    u8(0x89);
    u8(0xF2);
  }
  void mov_r14_rax() {
    u8(0x49);
    u8(0x89);
    u8(0xC6);
  }
};

struct SlowFixup {
  size_t jnz_patch = 0;
  size_t resume_pos = 0;
  uint32_t raw_upper = 0;
  bool preserve_r11 = false;
};

bool is_branch_lower(FastVU1Interpreter::LowerKind k) {
  return k == FastVU1Interpreter::LowerB || k == FastVU1Interpreter::LowerBal ||
         k == FastVU1Interpreter::LowerJr ||
         k == FastVU1Interpreter::LowerJalr ||
         k == FastVU1Interpreter::LowerIbeq ||
         k == FastVU1Interpreter::LowerIbne ||
         k == FastVU1Interpreter::LowerIbltz ||
         k == FastVU1Interpreter::LowerIbgtz ||
         k == FastVU1Interpreter::LowerIblez ||
         k == FastVU1Interpreter::LowerIbgez;
}

bool is_indirect_branch(FastVU1Interpreter::LowerKind k) {
  return k == FastVU1Interpreter::LowerJr || k == FastVU1Interpreter::LowerJalr;
}

bool is_uncond_direct_branch(FastVU1Interpreter::LowerKind k) {
  return k == FastVU1Interpreter::LowerB || k == FastVU1Interpreter::LowerBal;
}

bool is_supported_lower(const FastVU1Interpreter::DecodedPair& d) {
  if (d.i_bit) return true;
  // Allow every valid non-XGKICK lower op (including EFU/WAITP/MFP and all
  // branches).
  if (d.lower_pipeline == FastVU1Interpreter::PipelineXgkick) {
    return false;
  }
  if (d.lower_pipeline == FastVU1Interpreter::PipelineBranch) {
    return is_branch_lower(d.lower_kind);
  }
  return true;
}

bool upper_is_clip(uint32_t upper) {
  return (upper & 0x3Cu) == 0x3Cu &&
         static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu)) == 0x1Fu;
}

bool upper_reads_q(uint32_t upper) {
  const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
  if (op == 0x1Cu || op == 0x20u || op == 0x21u || op == 0x24u || op == 0x25u)
    return true;
  if (op >= 0x3Cu) {
    const uint8_t sp =
        static_cast<uint8_t>((upper & 0x3u) | ((upper >> 4) & 0x7Cu));
    return sp == 0x1Cu || sp == 0x20u || sp == 0x21u || sp == 0x24u ||
           sp == 0x25u;
  }
  return false;
}

void emit_helper_commit(X64Emit& e, bool preserve_r11) {
  if (preserve_r11) e.save_r11_slot();
  e.mov_rdi_rbp();
  e.mov_rsi_r14();
  e.call_ptr(
      reinterpret_cast<const void*>(&FastVU1Interpreter::jit_commit_if_ready));
  if (preserve_r11) e.load_r11_slot();
}

void emit_upper(X64Emit& e, const FastVU1Interpreter::DecodedPair& d,
                std::vector<SlowFixup>& slow_fixups, bool preserve_r11) {
  if (d.upper_is_nop) return;
  const uint32_t instr = d.upper;
  const uint8_t dest = vu_dest(instr);
  const uint8_t ft = vu_ft(instr);
  const uint8_t fs = vu_fs(instr);
  const uint8_t fd = vu_fd(instr);
  const uint8_t op = static_cast<uint8_t>(instr & 0x3Fu);

  if (upper_reads_q(instr)) {
    emit_helper_commit(e, preserve_r11);
  }

  auto emit_fmac_finish = [&](int32_t dst_off, bool skip_write) {
    if (dest == 0u || skip_write) return;
    // Check active lanes of xmm1 for Inf/NaN (exp == 0xFF).
    e.movaps(2, 1);
    e.movups_xmm_abs(0, kJitExpMask);
    e.pand(2, 0);
    e.pcmpeqd(2, 0);
    if (dest != 0xFu) {
      e.movups_xmm_abs(0, kJitDestMask[dest]);
      e.pand(2, 0);
    }
    e.ptest(2, 2);
    const size_t jnz = e.emit_jcc_rel32(0x85);  // jnz slow_path
    e.store_state_dest(dst_off, 1, dest);
    slow_fixups.push_back({jnz, e.pos, instr, preserve_r11});
  };

  auto emit_scalar_op = [&](int32_t dst_off, bool skip_write,
                            int32_t scalar_off, int kind) {
    if (dest == 0u || skip_write) return;
    e.movups_xmm_state(1, off_vf(fs));
    e.movss_xmm_state(2, scalar_off);
    e.shufps(2, 2, 0x00);
    if (kind == 0) {
      e.addps(1, 2);
    } else if (kind == 1) {
      e.subps(1, 2);
    } else if (kind == 2) {
      e.mulps(1, 2);
    } else if (kind == 3) {
      e.mulps(1, 2);
      e.movups_xmm_state(2, off_acc());
      e.addps(1, 2);
    } else {
      e.mulps(1, 2);
      e.movups_xmm_state(2, off_acc());
      e.subps(2, 1);
      e.movaps(1, 2);
    }
    emit_fmac_finish(dst_off, skip_write);
  };

  auto emit_vec_op = [&](int32_t dst_off, bool skip_write, int kind) {
    if (dest == 0u || skip_write) return;
    e.movups_xmm_state(1, off_vf(fs));
    e.movups_xmm_state(2, off_vf(ft));
    if (kind == 0) {
      e.addps(1, 2);
    } else if (kind == 1) {
      e.subps(1, 2);
    } else if (kind == 2) {
      e.mulps(1, 2);
    } else if (kind == 3) {
      e.mulps(1, 2);
      e.movups_xmm_state(2, off_acc());
      e.addps(1, 2);
    } else {
      e.mulps(1, 2);
      e.movups_xmm_state(2, off_acc());
      e.subps(2, 1);
      e.movaps(1, 2);
    }
    emit_fmac_finish(dst_off, skip_write);
  };

  auto emit_slow_call = [&]() {
    if (preserve_r11) e.save_r11_slot();
    e.mov_rdi_rbp();
    e.mov_esi_imm32(instr);
    e.call_ptr(
        reinterpret_cast<const void*>(&FastVU1Interpreter::jit_upper_slow));
    if (preserve_r11) e.load_r11_slot();
  };

  switch (op) {
    case 0x00:
    case 0x01:
    case 0x02:
    case 0x03:
      emit_scalar_op(off_vf(fd), fd == 0u,
                     off_vf(ft) + static_cast<int32_t>(op & 3u) * 4, 0);
      return;
    case 0x04:
    case 0x05:
    case 0x06:
    case 0x07:
      emit_scalar_op(off_vf(fd), fd == 0u,
                     off_vf(ft) + static_cast<int32_t>(op & 3u) * 4, 1);
      return;
    case 0x08:
    case 0x09:
    case 0x0A:
    case 0x0B:
      emit_scalar_op(off_vf(fd), fd == 0u,
                     off_vf(ft) + static_cast<int32_t>(op & 3u) * 4, 3);
      return;
    case 0x0C:
    case 0x0D:
    case 0x0E:
    case 0x0F:
      emit_scalar_op(off_vf(fd), fd == 0u,
                     off_vf(ft) + static_cast<int32_t>(op & 3u) * 4, 4);
      return;
    case 0x18:
    case 0x19:
    case 0x1A:
    case 0x1B:
      emit_scalar_op(off_vf(fd), fd == 0u,
                     off_vf(ft) + static_cast<int32_t>(op & 3u) * 4, 2);
      return;
    case 0x1C:
      emit_scalar_op(off_vf(fd), fd == 0u, off_q(), 2);
      return;
    case 0x1E:
      emit_scalar_op(off_vf(fd), fd == 0u, off_i(), 2);
      return;
    case 0x20:
      emit_scalar_op(off_vf(fd), fd == 0u, off_q(), 0);
      return;
    case 0x21:
      emit_scalar_op(off_vf(fd), fd == 0u, off_q(), 3);
      return;
    case 0x22:
      emit_scalar_op(off_vf(fd), fd == 0u, off_i(), 0);
      return;
    case 0x23:
      emit_scalar_op(off_vf(fd), fd == 0u, off_i(), 3);
      return;
    case 0x24:
      emit_scalar_op(off_vf(fd), fd == 0u, off_q(), 1);
      return;
    case 0x25:
      emit_scalar_op(off_vf(fd), fd == 0u, off_q(), 4);
      return;
    case 0x26:
      emit_scalar_op(off_vf(fd), fd == 0u, off_i(), 1);
      return;
    case 0x27:
      emit_scalar_op(off_vf(fd), fd == 0u, off_i(), 4);
      return;
    case 0x28:
      emit_vec_op(off_vf(fd), fd == 0u, 0);
      return;
    case 0x29:
      emit_vec_op(off_vf(fd), fd == 0u, 3);
      return;
    case 0x2A:
      emit_vec_op(off_vf(fd), fd == 0u, 2);
      return;
    case 0x2B:  // MAX
      if (fd == 0u || dest == 0u) return;
      e.movups_xmm_state(1, off_vf(fs));
      e.movups_xmm_state(2, off_vf(ft));
      e.maxps(1, 2);
      e.store_state_dest(off_vf(fd), 1, dest);
      return;
    case 0x2C:
      emit_vec_op(off_vf(fd), fd == 0u, 1);
      return;
    case 0x2D:
      emit_vec_op(off_vf(fd), fd == 0u, 4);
      return;
    case 0x2F:  // MIN
      if (fd == 0u || dest == 0u) return;
      e.movups_xmm_state(1, off_vf(fs));
      e.movups_xmm_state(2, off_vf(ft));
      e.minps(1, 2);
      e.store_state_dest(off_vf(fd), 1, dest);
      return;
    case 0x3C:
    case 0x3D:
    case 0x3E:
    case 0x3F: {
      const uint8_t sp =
          static_cast<uint8_t>((instr & 0x3u) | ((instr >> 4) & 0x7Cu));
      switch (sp) {
        case 0x00:
        case 0x01:
        case 0x02:
        case 0x03:
          emit_scalar_op(off_acc(), false,
                         off_vf(ft) + static_cast<int32_t>(sp & 3u) * 4, 0);
          return;
        case 0x04:
        case 0x05:
        case 0x06:
        case 0x07:
          emit_scalar_op(off_acc(), false,
                         off_vf(ft) + static_cast<int32_t>(sp & 3u) * 4, 1);
          return;
        case 0x08:
        case 0x09:
        case 0x0A:
        case 0x0B:
          emit_scalar_op(off_acc(), false,
                         off_vf(ft) + static_cast<int32_t>(sp & 3u) * 4, 3);
          return;
        case 0x0C:
        case 0x0D:
        case 0x0E:
        case 0x0F:
          emit_scalar_op(off_acc(), false,
                         off_vf(ft) + static_cast<int32_t>(sp & 3u) * 4, 4);
          return;
        case 0x10:
        case 0x11:
        case 0x12:
        case 0x13: {
          if (ft == 0u || dest == 0u) return;
          e.movdqu_xmm_state(1, off_vf(fs));
          e.cvtdq2ps(1, 1);
          if (sp != 0x10u) {
            e.movups_xmm_abs(2, kJitItofInvScale[sp - 0x10u]);
            e.mulps(1, 2);
          }
          e.store_state_dest(off_vf(ft), 1, dest);
          return;
        }
        case 0x14:
        case 0x15:
        case 0x16:
        case 0x17: {  // FTOI0/4/12/15 (exact fast path; overflows/NaN fall back to jit_upper_slow)
          if (ft == 0u || dest == 0u) return;
          e.movups_xmm_state(1, off_vf(fs));
          if (sp != 0x14u) {
            e.movups_xmm_abs(2, kJitFtoiScale[sp - 0x14u]);
            e.mulps(1, 2);
          }
          e.cvttps2dq(1, 1);
          e.movaps(2, 1);
          e.movups_xmm_abs(0, kJitSignBit);
          e.pcmpeqd(2, 0);
          if (dest != 0xFu) {
            e.movups_xmm_abs(0, kJitDestMask[dest]);
            e.pand(2, 0);
          }
          e.ptest(2, 2);
          const size_t jnz = e.emit_jcc_rel32(0x85);
          e.store_state_dest(off_vf(ft), 1, dest);
          slow_fixups.push_back({jnz, e.pos, instr, preserve_r11});
          return;
        }
        case 0x18:
        case 0x19:
        case 0x1A:
        case 0x1B:
          emit_scalar_op(off_acc(), false,
                         off_vf(ft) + static_cast<int32_t>(sp & 3u) * 4, 2);
          return;
        case 0x1C:
          emit_scalar_op(off_acc(), false, off_q(), 2);
          return;
        case 0x1D:  // ABS
          if (ft == 0u || dest == 0u) return;
          e.movups_xmm_state(1, off_vf(fs));
          e.movups_xmm_abs(0, kJitAbsMask);
          e.pand(1, 0);
          e.store_state_dest(off_vf(ft), 1, dest);
          return;
        case 0x1E:
          emit_scalar_op(off_acc(), false, off_i(), 2);
          return;
        case 0x1F:  // CLIP
          if (preserve_r11) e.save_r11_slot();
          e.mov_rdi_rbp();
          e.mov_esi_imm32(instr);
          e.mov_rdx_r14();
          e.call_ptr(
              reinterpret_cast<const void*>(&FastVU1Interpreter::jit_clip));
          if (preserve_r11) e.load_r11_slot();
          return;
        case 0x20:
          emit_scalar_op(off_acc(), false, off_q(), 0);
          return;
        case 0x21:
          emit_scalar_op(off_acc(), false, off_q(), 3);
          return;
        case 0x22:
          emit_scalar_op(off_acc(), false, off_i(), 0);
          return;
        case 0x23:
          emit_scalar_op(off_acc(), false, off_i(), 3);
          return;
        case 0x24:
          emit_scalar_op(off_acc(), false, off_q(), 1);
          return;
        case 0x25:
          emit_scalar_op(off_acc(), false, off_q(), 4);
          return;
        case 0x26:
          emit_scalar_op(off_acc(), false, off_i(), 1);
          return;
        case 0x27:
          emit_scalar_op(off_acc(), false, off_i(), 4);
          return;
        case 0x28:
          emit_vec_op(off_acc(), false, 0);
          return;
        case 0x29:
          emit_vec_op(off_acc(), false, 3);
          return;
        case 0x2A:
          emit_vec_op(off_acc(), false, 2);
          return;
        case 0x2C:
          emit_vec_op(off_acc(), false, 1);
          return;
        case 0x2D:
          emit_vec_op(off_acc(), false, 4);
          return;
        case 0x2F:
        case 0x30:
          return;
        default:
          emit_slow_call();
          return;
      }
    }
    default:
      emit_slow_call();
      return;
  }
}

void emit_lower_nonbranch(X64Emit& e, const FastVU1Interpreter::DecodedPair& d,
                          bool preserve_r11) {
  if (d.i_bit) {
    e.mov_state_imm32(off_i(), normalize_imm_bits(d.lower));
    return;
  }
  switch (d.lower_kind) {
    case FastVU1Interpreter::LowerNop:
      return;
    case FastVU1Interpreter::LowerLq:
      if (d.l_ft == 0u || d.l_dest == 0u) return;
      e.mov_eax_state(off_vi(d.l_fs));
      if (d.l_imm != 0) e.add_eax_imm32(static_cast<int32_t>(d.l_imm));
      e.shl_eax_4();
      e.and_eax_r13d();
      e.movups_xmm_vudata(1);
      e.store_state_dest(off_vf(d.l_ft), 1, d.l_dest);
      return;
    case FastVU1Interpreter::LowerSq:
      if (d.l_dest == 0u) return;
      e.mov_eax_state(off_vi(d.l_ft));
      if (d.l_imm != 0) e.add_eax_imm32(static_cast<int32_t>(d.l_imm));
      e.shl_eax_4();
      e.and_eax_r13d();
      e.movups_xmm_state(1, off_vf(d.l_fs));
      if (d.l_dest == 0xFu) {
        e.movups_vudata_xmm(1);
      } else {
        e.movups_xmm_vudata(3);
        e.movups_xmm_abs(0, kJitDestMask[d.l_dest]);
        e.blendvps(3, 1);
        e.movups_vudata_xmm(3);
      }
      return;
    case FastVU1Interpreter::LowerLqi:
      if (d.l_ft != 0u && d.l_dest != 0u) {
        e.movzx_eax_state16(off_vi(d.l_fs));
        e.shl_eax_4();
        e.and_eax_r13d();
        e.movups_xmm_vudata(1);
        e.store_state_dest(off_vf(d.l_ft), 1, d.l_dest);
      }
      if (d.l_fs != 0u) {
        e.mov_eax_state(off_vi(d.l_fs));
        e.add_eax_imm32(1);
        e.movsx_eax_ax();
        e.mov_state_eax(off_vi(d.l_fs));
      }
      return;
    case FastVU1Interpreter::LowerSqi:
      if (d.l_dest != 0u) {
        e.movzx_eax_state16(off_vi(d.l_ft));
        e.shl_eax_4();
        e.and_eax_r13d();
        e.movups_xmm_state(1, off_vf(d.l_fs));
        if (d.l_dest == 0xFu) {
          e.movups_vudata_xmm(1);
        } else {
          e.movups_xmm_vudata(3);
          e.movups_xmm_abs(0, kJitDestMask[d.l_dest]);
          e.blendvps(3, 1);
          e.movups_vudata_xmm(3);
        }
      }
      if (d.l_ft != 0u) {
        e.mov_eax_state(off_vi(d.l_ft));
        e.add_eax_imm32(1);
        e.movsx_eax_ax();
        e.mov_state_eax(off_vi(d.l_ft));
      }
      return;
    case FastVU1Interpreter::LowerIlw: {
      if (d.l_ft == 0u) return;
      const uint8_t dest = d.l_dest;
      const uint8_t comp = (dest & 0x8u)   ? 0u
                           : (dest & 0x4u) ? 1u
                           : (dest & 0x2u) ? 2u
                                           : 3u;
      e.mov_eax_state(off_vi(d.l_fs));
      if (d.l_imm != 0) e.add_eax_imm32(static_cast<int32_t>(d.l_imm));
      e.shl_eax_4();
      e.and_eax_r13d();
      e.movsx_eax_vudata16_disp8(static_cast<uint8_t>(comp * 4u));
      e.mov_state_eax(off_vi(d.l_ft));
      return;
    }
    case FastVU1Interpreter::LowerIsw: {
      if (d.l_dest == 0u) return;
      e.mov_eax_state(off_vi(d.l_fs));
      if (d.l_imm != 0) e.add_eax_imm32(static_cast<int32_t>(d.l_imm));
      e.shl_eax_4();
      e.and_eax_r13d();
      // Zero-extended 16-bit vi[ft] stored to each active 32-bit lane.
      e.mov_ecx_state(off_vi(d.l_ft));
      e.u8(0x81);
      e.u8(0xE1);
      e.u32(0xFFFFu);  // and ecx, 0xFFFF
      if (d.l_dest & 0x8u) e.mov_vudata_disp8_ecx(0);
      if (d.l_dest & 0x4u) e.mov_vudata_disp8_ecx(4);
      if (d.l_dest & 0x2u) e.mov_vudata_disp8_ecx(8);
      if (d.l_dest & 0x1u) e.mov_vudata_disp8_ecx(12);
      return;
    }
    case FastVU1Interpreter::LowerIaddiu:
    case FastVU1Interpreter::LowerIaddi:
      if (d.l_ft == 0u) return;
      e.mov_eax_state(off_vi(d.l_fs));
      if (d.l_imm != 0) e.add_eax_imm32(static_cast<int32_t>(d.l_imm));
      e.movsx_eax_ax();
      e.mov_state_eax(off_vi(d.l_ft));
      return;
    case FastVU1Interpreter::LowerIsubiu:
      if (d.l_ft == 0u) return;
      e.mov_eax_state(off_vi(d.l_fs));
      if (d.l_imm != 0) e.sub_eax_imm32(static_cast<int32_t>(d.l_imm));
      e.movsx_eax_ax();
      e.mov_state_eax(off_vi(d.l_ft));
      return;
    case FastVU1Interpreter::LowerIadd:
      if (d.l_fd == 0u) return;
      e.mov_eax_state(off_vi(d.l_fs));
      e.mov_ecx_state(off_vi(d.l_ft));
      e.add_eax_ecx();
      e.movsx_eax_ax();
      e.mov_state_eax(off_vi(d.l_fd));
      return;
    case FastVU1Interpreter::LowerIsub:
      if (d.l_fd == 0u) return;
      e.mov_eax_state(off_vi(d.l_fs));
      e.mov_ecx_state(off_vi(d.l_ft));
      e.sub_eax_ecx();
      e.movsx_eax_ax();
      e.mov_state_eax(off_vi(d.l_fd));
      return;
    case FastVU1Interpreter::LowerIand:
      if (d.l_fd == 0u) return;
      e.mov_eax_state(off_vi(d.l_fs));
      e.mov_ecx_state(off_vi(d.l_ft));
      e.and_eax_ecx();
      e.movsx_eax_ax();
      e.mov_state_eax(off_vi(d.l_fd));
      return;
    case FastVU1Interpreter::LowerIor:
      if (d.l_fd == 0u) return;
      e.mov_eax_state(off_vi(d.l_fs));
      e.mov_ecx_state(off_vi(d.l_ft));
      e.or_eax_ecx();
      e.movsx_eax_ax();
      e.mov_state_eax(off_vi(d.l_fd));
      return;
    case FastVU1Interpreter::LowerMove:
      if (d.l_ft == 0u || d.l_dest == 0u) return;
      e.movups_xmm_state(1, off_vf(d.l_fs));
      e.store_state_dest(off_vf(d.l_ft), 1, d.l_dest);
      return;
    case FastVU1Interpreter::LowerMr32:
      if (d.l_ft == 0u || d.l_dest == 0u) return;
      e.movups_xmm_state(1, off_vf(d.l_fs));
      e.shufps(1, 1, 0x39u);  // {1, 2, 3, 0}
      e.store_state_dest(off_vf(d.l_ft), 1, d.l_dest);
      return;
    case FastVU1Interpreter::LowerMtir:
      if (d.l_ft == 0u) return;
      e.movsx_eax_state16(off_vf(d.l_fs) + static_cast<int32_t>(d.l_fd) * 4);
      e.mov_state_eax(off_vi(d.l_ft));
      return;
    case FastVU1Interpreter::LowerMfir:
      if (d.l_ft == 0u || d.l_dest == 0u) return;
      e.movsx_eax_state16(off_vi(d.l_fs));
      e.movd_xmm_eax(1);
      e.shufps(1, 1, 0x00u);
      e.store_state_dest(off_vf(d.l_ft), 1, d.l_dest);
      return;
    case FastVU1Interpreter::LowerFcget:
      emit_helper_commit(e, preserve_r11);
      if (d.l_ft == 0u) return;
      e.mov_eax_state(off_clip());
      e.and_eax_imm32(0x0FFFu);
      e.mov_state_eax(off_vi(d.l_ft));
      return;
    case FastVU1Interpreter::LowerXtop:
      if (d.l_ft == 0u) return;
      e.mov_eax_state(off_top());
      e.and_eax_imm32(0x3FFu);
      e.mov_state_eax(off_vi(d.l_ft));
      return;
    case FastVU1Interpreter::LowerXitop:
      if (d.l_ft == 0u) return;
      e.mov_eax_state(off_itop());
      e.and_eax_imm32(0x3FFu);
      e.mov_state_eax(off_vi(d.l_ft));
      return;
    case FastVU1Interpreter::LowerDiv:
      if (preserve_r11) e.save_r11_slot();
      e.mov_rdi_rbp();
      e.mov_esi_imm32(d.lower);
      e.mov_rdx_r14();
      e.call_ptr(reinterpret_cast<const void*>(&FastVU1Interpreter::jit_div));
      e.mov_r14_rax();
      if (preserve_r11) e.load_r11_slot();
      return;
    case FastVU1Interpreter::LowerWaitq:
    case FastVU1Interpreter::LowerWaitp:
      // Resource stalls are emitted before emit_pair so upper + lower both
      // observe post-stall state.
      return;
    case FastVU1Interpreter::LowerXgkick:
      if (preserve_r11) e.save_r11_slot();
      if (d.l_fs == 0u) {
        e.mov_esi_imm32(0u);
      } else {
        e.movzx_eax_state16(off_vi(d.l_fs));
        e.mov_esi_eax();
      }
      e.mov_rdi_rbp();
      e.mov_rdx_r14();
      e.call_ptr(
          reinterpret_cast<const void*>(&FastVU1Interpreter::jit_xgkick));
      if (preserve_r11) e.load_r11_slot();
      return;
    default:
      if (preserve_r11) e.save_r11_slot();
      e.mov_rdi_rbp();
      e.mov_esi_imm32(d.lower);
      e.mov_rdx_r14();
      e.call_ptr(
          reinterpret_cast<const void*>(&FastVU1Interpreter::jit_lower_slow));
      e.mov_r14_rax();
      if (preserve_r11) e.load_r11_slot();
      return;
  }
}

void emit_branch_eval(X64Emit& e, const FastVU1Interpreter::DecodedPair& d,
                      uint8_t prev_delay_vi, uint32_t branch_pc) {
  if (d.lower_kind == FastVU1Interpreter::LowerB) {
    e.mov_r11b_imm(1u);
    return;
  }
  if (d.lower_kind == FastVU1Interpreter::LowerBal) {
    if (d.l_ft != 0u) {
      e.mov_state_imm32(off_vi(d.l_ft), (branch_pc + 16u) / 8u);
    }
    e.mov_r11b_imm(1u);
    return;
  }
  if (d.lower_kind == FastVU1Interpreter::LowerJr ||
      d.lower_kind == FastVU1Interpreter::LowerJalr) {
    // PS2 VU1 hardware: JR/JALR read the current vi[is] register rather than
    // the 1-cycle delayed branch VI backup (which applies only to IBxx).
    if (d.l_fs == 0u) {
      e.u8(0x31);
      e.u8(0xC0);  // xor eax, eax
    } else {
      e.movzx_eax_state16(off_vi(d.l_fs));
    }
    e.shl_eax_3();
    e.and_eax_imm32(0x3FFFu);
    e.mov_r11d_eax();
    if (d.lower_kind == FastVU1Interpreter::LowerJalr && d.l_ft != 0u) {
      e.mov_state_imm32(off_vi(d.l_ft), (branch_pc + 16u) / 8u);
    }
    return;
  }
  // Load left operand (fs) into eax (sign-extended 16-bit), honoring
  // prev_delay_vi in [rsp+8].
  if (d.l_fs == 0u) {
    e.u8(0x31);
    e.u8(0xC0);  // xor eax, eax
  } else if (d.l_fs == prev_delay_vi) {
    e.movsx_eax_slot_oldvi16();
  } else {
    e.movsx_eax_state16(off_vi(d.l_fs));
  }

  if (d.lower_kind == FastVU1Interpreter::LowerIbeq ||
      d.lower_kind == FastVU1Interpreter::LowerIbne) {
    if (d.l_ft == 0u) {
      e.u8(0x31);
      e.u8(0xC9);  // xor ecx, ecx
    } else if (d.l_ft == prev_delay_vi) {
      e.movsx_ecx_slot_oldvi16();
    } else {
      e.movsx_ecx_state16(off_vi(d.l_ft));
    }
    e.cmp_eax_ecx();
    e.setcc_r11b(d.lower_kind == FastVU1Interpreter::LowerIbeq
                     ? 0x94u
                     : 0x95u);  // sete / setne
    return;
  }

  e.test_eax_eax();
  switch (d.lower_kind) {
    case FastVU1Interpreter::LowerIbltz:
      e.setcc_r11b(0x9Cu);
      break;  // setl
    case FastVU1Interpreter::LowerIbgtz:
      e.setcc_r11b(0x9Fu);
      break;  // setg
    case FastVU1Interpreter::LowerIblez:
      e.setcc_r11b(0x9Eu);
      break;  // setle
    case FastVU1Interpreter::LowerIbgez:
      e.setcc_r11b(0x9Du);
      break;  // setge
    default:
      e.mov_r11b_imm(0u);
      break;
  }
}

void emit_pair(X64Emit& e, const FastVU1Interpreter::DecodedPair& d,
               std::vector<SlowFixup>& slow_fixups, bool is_branch,
               uint8_t prev_delay_vi, uint32_t pair_pc, bool preserve_r11) {
  if (d.upper_vf_shadow_reg != 0u) {
    const int32_t soff = off_vf(d.upper_vf_shadow_reg);
    e.movups_xmm_state(1, soff);
    e.movups_rsp_xmm1(16u);
    emit_upper(e, d, slow_fixups, preserve_r11);
    e.movups_xmm_state(1, soff);
    e.movups_rsp_xmm1(32u);
    e.movups_xmm1_rsp(16u);
    e.movups_state_xmm(soff, 1);
    if (is_branch) {
      emit_branch_eval(e, d, prev_delay_vi, pair_pc);
    } else {
      emit_lower_nonbranch(e, d, preserve_r11);
    }
    e.movups_xmm1_rsp(32u);
    e.movups_state_xmm(soff, 1);
  } else {
    emit_upper(e, d, slow_fixups, preserve_r11);
    if (is_branch) {
      emit_branch_eval(e, d, prev_delay_vi, pair_pc);
    } else {
      emit_lower_nonbranch(e, d, preserve_r11);
    }
  }
}

#endif  // __x86_64__ && __linux__

}  // namespace

VU1BlockJit::VU1BlockJit() {
#if defined(__x86_64__) && defined(__linux__)
  void* ptr = mmap(nullptr, kCodeBufSize, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (ptr != MAP_FAILED) {
    m_code_buf = static_cast<uint8_t*>(ptr);
  }
#endif
  m_slot_verified_gen.fill(UINT64_MAX);
  m_slot_reject_raw.fill(UINT64_MAX);
}

VU1BlockJit::~VU1BlockJit() {
#if defined(__x86_64__) && defined(__linux__)
  if (m_code_buf) {
    munmap(m_code_buf, kCodeBufSize);
    m_code_buf = nullptr;
  }
#endif
}

void VU1BlockJit::invalidate_all() {
  m_code_used = 0u;
  m_verified_generation = UINT64_MAX;
  for (auto& b : m_blocks) b.fn = nullptr;
  m_slot_verified_gen.fill(UINT64_MAX);
  m_slot_reject_raw.fill(UINT64_MAX);
}

void VU1BlockJit::unpatch_all_chains() {
  for (auto& b : m_blocks) {
    if (!b.fn) continue;
    uint8_t* code = reinterpret_cast<uint8_t*>(b.fn);
    if (b.chain_fall_patched && b.chain_fall_patch != 0u) {
      const int32_t rel =
          static_cast<int32_t>(static_cast<int64_t>(b.chain_fall_epilogue) -
                               static_cast<int64_t>(b.chain_fall_patch + 4u));
      std::memcpy(code + b.chain_fall_patch, &rel, 4u);
      b.chain_fall_patched = false;
    }
    if (b.chain_branch_patched && b.chain_branch_patch != 0u) {
      const int32_t rel =
          static_cast<int32_t>(static_cast<int64_t>(b.chain_branch_epilogue) -
                               static_cast<int64_t>(b.chain_branch_patch + 4u));
      std::memcpy(code + b.chain_branch_patch, &rel, 4u);
      b.chain_branch_patched = false;
    }
  }
}

void VU1BlockJit::try_chain(const CompiledBlock* prev, uint32_t next_pc,
                            const CompiledBlock* next,
                            uint64_t code_generation) {
#if defined(__x86_64__) && defined(__linux__)
  if (!m_code_buf || !prev || !next || !next->fn || !next->body_ptr) return;
  if (code_generation == UINT64_MAX || code_generation != m_verified_generation)
    return;
  if (!prev->can_chain_out || next->entry_overflow) return;
  if (prev->ends_with_delay_vi_write && next->starts_with_branch) return;

  const uint32_t prev_slot = prev->start_pc >> 3;
  const uint32_t next_slot = next->start_pc >> 3;
  if (prev_slot >= kMaxSlots || next_slot >= kMaxSlots) return;
  CompiledBlock& a = m_blocks[prev_slot];
  if (&a != prev || !a.fn || a.chain_verified_gen != code_generation) return;
  if (m_slot_verified_gen[next_slot] != code_generation) return;

  bool use_branch = false;
  if (next_pc == a.fallthrough_pc && a.chain_fall_patch != 0u &&
      !a.chain_fall_patched) {
    use_branch = false;
  } else if (a.ends_with_branch && next_pc == a.branch_target_pc &&
             a.chain_branch_patch != 0u && !a.chain_branch_patched) {
    use_branch = true;
  } else {
    return;
  }

  // Compute exact cycle-0 bridge stall from A's exit writes into B's entry
  // reads.
  uint32_t stall0 = 0u;
  for (uint32_t i = 0u; i < next->entry_vf_count; ++i) {
    const auto& er = next->entry_vf[i];
    if (er.cycle != 0u) break;
    for (uint32_t j = 0u; j < a.exit_vf_count; ++j) {
      const auto& w = a.exit_vf[j];
      if (w.reg == er.reg && (w.lanes & er.lanes) != 0u &&
          w.latency > w.cycles_before_end) {
        const uint32_t rem = w.latency - w.cycles_before_end;
        if (rem > stall0) stall0 = rem;
      }
    }
  }
  for (uint32_t i = 0u; i < next->entry_vi_count; ++i) {
    const auto& er = next->entry_vi[i];
    if (er.cycle != 0u) break;
    for (uint32_t j = 0u; j < a.exit_vi_count; ++j) {
      const auto& w = a.exit_vi[j];
      if (w.reg == er.reg && w.latency > w.cycles_before_end) {
        const uint32_t rem = w.latency - w.cycles_before_end;
        if (rem > stall0) stall0 = rem;
      }
    }
  }

  // Bail cleanly if B has any cycle > 0 entry read still waiting after stall0.
  for (uint32_t i = 0u; i < next->entry_vf_count; ++i) {
    const auto& er = next->entry_vf[i];
    if (er.cycle == 0u) continue;
    for (uint32_t j = 0u; j < a.exit_vf_count; ++j) {
      const auto& w = a.exit_vf[j];
      if (w.reg == er.reg && (w.lanes & er.lanes) != 0u &&
          w.latency > w.cycles_before_end) {
        const uint32_t rem = w.latency - w.cycles_before_end;
        if (rem > stall0 + er.cycle) return;
      }
    }
  }
  for (uint32_t i = 0u; i < next->entry_vi_count; ++i) {
    const auto& er = next->entry_vi[i];
    if (er.cycle == 0u) continue;
    for (uint32_t j = 0u; j < a.exit_vi_count; ++j) {
      const auto& w = a.exit_vi[j];
      if (w.reg == er.reg && w.latency > w.cycles_before_end) {
        const uint32_t rem = w.latency - w.cycles_before_end;
        if (rem > stall0 + er.cycle) return;
      }
    }
  }

  // Ensure no hazard from A survives past the end of B (when B is short).
  if (next->sim_cycle < 4u) {
    const uint32_t covered = next->sim_cycle + stall0;
    for (uint32_t j = 0u; j < a.exit_vf_count; ++j) {
      const auto& w = a.exit_vf[j];
      if (w.latency > w.cycles_before_end &&
          (w.latency - w.cycles_before_end) > covered)
        return;
    }
    for (uint32_t j = 0u; j < a.exit_vi_count; ++j) {
      const auto& w = a.exit_vi[j];
      if (w.latency > w.cycles_before_end &&
          (w.latency - w.cycles_before_end) > covered)
        return;
    }
  }

  uint8_t* a_code = reinterpret_cast<uint8_t*>(a.fn);
  const uint32_t patch_off =
      use_branch ? a.chain_branch_patch : a.chain_fall_patch;
  const uint32_t epi_off =
      use_branch ? a.chain_branch_epilogue : a.chain_fall_epilogue;
  const uint8_t* target_addr = next->body_ptr;

  if (stall0 > 0u) {
    if (stall0 >= 128u || m_code_used + 32u > kCodeBufSize) return;
    uint8_t* tramp = m_code_buf + m_code_used;
    X64Emit te{tramp, 0u, 32u, false};
    te.lea_rax_r14_disp8(static_cast<uint8_t>(stall0));
    te.cmp_rax_r15();
    const size_t jae_epi = te.emit_jcc_rel32(0x83);
    const int64_t epi_disp =
        reinterpret_cast<const uint8_t*>(a_code + epi_off) -
        (tramp + jae_epi + 4u);
    const int32_t epi_rel = static_cast<int32_t>(epi_disp);
    std::memcpy(tramp + jae_epi, &epi_rel, 4u);
    te.mov_r14_rax();
    const size_t jmp_next = te.emit_jmp_rel32();
    const int64_t next_disp = next->body_ptr - (tramp + jmp_next + 4u);
    const int32_t next_rel = static_cast<int32_t>(next_disp);
    std::memcpy(tramp + jmp_next, &next_rel, 4u);
    if (te.overflow) return;
    m_code_used += te.pos;
    target_addr = tramp;
  }

  const int64_t rel64 = target_addr - (a_code + patch_off + 4u);
  const int32_t rel = static_cast<int32_t>(rel64);
  std::memcpy(a_code + patch_off, &rel, 4u);
  if (use_branch)
    a.chain_branch_patched = true;
  else
    a.chain_fall_patched = true;
#else
  (void)prev;
  (void)next_pc;
  (void)next;
  (void)code_generation;
#endif
}

const VU1BlockJit::CompiledBlock* VU1BlockJit::get_or_compile(
    uint32_t pc, const uint8_t* vu_code, uint32_t code_size,
    uint64_t code_generation) {
  if (!m_code_buf || (pc & 7u) != 0u || pc + 8u > code_size) return nullptr;
  const uint32_t slot = pc >> 3;
  if (slot >= kMaxSlots) return nullptr;

  if (code_generation != UINT64_MAX &&
      code_generation != m_verified_generation) {
    unpatch_all_chains();
    m_verified_generation = code_generation;
  }

  CompiledBlock& entry = m_blocks[slot];
  if (entry.fn != nullptr) {
    // Fast path: generation unchanged since this slot was verified.
    if (code_generation != UINT64_MAX &&
        m_slot_verified_gen[slot] == code_generation) {
      return &entry;
    }
    // Generation changed (or untracked raw buffer): verify content hash.
    if (entry.start_pc == pc && entry.start_pc + entry.byte_len <= code_size &&
        fnv1a_64(vu_code + entry.start_pc, entry.byte_len) == entry.code_hash) {
      if (code_generation != UINT64_MAX) {
        m_slot_verified_gen[slot] = code_generation;
        entry.chain_verified_gen = code_generation;
      }
      return &entry;
    }
    unpatch_all_chains();
    entry.fn = nullptr;
  } else if (m_slot_reject_raw[slot] != UINT64_MAX) {
    if (code_generation != UINT64_MAX &&
        m_slot_verified_gen[slot] == code_generation) {
      return nullptr;
    }
    uint64_t raw = 0u;
    std::memcpy(&raw, vu_code + pc, 8u);
    if (raw == m_slot_reject_raw[slot]) {
      if (code_generation != UINT64_MAX) {
        m_slot_verified_gen[slot] = code_generation;
      }
      return nullptr;
    }
    m_slot_reject_raw[slot] = UINT64_MAX;
  }

  CompiledBlock compiled = compile_block(pc, vu_code, code_size);
  if (compiled.fn == nullptr) {
    uint64_t raw = 0u;
    std::memcpy(&raw, vu_code + pc, 8u);
    m_slot_reject_raw[slot] = raw;
    m_slot_verified_gen[slot] = code_generation;
    return nullptr;
  }
  entry = compiled;
  entry.chain_verified_gen = code_generation;
  m_slot_reject_raw[slot] = UINT64_MAX;
  m_slot_verified_gen[slot] = code_generation;
  return &entry;
}

VU1BlockJit::CompiledBlock VU1BlockJit::compile_block(uint32_t start_pc,
                                                      const uint8_t* vu_code,
                                                      uint32_t code_size) {
  CompiledBlock result{};
#if defined(__x86_64__) && defined(__linux__)
  constexpr uint32_t kMaxBlockInsns = 64u;
  constexpr uint32_t kPcMask = 0x3FFFu;

  // Step 1: Scan instructions belonging to this basic block.
  std::vector<FastVU1Interpreter::DecodedPair> insns;
  insns.reserve(kMaxBlockInsns);

  bool ends_with_branch = false;
  bool ends_with_xgkick = false;
  bool writes_vu_data = false;
  FastVU1Interpreter::LowerKind branch_kind = FastVU1Interpreter::LowerNop;
  uint32_t branch_target = 0u;
  uint32_t pc = start_pc;

  auto is_vu_data_write = [](const FastVU1Interpreter::DecodedPair& pair) {
    if (pair.i_bit) return false;
    const auto k = pair.lower_kind;
    return k == FastVU1Interpreter::LowerSq ||
           k == FastVU1Interpreter::LowerSqi ||
           k == FastVU1Interpreter::LowerIsw ||
           k == FastVU1Interpreter::LowerFallback;
  };

  while (insns.size() < kMaxBlockInsns && pc + 8u <= code_size) {
    uint64_t raw = 0u;
    std::memcpy(&raw, vu_code + pc, 8u);
    const FastVU1Interpreter::DecodedPair d =
        FastVU1Interpreter::decode_pair(raw);

    if (d.reserved_upper || d.reserved_lower || d.e_bit || d.d_bit || d.t_bit) {
      break;
    }

    if (!d.i_bit && d.lower_kind == FastVU1Interpreter::LowerXgkick) {
      insns.push_back(d);
      ends_with_xgkick = true;
      pc += 8u;
      break;
    }

    if (!is_supported_lower(d)) {
      break;
    }

    if (!d.i_bit && is_branch_lower(d.lower_kind)) {
      // Need a valid non-branch, non-control delay slot immediately following.
      const uint32_t delay_pc = pc + 8u;
      if (delay_pc + 8u > code_size) break;
      uint64_t delay_raw = 0u;
      std::memcpy(&delay_raw, vu_code + delay_pc, 8u);
      const FastVU1Interpreter::DecodedPair delay_d =
          FastVU1Interpreter::decode_pair(delay_raw);
      if (delay_d.reserved_upper || delay_d.reserved_lower || delay_d.e_bit ||
          delay_d.d_bit || delay_d.t_bit || !is_supported_lower(delay_d) ||
          (!delay_d.i_bit && is_branch_lower(delay_d.lower_kind))) {
        break;
      }
      if (is_vu_data_write(d) || is_vu_data_write(delay_d))
        writes_vu_data = true;
      insns.push_back(d);
      insns.push_back(delay_d);
      ends_with_branch = true;
      branch_kind = d.lower_kind;
      branch_target =
          (pc + 8u + static_cast<uint32_t>(static_cast<int32_t>(d.l_imm) * 8)) &
          kPcMask;
      pc = delay_pc + 8u;
      break;
    }

    if (is_vu_data_write(d)) writes_vu_data = true;
    insns.push_back(d);
    pc += 8u;
  }

  if (insns.empty()) return result;
  // Require at least 2 instructions so JIT call overhead pays off (except
  // blocks ending with XGKICK).
  if (insns.size() < 2u && !ends_with_xgkick) return result;
  result.writes_vu_data = writes_vu_data;
  result.ends_with_xgkick = ends_with_xgkick;

  // Reset bump allocator if getting full.
  if (m_code_used + 16384u > kCodeBufSize) {
    invalidate_all();
  }
  m_code_used = (m_code_used + 15u) & ~size_t(15u);

  // Step 2: Compute static intra-block cycle schedule and exact entry/exit
  // VF/VI hazard info.
  std::array<std::array<uint32_t, 4>, 32> vf_ready{};
  std::array<uint32_t, 16> vi_ready{};
  std::array<uint8_t, 32> vf_written_lanes{};
  uint16_t vi_written_mask = 0u;
  std::vector<uint8_t> pre_stall(insns.size(), 0u);
  uint32_t sim_cycle = 0u;

  for (size_t i = 0u; i < insns.size(); ++i) {
    const auto& d = insns[i];
    uint32_t ready = sim_cycle;
    for (uint32_t r = 0u; r < d.vf_read_count; ++r) {
      const uint8_t reg = d.vf_read[r].reg;
      const uint8_t lanes = d.vf_read[r].lanes;
      if ((lanes & 0x8u) && vf_ready[reg][0] > ready) ready = vf_ready[reg][0];
      if ((lanes & 0x4u) && vf_ready[reg][1] > ready) ready = vf_ready[reg][1];
      if ((lanes & 0x2u) && vf_ready[reg][2] > ready) ready = vf_ready[reg][2];
      if ((lanes & 0x1u) && vf_ready[reg][3] > ready) ready = vf_ready[reg][3];
    }
    for (uint32_t r = 0u; r < d.vi_read_count; ++r) {
      const uint8_t reg = d.vi_read[r];
      if (vi_ready[reg] > ready) ready = vi_ready[reg];
    }
    pre_stall[i] = static_cast<uint8_t>(ready - sim_cycle);
    sim_cycle = ready;

    if (sim_cycle < 4u) {
      for (uint32_t r = 0u; r < d.vf_read_count; ++r) {
        const uint8_t reg = d.vf_read[r].reg;
        const uint8_t ext_lanes =
            static_cast<uint8_t>(d.vf_read[r].lanes & ~vf_written_lanes[reg]);
        if (ext_lanes == 0u) continue;
        result.entry_vf_read_mask |= (1u << reg);
        if (result.entry_vf_count < 12u) {
          result.entry_vf[result.entry_vf_count++] = {
              reg, ext_lanes, static_cast<uint8_t>(sim_cycle)};
        } else {
          result.entry_overflow = true;
        }
      }
      for (uint32_t r = 0u; r < d.vi_read_count; ++r) {
        const uint8_t reg = d.vi_read[r];
        if ((vi_written_mask & static_cast<uint16_t>(1u << reg)) != 0u)
          continue;
        result.entry_vi_read_mask |= static_cast<uint16_t>(1u << reg);
        if (result.entry_vi_count < 4u) {
          result.entry_vi[result.entry_vi_count++] = {
              reg, static_cast<uint8_t>(sim_cycle)};
        } else {
          result.entry_overflow = true;
        }
      }
    }

    if (d.lower_vf_write.reg != 0u) {
      const uint32_t wr = sim_cycle + d.lower_vf_latency;
      const uint8_t l = d.lower_vf_write.lanes;
      vf_written_lanes[d.lower_vf_write.reg] |= l;
      if (l & 0x8u) vf_ready[d.lower_vf_write.reg][0] = wr;
      if (l & 0x4u) vf_ready[d.lower_vf_write.reg][1] = wr;
      if (l & 0x2u) vf_ready[d.lower_vf_write.reg][2] = wr;
      if (l & 0x1u) vf_ready[d.lower_vf_write.reg][3] = wr;
    }
    if (d.upper_vf_write.reg != 0u) {
      const uint32_t wr = sim_cycle + d.upper_vf_latency;
      const uint8_t l = d.upper_vf_write.lanes;
      vf_written_lanes[d.upper_vf_write.reg] |= l;
      if (l & 0x8u) vf_ready[d.upper_vf_write.reg][0] = wr;
      if (l & 0x4u) vf_ready[d.upper_vf_write.reg][1] = wr;
      if (l & 0x2u) vf_ready[d.upper_vf_write.reg][2] = wr;
      if (l & 0x1u) vf_ready[d.upper_vf_write.reg][3] = wr;
    }
    if (d.vi_write_reg != 0u && d.vi_write_latency > 1u) {
      vi_written_mask |= static_cast<uint16_t>(1u << d.vi_write_reg);
      vi_ready[d.vi_write_reg] = sim_cycle + d.vi_write_latency;
    }
    ++sim_cycle;
  }

  // Record VF/VI writes from the final 3 cycles so FastVU1Interpreter sees
  // exact exit hazards.
  const uint32_t end_cycle = sim_cycle;
  uint32_t cur_c = 0u;
  for (size_t i = 0u; i < insns.size(); ++i) {
    cur_c += pre_stall[i];
    const uint32_t rem = end_cycle - cur_c;
    if (rem <= 3u) {
      if (insns[i].lower_vf_write.reg != 0u && result.exit_vf_count < 8u) {
        result.exit_vf[result.exit_vf_count++] = {
            insns[i].lower_vf_write.reg, insns[i].lower_vf_write.lanes,
            static_cast<uint8_t>(rem), insns[i].lower_vf_latency};
      }
      if (insns[i].upper_vf_write.reg != 0u && result.exit_vf_count < 8u) {
        result.exit_vf[result.exit_vf_count++] = {
            insns[i].upper_vf_write.reg, insns[i].upper_vf_write.lanes,
            static_cast<uint8_t>(rem), insns[i].upper_vf_latency};
      }
      if (insns[i].vi_write_reg != 0u && insns[i].vi_write_latency > 1u &&
          result.exit_vi_count < 4u) {
        result.exit_vi[result.exit_vi_count++] = {insns[i].vi_write_reg,
                                                  static_cast<uint8_t>(rem),
                                                  insns[i].vi_write_latency};
      }
    }
    ++cur_c;
  }

  bool is_self_loop =
      ends_with_branch && !is_indirect_branch(branch_kind) &&
      (branch_target == start_pc) && !result.entry_overflow &&
      !(insns.back().vi_write_reg != 0u &&
        insns.back().delays_next_branch_read && !insns.front().i_bit &&
        is_branch_lower(insns.front().lower_kind));
  uint32_t loop_stall0 = 0u;
  if (is_self_loop) {
    for (uint32_t r = 0u; r < result.entry_vf_count; ++r) {
      const auto& er = result.entry_vf[r];
      if (er.cycle != 0u) continue;
      if ((er.lanes & 0x8u) && vf_ready[er.reg][0] > end_cycle + loop_stall0)
        loop_stall0 = vf_ready[er.reg][0] - end_cycle;
      if ((er.lanes & 0x4u) && vf_ready[er.reg][1] > end_cycle + loop_stall0)
        loop_stall0 = vf_ready[er.reg][1] - end_cycle;
      if ((er.lanes & 0x2u) && vf_ready[er.reg][2] > end_cycle + loop_stall0)
        loop_stall0 = vf_ready[er.reg][2] - end_cycle;
      if ((er.lanes & 0x1u) && vf_ready[er.reg][3] > end_cycle + loop_stall0)
        loop_stall0 = vf_ready[er.reg][3] - end_cycle;
    }
    for (uint32_t r = 0u; r < result.entry_vi_count; ++r) {
      const auto& er = result.entry_vi[r];
      if (er.cycle != 0u) continue;
      if (vi_ready[er.reg] > end_cycle + loop_stall0)
        loop_stall0 = vi_ready[er.reg] - end_cycle;
    }
    if (loop_stall0 >= 128u || (loop_stall0 > 0u && end_cycle < 4u)) {
      is_self_loop = false;
    }
    if (is_self_loop) {
      for (uint32_t r = 0u; r < result.entry_vf_count; ++r) {
        const auto& er = result.entry_vf[r];
        if (er.cycle == 0u) continue;
        const uint32_t rc = end_cycle + loop_stall0 + er.cycle;
        if (((er.lanes & 0x8u) && vf_ready[er.reg][0] > rc) ||
            ((er.lanes & 0x4u) && vf_ready[er.reg][1] > rc) ||
            ((er.lanes & 0x2u) && vf_ready[er.reg][2] > rc) ||
            ((er.lanes & 0x1u) && vf_ready[er.reg][3] > rc)) {
          is_self_loop = false;
          break;
        }
      }
    }
    if (is_self_loop) {
      for (uint32_t r = 0u; r < result.entry_vi_count; ++r) {
        const auto& er = result.entry_vi[r];
        if (er.cycle == 0u) continue;
        if (vi_ready[er.reg] > end_cycle + loop_stall0 + er.cycle) {
          is_self_loop = false;
          break;
        }
      }
    }
  }

  result.starts_with_branch =
      !insns.front().i_bit && is_branch_lower(insns.front().lower_kind) &&
      !is_uncond_direct_branch(insns.front().lower_kind);
  result.sim_cycle = end_cycle;
  result.ends_with_branch = ends_with_branch;
  result.ends_with_delay_vi_write = !insns.empty() &&
                                    insns.back().vi_write_reg != 0u &&
                                    insns.back().delays_next_branch_read;

  // Step 3: Emit x86-64 machine code!
  X64Emit e{};
  e.base = m_code_buf + m_code_used;
  e.cap = kCodeBufSize - m_code_used;

  std::vector<SlowFixup> slow_fixups;
  slow_fixups.reserve(16u);

  e.prologue();
  result.body_ptr = e.base + e.pos;
  const size_t loop_top = e.pos;

  uint32_t accum_cycles = 0u;
  auto flush_cycles = [&]() {
    if (accum_cycles > 0u) {
      e.add_r14_imm(accum_cycles);
      accum_cycles = 0u;
    }
  };

  for (size_t i = 0u; i < insns.size(); ++i) {
    const auto& d = insns[i];
    const bool is_br = ends_with_branch && (i + 2u == insns.size());
    const bool is_delay = ends_with_branch && (i + 1u == insns.size());
    const uint32_t pair_pc = start_pc + static_cast<uint32_t>(i) * 8u;

    accum_cycles += pre_stall[i];

    // Flush accumulated cycles before any instruction that inspects/updates r14
    // (cycle).
    const bool needs_exact_cycle =
        (!d.i_bit && (d.lower_kind == FastVU1Interpreter::LowerDiv ||
                      d.lower_kind == FastVU1Interpreter::LowerWaitq ||
                      d.lower_kind == FastVU1Interpreter::LowerWaitp ||
                      d.lower_kind == FastVU1Interpreter::LowerFcget ||
                      d.lower_kind == FastVU1Interpreter::LowerXgkick ||
                      d.lower_kind == FastVU1Interpreter::LowerFallback ||
                      d.lower_pipeline == FastVU1Interpreter::PipelineFdiv ||
                      d.lower_pipeline == FastVU1Interpreter::PipelineEfu)) ||
        (!d.upper_is_nop && (upper_reads_q(d.upper) || upper_is_clip(d.upper)));
    if (needs_exact_cycle) {
      flush_cycles();
    }

    // Pre-pair resource stalls (so both upper and lower observe post-stall
    // cycle/Q/P).
    if (!d.i_bit && d.has_resource_stall) {
      const bool upper_sensitive =
          !d.upper_is_nop && (upper_reads_q(d.upper) || upper_is_clip(d.upper));
      if (d.wait_q || (d.lower_pipeline == FastVU1Interpreter::PipelineFdiv &&
                       upper_sensitive)) {
        if (is_delay) e.save_r11_slot();
        e.mov_rdi_rbp();
        e.mov_rsi_r14();
        e.call_ptr(
            reinterpret_cast<const void*>(&FastVU1Interpreter::jit_waitq));
        e.mov_r14_rax();
        if (is_delay) e.load_r11_slot();
      } else if (d.wait_p) {
        if (is_delay) e.save_r11_slot();
        e.mov_rdi_rbp();
        e.mov_rsi_r14();
        e.call_ptr(
            reinterpret_cast<const void*>(&FastVU1Interpreter::jit_waitp));
        e.mov_r14_rax();
        if (is_delay) e.load_r11_slot();
      } else if (d.lower_pipeline == FastVU1Interpreter::PipelineEfu &&
                 upper_sensitive) {
        if (is_delay) e.save_r11_slot();
        e.mov_rdi_rbp();
        e.mov_rsi_r14();
        e.call_ptr(
            reinterpret_cast<const void*>(&FastVU1Interpreter::jit_stall_efu));
        e.mov_r14_rax();
        if (is_delay) e.load_r11_slot();
      }
    }

    // If the NEXT instruction is a branch or this is the LAST instruction and
    // THIS instruction has delays_next_branch_read, save old vi[vi_write_reg]
    // in [rsp+8].
    const bool next_is_br = ends_with_branch && (i + 3u == insns.size());
    const bool last_insn = (i + 1u == insns.size());
    const bool save_old_vi =
        (d.vi_write_reg != 0u && d.delays_next_branch_read) &&
        (next_is_br || last_insn);
    if (save_old_vi) {
      e.mov_slot_oldvi_from_state(off_vi(d.vi_write_reg));
    }

    const uint8_t prev_delay_vi =
        (is_br && i > 0u && insns[i - 1u].vi_write_reg != 0u &&
         insns[i - 1u].delays_next_branch_read)
            ? insns[i - 1u].vi_write_reg
            : 0u;

    emit_pair(e, d, slow_fixups, is_br, prev_delay_vi, pair_pc, is_delay);

    if (last_insn && save_old_vi) {
      if (is_delay) e.save_r11_slot();
      e.mov_rdi_rbp();
      e.mov_esi_imm32(d.vi_write_reg);
      e.mov_edx_slot_oldvi();
      e.call_ptr(reinterpret_cast<const void*>(
          &FastVU1Interpreter::jit_record_branch_vi));
      if (is_delay) e.load_r11_slot();
    }

    ++accum_cycles;
  }

  flush_cycles();

  const uint32_t fallthrough_pc = (pc >= code_size) ? 0u : pc;
  result.fallthrough_pc = fallthrough_pc;
  result.branch_target_pc = branch_target;
  const bool can_chain =
      (end_cycle >= 4u) && !ends_with_xgkick &&
      !(ends_with_branch && is_indirect_branch(branch_kind)) &&
      m_offsets.last_jit_block != 0;
  result.can_chain_out = can_chain;

  auto emit_chain_or_exit = [&](uint32_t target_pc, bool is_branch_arm) {
    if (!can_chain) {
      e.mov_state_imm32(off_pc(), target_pc);
      return;
    }
    e.cmp_r14_r15();
    const size_t jae_budget = e.emit_jcc_rel32(0x83);
    e.cmp_r14_rbp_disp32(m_offsets.next_commit_cycle);
    const size_t jae_commit = e.emit_jcc_rel32(0x83);
    e.test_byte_rbp_disp32_1(m_offsets.xgkick_active);
    const size_t jnz_xg = e.emit_jcc_rel32(0x85);
    const size_t jmp_chain = e.emit_jmp_rel32();
    const size_t epi_pos = e.pos;
    e.patch_rel32(jae_budget, epi_pos);
    e.patch_rel32(jae_commit, epi_pos);
    e.patch_rel32(jnz_xg, epi_pos);
    e.patch_rel32(jmp_chain, epi_pos);
    e.mov_state_imm32(off_pc(), target_pc);
    if (is_branch_arm) {
      result.chain_branch_patch = static_cast<uint32_t>(jmp_chain);
      result.chain_branch_epilogue = static_cast<uint32_t>(epi_pos);
    } else {
      result.chain_fall_patch = static_cast<uint32_t>(jmp_chain);
      result.chain_fall_epilogue = static_cast<uint32_t>(epi_pos);
    }
  };

  auto emit_self_loop_backedge = [&]() {
    if (loop_stall0 == 0u) {
      e.cmp_r14_r15();
      const size_t jb_loop = e.emit_jcc_rel32(0x82);  // jb loop_top
      e.patch_rel32(jb_loop, loop_top);
    } else {
      e.lea_rax_r14_disp8(static_cast<uint8_t>(loop_stall0));
      e.cmp_rax_r15();
      const size_t jae_exit = e.emit_jcc_rel32(0x83);
      e.mov_r14_rax();
      const size_t jmp_loop = e.emit_jmp_rel32();
      e.patch_rel32(jmp_loop, loop_top);
      e.patch_rel32(jae_exit, e.pos);
    }
  };

  if (ends_with_branch && is_indirect_branch(branch_kind)) {
    e.mov_state_r11d(off_pc());
  } else if (ends_with_branch && is_uncond_direct_branch(branch_kind)) {
    if (is_self_loop) {
      emit_self_loop_backedge();
      e.mov_state_imm32(off_pc(), branch_target);
    } else {
      emit_chain_or_exit(branch_target, true);
    }
  } else if (ends_with_branch) {
    e.test_r11b();
    const size_t jz_not_taken = e.emit_jcc_rel32(0x84);  // jz fallthrough
    // Branch taken:
    if (is_self_loop) {
      emit_self_loop_backedge();
      e.mov_state_imm32(off_pc(), branch_target);
    } else {
      emit_chain_or_exit(branch_target, true);
    }
    const size_t jmp_epi = e.emit_jmp_rel32();

    // Not taken:
    e.patch_rel32(jz_not_taken, e.pos);
    emit_chain_or_exit(fallthrough_pc, false);

    e.patch_rel32(jmp_epi, e.pos);
  } else {
    emit_chain_or_exit(fallthrough_pc, false);
  }

  if (m_offsets.last_jit_block != 0) {
    e.mov_rbp_disp32_imm64(
        m_offsets.last_jit_block,
        reinterpret_cast<uint64_t>(&m_blocks[start_pc >> 3]));
  }
  e.epilogue();

  // Emit out-of-line Inf/NaN slow paths for SSE upper ops.
  for (const auto& fix : slow_fixups) {
    e.patch_rel32(fix.jnz_patch, e.pos);
    if (fix.preserve_r11) e.save_r11_slot();
    e.mov_rdi_rbp();
    e.mov_esi_imm32(fix.raw_upper);
    e.call_ptr(
        reinterpret_cast<const void*>(&FastVU1Interpreter::jit_upper_slow));
    if (fix.preserve_r11) e.load_r11_slot();
    const size_t jmp_back = e.emit_jmp_rel32();
    e.patch_rel32(jmp_back, fix.resume_pos);
  }

  if (e.overflow) return result;

  result.fn = reinterpret_cast<BlockFn>(e.base);
  result.start_pc = start_pc;
  result.byte_len = static_cast<uint32_t>(insns.size()) * 8u;
  result.code_hash = fnv1a_64(vu_code + start_pc, result.byte_len);
  m_code_used += e.pos;
  return result;
#else
  (void)start_pc;
  (void)vu_code;
  (void)code_size;
  return result;
#endif
}

}  // namespace ps2_vu1
