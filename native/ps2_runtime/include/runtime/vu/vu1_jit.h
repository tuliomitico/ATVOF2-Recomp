#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

struct VU1State;

namespace ps2_vu1 {

class FastVU1Interpreter;

// Lightweight, 100% deterministic x86-64 microblock JIT for FastVU1Interpreter.
// Compiles straight-line VU1 basic blocks (and tight self-loops) directly to
// native SSE4.1 machine code when VU1 microcode does not read MAC/STATUS flags.
// Falls back seamlessly to FastVU1Interpreter for unsupported/rare instructions
// or non-x86-64/non-Linux platforms.
class VU1BlockJit {
 public:
  using BlockFn = uint64_t (*)(FastVU1Interpreter* self, VU1State* state,
                               uint8_t* vu_data, uint32_t data_mask,
                               uint64_t cycle, uint64_t budget_end);

  struct EntryVfRead {
    uint8_t reg = 0;
    uint8_t lanes = 0;
    uint8_t cycle = 0;
  };

  struct EntryViRead {
    uint8_t reg = 0;
    uint8_t cycle = 0;
  };

  struct ExitVfWrite {
    uint8_t reg = 0;
    uint8_t lanes = 0;
    uint8_t cycles_before_end = 0;
    uint8_t latency = 4;
  };

  struct ExitViWrite {
    uint8_t reg = 0;
    uint8_t cycles_before_end = 0;
    uint8_t latency = 4;
  };

  struct HostOffsets {
    int32_t next_commit_cycle = 0;
    int32_t xgkick_active = 0;
    int32_t xgkick_guard_start = 0;
    int32_t xgkick_guard_len = 0;
    int32_t fdiv_valid = 0;
    int32_t fdiv_ready_cycle = 0;
    int32_t fdiv_value = 0;
    int32_t fdiv_status_di = 0;
    int32_t flag_mask = 0;
    int32_t flag_pipeline = 0;
    int32_t flag_entry_size = 0;
    int32_t efu_mask = 0;
    int32_t efu_resource_ready = 0;
    int32_t efu0_ready_cycle = 0;
    int32_t efu0_value = 0;
    int32_t store_mask = 0;
    int32_t working_clip = 0;
    int32_t last_jit_block = 0;
  };

  struct CompiledBlock {
    BlockFn fn = nullptr;
    uint8_t* body_ptr = nullptr;
    uint64_t code_hash = 0;
    uint64_t chain_verified_gen = UINT64_MAX;
    uint32_t start_pc = 0;
    uint32_t byte_len = 0;
    uint32_t sim_cycle = 0;
    uint32_t fallthrough_pc = 0;
    uint32_t branch_target_pc = 0;
    uint32_t chain_fall_patch = 0;
    uint32_t chain_branch_patch = 0;
    uint32_t chain_fall_epilogue = 0;
    uint32_t chain_branch_epilogue = 0;
    uint32_t entry_vf_read_mask = 0;
    uint16_t entry_vi_read_mask = 0;
    bool starts_with_branch = false;
    bool entry_overflow = false;
    bool writes_vu_data = false;
    bool ends_with_xgkick = false;
    bool ends_with_branch = false;
    bool ends_with_delay_vi_write = false;
    bool can_chain_out = false;
    bool chain_fall_patched = false;
    bool chain_branch_patched = false;
    uint8_t entry_vf_count = 0;
    uint8_t entry_vi_count = 0;
    uint8_t exit_vf_count = 0;
    uint8_t exit_vi_count = 0;
    EntryVfRead entry_vf[12]{};
    EntryViRead entry_vi[4]{};
    ExitVfWrite exit_vf[8]{};
    ExitViWrite exit_vi[4]{};
  };

  VU1BlockJit();
  ~VU1BlockJit();

  void set_host_offsets(const HostOffsets& offsets) { m_offsets = offsets; }

  VU1BlockJit(const VU1BlockJit&) = delete;
  VU1BlockJit& operator=(const VU1BlockJit&) = delete;

  bool available() const { return m_code_buf != nullptr; }

  void invalidate_all();

  void try_chain(const CompiledBlock* prev, uint32_t next_pc,
                 const CompiledBlock* next, uint64_t code_generation);

  // Looks up or compiles a block starting at pc. Returns nullptr if the
  // instruction at pc must be executed by the interpreter.
  const CompiledBlock* get_or_compile(uint32_t pc, const uint8_t* vu_code,
                                      uint32_t code_size,
                                      uint64_t code_generation);

  inline const CompiledBlock* fast_get_or_compile(uint32_t pc,
                                                  const uint8_t* vu_code,
                                                  uint32_t code_size,
                                                  uint64_t code_generation) {
    if (__builtin_expect(!m_code_buf || (pc & 7u) != 0u || pc + 8u > code_size,
                         0))
      return nullptr;
    const uint32_t slot = pc >> 3;
    if (__builtin_expect(slot >= kMaxSlots, 0)) return nullptr;
    const CompiledBlock& entry = m_blocks[slot];
    if (__builtin_expect(entry.fn != nullptr && code_generation != UINT64_MAX &&
                             m_slot_verified_gen[slot] == code_generation,
                         1)) {
      return &entry;
    }
    if (__builtin_expect(m_slot_reject_raw[slot] != UINT64_MAX &&
                             code_generation != UINT64_MAX &&
                             m_slot_verified_gen[slot] == code_generation,
                         0)) {
      return nullptr;
    }
    return get_or_compile(pc, vu_code, code_size, code_generation);
  }

 private:
  static constexpr uint32_t kMaxSlots = 0x4000u / 8u;
  static constexpr size_t kCodeBufSize = 2u * 1024u * 1024u;

  uint8_t* m_code_buf = nullptr;
  size_t m_code_used = 0;
  uint64_t m_verified_generation = UINT64_MAX;
  HostOffsets m_offsets{};
  std::array<CompiledBlock, kMaxSlots> m_blocks{};
  std::array<uint64_t, kMaxSlots> m_slot_verified_gen{};
  std::array<uint64_t, kMaxSlots> m_slot_reject_raw{};

  void unpatch_all_chains();
  CompiledBlock compile_block(uint32_t start_pc, const uint8_t* vu_code,
                              uint32_t code_size);
};

}  // namespace ps2_vu1
