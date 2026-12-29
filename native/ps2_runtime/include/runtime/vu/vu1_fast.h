#pragma once

#include <array>
#include <cstdint>

#include "runtime/ps2_vu1.h"

class GS;
class PS2Memory;
class PS2Runtime;

namespace ps2_vu1 {

class VU1BlockJit;

// Fast, cycle- and bit-exact VU1 microcode interpreter installed via
// PS2Memory::setVu1MscalCallback / setVu1MscntCallback over native/ps2_runtime.
//
// Optimizations over PS2Recomp's reference VU1Interpreter:
//  1. Never zeroes the 64 KiB XGKICK packet buffer on MSCAL/XGKICK.
//  2. Per-PC 64-bit raw-word decode cache (avoids 2048-pair rebuilds on
//  VIF_MPG).
//  3. Static dead-flag detection: skips FMAC MAC/STATUS flag calculation &
//  queue
//     when no instruction in VU1 code memory reads MAC/STATUS.
//  4. Writes VF/ACC/VI directly into VU1State (preserving exact same-cycle
//  shadow,
//     branch-delay VI backup, and stall-cycle timing) and writes stores
//     directly when XGKICK is inactive, eliminating per-cycle write-queue
//     scans.
//  5. Active bitmasks + m_next_commit_cycle fast-exit for remaining async
//  pipelines
//     (CLIP/flag, FDIV, EFU, XGKICK-active stores).
class FastVU1Interpreter {
 public:
  FastVU1Interpreter();
  ~FastVU1Interpreter();

  void reset();

  static constexpr uint32_t kDefaultMaxCycles =
      VU1Interpreter::kDefaultMaxCycles;

  void execute(uint8_t* vu_code, uint32_t code_size, uint8_t* vu_data,
               uint32_t data_size, GS& gs, PS2Memory* memory = nullptr,
               uint32_t start_pc = 0, uint32_t top = 0, uint32_t itop = 0,
               uint32_t max_cycles = kDefaultMaxCycles);

  void resume(uint8_t* vu_code, uint32_t code_size, uint8_t* vu_data,
              uint32_t data_size, GS& gs, PS2Memory* memory = nullptr,
              uint32_t top = 0, uint32_t itop = 0,
              uint32_t max_cycles = kDefaultMaxCycles);

  VU1State& state() { return m_state; }
  const VU1State& state() const { return m_state; }

  enum Pipeline : uint8_t {
    PipelineNone = 0,
    PipelineFmac,
    PipelineLsu,
    PipelineFdiv,
    PipelineEfu,
    PipelineIalu,
    PipelineBranch,
    PipelineXgkick
  };

  enum LowerKind : uint8_t {
    LowerNop = 0,
    LowerLq,
    LowerSq,
    LowerLqi,
    LowerSqi,
    LowerLqd,
    LowerSqd,
    LowerIlw,
    LowerIsw,
    LowerIlwr,
    LowerIswr,
    LowerIaddiu,
    LowerIsubiu,
    LowerIadd,
    LowerIsub,
    LowerIand,
    LowerIor,
    LowerIaddi,
    LowerMove,
    LowerMr32,
    LowerMtir,
    LowerMfir,
    LowerMfp,
    LowerFceq,
    LowerFcand,
    LowerFcor,
    LowerFcget,
    LowerB,
    LowerBal,
    LowerJr,
    LowerJalr,
    LowerIbeq,
    LowerIbne,
    LowerIbltz,
    LowerIbgtz,
    LowerIblez,
    LowerIbgez,
    LowerDiv,
    LowerWaitq,
    LowerWaitp,
    LowerXtop,
    LowerXitop,
    LowerXgkick,
    LowerFallback
  };

  struct VfAccess {
    uint8_t reg = 0;
    uint8_t lanes = 0;
  };

  struct DecodedPair {
    uint64_t raw = UINT64_MAX;  // Sentinel so first access decodes
    uint32_t lower = 0;
    uint32_t upper = 0;

    VfAccess vf_read[4]{};
    uint8_t vf_read_count = 0;

    uint8_t vi_read[2]{};
    uint8_t vi_read_count = 0;

    VfAccess upper_vf_write{};
    uint8_t upper_vf_latency = 0;

    VfAccess lower_vf_write{};
    uint8_t lower_vf_latency = 0;

    uint8_t vi_write_reg = 0;
    uint8_t vi_write_latency = 0;

    uint8_t upper_vf_shadow_reg = 0;
    uint8_t suppressed_lower_vf = 0;

    Pipeline lower_pipeline = PipelineNone;
    LowerKind lower_kind = LowerFallback;
    uint8_t l_fs = 0;
    uint8_t l_ft = 0;
    uint8_t l_fd = 0;
    uint8_t l_dest = 0;
    int16_t l_imm = 0;

    uint8_t ctrl_flags = 0;
    bool i_bit = false;
    bool e_bit = false;
    bool d_bit = false;
    bool t_bit = false;
    bool upper_is_nop = false;
    bool lower_is_nop = false;
    bool wait_q = false;
    bool wait_p = false;
    bool has_resource_stall = false;
    bool has_latency_write = false;
    bool delays_next_branch_read = false;
    bool reserved_upper = false;
    bool reserved_lower = false;
  };

  static DecodedPair decode_pair(uint64_t raw);
  static void jit_upper_slow(FastVU1Interpreter* self, uint32_t raw_upper);
  static void jit_clip(FastVU1Interpreter* self, uint32_t raw_upper,
                       uint64_t cycle);
  static uint64_t jit_div(FastVU1Interpreter* self, uint32_t raw_lower,
                          uint64_t cycle);
  static uint64_t jit_waitq(FastVU1Interpreter* self, uint64_t cycle);
  static uint64_t jit_waitp(FastVU1Interpreter* self, uint64_t cycle);
  static uint64_t jit_stall_efu(FastVU1Interpreter* self, uint64_t cycle);
  static uint64_t jit_efu(FastVU1Interpreter* self, uint32_t raw_lower,
                          uint64_t cycle);
  static uint64_t jit_lower_slow(FastVU1Interpreter* self, uint32_t raw_lower,
                                 uint64_t cycle);
  static void jit_commit_if_ready(FastVU1Interpreter* self, uint64_t cycle);
  static void jit_xgkick(FastVU1Interpreter* self, uint32_t qword_address,
                         uint64_t cycle);
  static void jit_sync_xgkick(FastVU1Interpreter* self, uint64_t cycle);
  static void jit_record_branch_vi(FastVU1Interpreter* self, uint8_t reg,
                                   int32_t old_val);

  struct PerfStats {
    uint64_t calls = 0;
    uint64_t flag_fallback_calls = 0;
    uint64_t jit_entries = 0;
    uint64_t interp_steps = 0;
    uint64_t xgkick_syncs = 0;
    uint64_t xgkick_ns = 0;
    uint64_t efu_calls = 0;
    uint64_t clip_calls = 0;
    uint64_t lower_slow_calls = 0;
    uint32_t top_flag_pc = 0;
    uint64_t top_flag_count = 0;
  };
  PerfStats take_perf_stats() {
    PerfStats out = m_perf;
    m_perf = {};
    return out;
  }

 private:
  static constexpr uint8_t kCtrlIBit = 1u << 0;
  static constexpr uint8_t kCtrlEBit = 1u << 1;
  static constexpr uint8_t kCtrlDBit = 1u << 2;
  static constexpr uint8_t kCtrlTBit = 1u << 3;
  static constexpr uint8_t kCtrlReserved = 1u << 4;
  static constexpr uint8_t kCtrlShadow = 1u << 5;
  static constexpr uint8_t kCtrlDelayBranchVi = 1u << 6;
  static constexpr uint8_t kCtrlWritesVf0 = 1u << 7;

  struct FlagPipelineEntry {
    uint64_t ready_cycle = 0;
    uint64_t issue_cycle = 0;
    uint32_t mac = 0;
    uint32_t status = 0;
    uint32_t extra_sticky = 0;
    uint32_t clip = 0;
    bool writes_mac = false;
    bool writes_status = false;
    bool writes_sticky = false;
    bool writes_clip = false;
  };

  struct ScalarPipelineEntry {
    uint64_t ready_cycle = 0;
    float value = 0.0f;
    uint32_t status_di = 0;
  };

  struct PendingStore {
    uint64_t ready_cycle = 0;
    uint32_t address = 0;
    uint32_t words[4]{};
    uint8_t lane_mask = 0;
  };

  struct XgkickPipeline {
    static constexpr uint32_t kBufferSize = 0x10000u;
    std::array<uint8_t, kBufferSize> packet{};
    uint32_t source_address = 0;
    uint32_t total_bytes = 0;
    uint32_t copied_bytes = 0;
    uint32_t current_tag_end = 0;
    uint32_t cycle_credit = 0;
    uint32_t guard_start = 0;
    uint32_t guard_len = 0;
    uint64_t issue_cycle = 0;
    uint64_t synced_cycle = 0;
    bool active = false;
    bool current_tag_eop = false;

    void reset_header() {
      source_address = 0;
      total_bytes = 0;
      copied_bytes = 0;
      current_tag_end = 0;
      cycle_credit = 0;
      guard_start = 0;
      guard_len = 0;
      issue_cycle = 0;
      synced_cycle = 0;
      active = false;
      current_tag_eop = false;
    }
  };

  static constexpr uint32_t kFmacLatency = 4u;
  static constexpr uint32_t kMaxFlagEntries = 8u;
  static constexpr uint32_t kMaxPendingStores = 8u;
  static constexpr uint32_t kMaxDecodedPairs = 0x4000u / 8u;

  VU1State m_state{};
  std::array<DecodedPair, kMaxDecodedPairs> m_decoded_cache{};
  const uint8_t* m_scanned_vu_code = nullptr;
  const PS2Memory* m_scanned_memory = nullptr;
  uint32_t m_scanned_code_size = 0;
  uint64_t m_scanned_generation = UINT64_MAX;
  bool m_global_code_reads_mac_or_status = true;
  bool m_global_code_reads_status = true;
  bool m_code_reads_mac_or_status = true;
  bool m_mac_only_mode = false;
  std::array<uint8_t, kMaxDecodedPairs> m_entry_flag_state{};
  std::array<uint8_t, kMaxDecodedPairs> m_mac_live{};

  std::array<FlagPipelineEntry, kMaxFlagEntries> m_flag_pipeline{};
  ScalarPipelineEntry m_fdiv{};
  std::array<ScalarPipelineEntry, 2> m_efu{};
  std::array<PendingStore, kMaxPendingStores> m_store_pipeline{};
  XgkickPipeline m_xgkick{};

  uint8_t m_flag_mask = 0;
  bool m_fdiv_valid = false;
  uint8_t m_efu_mask = 0;
  uint8_t m_store_mask = 0;
  uint64_t m_next_commit_cycle = UINT64_MAX;

  std::array<std::array<uint64_t, 4>, 32> m_vf_ready{};
  std::array<uint64_t, 32> m_vf_ready_max{};
  std::array<uint64_t, 16> m_vi_ready{};
  uint64_t m_max_ready_cycle = 0;

  uint64_t m_cycle = 0;
  uint64_t m_efu_resource_ready = 0;
  uint32_t m_working_clip = 0;
  int32_t m_vi_branch_backup_value = 0;
  uint8_t m_vi_branch_backup_reg = 0;
  bool m_vi_branch_backup_valid = false;
  uint8_t* m_active_vu_data = nullptr;
  uint32_t m_active_vu_data_size = 0;
  GS* m_active_gs = nullptr;
  PS2Memory* m_active_memory = nullptr;
  const void* m_last_jit_block = nullptr;
  uint32_t m_saved_mxcsr = 0;
  uint32_t m_active_mxcsr = 0;
  bool m_mxcsr_active = false;
  bool m_stop_requested = false;
  bool m_pending_halt_d = false;
  bool m_pending_halt_t = false;
  bool m_perf_log = false;
  PerfStats m_perf{};

  void run(uint8_t* vu_code, uint32_t code_size, uint8_t* vu_data,
           uint32_t data_size, GS& gs, PS2Memory* memory, uint32_t max_cycles);

  void scan_code_flag_usage(const uint8_t* vu_code, uint32_t code_size,
                            const PS2Memory* memory);

  template <bool TrackFlags>
  inline void exec_upper_impl(uint32_t instr);
  void exec_upper(uint32_t instr);
  void exec_lower(uint32_t instr, uint8_t* vu_data, uint32_t data_size);
  inline void exec_lower_fast(const DecodedPair& decoded, uint8_t* vu_data,
                              uint32_t data_size);

  void update_fmac_flags(const uint8_t lane_flags[4], uint8_t dest,
                         uint32_t extra_sticky);
  void queue_fsset(uint16_t immediate);
  void queue_clip(uint32_t clip);
  void queue_fcset(uint32_t clip);
  void queue_q(float value, uint32_t latency, uint32_t status_di);
  void queue_p(float value, uint32_t latency);
  void write_or_queue_store(uint32_t address, const uint32_t words[4],
                            uint8_t lane_mask);
  void start_xgkick(uint32_t qword_address);

  void reset_scheduler();
  void commit_ready_pipelines();
  void advance_one_cycle();
  void advance_to(uint64_t target_cycle);
  void flush_pipelines();
  void progress_xgkick();
  void progress_xgkick_cycles(uint64_t cycles);
  void sync_xgkick_to(uint64_t target_cycle);
  uint64_t xgkick_cycles_for_current_tag() const;
  void finish_xgkick();
  uint64_t calculate_pair_ready_cycle(const DecodedPair& decoded) const;
  void mark_pair_writes(const DecodedPair& decoded);
  bool pipelines_pending() const;

  int32_t read_branch_vi(uint8_t reg) const;
  void record_vi_write_for_branch(uint8_t reg, int32_t old_value);
  void report_reserved(bool upper, uint32_t instruction);

  friend class VU1BlockJit;
  VU1BlockJit* m_jit = nullptr;
};

}  // namespace ps2_vu1
