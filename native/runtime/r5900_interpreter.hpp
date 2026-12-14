#ifndef ATV2_RUNTIME_R5900_INTERPRETER_HPP
#define ATV2_RUNTIME_R5900_INTERPRETER_HPP

#include "ps2_runtime.h"
#include "../hle/ee_kernel.hpp"
#include "../hle/ee_timers.hpp"

#include <cstdint>
#include <vector>

namespace atv2::runtime {

// Deterministic MIPS R5900 reference interpreter operating on an isolated
// R5900Context + 32 MiB RDRAM + HLE kernel/timers.
class R5900Interpreter {
public:
    static constexpr uint32_t kRamSize = 0x02000000U;
    static constexpr uint32_t kRamMask = kRamSize - 1U;

    R5900Interpreter() { reset(); }

    void reset();
    bool load_elf_bytes(const uint8_t* elf_data, size_t elf_size);

    // Execute starting from `entry_pc` until returning to `stop_ra` or hitting `max_steps`.
    uint64_t run_function(uint32_t entry_pc, uint32_t stop_ra = 0xDEADC0DEU, uint64_t max_steps = 2000000ULL);
    void step_one();

    R5900Context& ctx() { return ctx_; }
    const R5900Context& ctx() const { return ctx_; }
    uint8_t* rdram() { return rdram_.data(); }
    const uint8_t* rdram() const { return rdram_.data(); }
    atv2::hle::EeTimers& timers() { return timers_; }
    const atv2::hle::EeTimers& timers() const { return timers_; }
    atv2::hle::EeKernel& kernel() { return kernel_; }
    const atv2::hle::EeKernel& kernel() const { return kernel_; }

    uint64_t step_count() const { return steps_; }

private:
    uint32_t fetch32(uint32_t pc) const;
    uint32_t mem_read32(uint32_t addr) const;
    void mem_write32(uint32_t addr, uint32_t val);
    void exec_instruction(uint32_t word, uint32_t pc);
    void exec_special(uint32_t word);
    void exec_regimm(uint32_t word, uint32_t pc);
    void exec_mmi(uint32_t word);
    void exec_cop0(uint32_t word);
    void exec_cop1(uint32_t word, uint32_t pc);
    void exec_delay_slot(uint32_t branch_pc);

    R5900Context ctx_{};
    std::vector<uint8_t> rdram_;
    atv2::hle::EeTimers timers_{};
    atv2::hle::EeKernel kernel_{};
    uint64_t steps_ = 0;
    bool halt_ = false;
};

}  // namespace atv2::runtime

#endif
