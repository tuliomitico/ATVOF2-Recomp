#ifndef ATV2_HLE_EE_TIMERS_HPP
#define ATV2_HLE_EE_TIMERS_HPP

#include <array>
#include <cstdint>

namespace atv2::hle {

// Deterministic PlayStation 2 EE Timer0..Timer3 + GS VBlank state.
// Driven solely by emulated cycles / frame ticks (no host wall-clock).
struct EeTimerChannel {
    uint32_t count = 0;
    uint32_t mode = 0;
    uint32_t comp = 0;
    uint32_t hold = 0;
};

class EeTimers {
public:
    EeTimers() { reset(); }

    void reset();
    void step_cycles(uint32_t cycles);
    void advance_vblank();

    uint32_t read32(uint32_t addr) const;
    void write32(uint32_t addr, uint32_t val);

    uint64_t total_cycles() const { return total_cycles_; }
    uint32_t vblank_count() const { return vblank_count_; }
    bool take_timer_irq(int channel);

private:
    std::array<EeTimerChannel, 4> channels_{};
    std::array<bool, 4> irq_pending_{};
    uint64_t total_cycles_ = 0;
    uint32_t vblank_count_ = 0;
    uint64_t gs_csr_ = 0;
};

}  // namespace atv2::hle

#endif
