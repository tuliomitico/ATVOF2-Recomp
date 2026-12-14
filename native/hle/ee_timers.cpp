#include "ee_timers.hpp"

#include <cstddef>

namespace atv2::hle {

void EeTimers::reset() {
    channels_.fill(EeTimerChannel{});
    irq_pending_.fill(false);
    total_cycles_ = 0;
    vblank_count_ = 0;
    gs_csr_ = 0x00000008ULL;  // VSINT flag clear/ready bit
}

void EeTimers::step_cycles(uint32_t cycles) {
    total_cycles_ += cycles;
    for (int i = 0; i < 4; ++i) {
        auto& ch = channels_[static_cast<size_t>(i)];
        if ((ch.mode & 0x80U) == 0U) {  // CUE (Count Enable)
            continue;
        }
        const uint32_t clks_shift = (ch.mode & 0x3U) == 0U ? 0U :
                                    ((ch.mode & 0x3U) == 1U ? 4U :
                                     ((ch.mode & 0x3U) == 2U ? 8U : 10U));
        const uint32_t inc = cycles >> clks_shift;
        if (inc == 0U) {
            continue;
        }
        const uint32_t prev = ch.count;
        uint32_t next = (prev + inc) & 0xFFFFU;
        if ((ch.mode & 0x100U) != 0U && ch.comp != 0U && prev < ch.comp && next >= ch.comp) {
            if ((ch.mode & 0x40U) != 0U) {  // ZRET
                next = 0U;
            }
            ch.mode |= (1U << 10);  // EQUF
            if ((ch.mode & 0x100U) != 0U) {
                irq_pending_[static_cast<size_t>(i)] = true;
            }
        }
        if (prev + inc >= 0x10000U) {
            ch.mode |= (1U << 11);  // OVFF
            if ((ch.mode & 0x200U) != 0U) {
                irq_pending_[static_cast<size_t>(i)] = true;
            }
        }
        ch.count = next;
    }
}

void EeTimers::advance_vblank() {
    ++vblank_count_;
    gs_csr_ |= (1ULL << 3);  // VSINT
    gs_csr_ ^= (1ULL << 13); // FIELD toggle
}

uint32_t EeTimers::read32(uint32_t addr) const {
    const uint32_t phys = addr & 0x1FFFFFFFU;
    if (phys >= 0x10000000U && phys < 0x10002000U) {
        const uint32_t ch_idx = (phys - 0x10000000U) >> 11;
        const uint32_t reg_off = phys & 0xFFU;
        if (ch_idx < 4U) {
            const auto& ch = channels_[ch_idx];
            switch (reg_off) {
                case 0x00: return ch.count;
                case 0x10: return ch.mode;
                case 0x20: return ch.comp;
                case 0x30: return ch.hold;
                default: return 0U;
            }
        }
    }
    if (phys == 0x12001000U) {
        return static_cast<uint32_t>(gs_csr_ & 0xFFFFFFFFU);
    }
    if (phys == 0x12001004U) {
        return static_cast<uint32_t>(gs_csr_ >> 32);
    }
    return 0U;
}

void EeTimers::write32(uint32_t addr, uint32_t val) {
    const uint32_t phys = addr & 0x1FFFFFFFU;
    if (phys >= 0x10000000U && phys < 0x10002000U) {
        const uint32_t ch_idx = (phys - 0x10000000U) >> 11;
        const uint32_t reg_off = phys & 0xFFU;
        if (ch_idx < 4U) {
            auto& ch = channels_[ch_idx];
            switch (reg_off) {
                case 0x00: ch.count = val & 0xFFFFU; break;
                case 0x10: {
                    // Bits 10 and 11 are cleared by writing 1
                    const uint32_t clear_mask = val & ((1U << 10) | (1U << 11));
                    ch.mode = (val & 0x3FFU) | (ch.mode & ~clear_mask & 0xC00U);
                    break;
                }
                case 0x20: ch.comp = val & 0xFFFFU; break;
                case 0x30: ch.hold = val & 0xFFFFU; break;
                default: break;
            }
        }
        return;
    }
    if (phys == 0x12001000U) {
        if ((val & (1U << 3)) != 0U) {
            gs_csr_ &= ~(1ULL << 3);
        }
        if ((val & (1U << 9)) != 0U) {  // Reset GS
            gs_csr_ &= ~(1ULL << 9);
        }
    }
}

bool EeTimers::take_timer_irq(int channel) {
    if (channel < 0 || channel >= 4) {
        return false;
    }
    const bool pending = irq_pending_[static_cast<size_t>(channel)];
    irq_pending_[static_cast<size_t>(channel)] = false;
    return pending;
}

}  // namespace atv2::hle
