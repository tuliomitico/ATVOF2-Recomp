#ifndef ATV2_HLE_EE_KERNEL_HPP
#define ATV2_HLE_EE_KERNEL_HPP

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace atv2::hle {

struct EeThread {
    int32_t id = 0;
    uint32_t entry = 0;
    uint32_t stack = 0;
    uint32_t stack_size = 0;
    uint32_t gp = 0;
    int32_t priority = 64;
    uint32_t option = 0;
    bool active = false;
    bool sleeping = false;
};

struct EeSema {
    int32_t id = 0;
    int32_t count = 0;
    int32_t max_count = 1;
    int32_t wait_threads = 0;
    bool active = false;
};

struct EeIntcHandler {
    int32_t id = 0;
    int32_t cause = 0;
    uint32_t addr = 0;
    uint32_t arg = 0;
    uint32_t gp = 0;
    bool enabled = true;
};

struct SyscallRegs {
    uint64_t gpr[32]{};
};

// Deterministic OS HLE for PS2 EE Kernel syscalls observed in SCUS_972.11.
class EeKernel {
public:
    EeKernel() { reset(); }

    void reset();

    // Dispatches syscall `id` (signed or unsigned 8-bit from $v1).
    // Returns true if handled deterministically.
    bool dispatch_syscall(int32_t id, SyscallRegs& regs, uint8_t* rdram, uint32_t rdram_size);

    uint32_t heap_base() const { return heap_base_; }
    uint32_t heap_end() const { return heap_end_; }
    uint32_t gs_imr() const { return gs_imr_; }
    int32_t current_thread_id() const { return current_tid_; }
    const std::vector<EeIntcHandler>& intc_handlers() const { return intc_handlers_; }
    uint32_t syscall_count() const { return syscall_count_; }

private:
    static uint32_t u32(uint64_t v) { return static_cast<uint32_t>(v); }
    static void set_v0(SyscallRegs& r, int32_t v) {
        r.gpr[2] = static_cast<uint64_t>(static_cast<int64_t>(v));
    }

    int32_t current_tid_ = 1;
    int32_t next_tid_ = 2;
    int32_t next_sema_id_ = 1;
    int32_t next_handler_id_ = 1;
    uint32_t heap_base_ = 0x00525900U;
    uint32_t heap_end_ = 0x01F00000U;
    uint32_t gs_imr_ = 0x0000FF00U;
    uint32_t gs_crtc_mode_ = 0;
    uint32_t gs_crtc_interlace_ = 0;
    uint32_t gs_crtc_ffmd_ = 0;
    uint32_t intc_mask_ = 0;
    uint32_t dmac_mask_ = 0;
    uint32_t sif_dma_stat_ = 0;
    uint32_t syscall_count_ = 0;

    std::unordered_map<int32_t, EeThread> threads_;
    std::unordered_map<int32_t, EeSema> semas_;
    std::vector<EeIntcHandler> intc_handlers_;
    std::vector<EeIntcHandler> dmac_handlers_;
    std::array<uint32_t, 64> sif_regs_{};
};

}  // namespace atv2::hle

#endif
