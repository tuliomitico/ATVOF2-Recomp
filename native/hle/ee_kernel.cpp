#include "ee_kernel.hpp"

#include <algorithm>
#include <cstring>

namespace atv2::hle {

void EeKernel::reset() {
    current_tid_ = 1;
    next_tid_ = 2;
    next_sema_id_ = 1;
    next_handler_id_ = 1;
    heap_base_ = 0x00525900U;
    heap_end_ = 0x01F00000U;
    gs_imr_ = 0x0000FF00U;
    gs_crtc_mode_ = 0;
    gs_crtc_interlace_ = 0;
    gs_crtc_ffmd_ = 0;
    intc_mask_ = 0;
    dmac_mask_ = 0;
    sif_dma_stat_ = 0;
    syscall_count_ = 0;
    threads_.clear();
    semas_.clear();
    intc_handlers_.clear();
    dmac_handlers_.clear();
    sif_regs_.fill(0U);

    EeThread main_th;
    main_th.id = 1;
    main_th.active = true;
    main_th.priority = 64;
    threads_[1] = main_th;
}

bool EeKernel::dispatch_syscall(int32_t id, SyscallRegs& regs, uint8_t* rdram, uint32_t rdram_size) {
    ++syscall_count_;
    const int32_t sc = (id < 0) ? -id : id;
    const uint32_t a0 = u32(regs.gpr[4]);
    const uint32_t a1 = u32(regs.gpr[5]);
    const uint32_t a2 = u32(regs.gpr[6]);
    const uint32_t a3 = u32(regs.gpr[7]);

    switch (sc) {
        case 0x01:  // ResetEE
            set_v0(regs, 0);
            return true;
        case 0x02:  // SetGsCrt(interlace, mode, ffmd)
            gs_crtc_interlace_ = a0;
            gs_crtc_mode_ = a1;
            gs_crtc_ffmd_ = a2;
            set_v0(regs, 0);
            return true;
        case 0x0F:  // InitTLBFunctions / InitTLB
        case 0x0C:
        case 0x0D:
        case 0x0E:
            set_v0(regs, 0);
            return true;
        case 0x10: {  // AddIntcHandler(cause, handler, next, arg)
            EeIntcHandler h;
            h.id = next_handler_id_++;
            h.cause = static_cast<int32_t>(a0);
            h.addr = a1;
            h.arg = a3;
            h.gp = u32(regs.gpr[28]);
            intc_handlers_.push_back(h);
            set_v0(regs, h.id);
            return true;
        }
        case 0x11: {  // RemoveIntcHandler(cause, hid)
            intc_handlers_.erase(
                std::remove_if(intc_handlers_.begin(), intc_handlers_.end(),
                               [&](const EeIntcHandler& h) { return h.cause == static_cast<int32_t>(a0) && h.id == static_cast<int32_t>(a1); }),
                intc_handlers_.end());
            set_v0(regs, 0);
            return true;
        }
        case 0x12: {  // AddDmacHandler
            EeIntcHandler h;
            h.id = next_handler_id_++;
            h.cause = static_cast<int32_t>(a0);
            h.addr = a1;
            h.arg = a3;
            h.gp = u32(regs.gpr[28]);
            dmac_handlers_.push_back(h);
            set_v0(regs, h.id);
            return true;
        }
        case 0x13: {  // RemoveDmacHandler
            dmac_handlers_.erase(
                std::remove_if(dmac_handlers_.begin(), dmac_handlers_.end(),
                               [&](const EeIntcHandler& h) { return h.cause == static_cast<int32_t>(a0) && h.id == static_cast<int32_t>(a1); }),
                dmac_handlers_.end());
            set_v0(regs, 0);
            return true;
        }
        case 0x14:  // _EnableIntc
            intc_mask_ |= (1U << (a0 & 31U));
            set_v0(regs, 1);
            return true;
        case 0x15:  // _DisableIntc
            intc_mask_ &= ~(1U << (a0 & 31U));
            set_v0(regs, 1);
            return true;
        case 0x16:  // _EnableDmac
            dmac_mask_ |= (1U << (a0 & 31U));
            set_v0(regs, 1);
            return true;
        case 0x17:  // _DisableDmac
            dmac_mask_ &= ~(1U << (a0 & 31U));
            set_v0(regs, 1);
            return true;
        case 0x1A:  // SetAlarm
            set_v0(regs, next_handler_id_++);
            return true;
        case 0x1B:  // ReleaseAlarm
            set_v0(regs, 0);
            return true;
        case 0x20: {  // CreateThread(ThreadParam*)
            EeThread th;
            th.id = next_tid_++;
            if (rdram && a0 + 0x1C <= rdram_size) {
                std::memcpy(&th.entry, rdram + a0 + 0x04, 4);
                std::memcpy(&th.stack, rdram + a0 + 0x08, 4);
                std::memcpy(&th.stack_size, rdram + a0 + 0x0C, 4);
                std::memcpy(&th.gp, rdram + a0 + 0x10, 4);
                std::memcpy(&th.priority, rdram + a0 + 0x14, 4);
                std::memcpy(&th.option, rdram + a0 + 0x18, 4);
            }
            threads_[th.id] = th;
            set_v0(regs, th.id);
            return true;
        }
        case 0x21:  // DeleteThread
            threads_.erase(static_cast<int32_t>(a0));
            set_v0(regs, 0);
            return true;
        case 0x22:  // StartThread
            if (auto it = threads_.find(static_cast<int32_t>(a0)); it != threads_.end()) {
                it->second.active = true;
            }
            set_v0(regs, 0);
            return true;
        case 0x23:  // ExitThread
        case 0x24:  // ExitDeleteThread
        case 0x25:  // TerminateThread
        case 0x27:  // DisableDispatchThread
        case 0x28:  // EnableDispatchThread
            set_v0(regs, 0);
            return true;
        case 0x29:  // ChangeThreadPriority
            if (auto it = threads_.find(static_cast<int32_t>(a0)); it != threads_.end()) {
                int32_t prev = it->second.priority;
                it->second.priority = static_cast<int32_t>(a1);
                set_v0(regs, prev);
                return true;
            }
            set_v0(regs, 64);
            return true;
        case 0x2B:  // RotateThreadReadyQueue
            set_v0(regs, 0);
            return true;
        case 0x2F:  // GetThreadId
            set_v0(regs, current_tid_);
            return true;
        case 0x30:  // ReferThreadStatus
            set_v0(regs, 1);
            return true;
        case 0x32:  // SleepThread
            if (auto it = threads_.find(current_tid_); it != threads_.end()) {
                it->second.sleeping = true;
            }
            set_v0(regs, 0);
            return true;
        case 0x33:  // WakeupThread
        case 0x35:  // CancelWakeupThread
            if (auto it = threads_.find(static_cast<int32_t>(a0)); it != threads_.end()) {
                it->second.sleeping = false;
            }
            set_v0(regs, 0);
            return true;
        case 0x3C: {  // SetupThread(gp, stack, stack_size, args, root) -> stack_top
            uint32_t sp = (a1 == 0xFFFFFFFFU || a1 == 0U) ? 0x01FF0000U : (a1 + a2);
            sp &= ~0xFU;
            if (sp >= 0x100U) {
                sp -= 0x100U;
            }
            set_v0(regs, static_cast<int32_t>(sp));
            return true;
        }
        case 0x3D:  // SetupHeap(heap_start, heap_size)
            heap_base_ = a0;
            heap_end_ = (a1 == 0xFFFFFFFFU) ? 0x01F00000U : (a0 + a1);
            set_v0(regs, static_cast<int32_t>(heap_end_));
            return true;
        case 0x3E:  // EndOfHeap
            set_v0(regs, static_cast<int32_t>(heap_end_));
            return true;
        case 0x40: {  // CreateSema(SemaParam*)
            EeSema s;
            s.id = next_sema_id_++;
            s.active = true;
            if (rdram && a0 + 0x10 <= rdram_size) {
                std::memcpy(&s.count, rdram + a0 + 0x00, 4);
                std::memcpy(&s.max_count, rdram + a0 + 0x04, 4);
            }
            semas_[s.id] = s;
            set_v0(regs, s.id);
            return true;
        }
        case 0x41:  // DeleteSema
            semas_.erase(static_cast<int32_t>(a0));
            set_v0(regs, 0);
            return true;
        case 0x42:  // SignalSema
        case 0x43:  // iSignalSema
            if (auto it = semas_.find(static_cast<int32_t>(a0)); it != semas_.end()) {
                if (it->second.count < it->second.max_count) {
                    ++it->second.count;
                }
            }
            set_v0(regs, 0);
            return true;
        case 0x44:  // WaitSema
        case 0x45:  // PollSema
            if (auto it = semas_.find(static_cast<int32_t>(a0)); it != semas_.end()) {
                if (it->second.count > 0) {
                    --it->second.count;
                    set_v0(regs, static_cast<int32_t>(a0));
                } else if (sc == 0x44) {
                    set_v0(regs, static_cast<int32_t>(a0));
                } else {
                    set_v0(regs, -1);
                }
                return true;
            }
            set_v0(regs, 0);
            return true;
        case 0x47:  // ReferSemaStatus
            set_v0(regs, 0);
            return true;
        case 0x64:  // FlushCache
            set_v0(regs, 0);
            return true;
        case 0x70:  // GsGetIMR
            set_v0(regs, static_cast<int32_t>(gs_imr_));
            return true;
        case 0x71: {  // GsPutIMR
            const uint32_t prev = gs_imr_;
            gs_imr_ = a0;
            set_v0(regs, static_cast<int32_t>(prev));
            return true;
        }
        case 0x73:  // SetVSyncFlag
        case 0x74:  // SetSyscall
        case 0x76:  // SifDmaStat
            set_v0(regs, static_cast<int32_t>(sif_dma_stat_));
            return true;
        case 0x77:  // SifSetDma
            set_v0(regs, 1);
            return true;
        case 0x78:  // SifSetDChain
            set_v0(regs, 0);
            return true;
        case 0x79:  // SifSetReg
            if (a0 < sif_regs_.size()) {
                sif_regs_[a0] = a1;
            }
            set_v0(regs, 0);
            return true;
        case 0x7A:  // SifGetReg
            set_v0(regs, a0 < sif_regs_.size() ? static_cast<int32_t>(sif_regs_[a0]) : 0);
            return true;
        case 0x7C:  // Deci2Call
            set_v0(regs, 0);
            return true;
        case 0x7F:  // GetMemorySize
            set_v0(regs, 0x02000000);
            return true;
        default:
            set_v0(regs, 0);
            return true;
    }
}

}  // namespace atv2::hle
