#include "r5900_interpreter.hpp"
#include "ps2_runtime_macros.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace atv2::runtime {

namespace {

inline int32_t s16_imm(uint32_t w) {
    return static_cast<int16_t>(w & 0xFFFFU);
}

inline uint32_t u16_imm(uint32_t w) {
    return w & 0xFFFFU;
}

inline uint32_t f_bits(float f) {
    return std::bit_cast<uint32_t>(f);
}

inline float bits_f(uint32_t b) {
    return std::bit_cast<float>(b);
}

}  // namespace

void R5900Interpreter::reset() {
    ctx_ = R5900Context{};
    rdram_.assign(kRamSize, 0);
    timers_.reset();
    kernel_.reset();
    steps_ = 0;
    halt_ = false;
}

bool R5900Interpreter::load_elf_bytes(const uint8_t* elf_data, size_t elf_size) {
    if (!elf_data || elf_size < 52U) {
        return false;
    }
    if (elf_data[0] != 0x7F || elf_data[1] != 'E' || elf_data[2] != 'L' || elf_data[3] != 'F') {
        return false;
    }
    uint32_t e_entry = 0, e_phoff = 0;
    uint16_t e_phentsize = 0, e_phnum = 0;
    std::memcpy(&e_entry, elf_data + 24, 4);
    std::memcpy(&e_phoff, elf_data + 28, 4);
    std::memcpy(&e_phentsize, elf_data + 42, 2);
    std::memcpy(&e_phnum, elf_data + 44, 2);

    for (uint16_t i = 0; i < e_phnum; ++i) {
        const size_t ph = static_cast<size_t>(e_phoff) + static_cast<size_t>(i) * e_phentsize;
        if (ph + 32U > elf_size) {
            return false;
        }
        uint32_t p_type = 0, p_offset = 0, p_vaddr = 0, p_filesz = 0, p_memsz = 0;
        std::memcpy(&p_type, elf_data + ph + 0, 4);
        std::memcpy(&p_offset, elf_data + ph + 4, 4);
        std::memcpy(&p_vaddr, elf_data + ph + 8, 4);
        std::memcpy(&p_filesz, elf_data + ph + 16, 4);
        std::memcpy(&p_memsz, elf_data + ph + 20, 4);
        if (p_type != 1U) {
            continue;
        }
        const uint32_t phys = p_vaddr & kRamMask;
        if (phys + p_memsz > kRamSize || static_cast<size_t>(p_offset) + p_filesz > elf_size) {
            return false;
        }
        if (p_filesz > 0U) {
            std::memcpy(rdram_.data() + phys, elf_data + p_offset, p_filesz);
        }
        if (p_memsz > p_filesz) {
            std::memset(rdram_.data() + phys + p_filesz, 0, p_memsz - p_filesz);
        }
    }
    ctx_.pc = e_entry;
    return true;
}

uint32_t R5900Interpreter::fetch32(uint32_t pc) const {
    return Ps2FastRead32(rdram_.data(), pc);
}

uint32_t R5900Interpreter::mem_read32(uint32_t addr) const {
    if (Ps2IsSpecialAddress(addr)) {
        return timers_.read32(addr);
    }
    return Ps2FastRead32(rdram_.data(), addr);
}

void R5900Interpreter::mem_write32(uint32_t addr, uint32_t val) {
    if (Ps2IsSpecialAddress(addr)) {
        timers_.write32(addr, val);
        return;
    }
    Ps2FastWrite32(rdram_.data(), addr, val);
}

void R5900Interpreter::exec_delay_slot(uint32_t branch_pc) {
    const uint32_t ds_pc = branch_pc + 4U;
    const uint32_t ds_word = fetch32(ds_pc);
    ctx_.in_delay_slot = true;
    ctx_.branch_pc = branch_pc;
    ctx_.pc = ds_pc;
    exec_instruction(ds_word, ds_pc);
    ctx_.in_delay_slot = false;
}

uint64_t R5900Interpreter::run_function(uint32_t entry_pc, uint32_t stop_ra, uint64_t max_steps) {
    ctx_.pc = entry_pc;
    SET_GPR_S32((&ctx_), 31, static_cast<int32_t>(stop_ra));
    halt_ = false;
    uint64_t local_steps = 0;
    while (!halt_ && ctx_.pc != stop_ra && local_steps < max_steps) {
        step_one();
        ++local_steps;
    }
    return local_steps;
}

void R5900Interpreter::step_one() {
    const uint32_t pc = ctx_.pc;
    const uint32_t word = fetch32(pc);
    ctx_.pc = pc + 4U;
    ++steps_;
    ++ctx_.insn_count;
    exec_instruction(word, pc);
}

void R5900Interpreter::exec_instruction(uint32_t word, uint32_t pc) {
    if (word == 0U) {
        return;
    }
    const uint32_t op = (word >> 26) & 0x3FU;
    const uint32_t rs = (word >> 21) & 31U;
    const uint32_t rt = (word >> 16) & 31U;

    switch (op) {
        case 0x00:
            exec_special(word);
            return;
        case 0x01:
            exec_regimm(word, pc);
            return;
        case 0x02: {  // J
            const uint32_t target = ((pc + 4U) & 0xF0000000U) | ((word & 0x03FFFFFFU) << 2);
            if (!ctx_.in_delay_slot) {
                exec_delay_slot(pc);
            }
            ctx_.pc = target;
            return;
        }
        case 0x03: {  // JAL
            const uint32_t target = ((pc + 4U) & 0xF0000000U) | ((word & 0x03FFFFFFU) << 2);
            SET_GPR_S32((&ctx_), 31, static_cast<int32_t>(pc + 8U));
            if (!ctx_.in_delay_slot) {
                exec_delay_slot(pc);
            }
            ctx_.pc = target;
            return;
        }
        case 0x04: {  // BEQ
            const bool taken = GPR_U64((&ctx_), rs) == GPR_U64((&ctx_), rt);
            const uint32_t target = pc + 4U + static_cast<uint32_t>(s16_imm(word) << 2);
            if (!ctx_.in_delay_slot) exec_delay_slot(pc);
            if (taken) ctx_.pc = target;
            return;
        }
        case 0x05: {  // BNE
            const bool taken = GPR_U64((&ctx_), rs) != GPR_U64((&ctx_), rt);
            const uint32_t target = pc + 4U + static_cast<uint32_t>(s16_imm(word) << 2);
            if (!ctx_.in_delay_slot) exec_delay_slot(pc);
            if (taken) ctx_.pc = target;
            return;
        }
        case 0x06: {  // BLEZ
            const bool taken = GPR_S64((&ctx_), rs) <= 0;
            const uint32_t target = pc + 4U + static_cast<uint32_t>(s16_imm(word) << 2);
            if (!ctx_.in_delay_slot) exec_delay_slot(pc);
            if (taken) ctx_.pc = target;
            return;
        }
        case 0x07: {  // BGTZ
            const bool taken = GPR_S64((&ctx_), rs) > 0;
            const uint32_t target = pc + 4U + static_cast<uint32_t>(s16_imm(word) << 2);
            if (!ctx_.in_delay_slot) exec_delay_slot(pc);
            if (taken) ctx_.pc = target;
            return;
        }
        case 0x08:  // ADDI
        case 0x09:  // ADDIU
            SET_GPR_S32((&ctx_), rt, static_cast<int32_t>(ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)))));
            return;
        case 0x0A:  // SLTI
            SET_GPR_U64((&ctx_), rt, (GPR_S64((&ctx_), rs) < static_cast<int64_t>(s16_imm(word))) ? 1ULL : 0ULL);
            return;
        case 0x0B:  // SLTIU
            SET_GPR_U64((&ctx_), rt, (GPR_U64((&ctx_), rs) < static_cast<uint64_t>(static_cast<int64_t>(s16_imm(word)))) ? 1ULL : 0ULL);
            return;
        case 0x0C:  // ANDI
            SET_GPR_U64((&ctx_), rt, GPR_U64((&ctx_), rs) & static_cast<uint64_t>(u16_imm(word)));
            return;
        case 0x0D:  // ORI
            SET_GPR_U64((&ctx_), rt, GPR_U64((&ctx_), rs) | static_cast<uint64_t>(u16_imm(word)));
            return;
        case 0x0E:  // XORI
            SET_GPR_U64((&ctx_), rt, GPR_U64((&ctx_), rs) ^ static_cast<uint64_t>(u16_imm(word)));
            return;
        case 0x0F:  // LUI
            SET_GPR_S32((&ctx_), rt, static_cast<int32_t>(u16_imm(word) << 16));
            return;
        case 0x10:
            exec_cop0(word);
            return;
        case 0x11:
            exec_cop1(word, pc);
            return;
        case 0x14: {  // BEQL
            const bool taken = GPR_U64((&ctx_), rs) == GPR_U64((&ctx_), rt);
            const uint32_t target = pc + 4U + static_cast<uint32_t>(s16_imm(word) << 2);
            if (taken) {
                if (!ctx_.in_delay_slot) exec_delay_slot(pc);
                ctx_.pc = target;
            } else {
                ctx_.pc = pc + 8U;
            }
            return;
        }
        case 0x15: {  // BNEL
            const bool taken = GPR_U64((&ctx_), rs) != GPR_U64((&ctx_), rt);
            const uint32_t target = pc + 4U + static_cast<uint32_t>(s16_imm(word) << 2);
            if (taken) {
                if (!ctx_.in_delay_slot) exec_delay_slot(pc);
                ctx_.pc = target;
            } else {
                ctx_.pc = pc + 8U;
            }
            return;
        }
        case 0x18:  // DADDI
        case 0x19:  // DADDIU
            SET_GPR_U64((&ctx_), rt, GPR_U64((&ctx_), rs) + static_cast<uint64_t>(static_cast<int64_t>(s16_imm(word))));
            return;
        case 0x1C:  // MMI
            exec_mmi(word);
            return;
        case 0x1E: {  // LQ
            const uint32_t addr = ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word))) & ~0xFU;
            SET_GPR_VEC((&ctx_), rt, Ps2FastRead128(rdram_.data(), addr));
            return;
        }
        case 0x1F: {  // SQ
            const uint32_t addr = ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word))) & ~0xFU;
            Ps2FastWrite128(rdram_.data(), addr, GPR_VEC((&ctx_), rt));
            return;
        }
        case 0x20:  // LB
            SET_GPR_S32((&ctx_), rt, static_cast<int32_t>(static_cast<int8_t>(Ps2FastRead8(rdram_.data(), ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)))))));
            return;
        case 0x21:  // LH
            SET_GPR_S32((&ctx_), rt, static_cast<int32_t>(static_cast<int16_t>(Ps2FastRead16(rdram_.data(), ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)))))));
            return;
        case 0x23: {  // LW
            const uint32_t addr = ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)));
            SET_GPR_S32((&ctx_), rt, static_cast<int32_t>(mem_read32(addr)));
            return;
        }
        case 0x24:  // LBU
            SET_GPR_S32((&ctx_), rt, static_cast<int32_t>(Ps2FastRead8(rdram_.data(), ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word))))));
            return;
        case 0x25:  // LHU
            SET_GPR_S32((&ctx_), rt, static_cast<int32_t>(Ps2FastRead16(rdram_.data(), ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word))))));
            return;
        case 0x27: {  // LWU
            const uint32_t addr = ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)));
            SET_GPR_U64((&ctx_), rt, static_cast<uint64_t>(mem_read32(addr)));
            return;
        }
        case 0x28:  // SB
            Ps2FastWrite8(rdram_.data(), ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word))), static_cast<uint8_t>(GPR_U32((&ctx_), rt)));
            return;
        case 0x29:  // SH
            Ps2FastWrite16(rdram_.data(), ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word))), static_cast<uint16_t>(GPR_U32((&ctx_), rt)));
            return;
        case 0x2B: {  // SW
            const uint32_t addr = ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)));
            mem_write32(addr, GPR_U32((&ctx_), rt));
            return;
        }
        case 0x31: {  // LWC1
            const uint32_t addr = ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)));
            ctx_.f[rt] = bits_f(mem_read32(addr));
            return;
        }
        case 0x33:  // PREF
            return;
        case 0x37: {  // LD
            const uint32_t addr = ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)));
            SET_GPR_U64((&ctx_), rt, Ps2FastRead64(rdram_.data(), addr));
            return;
        }
        case 0x39: {  // SWC1
            const uint32_t addr = ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)));
            mem_write32(addr, f_bits(ctx_.f[rt]));
            return;
        }
        case 0x3F: {  // SD
            const uint32_t addr = ADD32(GPR_U32((&ctx_), rs), static_cast<uint32_t>(s16_imm(word)));
            Ps2FastWrite64(rdram_.data(), addr, GPR_U64((&ctx_), rt));
            return;
        }
        default:
            return;
    }
}

void R5900Interpreter::exec_special(uint32_t word) {
    const uint32_t rs = (word >> 21) & 31U;
    const uint32_t rt = (word >> 16) & 31U;
    const uint32_t rd = (word >> 11) & 31U;
    const uint32_t sa = (word >> 6) & 31U;
    const uint32_t funct = word & 0x3FU;
    const uint32_t pc = ctx_.pc - 4U;

    switch (funct) {
        case 0x00:  // SLL
            SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(SLL32(GPR_U32((&ctx_), rt), sa)));
            return;
        case 0x02:  // SRL
            SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(SRL32(GPR_U32((&ctx_), rt), sa)));
            return;
        case 0x03:  // SRA
            SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(SRA32(GPR_U32((&ctx_), rt), sa)));
            return;
        case 0x04:  // SLLV
            SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(SLL32(GPR_U32((&ctx_), rt), GPR_U32((&ctx_), rs) & 31U)));
            return;
        case 0x06:  // SRLV
            SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(SRL32(GPR_U32((&ctx_), rt), GPR_U32((&ctx_), rs) & 31U)));
            return;
        case 0x07:  // SRAV
            SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(SRA32(GPR_U32((&ctx_), rt), GPR_U32((&ctx_), rs) & 31U)));
            return;
        case 0x08: {  // JR
            const uint32_t target = GPR_U32((&ctx_), rs);
            if (!ctx_.in_delay_slot) exec_delay_slot(pc);
            ctx_.pc = target;
            return;
        }
        case 0x09: {  // JALR
            const uint32_t target = GPR_U32((&ctx_), rs);
            SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(pc + 8U));
            if (!ctx_.in_delay_slot) exec_delay_slot(pc);
            ctx_.pc = target;
            return;
        }
        case 0x0A:  // MOVZ
            if (GPR_U64((&ctx_), rt) == 0ULL) {
                SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rs));
            }
            return;
        case 0x0B:  // MOVN
            if (GPR_U64((&ctx_), rt) != 0ULL) {
                SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rs));
            }
            return;
        case 0x0C: {  // SYSCALL
            atv2::hle::SyscallRegs sregs{};
            for (int i = 0; i < 32; ++i) {
                sregs.gpr[i] = GPR_U64((&ctx_), i);
            }
            const int32_t sc_num = static_cast<int32_t>(GPR_S32((&ctx_), 3));
            kernel_.dispatch_syscall(sc_num, sregs, rdram_.data(), kRamSize);
            SET_GPR_S32((&ctx_), 2, static_cast<int32_t>(sregs.gpr[2]));
            return;
        }
        case 0x0F:  // SYNC
            return;
        case 0x10:  // MFHI
            SET_GPR_U64((&ctx_), rd, ctx_.hi);
            return;
        case 0x11:  // MTHI
            ctx_.hi = GPR_U64((&ctx_), rs);
            return;
        case 0x12:  // MFLO
            SET_GPR_U64((&ctx_), rd, ctx_.lo);
            return;
        case 0x13:  // MTLO
            ctx_.lo = GPR_U64((&ctx_), rs);
            return;
        case 0x14:  // DSLLV
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rt) << (GPR_U32((&ctx_), rs) & 63U));
            return;
        case 0x16:  // DSRLV
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rt) >> (GPR_U32((&ctx_), rs) & 63U));
            return;
        case 0x17:  // DSRAV
            SET_GPR_S64((&ctx_), rd, GPR_S64((&ctx_), rt) >> (GPR_U32((&ctx_), rs) & 63U));
            return;
        case 0x18: {  // MULT (R5900 3-operand rd support)
            const int64_t res = static_cast<int64_t>(GPR_S32((&ctx_), rs)) * static_cast<int64_t>(GPR_S32((&ctx_), rt));
            ctx_.lo = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(res)));
            ctx_.hi = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(res >> 32)));
            if (rd != 0U) SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(res));
            return;
        }
        case 0x19: {  // MULTU
            const uint64_t res = static_cast<uint64_t>(GPR_U32((&ctx_), rs)) * static_cast<uint64_t>(GPR_U32((&ctx_), rt));
            ctx_.lo = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(res)));
            ctx_.hi = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(res >> 32)));
            if (rd != 0U) SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(res));
            return;
        }
        case 0x1A: {  // DIV
            const int32_t a = GPR_S32((&ctx_), rs);
            const int32_t b = GPR_S32((&ctx_), rt);
            if (b != 0) {
                ctx_.lo = static_cast<uint64_t>(static_cast<int64_t>(a / b));
                ctx_.hi = static_cast<uint64_t>(static_cast<int64_t>(a % b));
            } else {
                ctx_.lo = (a >= 0) ? 0xFFFFFFFFFFFFFFFFULL : 1ULL;
                ctx_.hi = static_cast<uint64_t>(static_cast<int64_t>(a));
            }
            return;
        }
        case 0x1B: {  // DIVU
            const uint32_t a = GPR_U32((&ctx_), rs);
            const uint32_t b = GPR_U32((&ctx_), rt);
            if (b != 0U) {
                ctx_.lo = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(a / b)));
                ctx_.hi = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(a % b)));
            } else {
                ctx_.lo = 0xFFFFFFFFFFFFFFFFULL;
                ctx_.hi = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(a)));
            }
            return;
        }
        case 0x20:  // ADD
        case 0x21:  // ADDU
            SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(ADD32(GPR_U32((&ctx_), rs), GPR_U32((&ctx_), rt))));
            return;
        case 0x22:  // SUB
        case 0x23:  // SUBU
            SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(SUB32(GPR_U32((&ctx_), rs), GPR_U32((&ctx_), rt))));
            return;
        case 0x24:  // AND
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rs) & GPR_U64((&ctx_), rt));
            return;
        case 0x25:  // OR
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rs) | GPR_U64((&ctx_), rt));
            return;
        case 0x26:  // XOR
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rs) ^ GPR_U64((&ctx_), rt));
            return;
        case 0x27:  // NOR
            SET_GPR_U64((&ctx_), rd, ~(GPR_U64((&ctx_), rs) | GPR_U64((&ctx_), rt)));
            return;
        case 0x2A:  // SLT
            SET_GPR_U64((&ctx_), rd, (GPR_S64((&ctx_), rs) < GPR_S64((&ctx_), rt)) ? 1ULL : 0ULL);
            return;
        case 0x2B:  // SLTU
            SET_GPR_U64((&ctx_), rd, (GPR_U64((&ctx_), rs) < GPR_U64((&ctx_), rt)) ? 1ULL : 0ULL);
            return;
        case 0x2C:  // DADD
        case 0x2D:  // DADDU
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rs) + GPR_U64((&ctx_), rt));
            return;
        case 0x2E:  // DSUB
        case 0x2F:  // DSUBU
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rs) - GPR_U64((&ctx_), rt));
            return;
        case 0x38:  // DSLL
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rt) << sa);
            return;
        case 0x3A:  // DSRL
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rt) >> sa);
            return;
        case 0x3B:  // DSRA
            SET_GPR_S64((&ctx_), rd, GPR_S64((&ctx_), rt) >> sa);
            return;
        case 0x3C:  // DSLL32
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rt) << (32U + sa));
            return;
        case 0x3E:  // DSRL32
            SET_GPR_U64((&ctx_), rd, GPR_U64((&ctx_), rt) >> (32U + sa));
            return;
        case 0x3F:  // DSRA32
            SET_GPR_S64((&ctx_), rd, GPR_S64((&ctx_), rt) >> (32U + sa));
            return;
        default:
            return;
    }
}

void R5900Interpreter::exec_regimm(uint32_t word, uint32_t pc) {
    const uint32_t rs = (word >> 21) & 31U;
    const uint32_t rt = (word >> 16) & 31U;
    const uint32_t target = pc + 4U + static_cast<uint32_t>(s16_imm(word) << 2);
    bool taken = false;
    switch (rt) {
        case 0x00: taken = GPR_S64((&ctx_), rs) < 0; break;   // BLTZ
        case 0x01: taken = GPR_S64((&ctx_), rs) >= 0; break;  // BGEZ
        case 0x10:  // BLTZAL
            SET_GPR_S32((&ctx_), 31, static_cast<int32_t>(pc + 8U));
            taken = GPR_S64((&ctx_), rs) < 0;
            break;
        case 0x11:  // BGEZAL
            SET_GPR_S32((&ctx_), 31, static_cast<int32_t>(pc + 8U));
            taken = GPR_S64((&ctx_), rs) >= 0;
            break;
        default:
            return;
    }
    if (!ctx_.in_delay_slot) exec_delay_slot(pc);
    if (taken) ctx_.pc = target;
}

void R5900Interpreter::exec_mmi(uint32_t word) {
    const uint32_t rs = (word >> 21) & 31U;
    const uint32_t rt = (word >> 16) & 31U;
    const uint32_t rd = (word >> 11) & 31U;
    const uint32_t sa = (word >> 6) & 31U;
    const uint32_t funct = word & 0x3FU;

    switch (funct) {
        case 0x08: {  // MMI0
            if (sa == 0x10U) {  // PADDUW? Wait: PADDUW is MMI1 sa=0x10!
                SET_GPR_VEC((&ctx_), rd, ps2_paddu32(GPR_VEC((&ctx_), rs), GPR_VEC((&ctx_), rt)));
            }
            return;
        }
        case 0x18: {  // MULT1
            const int64_t res = static_cast<int64_t>(GPR_S32((&ctx_), rs)) * static_cast<int64_t>(GPR_S32((&ctx_), rt));
            ctx_.lo1 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(res)));
            ctx_.hi1 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(res >> 32)));
            if (rd != 0U) SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(res));
            return;
        }
        case 0x19: {  // MULTU1
            const uint64_t res = static_cast<uint64_t>(GPR_U32((&ctx_), rs)) * static_cast<uint64_t>(GPR_U32((&ctx_), rt));
            ctx_.lo1 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(res)));
            ctx_.hi1 = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(res >> 32)));
            if (rd != 0U) SET_GPR_S32((&ctx_), rd, static_cast<int32_t>(res));
            return;
        }
        case 0x28: {  // MMI1 (sa=0x10 -> PADDUW)
            if (sa == 0x10U) {
                SET_GPR_VEC((&ctx_), rd, ps2_paddu32(GPR_VEC((&ctx_), rs), GPR_VEC((&ctx_), rt)));
            } else if (sa == 0x12U) {  // POR? Wait: POR is MMI2 sa=0x12!
                SET_GPR_VEC((&ctx_), rd, PS2_POR(GPR_VEC((&ctx_), rs), GPR_VEC((&ctx_), rt)));
            }
            return;
        }
        case 0x09: {  // MMI2
            if (sa == 0x0EU) {  // PCPYLD
                SET_GPR_VEC((&ctx_), rd, PS2_PCPYLD(GPR_VEC((&ctx_), rs), GPR_VEC((&ctx_), rt)));
            } else if (sa == 0x12U) {  // POR
                SET_GPR_VEC((&ctx_), rd, PS2_POR(GPR_VEC((&ctx_), rs), GPR_VEC((&ctx_), rt)));
            } else if (sa == 0x13U) {  // PNOR
                SET_GPR_VEC((&ctx_), rd, PS2_PNOR(GPR_VEC((&ctx_), rs), GPR_VEC((&ctx_), rt)));
            }
            return;
        }
        case 0x29: {  // MMI3
            if (sa == 0x0EU) {  // PCPYUD
                SET_GPR_VEC((&ctx_), rd, _mm_unpackhi_epi64(GPR_VEC((&ctx_), rt), GPR_VEC((&ctx_), rs)));
            } else if (sa == 0x12U) {  // POR
                SET_GPR_VEC((&ctx_), rd, PS2_POR(GPR_VEC((&ctx_), rs), GPR_VEC((&ctx_), rt)));
            }
            return;
        }
        default:
            return;
    }
}

void R5900Interpreter::exec_cop0(uint32_t word) {
    const uint32_t rs = (word >> 21) & 31U;
    if (rs == 0x10U) {
        const uint32_t funct = word & 0x3FU;
        if (funct == 0x38U) ctx_.cop0_status |= 0x10000U;   // EI
        if (funct == 0x39U) ctx_.cop0_status &= ~0x10000U;  // DI
    }
}

void R5900Interpreter::exec_cop1(uint32_t word, uint32_t pc) {
    const uint32_t fmt = (word >> 21) & 31U;
    const uint32_t ft = (word >> 16) & 31U;
    const uint32_t fs = (word >> 11) & 31U;
    const uint32_t fd = (word >> 6) & 31U;
    const uint32_t funct = word & 0x3FU;

    switch (fmt) {
        case 0x00:  // MFC1
            SET_GPR_S32((&ctx_), ft, static_cast<int32_t>(f_bits(ctx_.f[fs])));
            return;
        case 0x02:  // CFC1
            if (fs == 31U) {
                SET_GPR_S32((&ctx_), ft, static_cast<int32_t>(ctx_.fcr31));
            }
            return;
        case 0x04:  // MTC1
            ctx_.f[fs] = bits_f(GPR_U32((&ctx_), ft));
            return;
        case 0x06:  // CTC1
            if (fs == 31U) {
                ctx_.fcr31 = GPR_U32((&ctx_), ft);
            }
            return;
        case 0x08: {  // BC1F / BC1T / BC1FL / BC1TL
            const bool cc = ((ctx_.fcr31 >> 23) & 1U) != 0U;
            const bool want_t = (ft & 1U) != 0U;
            const bool likely = (ft & 2U) != 0U;
            const bool taken = (cc == want_t);
            const uint32_t target = pc + 4U + static_cast<uint32_t>(s16_imm(word) << 2);
            if (likely) {
                if (taken) {
                    if (!ctx_.in_delay_slot) exec_delay_slot(pc);
                    ctx_.pc = target;
                } else {
                    ctx_.pc = pc + 8U;
                }
            } else {
                if (!ctx_.in_delay_slot) exec_delay_slot(pc);
                if (taken) ctx_.pc = target;
            }
            return;
        }
        case 0x10: {  // S
            const float a = ctx_.f[fs];
            const float b = ctx_.f[ft];
            switch (funct) {
                case 0x00: ctx_.f[fd] = FPU_ADD_S(a, b); return;
                case 0x01: ctx_.f[fd] = FPU_SUB_S(a, b); return;
                case 0x02: ctx_.f[fd] = FPU_MUL_S(a, b); return;
                case 0x03: ctx_.f[fd] = FPU_DIV_S(a, b); return;
                case 0x04: ctx_.f[fd] = FPU_SQRT_S(b); return;
                case 0x05: ctx_.f[fd] = FPU_ABS_S(a); return;
                case 0x06: ctx_.f[fd] = FPU_MOV_S(a); return;
                case 0x07: ctx_.f[fd] = FPU_NEG_S(a); return;
                case 0x16: ctx_.f[fd] = FPU_RSQRT_S(a, b); return;
                case 0x18: ctx_.f_acc = FPU_ADD_S(a, b); return;
                case 0x19: ctx_.f_acc = FPU_SUB_S(a, b); return;
                case 0x1A: ctx_.f_acc = FPU_MUL_S(a, b); return;
                case 0x1C: ctx_.f[fd] = FPU_ADD_S(ctx_.f_acc, FPU_MUL_S(a, b)); return;
                case 0x1D: ctx_.f[fd] = FPU_SUB_S(ctx_.f_acc, FPU_MUL_S(a, b)); return;
                case 0x1E: ctx_.f_acc = FPU_ADD_S(ctx_.f_acc, FPU_MUL_S(a, b)); return;
                case 0x1F: ctx_.f_acc = FPU_SUB_S(ctx_.f_acc, FPU_MUL_S(a, b)); return;
                case 0x24: ctx_.f[fd] = bits_f(static_cast<uint32_t>(FPU_CVT_W_S(a))); return;
                case 0x28: ctx_.f[fd] = std::max(a, b); return;
                case 0x29: ctx_.f[fd] = std::min(a, b); return;
                case 0x32:
                case 0x3A:
                    ctx_.fcr31 = (ctx_.fcr31 & ~(1U << 23)) | (FPU_C_EQ_S(a, b) ? (1U << 23) : 0U);
                    return;
                case 0x34:
                case 0x3C:
                    ctx_.fcr31 = (ctx_.fcr31 & ~(1U << 23)) | (FPU_C_LT_S(a, b) ? (1U << 23) : 0U);
                    return;
                case 0x36:
                case 0x3E:
                    ctx_.fcr31 = (ctx_.fcr31 & ~(1U << 23)) | (FPU_C_LE_S(a, b) ? (1U << 23) : 0U);
                    return;
                default:
                    return;
            }
        }
        case 0x14: {  // W -> S
            if (funct == 0x20U) {
                ctx_.f[fd] = FPU_CVT_S_W(static_cast<int32_t>(f_bits(ctx_.f[fs])));
            }
            return;
        }
        default:
            return;
    }
}

}  // namespace atv2::runtime
