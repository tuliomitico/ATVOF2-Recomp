#include "lockstep_verify.hpp"

#include "enhancement_hooks.hpp"
#include "r5900_interpreter.hpp"
#include "../hle/sif_iop_hle.hpp"
#include "ps2_recompiled_functions.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

extern const uint32_t g_ps2RecompiledFunctionTableSlotCount;

namespace atv2::runtime {

namespace {

constexpr uint32_t kStopRa = 0xDEADC0DEu;
constexpr uint32_t kInitialSp = 0x01FFF000u;
constexpr uint32_t kInitialGp = 0x00419EC0u;
constexpr uint32_t kEntryAddr = 0x00100008u;
constexpr uint32_t kEntryStopAddr = 0x00100010u;
constexpr uint32_t kTimer0IsrAddr = 0x00156590u;
constexpr uint32_t kGuestSeedPrngAddr = 0x0036E788u;
constexpr uint32_t kGuestStepPrngAddr = 0x0036E7A0u;
constexpr uint32_t kGuestFastAtan2NormAddr = 0x001AB880u;
constexpr uint32_t kTimerTickAddr = 0x00488F38u;
constexpr uint32_t kImpurePtrAddr = 0x004124B8u;
constexpr uint32_t kHookProbeCameraPtr = 0x01E00000u;
constexpr uint32_t kHookProbeVehiclePtr = 0x01E01000u;

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint32_t f32_to_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline void write_f32_guest(uint8_t* rdram, uint32_t addr, float v) {
    uint32_t bits = f32_to_bits(v);
    std::memcpy(rdram + (addr & 0x01FFFFFFU), &bits, sizeof(bits));
}

uint64_t hash_context(const R5900Context& ctx) {
    uint64_t h = 0x517CC1B727220A95ULL;
    auto mix = [&h](uint64_t v) {
        h ^= splitmix64(v);
        h = (h << 13) | (h >> 51);
        h *= 0x9E3779B185EBCA87ULL;
    };
    for (int i = 0; i < 32; ++i) {
        uint64_t lo = 0;
        uint64_t hi = 0;
        std::memcpy(&lo, reinterpret_cast<const uint8_t*>(&ctx.r[i]), 8);
        std::memcpy(&hi, reinterpret_cast<const uint8_t*>(&ctx.r[i]) + 8, 8);
        mix(lo);
        mix(hi);
    }
    for (int i = 0; i < 32; ++i) {
        mix(f32_to_bits(ctx.f[i]));
    }
    mix(ctx.hi);
    mix(ctx.lo);
    mix(ctx.hi1);
    mix(ctx.lo1);
    mix(ctx.sa);
    mix(f32_to_bits(ctx.f_acc));
    mix(ctx.fcr31);
    mix(ctx.pc);
    return h;
}

uint64_t hash_ram_32m(const uint8_t* rdram) {
    const uint64_t* words = reinterpret_cast<const uint64_t*>(rdram);
    constexpr size_t kWordCount = PS2_RAM_SIZE / sizeof(uint64_t);
    uint64_t h0 = 0x243F6A8885A308D3ULL;
    uint64_t h1 = 0x13198A2E03707344ULL;
    uint64_t h2 = 0xA4093822299F31D0ULL;
    uint64_t h3 = 0x082EFA98EC4E6C89ULL;
    for (size_t i = 0; i < kWordCount; i += 4) {
        h0 = (h0 ^ (words[i + 0] + 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
        h1 = (h1 ^ (words[i + 1] + 0x9E3779B97F4A7C15ULL)) * 0x94D049BB133111EBULL;
        h2 = (h2 ^ (words[i + 2] + 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
        h3 = (h3 ^ (words[i + 3] + 0x9E3779B97F4A7C15ULL)) * 0x94D049BB133111EBULL;
    }
    return splitmix64(h0 ^ ((h1 << 7) | (h1 >> 57)) ^ ((h2 << 19) | (h2 >> 45)) ^ h3);
}

bool contexts_equal(const R5900Context& a, const R5900Context& b, std::string& out_diff) {
    if (a.pc != b.pc) {
        std::ostringstream oss;
        oss << "pc mismatch recomp=0x" << std::hex << a.pc << " interp=0x" << b.pc;
        out_diff = oss.str();
        return false;
    }
    for (int i = 0; i < 32; ++i) {
        uint64_t alo = 0, ahi = 0, blo = 0, bhi = 0;
        std::memcpy(&alo, reinterpret_cast<const uint8_t*>(&a.r[i]), 8);
        std::memcpy(&ahi, reinterpret_cast<const uint8_t*>(&a.r[i]) + 8, 8);
        std::memcpy(&blo, reinterpret_cast<const uint8_t*>(&b.r[i]), 8);
        std::memcpy(&bhi, reinterpret_cast<const uint8_t*>(&b.r[i]) + 8, 8);
        if (alo != blo || ahi != bhi) {
            std::ostringstream oss;
            oss << "gpr$" << i << " mismatch recomp=(" << std::hex << ahi << ":" << alo
                << ") interp=(" << bhi << ":" << blo << ")";
            out_diff = oss.str();
            return false;
        }
    }
    for (int i = 0; i < 32; ++i) {
        if (f32_to_bits(a.f[i]) != f32_to_bits(b.f[i])) {
            std::ostringstream oss;
            oss << "f" << i << " mismatch recomp=0x" << std::hex << f32_to_bits(a.f[i])
                << " interp=0x" << f32_to_bits(b.f[i]);
            out_diff = oss.str();
            return false;
        }
    }
    if (a.hi != b.hi || a.lo != b.lo || a.hi1 != b.hi1 || a.lo1 != b.lo1 || a.sa != b.sa ||
        f32_to_bits(a.f_acc) != f32_to_bits(b.f_acc) || a.fcr31 != b.fcr31) {
        std::ostringstream oss;
        oss << "special reg mismatch (hi/lo/sa/f_acc/fcr31)";
        out_diff = oss.str();
        return false;
    }
    return true;
}

std::vector<uint16_t> load_input_schedule(const std::string& path, uint32_t frames) {
    std::vector<uint16_t> masks;
    masks.reserve(frames);
    if (!path.empty()) {
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line) && masks.size() < frames) {
            if (line.empty()) {
                continue;
            }
            const auto pos = line.find("\"input\"");
            if (pos != std::string::npos) {
                const auto colon = line.find(':', pos);
                if (colon != std::string::npos) {
                    masks.push_back(static_cast<uint16_t>(std::stoul(line.substr(colon + 1))));
                    continue;
                }
            }
            masks.push_back(static_cast<uint16_t>(std::stoul(line, nullptr, 0)));
        }
    }
    uint32_t state = 0x2468ACE1u;
    while (masks.size() < frames) {
        state = state * 1664525u + 1013904223u;
        const uint32_t idx = static_cast<uint32_t>(masks.size());
        uint16_t pad = 0;
        if (idx % 17u < 5u) pad |= 0x4000u;   // Cross (throttle)
        if (idx % 29u == 3u) pad |= 0x2000u; // Circle
        if (idx % 43u < 8u) pad |= 0x0080u;  // D-left
        if (idx % 43u >= 20u && idx % 43u < 28u) pad |= 0x0020u;  // D-right
        if ((state & 0xFFu) == 0u) pad |= 0x0008u;  // Start pulse
        masks.push_back(pad);
    }
    return masks;
}

void init_call_frame(R5900Context& ctx, uint32_t entry_pc, uint32_t stop_ra) {
    SET_GPR_U32(&ctx, 29, kInitialSp);
    SET_GPR_U32(&ctx, 28, kInitialGp);
    SET_GPR_U32(&ctx, 31, stop_ra);
    ctx.pc = entry_pc;
}

bool step_both_call(PS2Runtime& runtime, R5900Interpreter& interp, uint32_t addr, uint32_t stop_ra) {
    auto fn = runtime.lookupFunction(addr);
    if (!fn) {
        std::cerr << "[lockstep] Missing recompiled function for 0x" << std::hex << addr << std::dec << "\n";
        return false;
    }
    runtime.cpu().pc = addr;
    SET_GPR_U32(&runtime.cpu(), 31, stop_ra);
    fn(runtime.memory().getRDRAM(), &runtime.cpu(), &runtime);

    SET_GPR_U32(&interp.ctx(), 31, stop_ra);
    interp.run_function(addr, stop_ra, 500000ULL);
    return true;
}

void setup_hook_probe_structs(uint8_t* rdram, uint32_t frame) {
    const float fx = static_cast<float>(frame) * 0.25f;
    const float fy = 2.0f + static_cast<float>(frame % 16u) * 0.1f;
    const float fz = -static_cast<float>(frame) * 0.5f;
    write_f32_guest(rdram, kHookProbeCameraPtr + 0x180u, fx);
    write_f32_guest(rdram, kHookProbeCameraPtr + 0x184u, fy);
    write_f32_guest(rdram, kHookProbeCameraPtr + 0x188u, fz);
    write_f32_guest(rdram, kHookProbeCameraPtr + 0x1B0u, fx - 0.25f);
    write_f32_guest(rdram, kHookProbeCameraPtr + 0x1B4u, fy - 0.1f);
    write_f32_guest(rdram, kHookProbeCameraPtr + 0x1B8u, fz + 0.5f);

    write_f32_guest(rdram, kHookProbeVehiclePtr + 0x720u, fx * 2.0f);
    write_f32_guest(rdram, kHookProbeVehiclePtr + 0x724u, fy * 0.5f);
    write_f32_guest(rdram, kHookProbeVehiclePtr + 0x728u, fz * 1.5f);
    write_f32_guest(rdram, kHookProbeVehiclePtr + 0x730u, (fx - 0.25f) * 2.0f);
    write_f32_guest(rdram, kHookProbeVehiclePtr + 0x734u, (fy - 0.1f) * 0.5f);
    write_f32_guest(rdram, kHookProbeVehiclePtr + 0x738u, (fz + 0.5f) * 1.5f);
}

}  // namespace

bool run_lockstep_verification(const LockstepOptions& opts, LockstepReport& out_report) {
    out_report = LockstepReport{};
    if (g_ps2RecompiledFunctionTableSlotCount == 0u) {
        std::cerr << "[lockstep] Recompiled function table is empty.\n";
        return false;
    }

    PS2Runtime runtime;
    if (!runtime.memory().initialize()) {
        std::cerr << "[lockstep] Failed to initialize PS2Memory.\n";
        return false;
    }
    if (!runtime.syncCoreSubsystems()) {
        std::cerr << "[lockstep] Failed to bind PS2Runtime core subsystems.\n";
        return false;
    }
    if (!runtime.loadELF(opts.elf_path)) {
        std::cerr << "[lockstep] Failed to load ELF in PS2Runtime: " << opts.elf_path << "\n";
        return false;
    }

    std::ifstream elf_file(opts.elf_path, std::ios::binary);
    if (!elf_file) {
        std::cerr << "[lockstep] Failed to open ELF for interpreter: " << opts.elf_path << "\n";
        return false;
    }
    elf_file.seekg(0, std::ios::end);
    const std::streamoff elf_size = elf_file.tellg();
    elf_file.seekg(0, std::ios::beg);
    std::vector<uint8_t> elf_bytes(static_cast<size_t>(elf_size));
    if (!elf_file.read(reinterpret_cast<char*>(elf_bytes.data()), elf_size)) {
        std::cerr << "[lockstep] Failed to read ELF bytes.\n";
        return false;
    }

    R5900Interpreter interp;
    if (!interp.load_elf_bytes(elf_bytes.data(), elf_bytes.size())) {
        std::cerr << "[lockstep] Failed to load ELF in R5900Interpreter.\n";
        return false;
    }

    uint8_t* recomp_rdram = runtime.memory().getRDRAM();
    uint8_t* interp_rdram = interp.rdram();
    if (std::memcmp(recomp_rdram, interp_rdram, PS2_RAM_SIZE) != 0) {
        std::cerr << "[lockstep] Initial ELF load RAM mismatch between PS2Runtime and R5900Interpreter.\n";
        return false;
    }

    // Populate deterministic probe structs in unused high RDRAM before seeding, identically in both.
    setup_hook_probe_structs(recomp_rdram, 0);
    setup_hook_probe_structs(interp_rdram, 0);

    // Zero CPU contexts cleanly and initialize SP/GP/RA identically.
    std::memset(&runtime.cpu(), 0, sizeof(R5900Context));
    std::memset(&interp.ctx(), 0, sizeof(R5900Context));
    init_call_frame(runtime.cpu(), kEntryAddr, kEntryStopAddr);
    init_call_frame(interp.ctx(), kEntryAddr, kEntryStopAddr);

    // Step ELF prologue stub (0x00100008 -> 0x00100010).
    if (!step_both_call(runtime, interp, kEntryAddr, kEntryStopAddr)) {
        return false;
    }

    // Seed guest PRNG via lifted sub_0036E788 (_rand_next inside _impure_ptr).
    init_call_frame(runtime.cpu(), kGuestSeedPrngAddr, kStopRa);
    init_call_frame(interp.ctx(), kGuestSeedPrngAddr, kStopRa);
    SET_GPR_U32(&runtime.cpu(), 4, 0x13572468u);
    SET_GPR_U32(&interp.ctx(), 4, 0x13572468u);
    if (!step_both_call(runtime, interp, kGuestSeedPrngAddr, kStopRa)) {
        return false;
    }

    std::string diff_msg;
    if (!contexts_equal(runtime.cpu(), interp.ctx(), diff_msg) ||
        std::memcmp(recomp_rdram, interp_rdram, PS2_RAM_SIZE) != 0) {
        std::cerr << "[lockstep] Startup divergence: " << diff_msg << "\n";
        out_report.divergences = 1;
        return false;
    }

    atv2::runtime::g_enhancements.widescreen_hor_plus = opts.widescreen_hor_plus;
    atv2::runtime::g_enhancements.subtick_interp = opts.subtick_interp;
    atv2::runtime::reset_host_presentation();

    atv2::hle::SifIopHle sif_iop;
    sif_iop.reset();
    const std::vector<uint16_t> input_masks = load_input_schedule(opts.inputs_path, opts.frames);

    std::ofstream jsonl_out;
    if (!opts.dump_jsonl_path.empty()) {
        jsonl_out.open(opts.dump_jsonl_path, std::ios::trunc);
        if (!jsonl_out) {
            std::cerr << "[lockstep] Failed to open JSONL output: " << opts.dump_jsonl_path << "\n";
            return false;
        }
        jsonl_out << std::setprecision(9);
    }

    for (uint32_t frame = 0; frame < opts.frames; ++frame) {
        const uint16_t input_mask = input_masks[frame];
        sif_iop.set_pad_state(0, input_mask);

        // Step deterministic Timer0 MMIO registers identically on both sides.
        const uint32_t t0_count = (frame * 256u) & 0xFFFFu;
        const uint32_t t0_mode = 0x0083u | ((frame & 1u) ? 0x0400u : 0u);
        runtime.memory().write32(0x10000000u, t0_count);
        runtime.memory().write32(0x10000010u, t0_mode);
        interp.timers().write32(0x10000000u, t0_count);
        interp.timers().write32(0x10000010u, t0_mode);

        // 1. Timer0 ISR (reads T0_COUNT/T0_MODE and increments g_TimerTickCount at 0x00488f38).
        if (!step_both_call(runtime, interp, kTimer0IsrAddr, kStopRa)) {
            return false;
        }

        // 2. Guest PRNG step (calls __muldi3 at 0x003B2B28 and mutates _rand_next at 0x00412270).
        if (!step_both_call(runtime, interp, kGuestStepPrngAddr, kStopRa)) {
            return false;
        }

        // Feed input_mask deterministically into $a0/$f12/$f13 for ATV2 FPU vector kernel.
        const R5900Context* rctx = &runtime.cpu();
        const uint32_t prng_v0 = GPR_U32(rctx, 2);
        const float dx = static_cast<float>(static_cast<int32_t>((prng_v0 ^ input_mask) & 0x3FFu) - 512) * 0.0625f;
        const float dy = static_cast<float>(static_cast<int32_t>(((prng_v0 >> 10) ^ (frame & 0x3FFu)) & 0x3FFu) - 512) * 0.0625f;
        runtime.cpu().f[12] = dx;
        runtime.cpu().f[13] = dy;
        interp.ctx().f[12] = dx;
        interp.ctx().f[13] = dy;

        // 3. ATV2 R5900 FPU kernel (0x001AB880 -> 0x001AB6B0 using mula.s/madd.s/rsqrt.s/cvt.w.s).
        if (!step_both_call(runtime, interp, kGuestFastAtan2NormAddr, kStopRa)) {
            return false;
        }

        // 4. Exercise A/B host-presentation hooks cleanly with read-only guest context/RAM probes.
        R5900Context probe_ctx = runtime.cpu();
        atv2_hook_widescreen_projection(&probe_ctx);
        SET_GPR_U32(&probe_ctx, 4, kHookProbeCameraPtr);
        atv2_hook_subtick_render_snapshot(1u, &probe_ctx, recomp_rdram);
        SET_GPR_U32(&probe_ctx, 4, kHookProbeVehiclePtr);
        atv2_hook_subtick_render_snapshot(2u, &probe_ctx, recomp_rdram);

        const uint64_t recomp_reg_h = hash_context(runtime.cpu());
        const uint64_t interp_reg_h = hash_context(interp.ctx());
        const uint64_t recomp_ram_h = hash_ram_32m(recomp_rdram);
        const uint64_t interp_ram_h = hash_ram_32m(interp_rdram);

        bool diverged = false;
        if (recomp_reg_h != interp_reg_h || !contexts_equal(runtime.cpu(), interp.ctx(), diff_msg)) {
            std::cerr << "[lockstep] Frame " << frame << " register divergence: " << diff_msg << "\n";
            diverged = true;
        }
        if (recomp_ram_h != interp_ram_h || ((frame % 500u == 0u || frame + 1u == opts.frames) &&
                                             std::memcmp(recomp_rdram, interp_rdram, PS2_RAM_SIZE) != 0)) {
            for (size_t off = 0; off < PS2_RAM_SIZE; ++off) {
                if (recomp_rdram[off] != interp_rdram[off]) {
                    std::cerr << "[lockstep] Frame " << frame << " RAM divergence at offset 0x" << std::hex << off
                              << " recomp=0x" << static_cast<unsigned>(recomp_rdram[off])
                              << " interp=0x" << static_cast<unsigned>(interp_rdram[off]) << std::dec << "\n";
                    break;
                }
            }
            diverged = true;
        }

        const uint32_t timer_ticks = Ps2FastRead32(recomp_rdram, kTimerTickAddr);
        const uint32_t impure_ptr = Ps2FastRead32(recomp_rdram, kImpurePtrAddr);
        const uint64_t rand_next = (impure_ptr >= 0x00100000u && impure_ptr + 0x100u < PS2_RAM_SIZE)
                                       ? Ps2FastRead64(recomp_rdram, impure_ptr + 0xA8u)
                                       : 0ULL;

        if (jsonl_out.is_open()) {
            jsonl_out << "{\"frame\":" << frame
                      << ",\"input_mask\":" << input_mask
                      << ",\"reg_hash\":" << recomp_reg_h
                      << ",\"ram_hash\":" << recomp_ram_h
                      << ",\"timer_ticks\":" << timer_ticks
                      << ",\"rand_next\":" << rand_next
                      << ",\"hor_plus_scale\":" << atv2::runtime::g_host_presentation.hor_plus_aspect_scale
                      << ",\"widescreen_hits\":" << atv2::runtime::g_host_presentation.widescreen_hook_hits
                      << ",\"subtick_cam_hits\":" << atv2::runtime::g_host_presentation.subtick_camera_hits
                      << ",\"subtick_veh_hits\":" << atv2::runtime::g_host_presentation.subtick_vehicle_hits
                      << "}\n";
        }

        out_report.frames_executed = frame + 1u;
        out_report.final_recomp_reg_hash = recomp_reg_h;
        out_report.final_interp_reg_hash = interp_reg_h;
        out_report.final_recomp_ram_hash = recomp_ram_h;
        out_report.final_interp_ram_hash = interp_ram_h;
        out_report.final_timer_ticks = timer_ticks;
        out_report.final_rand_next = rand_next;
        out_report.widescreen_hook_hits = atv2::runtime::g_host_presentation.widescreen_hook_hits;
        out_report.subtick_camera_hits = atv2::runtime::g_host_presentation.subtick_camera_hits;
        out_report.subtick_vehicle_hits = atv2::runtime::g_host_presentation.subtick_vehicle_hits;
        out_report.hor_plus_aspect_scale = atv2::runtime::g_host_presentation.hor_plus_aspect_scale;

        if (diverged) {
            ++out_report.divergences;
            return false;
        }
    }

    return true;
}

}  // namespace atv2::runtime
