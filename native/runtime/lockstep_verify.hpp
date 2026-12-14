#ifndef ATV2_RUNTIME_LOCKSTEP_VERIFY_HPP
#define ATV2_RUNTIME_LOCKSTEP_VERIFY_HPP

#include <cstdint>
#include <string>

namespace atv2::runtime {

struct LockstepOptions {
    std::string elf_path = "extracted/SCUS_972.11";
    std::string inputs_path;
    std::string dump_jsonl_path;
    uint32_t frames = 10000;
    bool widescreen_hor_plus = false;
    bool subtick_interp = false;
};

struct LockstepReport {
    uint32_t frames_executed = 0;
    uint32_t divergences = 0;
    uint64_t final_recomp_reg_hash = 0;
    uint64_t final_interp_reg_hash = 0;
    uint64_t final_recomp_ram_hash = 0;
    uint64_t final_interp_ram_hash = 0;
    uint32_t final_timer_ticks = 0;
    uint64_t final_rand_next = 0;
    uint64_t widescreen_hook_hits = 0;
    uint64_t subtick_camera_hits = 0;
    uint64_t subtick_vehicle_hits = 0;
    float hor_plus_aspect_scale = 1.0f;
};

// Runs PS2Recomp statically lifted functions headlessly in lockstep against
// R5900Interpreter across isolated 32 MiB EE RAM instances for `opts.frames`
// frames, checking register + full RAM hashes on every frame.
bool run_lockstep_verification(const LockstepOptions& opts, LockstepReport& out_report);

}  // namespace atv2::runtime

#endif
