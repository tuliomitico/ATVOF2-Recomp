#include "ps2_runtime.h"
#include "ps2_stubs.h"
#include "runtime/enhancement_hooks.hpp"
#include "runtime/lockstep_verify.hpp"
#include "runtime/gs_menu_opt.hpp"
#include "runtime/mpeg_audio_demux.hpp"
#include "runtime/ps2sound_overrides.hpp"
#include "runtime/vu1_fast.hpp"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

extern const uint32_t g_ps2RecompiledFunctionTableSlotCount;

namespace {

void print_usage(const char* argv0) {
    std::cerr << "Usage:\n"
              << "  " << argv0 << " [--play] [--elf <path>] [--cd-root <dir>] [--iso <path>]"
              << " [--mc-root <dir>] [--title <string>]"
              << " [--widescreen-hor-plus <0|1>] [--subtick-interp <0|1>]\n"
              << "  " << argv0 << " --verify [--elf <path>] [--inputs <path>] [--frames <N>]"
              << " [--widescreen-hor-plus <0|1>] [--subtick-interp <0|1>] [--dump-jsonl <path>]\n";
}

void atv2_play_malloc_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    const uint32_t size = getRegU32(ctx, 4);
    ctx->pc = getRegU32(ctx, 31);
    if (runtime != nullptr && size > 0x01000000u) {
        const uint64_t end = runtime->guestHeapEnd();
        const uint64_t limit = runtime->guestHeapLimit();
        constexpr uint64_t kLibcHeadroom = 0x00080000ULL;
        if (end + static_cast<uint64_t>(size) + kLibcHeadroom > limit) {
            setReturnU32(ctx, 0u);
            return;
        }
    }
    ps2_stubs::malloc(rdram, ctx, runtime);
}

int run_play_mode(const std::string& elf_path,
                  const std::string& cd_root,
                  const std::string& iso_path,
                  const std::string& mc_root,
                  const std::string& title,
                  bool widescreen_hor_plus,
                  bool subtick_interp) {
    if (g_ps2RecompiledFunctionTableSlotCount == 0u) {
        std::cerr << "[play] Recompiled function table is empty.\n";
        return 1;
    }

    atv2::runtime::g_enhancements.widescreen_hor_plus = widescreen_hor_plus;
    atv2::runtime::g_enhancements.subtick_interp = subtick_interp;
    atv2::runtime::reset_host_presentation();

    PS2Runtime runtime;
    if (!runtime.initialize(title.c_str())) {
        std::cerr << "[play] Failed to initialize PS2Runtime window/audio subsystems.\n";
        return 1;
    }

    if (!runtime.loadELF(elf_path)) {
        std::cerr << "[play] Failed to load ELF: " << elf_path << "\n";
        return 1;
    }

    // loadELF() calls configureIoPathsFromElf(), so apply cdRoot/mcRoot/cdImage immediately after it.
    PS2Runtime::IoPaths io_paths = PS2Runtime::getIoPaths();
    io_paths.cdRoot = std::filesystem::path(cd_root);
    io_paths.hostRoot = io_paths.cdRoot;
    io_paths.mcRoot = std::filesystem::path(mc_root);
    if (!iso_path.empty()) {
        io_paths.cdImage = std::filesystem::path(iso_path);
    }
    std::error_code ec;
    std::filesystem::create_directories(io_paths.mcRoot, ec);
    PS2Runtime::setIoPaths(io_paths);
    runtime.replaceFunction(0x0036BD98u, atv2_play_malloc_hle);
    atv2::runtime::install_mpeg_audio_demux_overrides(runtime);
    atv2::runtime::install_ps2sound_overrides(runtime);
    atv2::runtime::install_fast_vu1_override(runtime);
    atv2::runtime::install_gs_menu_optimizations(runtime);

    const PS2Runtime::IoPaths applied = PS2Runtime::getIoPaths();
    std::cout << "[play] Launching ATV Offroad Fury 2 (USA v2.00)\n"
              << "  ELF:          " << applied.elfPath.string() << "\n"
              << "  CD root:      " << applied.cdRoot.string() << "\n"
              << "  ISO image:    " << (applied.cdImage.empty() ? "(none - using cdRoot files)" : applied.cdImage.string()) << "\n"
              << "  Memory Card:  " << applied.mcRoot.string() << "\n"
              << "  Enhancements: widescreen_hor_plus=" << (widescreen_hor_plus ? 1 : 0)
              << " subtick_interp=" << (subtick_interp ? 1 : 0) << "\n"
              << "  Controls:     Arrows=D-Pad, WASD=Left Stick, Z/X/C/V=Square/Cross/Circle/Triangle,\n"
              << "                Q/E/1/3=L1/R1/L2/R2, Enter=Start, Right Shift=Select (or SDL gamepad)\n";
    std::cout.flush();

    runtime.run();

    std::cout.flush();
    std::cerr.flush();
    std::_Exit(0);
}

}  // namespace

int main(int argc, char** argv) {
    bool verify_mode = false;
    bool play_mode = false;
    bool elf_explicit = false;
    bool cd_root_explicit = false;
    bool iso_explicit = false;
    bool mc_root_explicit = false;

    atv2::runtime::LockstepOptions opts;
    std::string cd_root;
    std::string iso_path;
    std::string mc_root = "extracted/mc0";
    std::string title = "ATV Offroad Fury 2 (USA v2.00) | Static Recomp";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--verify") {
            verify_mode = true;
        } else if (arg == "--play") {
            play_mode = true;
        } else if (arg == "--elf") {
            opts.elf_path = need_val("--elf");
            elf_explicit = true;
        } else if (arg == "--cd-root") {
            cd_root = need_val("--cd-root");
            cd_root_explicit = true;
        } else if (arg == "--iso") {
            iso_path = need_val("--iso");
            iso_explicit = true;
        } else if (arg == "--mc-root") {
            mc_root = need_val("--mc-root");
            mc_root_explicit = true;
        } else if (arg == "--title") {
            title = need_val("--title");
        } else if (arg == "--inputs") {
            opts.inputs_path = need_val("--inputs");
        } else if (arg == "--frames") {
            opts.frames = static_cast<uint32_t>(std::stoul(need_val("--frames")));
        } else if (arg == "--widescreen-hor-plus") {
            opts.widescreen_hor_plus = std::stoi(need_val("--widescreen-hor-plus")) != 0;
        } else if (arg == "--subtick-interp") {
            opts.subtick_interp = std::stoi(need_val("--subtick-interp")) != 0;
        } else if (arg == "--dump-jsonl") {
            opts.dump_jsonl_path = need_val("--dump-jsonl");
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (verify_mode && play_mode) {
        std::cerr << "Cannot specify both --verify and --play.\n";
        return 2;
    }

    if (verify_mode) {
        atv2::runtime::LockstepReport report{};
        const bool ok = atv2::runtime::run_lockstep_verification(opts, report);
        std::cout << "{\"frames\":" << report.frames_executed
                  << ",\"divergences\":" << report.divergences
                  << ",\"final_recomp_reg_hash\":" << report.final_recomp_reg_hash
                  << ",\"final_interp_reg_hash\":" << report.final_interp_reg_hash
                  << ",\"final_recomp_ram_hash\":" << report.final_recomp_ram_hash
                  << ",\"final_interp_ram_hash\":" << report.final_interp_ram_hash
                  << ",\"timer_ticks\":" << report.final_timer_ticks
                  << ",\"rand_next\":" << report.final_rand_next
                  << ",\"hor_plus_scale\":" << report.hor_plus_aspect_scale
                  << ",\"widescreen_hits\":" << report.widescreen_hook_hits
                  << ",\"subtick_camera_hits\":" << report.subtick_camera_hits
                  << ",\"subtick_vehicle_hits\":" << report.subtick_vehicle_hits
                  << "}\n";
        return ok ? 0 : 1;
    }

    std::error_code ec;
    if (!elf_explicit) {
        if (std::filesystem::exists("extracted/disc/SCUS_972.11", ec)) {
            opts.elf_path = "extracted/disc/SCUS_972.11";
        } else {
            opts.elf_path = "extracted/SCUS_972.11";
        }
    }
    if (!cd_root_explicit) {
        if (std::filesystem::is_directory("extracted/disc", ec)) {
            cd_root = "extracted/disc";
        } else {
            const std::filesystem::path parent = std::filesystem::path(opts.elf_path).parent_path();
            cd_root = parent.empty() ? "." : parent.string();
        }
    }
    if (!iso_explicit && std::filesystem::is_regular_file("extracted/ATV2.iso", ec)) {
        iso_path = "extracted/ATV2.iso";
    }
    (void)mc_root_explicit;

    return run_play_mode(
        opts.elf_path,
        cd_root,
        iso_path,
        mc_root,
        title,
        opts.widescreen_hor_plus,
        opts.subtick_interp);
}
