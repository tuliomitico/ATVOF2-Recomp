#include <dlfcn.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "libretro_minimal.h"
#include "oracle_frame_dump.hpp"
#include "oracle_gl.hpp"
#include "oracle_state.hpp"

using oracle::g_state;
using oracle::InputSpan;

namespace {

void core_log_cb(enum retro_log_level level, const char* fmt, ...) {
  if (!g_state.verbose && level < RETRO_LOG_WARN) {
    return;
  }
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "[core:%d] ", static_cast<int>(level));
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
}

bool env_cb(unsigned cmd, void* data) {
  switch (cmd) {
    case RETRO_ENVIRONMENT_GET_CAN_DUPE: {
      *static_cast<bool*>(data) = true;
      return true;
    }
    case RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY: {
      *static_cast<const char**>(data) = g_state.system_dir.c_str();
      return true;
    }
    case RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY: {
      *static_cast<const char**>(data) = g_state.save_dir.c_str();
      return true;
    }
    case RETRO_ENVIRONMENT_GET_LOG_INTERFACE: {
      auto* cb = static_cast<struct retro_log_callback*>(data);
      cb->log = core_log_cb;
      return true;
    }
    case RETRO_ENVIRONMENT_SET_PIXEL_FORMAT: {
      const auto fmt = *static_cast<const int*>(data);
      return fmt == RETRO_PIXEL_FORMAT_XRGB8888 ||
             fmt == RETRO_PIXEL_FORMAT_RGB565;
    }
    case RETRO_ENVIRONMENT_SET_HW_RENDER: {
      auto* hw = static_cast<struct retro_hw_render_callback*>(data);
      hw->get_current_framebuffer = oracle::hw_get_current_framebuffer;
      hw->get_proc_address = oracle::resolve_gl_proc;
      g_state.hw_render = *hw;
      g_state.hw_render_requested = true;
      return true;
    }
    case RETRO_ENVIRONMENT_SET_HW_SHARED_CONTEXT: {
      return true;
    }
    case RETRO_ENVIRONMENT_SET_VARIABLES:
    case RETRO_ENVIRONMENT_SET_PERFORMANCE_LEVEL:
    case RETRO_ENVIRONMENT_SET_INPUT_DESCRIPTORS:
    case RETRO_ENVIRONMENT_SET_GEOMETRY:
    case RETRO_ENVIRONMENT_SET_SYSTEM_AV_INFO:
    case RETRO_ENVIRONMENT_SET_CONTROLLER_INFO:
    case RETRO_ENVIRONMENT_SET_CORE_OPTIONS:
    case RETRO_ENVIRONMENT_SET_CORE_OPTIONS_V2:
      return true;
    case RETRO_ENVIRONMENT_GET_VARIABLE: {
      auto* var = static_cast<struct retro_variable*>(data);
      if (var && var->key) {
        if (std::strcmp(var->key, "play_res_multi") == 0) {
          var->value = "1";
          return true;
        }
        if (std::strcmp(var->key, "play_bilinear_filtering") == 0) {
          var->value = "disabled";
          return true;
        }
        if (std::strcmp(var->key, "play_presentation_mode") == 0) {
          var->value = "fit";
          return true;
        }
      }
      if (var) var->value = nullptr;
      return false;
    }
    case RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE: {
      *static_cast<bool*>(data) = false;
      return true;
    }
    case RETRO_ENVIRONMENT_GET_CORE_OPTIONS_VERSION: {
      *static_cast<unsigned*>(data) = 0;
      return true;
    }
    default:
      return false;
  }
}

void video_refresh_cb(const void*, unsigned, unsigned, size_t) {}
void audio_sample_cb(int16_t, int16_t) {}
size_t audio_sample_batch_cb(const int16_t*, size_t frames) { return frames; }
void input_poll_cb() {}

int16_t input_state_cb(unsigned port, unsigned device, unsigned index,
                       unsigned id) {
  if (port != 0 || device != RETRO_DEVICE_JOYPAD || index != 0 || id >= 16) {
    return 0;
  }
  return ((g_state.current_input_mask >> id) & 1U) ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string core_path = "/usr/lib/libretro/play_libretro.so";
  std::string iso_path;
  std::string out_path;
  std::string inputs_path;
  std::string state_dir = "/tmp/atv2_oracle_state";
  uint32_t frames = 300;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--core" && i + 1 < argc)
      core_path = argv[++i];
    else if (arg == "--iso" && i + 1 < argc)
      iso_path = argv[++i];
    else if (arg == "--out" && i + 1 < argc)
      out_path = argv[++i];
    else if (arg == "--inputs" && i + 1 < argc)
      inputs_path = argv[++i];
    else if (arg == "--state-dir" && i + 1 < argc)
      state_dir = argv[++i];
    else if (arg == "--frames" && i + 1 < argc)
      frames = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
    else if (arg == "--verbose")
      g_state.verbose = true;
  }

  if (iso_path.empty() || out_path.empty()) {
    std::fprintf(
        stderr,
        "Usage: %s --iso <path.iso> --out <out.oracle.jsonl> [--core <.so>] "
        "[--inputs <file>] [--frames N] [--state-dir <dir>] [--verbose]\n",
        argv[0]);
    return 2;
  }

  g_state.state_dir = state_dir;
  g_state.system_dir = state_dir + "/system";
  g_state.save_dir = state_dir + "/save";
  std::filesystem::create_directories(g_state.system_dir);
  std::filesystem::create_directories(g_state.save_dir);

  void* lib = dlopen(core_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    std::fprintf(stderr, "dlopen(%s) failed: %s\n", core_path.c_str(),
                 dlerror());
    return 1;
  }

  auto p_set_env = reinterpret_cast<void (*)(retro_environment_t)>(
      dlsym(lib, "retro_set_environment"));
  auto p_set_video = reinterpret_cast<void (*)(retro_video_refresh_t)>(
      dlsym(lib, "retro_set_video_refresh"));
  auto p_set_audio = reinterpret_cast<void (*)(retro_audio_sample_t)>(
      dlsym(lib, "retro_set_audio_sample"));
  auto p_set_audio_batch =
      reinterpret_cast<void (*)(retro_audio_sample_batch_t)>(
          dlsym(lib, "retro_set_audio_sample_batch"));
  auto p_set_input_poll = reinterpret_cast<void (*)(retro_input_poll_t)>(
      dlsym(lib, "retro_set_input_poll"));
  auto p_set_input_state = reinterpret_cast<void (*)(retro_input_state_t)>(
      dlsym(lib, "retro_set_input_state"));
  auto p_init = reinterpret_cast<void (*)(void)>(dlsym(lib, "retro_init"));
  auto p_deinit = reinterpret_cast<void (*)(void)>(dlsym(lib, "retro_deinit"));
  auto p_load_game = reinterpret_cast<bool (*)(const struct retro_game_info*)>(
      dlsym(lib, "retro_load_game"));
  auto p_unload_game =
      reinterpret_cast<void (*)(void)>(dlsym(lib, "retro_unload_game"));
  auto p_run = reinterpret_cast<void (*)(void)>(dlsym(lib, "retro_run"));
  auto p_get_mem_data = reinterpret_cast<void* (*)(unsigned)>(
      dlsym(lib, "retro_get_memory_data"));
  auto p_get_mem_size = reinterpret_cast<size_t (*)(unsigned)>(
      dlsym(lib, "retro_get_memory_size"));

  if (!p_set_env || !p_set_video || !p_set_audio || !p_set_audio_batch ||
      !p_set_input_poll || !p_set_input_state || !p_init || !p_deinit ||
      !p_load_game || !p_unload_game || !p_run || !p_get_mem_data ||
      !p_get_mem_size) {
    std::fprintf(stderr, "Missing required libretro symbols\n");
    return 1;
  }

  p_set_env(env_cb);
  p_set_video(video_refresh_cb);
  p_set_audio(audio_sample_cb);
  p_set_audio_batch(audio_sample_batch_cb);
  p_set_input_poll(input_poll_cb);
  p_set_input_state(input_state_cb);

  p_init();

  struct retro_game_info game_info{};
  game_info.path = iso_path.c_str();
  if (!p_load_game(&game_info)) {
    std::fprintf(stderr, "retro_load_game failed for %s\n", iso_path.c_str());
    p_deinit();
    dlclose(lib);
    return 1;
  }

  if (g_state.hw_render_requested) {
    unsigned maj =
        g_state.hw_render.version_major ? g_state.hw_render.version_major : 3;
    unsigned min = g_state.hw_render.version_minor;
    if (!oracle::init_glx_context(maj, min) &&
        !oracle::init_egl_context(maj, min)) {
      std::fprintf(
          stderr,
          "Failed to initialize headless OpenGL %u.%u context via GLX or EGL\n",
          maj, min);
      p_unload_game();
      p_deinit();
      dlclose(lib);
      return 1;
    }
    if (g_state.hw_render.context_reset) {
      g_state.hw_render.context_reset();
    }
  }

  std::filesystem::create_directories(
      std::filesystem::path(out_path).parent_path());
  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out) {
    std::fprintf(stderr, "Failed to open output file %s\n", out_path.c_str());
    if (g_state.hw_render_requested && g_state.hw_render.context_destroy) {
      g_state.hw_render.context_destroy();
    }
    p_unload_game();
    p_deinit();
    oracle::shutdown_gl_context();
    dlclose(lib);
    return 1;
  }

  std::vector<InputSpan> inputs = oracle::load_inputs(inputs_path);
  for (uint32_t frame = 0; frame < frames; ++frame) {
    g_state.current_input_mask = oracle::mask_for_frame(inputs, frame);
    p_run();
    const uint8_t* ram =
        static_cast<const uint8_t*>(p_get_mem_data(RETRO_MEMORY_SYSTEM_RAM));
    size_t ram_size = p_get_mem_size(RETRO_MEMORY_SYSTEM_RAM);
    if (!ram || ram_size < oracle::kEeRamSize) {
      std::fprintf(
          stderr,
          "Invalid RETRO_MEMORY_SYSTEM_RAM (%p, %zu bytes) at frame %u\n",
          static_cast<const void*>(ram), ram_size, frame);
      return 1;
    }
    oracle::dump_frame_jsonl(out, frame, g_state.current_input_mask, ram);
  }
  out.flush();

  if (g_state.hw_render_requested && g_state.hw_render.context_destroy) {
    g_state.hw_render.context_destroy();
  }
  p_unload_game();
  p_deinit();
  oracle::shutdown_gl_context();
  dlclose(lib);

  std::fprintf(stderr, "Oracle completed %u frames -> %s\n", frames,
               out_path.c_str());
  return 0;
}
