#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <GL/glx.h>
#include <X11/Xlib.h>
#include <dlfcn.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "libretro_minimal.h"

namespace {

constexpr uint32_t kEeRamSize = 0x02000000;  // 32 MiB PS2 EE RAM
constexpr uint32_t kElfEntryInsnAddr = 0x00100008;
constexpr uint32_t kExpectedEntryWord = 0x70000c28;
constexpr uint32_t kAddrGamePtr = 0x00404818;
constexpr uint32_t kAddrGameRunning = 0x00488f30;
constexpr uint32_t kAddrTimerTickCount = 0x00488f38;
constexpr uint32_t kAddrImpurePtr = 0x004124b8;
constexpr uint32_t kDataBssStart = 0x00404800;
constexpr uint32_t kDataBssEnd = 0x00525900;

struct InputSpan {
  uint32_t start_frame;
  uint32_t end_frame;
  uint32_t mask;
};

struct OracleState {
  std::string state_dir;
  std::string system_dir;
  std::string save_dir;
  struct retro_hw_render_callback hw_render{};
  bool hw_render_requested = false;
  uint32_t current_input_mask = 0;

  // Headless OpenGL state (EGL primary, GLX fallback)
  bool using_egl = false;
  EGLDisplay egl_dpy = EGL_NO_DISPLAY;
  EGLContext egl_ctx = EGL_NO_CONTEXT;
  EGLSurface egl_surf = EGL_NO_SURFACE;

  Display* x_dpy = nullptr;
  GLXContext glx_ctx = nullptr;
  GLXPbuffer glx_pbuf = 0;

  GLuint fbo = 0;
  GLuint color_rb = 0;
  GLuint depth_rb = 0;
  unsigned fb_width = 640;
  unsigned fb_height = 448;
  bool gl_initialized = false;
  bool verbose = false;
};

OracleState g_state;

PFNGLGENFRAMEBUFFERSPROC p_glGenFramebuffers = nullptr;
PFNGLBINDFRAMEBUFFERPROC p_glBindFramebuffer = nullptr;
PFNGLGENRENDERBUFFERSPROC p_glGenRenderbuffers = nullptr;
PFNGLBINDRENDERBUFFERPROC p_glBindRenderbuffer = nullptr;
PFNGLRENDERBUFFERSTORAGEPROC p_glRenderbufferStorage = nullptr;
PFNGLFRAMEBUFFERRENDERBUFFERPROC p_glFramebufferRenderbuffer = nullptr;
PFNGLCHECKFRAMEBUFFERSTATUSPROC p_glCheckFramebufferStatus = nullptr;
PFNGLDELETEFRAMEBUFFERSPROC p_glDeleteFramebuffers = nullptr;
PFNGLDELETERENDERBUFFERSPROC p_glDeleteRenderbuffers = nullptr;

retro_proc_address_t resolve_gl_proc(const char* sym) {
  if (g_state.using_egl) {
    return reinterpret_cast<retro_proc_address_t>(eglGetProcAddress(sym));
  }
  return reinterpret_cast<retro_proc_address_t>(
      glXGetProcAddressARB(reinterpret_cast<const GLubyte*>(sym)));
}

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

bool create_offscreen_fbo(unsigned w, unsigned h) {
  p_glGenFramebuffers = reinterpret_cast<PFNGLGENFRAMEBUFFERSPROC>(
      resolve_gl_proc("glGenFramebuffers"));
  p_glBindFramebuffer = reinterpret_cast<PFNGLBINDFRAMEBUFFERPROC>(
      resolve_gl_proc("glBindFramebuffer"));
  p_glGenRenderbuffers = reinterpret_cast<PFNGLGENRENDERBUFFERSPROC>(
      resolve_gl_proc("glGenRenderbuffers"));
  p_glBindRenderbuffer = reinterpret_cast<PFNGLBINDRENDERBUFFERPROC>(
      resolve_gl_proc("glBindRenderbuffer"));
  p_glRenderbufferStorage = reinterpret_cast<PFNGLRENDERBUFFERSTORAGEPROC>(
      resolve_gl_proc("glRenderbufferStorage"));
  p_glFramebufferRenderbuffer =
      reinterpret_cast<PFNGLFRAMEBUFFERRENDERBUFFERPROC>(
          resolve_gl_proc("glFramebufferRenderbuffer"));
  p_glCheckFramebufferStatus =
      reinterpret_cast<PFNGLCHECKFRAMEBUFFERSTATUSPROC>(
          resolve_gl_proc("glCheckFramebufferStatus"));
  p_glDeleteFramebuffers = reinterpret_cast<PFNGLDELETEFRAMEBUFFERSPROC>(
      resolve_gl_proc("glDeleteFramebuffers"));
  p_glDeleteRenderbuffers = reinterpret_cast<PFNGLDELETERENDERBUFFERSPROC>(
      resolve_gl_proc("glDeleteRenderbuffers"));

  if (!p_glGenFramebuffers || !p_glBindFramebuffer || !p_glGenRenderbuffers ||
      !p_glBindRenderbuffer || !p_glRenderbufferStorage ||
      !p_glFramebufferRenderbuffer || !p_glCheckFramebufferStatus) {
    std::fprintf(stderr, "Missing GL framebuffer entrypoints\n");
    return false;
  }

  p_glGenFramebuffers(1, &g_state.fbo);
  p_glBindFramebuffer(GL_FRAMEBUFFER, g_state.fbo);

  p_glGenRenderbuffers(1, &g_state.color_rb);
  p_glBindRenderbuffer(GL_RENDERBUFFER, g_state.color_rb);
  p_glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, static_cast<GLsizei>(w),
                          static_cast<GLsizei>(h));
  p_glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                              GL_RENDERBUFFER, g_state.color_rb);

  p_glGenRenderbuffers(1, &g_state.depth_rb);
  p_glBindRenderbuffer(GL_RENDERBUFFER, g_state.depth_rb);
  p_glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8,
                          static_cast<GLsizei>(w), static_cast<GLsizei>(h));
  p_glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                              GL_RENDERBUFFER, g_state.depth_rb);

  GLenum status = p_glCheckFramebufferStatus(GL_FRAMEBUFFER);
  p_glBindFramebuffer(GL_FRAMEBUFFER, 0);
  if (status != GL_FRAMEBUFFER_COMPLETE) {
    std::fprintf(stderr, "Offscreen FBO incomplete: 0x%x\n", status);
    return false;
  }
  g_state.fb_width = w;
  g_state.fb_height = h;
  return true;
}

bool init_egl_context(unsigned major, unsigned minor) {
  PFNEGLGETPLATFORMDISPLAYEXTPROC get_platform_display =
      reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
          eglGetProcAddress("eglGetPlatformDisplayEXT"));

  EGLDisplay dpy = EGL_NO_DISPLAY;
  if (get_platform_display) {
    dpy = get_platform_display(EGL_PLATFORM_SURFACELESS_MESA,
                               EGL_DEFAULT_DISPLAY, nullptr);
  }
  if (dpy == EGL_NO_DISPLAY) {
    dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  }
  if (dpy == EGL_NO_DISPLAY) {
    return false;
  }
  if (!eglInitialize(dpy, nullptr, nullptr)) {
    return false;
  }
  if (!eglBindAPI(EGL_OPENGL_API)) {
    eglTerminate(dpy);
    return false;
  }

  const EGLint cfg_attribs_pbuf[] = {EGL_SURFACE_TYPE,
                                     EGL_PBUFFER_BIT,
                                     EGL_RENDERABLE_TYPE,
                                     EGL_OPENGL_BIT,
                                     EGL_RED_SIZE,
                                     8,
                                     EGL_GREEN_SIZE,
                                     8,
                                     EGL_BLUE_SIZE,
                                     8,
                                     EGL_ALPHA_SIZE,
                                     8,
                                     EGL_DEPTH_SIZE,
                                     24,
                                     EGL_NONE};
  EGLConfig cfg = nullptr;
  EGLint num_cfg = 0;
  EGLSurface surf = EGL_NO_SURFACE;
  if (eglChooseConfig(dpy, cfg_attribs_pbuf, &cfg, 1, &num_cfg) &&
      num_cfg > 0) {
    const EGLint pbuf_attribs[] = {EGL_WIDTH, 640, EGL_HEIGHT, 448, EGL_NONE};
    surf = eglCreatePbufferSurface(dpy, cfg, pbuf_attribs);
  }
  if (surf == EGL_NO_SURFACE) {
    const EGLint cfg_attribs_min[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                                      EGL_NONE};
    if (!eglChooseConfig(dpy, cfg_attribs_min, &cfg, 1, &num_cfg) ||
        num_cfg == 0) {
      eglTerminate(dpy);
      return false;
    }
  }

  const EGLint ctx_attribs[] = {EGL_CONTEXT_MAJOR_VERSION,
                                static_cast<EGLint>(major),
                                EGL_CONTEXT_MINOR_VERSION,
                                static_cast<EGLint>(minor),
                                EGL_CONTEXT_OPENGL_PROFILE_MASK,
                                EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                                EGL_NONE};
  EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attribs);
  if (ctx == EGL_NO_CONTEXT) {
    if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
    eglTerminate(dpy);
    return false;
  }

  if (!eglMakeCurrent(dpy, surf, surf, ctx)) {
    eglDestroyContext(dpy, ctx);
    if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
    eglTerminate(dpy);
    return false;
  }

  g_state.using_egl = true;
  g_state.egl_dpy = dpy;
  g_state.egl_surf = surf;
  g_state.egl_ctx = ctx;
  g_state.gl_initialized = create_offscreen_fbo(640, 448);
  return g_state.gl_initialized;
}

typedef GLXContext (*PFNGLXCREATECONTEXTATTRIBSARBPROC)(Display*, GLXFBConfig,
                                                        GLXContext, Bool,
                                                        const int*);

bool init_glx_context(unsigned major, unsigned minor) {
  Display* dpy = XOpenDisplay(nullptr);
  if (!dpy) {
    return false;
  }
  const int fb_attribs[] = {GLX_X_RENDERABLE,
                            True,
                            GLX_DRAWABLE_TYPE,
                            GLX_PBUFFER_BIT,
                            GLX_RENDER_TYPE,
                            GLX_RGBA_BIT,
                            GLX_RED_SIZE,
                            8,
                            GLX_GREEN_SIZE,
                            8,
                            GLX_BLUE_SIZE,
                            8,
                            GLX_ALPHA_SIZE,
                            8,
                            GLX_DEPTH_SIZE,
                            24,
                            None};
  int count = 0;
  GLXFBConfig* cfgs =
      glXChooseFBConfig(dpy, DefaultScreen(dpy), fb_attribs, &count);
  if (!cfgs || count == 0) {
    if (cfgs) XFree(cfgs);
    XCloseDisplay(dpy);
    return false;
  }
  GLXFBConfig cfg = cfgs[0];
  XFree(cfgs);

  const int pbuf_attribs[] = {GLX_PBUFFER_WIDTH, 640, GLX_PBUFFER_HEIGHT, 448,
                              None};
  GLXPbuffer pbuf = glXCreatePbuffer(dpy, cfg, pbuf_attribs);
  auto create_ctx_attribs =
      reinterpret_cast<PFNGLXCREATECONTEXTATTRIBSARBPROC>(glXGetProcAddressARB(
          reinterpret_cast<const GLubyte*>("glXCreateContextAttribsARB")));
  if (!create_ctx_attribs || !pbuf) {
    if (pbuf) glXDestroyPbuffer(dpy, pbuf);
    XCloseDisplay(dpy);
    return false;
  }
  const int ctx_attribs[] = {GLX_CONTEXT_MAJOR_VERSION_ARB,
                             static_cast<int>(major),
                             GLX_CONTEXT_MINOR_VERSION_ARB,
                             static_cast<int>(minor),
                             GLX_CONTEXT_PROFILE_MASK_ARB,
                             GLX_CONTEXT_CORE_PROFILE_BIT_ARB,
                             None};
  GLXContext ctx = create_ctx_attribs(dpy, cfg, nullptr, True, ctx_attribs);
  if (!ctx || !glXMakeContextCurrent(dpy, pbuf, pbuf, ctx)) {
    if (ctx) glXDestroyContext(dpy, ctx);
    glXDestroyPbuffer(dpy, pbuf);
    XCloseDisplay(dpy);
    return false;
  }

  g_state.using_egl = false;
  g_state.x_dpy = dpy;
  g_state.glx_pbuf = pbuf;
  g_state.glx_ctx = ctx;
  g_state.gl_initialized = create_offscreen_fbo(640, 448);
  return g_state.gl_initialized;
}

void shutdown_gl_context() {
  if (g_state.gl_initialized) {
    if (p_glDeleteFramebuffers && g_state.fbo)
      p_glDeleteFramebuffers(1, &g_state.fbo);
    if (p_glDeleteRenderbuffers && g_state.color_rb)
      p_glDeleteRenderbuffers(1, &g_state.color_rb);
    if (p_glDeleteRenderbuffers && g_state.depth_rb)
      p_glDeleteRenderbuffers(1, &g_state.depth_rb);
  }
  if (g_state.using_egl && g_state.egl_dpy != EGL_NO_DISPLAY) {
    eglMakeCurrent(g_state.egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE,
                   EGL_NO_CONTEXT);
    if (g_state.egl_ctx != EGL_NO_CONTEXT)
      eglDestroyContext(g_state.egl_dpy, g_state.egl_ctx);
    if (g_state.egl_surf != EGL_NO_SURFACE)
      eglDestroySurface(g_state.egl_dpy, g_state.egl_surf);
    eglTerminate(g_state.egl_dpy);
  } else if (g_state.x_dpy) {
    glXMakeContextCurrent(g_state.x_dpy, None, None, nullptr);
    if (g_state.glx_ctx) glXDestroyContext(g_state.x_dpy, g_state.glx_ctx);
    if (g_state.glx_pbuf) glXDestroyPbuffer(g_state.x_dpy, g_state.glx_pbuf);
    XCloseDisplay(g_state.x_dpy);
  }
}

uintptr_t hw_get_current_framebuffer() {
  return static_cast<uintptr_t>(g_state.fbo);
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
      hw->get_current_framebuffer = hw_get_current_framebuffer;
      hw->get_proc_address = resolve_gl_proc;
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

inline bool valid_ee_ptr(uint32_t addr, uint32_t size = 4) {
  return addr >= 0x00100000U && (addr & 3U) == 0 && (addr + size) <= kEeRamSize;
}

inline uint32_t read_u32(const uint8_t* ram, uint32_t addr) {
  if (addr + 4 > kEeRamSize) return 0;
  uint32_t v = 0;
  std::memcpy(&v, ram + addr, 4);
  return v;
}

inline uint64_t read_u64(const uint8_t* ram, uint32_t addr) {
  if (addr + 8 > kEeRamSize) return 0;
  uint64_t v = 0;
  std::memcpy(&v, ram + addr, 8);
  return v;
}

inline float read_f32(const uint8_t* ram, uint32_t addr) {
  if (addr + 4 > kEeRamSize) return 0.0f;
  float v = 0.0f;
  std::memcpy(&v, ram + addr, 4);
  return v;
}

uint32_t crc32_range(const uint8_t* data, size_t len) {
  uint32_t crc = 0xffffffffU;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc >> 1) ^ (0xedb88320U & static_cast<uint32_t>(
                                            -static_cast<int32_t>(crc & 1U)));
    }
  }
  return ~crc;
}

std::string fmt_f32(float v) {
  char buf[64];
  if (!(v == v)) return "null";
  std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(v));
  return std::string(buf);
}

std::string fmt_hex32(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08x", v);
  return std::string(buf);
}

std::string fmt_hex64(uint64_t v) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "0x%016llx",
                static_cast<unsigned long long>(v));
  return std::string(buf);
}

std::vector<InputSpan> load_inputs(const std::string& path) {
  std::vector<InputSpan> spans;
  if (path.empty()) return spans;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    auto hash_pos = line.find('#');
    if (hash_pos != std::string::npos) line = line.substr(0, hash_pos);
    std::istringstream iss(line);
    uint32_t s = 0, e = 0;
    std::string mask_str;
    if (iss >> s >> e >> mask_str) {
      uint32_t m =
          static_cast<uint32_t>(std::strtoul(mask_str.c_str(), nullptr, 0));
      spans.push_back({s, e, m});
    }
  }
  return spans;
}

uint32_t mask_for_frame(const std::vector<InputSpan>& spans, uint32_t frame) {
  uint32_t mask = 0;
  for (const auto& sp : spans) {
    if (frame >= sp.start_frame && frame <= sp.end_frame) {
      mask |= sp.mask;
    }
  }
  return mask;
}

void dump_vehicle_json(std::ostream& out, const uint8_t* ram, uint32_t veh_ptr,
                       int slot) {
  if (!valid_ee_ptr(veh_ptr, 0xa00)) {
    out << "null";
    return;
  }
  uint32_t info_ptr = read_u32(ram, veh_ptr + 0x30);
  uint64_t state_flags =
      valid_ee_ptr(info_ptr, 0x10) ? read_u64(ram, info_ptr + 0x8) : 0;
  uint32_t rb_ptr = read_u32(ram, veh_ptr + 0x150);
  uint32_t xform_ptr =
      valid_ee_ptr(rb_ptr, 0x280) ? read_u32(ram, rb_ptr + 0x264) : 0;

  float x = valid_ee_ptr(xform_ptr, 0x100) ? read_f32(ram, xform_ptr + 0xf0)
                                           : read_f32(ram, veh_ptr + 0x720);
  float y = valid_ee_ptr(xform_ptr, 0x100) ? read_f32(ram, xform_ptr + 0xf4)
                                           : read_f32(ram, veh_ptr + 0x724);
  float z = valid_ee_ptr(xform_ptr, 0x100) ? read_f32(ram, xform_ptr + 0xf8)
                                           : read_f32(ram, veh_ptr + 0x728);
  float vx = read_f32(ram, veh_ptr + 0x740);
  float vy = read_f32(ram, veh_ptr + 0x744);
  float vz = read_f32(ram, veh_ptr + 0x748);
  float speed = read_f32(ram, veh_ptr + 0x9e0);
  uint32_t wreck_state = read_u32(ram, veh_ptr + 0x7f0);
  uint32_t race_flag = read_u32(ram, veh_ptr + 0x854);
  uint32_t airborne = read_u32(ram, veh_ptr + 0x908);

  uint32_t rider_ptr = read_u32(ram, veh_ptr + 0x884);
  uint32_t stunt_anim = 0xff;
  uint32_t sec_anim = 0xff;
  float stunt_time = 0.0f;
  uint32_t ragdoll = 0;
  if (valid_ee_ptr(rider_ptr, 0x500)) {
    stunt_anim = read_u32(ram, rider_ptr + 0x4e4);
    sec_anim = read_u32(ram, rider_ptr + 0x40c);
    stunt_time = read_f32(ram, rider_ptr + 0x3fc);
    uint32_t wrecker_ptr = read_u32(ram, rider_ptr + 0x24c);
    if (valid_ee_ptr(wrecker_ptr, 0xe0)) {
      ragdoll = read_u32(ram, wrecker_ptr + 0xd0);
    }
  }

  out << "{"
      << "\"slot\":" << slot << ",\"ptr\":\"" << fmt_hex32(veh_ptr) << "\""
      << ",\"x\":" << fmt_f32(x) << ",\"y\":" << fmt_f32(y)
      << ",\"z\":" << fmt_f32(z) << ",\"vx\":" << fmt_f32(vx)
      << ",\"vy\":" << fmt_f32(vy) << ",\"vz\":" << fmt_f32(vz)
      << ",\"speed\":" << fmt_f32(speed) << ",\"state_flags\":\""
      << fmt_hex64(state_flags) << "\""
      << ",\"race_flag\":" << race_flag
      << ",\"wreck_state_hp_equiv\":" << wreck_state
      << ",\"ragdoll\":" << ragdoll << ",\"airborne\":" << airborne
      << ",\"anim\":{\"stunt_id\":" << stunt_anim
      << ",\"secondary_id\":" << sec_anim
      << ",\"stunt_time\":" << fmt_f32(stunt_time) << "}"
      << "}";
}

void dump_frame_jsonl(std::ostream& out, uint32_t frame, uint32_t input_mask,
                      const uint8_t* ram) {
  bool elf_loaded = (read_u32(ram, kElfEntryInsnAddr) == kExpectedEntryWord);
  uint32_t timer_ticks = read_u32(ram, kAddrTimerTickCount);
  uint32_t game_running = read_u32(ram, kAddrGameRunning);
  uint32_t game_ptr = read_u32(ram, kAddrGamePtr);
  uint32_t impure_ptr = read_u32(ram, kAddrImpurePtr);
  uint64_t rng_state =
      valid_ee_ptr(impure_ptr, 0xb0) ? read_u64(ram, impure_ptr + 0xa8) : 0;

  uint32_t paused = 0;
  float frame_dt = 0.0f;
  uint32_t event_ptr = 0;
  uint32_t racers_ptr = 0;
  int32_t racer_count = 0;
  uint32_t cam_ptr = 0;

  if (valid_ee_ptr(game_ptr, 0x300)) {
    paused = read_u32(ram, game_ptr + 0x120);
    frame_dt = read_f32(ram, game_ptr + 0x258);
    event_ptr = read_u32(ram, game_ptr + 0x29c);
  }
  if (valid_ee_ptr(event_ptr, 0xd0)) {
    racers_ptr = read_u32(ram, event_ptr + 0x40);
    uint32_t cam_mgr = read_u32(ram, event_ptr + 0xc0);
    if (valid_ee_ptr(cam_mgr, 0x2c0)) {
      uint32_t cam_ctrl = read_u32(ram, cam_mgr + 0x2b0);
      if (valid_ee_ptr(cam_ctrl, 0x70)) {
        cam_ptr = read_u32(ram, cam_ctrl + 0x60);
      }
    }
  }

  uint32_t veh_arr_ptr = 0;
  if (valid_ee_ptr(racers_ptr, 0xb0)) {
    veh_arr_ptr = read_u32(ram, racers_ptr + 0x34);
    racer_count = static_cast<int32_t>(read_u32(ram, racers_ptr + 0x88));
    if (racer_count < 0 || racer_count > 16) racer_count = 0;
  }

  uint32_t bss_crc =
      crc32_range(ram + kDataBssStart, kDataBssEnd - kDataBssStart);
  uint32_t ram_crc = crc32_range(ram, kEeRamSize);

  out << "{"
      << "\"frame\":" << frame
      << ",\"elf_loaded\":" << (elf_loaded ? "true" : "false")
      << ",\"input_mask\":\"" << fmt_hex32(input_mask) << "\""
      << ",\"timer_ticks\":" << timer_ticks << ",\"rng_state\":\""
      << fmt_hex64(rng_state) << "\""
      << ",\"game\":{\"ptr\":\"" << fmt_hex32(game_ptr) << "\""
      << ",\"running\":" << game_running << ",\"paused\":" << paused
      << ",\"frame_dt\":" << fmt_f32(frame_dt) << ",\"event_ptr\":\""
      << fmt_hex32(event_ptr) << "\""
      << ",\"racers_ptr\":\"" << fmt_hex32(racers_ptr) << "\""
      << ",\"racer_count\":" << racer_count << "}";

  if (valid_ee_ptr(cam_ptr, 0x260)) {
    out << ",\"camera\":{\"ptr\":\"" << fmt_hex32(cam_ptr) << "\""
        << ",\"x\":" << fmt_f32(read_f32(ram, cam_ptr + 0x180))
        << ",\"y\":" << fmt_f32(read_f32(ram, cam_ptr + 0x184))
        << ",\"z\":" << fmt_f32(read_f32(ram, cam_ptr + 0x188))
        << ",\"speed\":" << fmt_f32(read_f32(ram, cam_ptr + 0x250)) << "}";
  } else {
    out << ",\"camera\":null";
  }

  out << ",\"player\":";
  if (racer_count >= 1 && valid_ee_ptr(veh_arr_ptr, 4)) {
    dump_vehicle_json(out, ram, read_u32(ram, veh_arr_ptr), 0);
  } else {
    out << "null";
  }

  out << ",\"opponents\":[";
  bool first_opp = true;
  if (racer_count > 1 &&
      valid_ee_ptr(veh_arr_ptr, static_cast<uint32_t>(racer_count * 4))) {
    for (int i = 1; i < racer_count; ++i) {
      if (!first_opp) out << ",";
      first_opp = false;
      dump_vehicle_json(
          out, ram, read_u32(ram, veh_arr_ptr + static_cast<uint32_t>(i * 4)),
          i);
    }
  }
  out << "]"
      << ",\"data_bss_crc32\":\"" << fmt_hex32(bss_crc) << "\""
      << ",\"ram_crc32\":\"" << fmt_hex32(ram_crc) << "\""
      << "}\n";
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
    if (!init_glx_context(maj, min) && !init_egl_context(maj, min)) {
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
    shutdown_gl_context();
    dlclose(lib);
    return 1;
  }

  std::vector<InputSpan> inputs = load_inputs(inputs_path);
  for (uint32_t frame = 0; frame < frames; ++frame) {
    g_state.current_input_mask = mask_for_frame(inputs, frame);
    p_run();
    const uint8_t* ram =
        static_cast<const uint8_t*>(p_get_mem_data(RETRO_MEMORY_SYSTEM_RAM));
    size_t ram_size = p_get_mem_size(RETRO_MEMORY_SYSTEM_RAM);
    if (!ram || ram_size < kEeRamSize) {
      std::fprintf(
          stderr,
          "Invalid RETRO_MEMORY_SYSTEM_RAM (%p, %zu bytes) at frame %u\n",
          static_cast<const void*>(ram), ram_size, frame);
      return 1;
    }
    dump_frame_jsonl(out, frame, g_state.current_input_mask, ram);
  }
  out.flush();

  if (g_state.hw_render_requested && g_state.hw_render.context_destroy) {
    g_state.hw_render.context_destroy();
  }
  p_unload_game();
  p_deinit();
  shutdown_gl_context();
  dlclose(lib);

  std::fprintf(stderr, "Oracle completed %u frames -> %s\n", frames,
               out_path.c_str());
  return 0;
}
