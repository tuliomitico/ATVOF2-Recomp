// Shared mutable state of the libretro oracle host (paths, GL handles, input).
#pragma once

#include <EGL/egl.h>
#include <GL/gl.h>
#include <GL/glx.h>
#include <X11/Xlib.h>

#include <cstdint>
#include <string>

#include "libretro_minimal.h"

namespace oracle {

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

extern OracleState g_state;

}  // namespace oracle
