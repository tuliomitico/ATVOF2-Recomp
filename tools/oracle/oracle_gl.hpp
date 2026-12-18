// Headless OpenGL context (GLX preferred, EGL fallback) for the libretro core.
#pragma once

#include <cstdint>

#include "libretro_minimal.h"

namespace oracle {

retro_proc_address_t resolve_gl_proc(const char* sym);
bool init_egl_context(unsigned major, unsigned minor);
bool init_glx_context(unsigned major, unsigned minor);
void shutdown_gl_context();
uintptr_t hw_get_current_framebuffer();

}  // namespace oracle
