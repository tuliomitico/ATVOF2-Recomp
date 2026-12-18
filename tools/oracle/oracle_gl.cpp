#include "oracle_gl.hpp"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "oracle_state.hpp"

namespace oracle {

namespace {
PFNGLGENFRAMEBUFFERSPROC p_glGenFramebuffers = nullptr;
PFNGLBINDFRAMEBUFFERPROC p_glBindFramebuffer = nullptr;
PFNGLGENRENDERBUFFERSPROC p_glGenRenderbuffers = nullptr;
PFNGLBINDRENDERBUFFERPROC p_glBindRenderbuffer = nullptr;
PFNGLRENDERBUFFERSTORAGEPROC p_glRenderbufferStorage = nullptr;
PFNGLFRAMEBUFFERRENDERBUFFERPROC p_glFramebufferRenderbuffer = nullptr;
PFNGLCHECKFRAMEBUFFERSTATUSPROC p_glCheckFramebufferStatus = nullptr;
PFNGLDELETEFRAMEBUFFERSPROC p_glDeleteFramebuffers = nullptr;
PFNGLDELETERENDERBUFFERSPROC p_glDeleteRenderbuffers = nullptr;
}  // namespace

retro_proc_address_t resolve_gl_proc(const char* sym) {
  if (g_state.using_egl) {
    return reinterpret_cast<retro_proc_address_t>(eglGetProcAddress(sym));
  }
  return reinterpret_cast<retro_proc_address_t>(
      glXGetProcAddressARB(reinterpret_cast<const GLubyte*>(sym)));
}

static bool create_offscreen_fbo(unsigned w, unsigned h) {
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

}  // namespace oracle
