#include "gs_gl_context.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glx.h>
#include <GL/glxext.h>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace ps2_gs_gl {

namespace {

constexpr GLint kMinFragSsboBlocks = 3;
constexpr GLint kMinComputeSsboBlocks = 4;
constexpr GLint kMinComputeWorkGroupInvocations = 256;
constexpr GLint kMinComputeSharedBytes = 2048;  // 512 x uint32 CLUT scratch
constexpr GLint kMinSsboBindings = 8;

void* loadSymbol(bool useEgl, const char* name) {
  if (useEgl) {
    return reinterpret_cast<void*>(eglGetProcAddress(name));
  }
  return reinterpret_cast<void*>(
      glXGetProcAddressARB(reinterpret_cast<const GLubyte*>(name)));
}

bool isSoftwareRenderer(const char* renderer) {
  if (!renderer) return false;
  return std::strstr(renderer, "llvmpipe") != nullptr ||
         std::strstr(renderer, "softpipe") != nullptr ||
         std::strstr(renderer, "swrast") != nullptr ||
         std::strstr(renderer, "Software Rasterizer") != nullptr;
}

void APIENTRY glDebugCallback(GLenum /*source*/, GLenum type, GLuint id,
                              GLenum severity, GLsizei /*length*/,
                              const GLchar* message,
                              const void* /*userParam*/) {
  if (severity == GL_DEBUG_SEVERITY_NOTIFICATION) return;
  std::cerr << "[GS-GL:dbg] type=0x" << std::hex << type << " id=" << std::dec
            << id << " sev=0x" << std::hex << severity << std::dec << " "
            << (message ? message : "") << std::endl;
}

}  // namespace

GlContext::~GlContext() { shutdown(); }

const char* GlContext::interlockModeName() const {
  switch (m_interlock) {
    case InterlockMode::Arb:
      return "ARB_fragment_shader_interlock";
    case InterlockMode::Nv:
      return "NV_fragment_shader_interlock";
    case InterlockMode::Intel:
      return "INTEL_fragment_shader_ordering";
    case InterlockMode::Disabled:
    default:
      return "disabled (atomic fallback)";
  }
}

bool GlContext::initialize() {
  if (m_ready) return true;
  if (!initEgl() && !initGlx()) {
    shutdown();
    return false;
  }
  if (!loadProcs() || !probeCapabilities()) {
    shutdown();
    return false;
  }
  enableDebugOutputIfRequested();
  m_ready = true;
  return true;
}

bool GlContext::initEgl() {
  auto tryDisplay = [&](EGLDisplay dpy) -> bool {
    if (dpy == EGL_NO_DISPLAY) return false;
    EGLint major = 0, minor = 0;
    if (!eglInitialize(dpy, &major, &minor)) return false;
    if (!eglBindAPI(EGL_OPENGL_API)) {
      eglTerminate(dpy);
      return false;
    }

    const EGLint cfgAttribs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_NONE,
    };
    EGLConfig cfg = nullptr;
    EGLint numCfg = 0;
    bool hasPbuffer =
        eglChooseConfig(dpy, cfgAttribs, &cfg, 1, &numCfg) && numCfg > 0;

    EGLSurface surf = EGL_NO_SURFACE;
    if (hasPbuffer) {
      const EGLint pbufAttribs[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
      surf = eglCreatePbufferSurface(dpy, cfg, pbufAttribs);
    }

    const EGLint ctxAttribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 4,
        EGL_CONTEXT_MINOR_VERSION, 3,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_NONE,
    };
    EGLContext ctx =
        eglCreateContext(dpy, hasPbuffer ? cfg : EGL_NO_CONFIG_KHR,
                         EGL_NO_CONTEXT, ctxAttribs);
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

    const auto* rend =
        reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    if (isSoftwareRenderer(rend)) {
      eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
      eglDestroyContext(dpy, ctx);
      if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
      eglTerminate(dpy);
      return false;
    }

    m_eglDisplay = dpy;
    m_eglContext = ctx;
    m_eglSurface = surf;
    m_useEgl = true;
    return true;
  };

  // Prefer hardware EGL devices (NVIDIA/AMD/Intel); reject software rasterizers.
  auto queryDevices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(
      eglGetProcAddress("eglQueryDevicesEXT"));
  auto getPlatformDisplay = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
      eglGetProcAddress("eglGetPlatformDisplayEXT"));
  if (queryDevices && getPlatformDisplay) {
    EGLint numDevs = 0;
    if (queryDevices(0, nullptr, &numDevs) && numDevs > 0) {
      std::vector<EGLDeviceEXT> devs(static_cast<size_t>(numDevs));
      if (queryDevices(numDevs, devs.data(), &numDevs)) {
        for (int i = 0; i < numDevs; ++i) {
          EGLDisplay dpy =
              getPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, devs[i], nullptr);
          if (tryDisplay(dpy)) return true;
        }
      }
    }
  }

  return tryDisplay(eglGetDisplay(EGL_DEFAULT_DISPLAY));
}

bool GlContext::initGlx() {
  Display* dpy = XOpenDisplay(nullptr);
  if (!dpy) return false;

  const int fbAttribs[] = {
      GLX_DRAWABLE_TYPE, GLX_PBUFFER_BIT,
      GLX_RENDER_TYPE, GLX_RGBA_BIT,
      GLX_RED_SIZE, 8,
      GLX_GREEN_SIZE, 8,
      GLX_BLUE_SIZE, 8,
      None,
  };
  int count = 0;
  GLXFBConfig* fbc =
      glXChooseFBConfig(dpy, DefaultScreen(dpy), fbAttribs, &count);
  if (!fbc || count == 0) {
    if (fbc) XFree(fbc);
    XCloseDisplay(dpy);
    return false;
  }

  auto createCtxAttribs = reinterpret_cast<PFNGLXCREATECONTEXTATTRIBSARBPROC>(
      glXGetProcAddressARB(
          reinterpret_cast<const GLubyte*>("glXCreateContextAttribsARB")));
  if (!createCtxAttribs) {
    XFree(fbc);
    XCloseDisplay(dpy);
    return false;
  }

  const int pbufAttribs[] = {GLX_PBUFFER_WIDTH, 16, GLX_PBUFFER_HEIGHT, 16,
                             None};
  GLXPbuffer pbuf = glXCreatePbuffer(dpy, fbc[0], pbufAttribs);
  const int ctxAttribs[] = {
      GLX_CONTEXT_MAJOR_VERSION_ARB, 4,
      GLX_CONTEXT_MINOR_VERSION_ARB, 3,
      GLX_CONTEXT_PROFILE_MASK_ARB, GLX_CONTEXT_CORE_PROFILE_BIT_ARB,
      None,
  };
  GLXContext ctx = createCtxAttribs(dpy, fbc[0], nullptr, True, ctxAttribs);
  XFree(fbc);
  if (!pbuf || !ctx || !glXMakeContextCurrent(dpy, pbuf, pbuf, ctx)) {
    if (ctx) glXDestroyContext(dpy, ctx);
    if (pbuf) glXDestroyPbuffer(dpy, pbuf);
    XCloseDisplay(dpy);
    return false;
  }

  const auto* rend = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
  if (isSoftwareRenderer(rend)) {
    glXMakeContextCurrent(dpy, None, None, nullptr);
    glXDestroyContext(dpy, ctx);
    glXDestroyPbuffer(dpy, pbuf);
    XCloseDisplay(dpy);
    return false;
  }

  m_xDisplay = dpy;
  m_glxContext = ctx;
  m_glxPbuffer = static_cast<uint64_t>(pbuf);
  m_useEgl = false;
  return true;
}

bool GlContext::loadProcs() {
#define LOAD_GL(field, name)                                               \
  m_gl.field = reinterpret_cast<decltype(m_gl.field)>(                     \
      loadSymbol(m_useEgl, name));                                         \
  if (!m_gl.field) return false

  LOAD_GL(GenBuffers, "glGenBuffers");
  LOAD_GL(DeleteBuffers, "glDeleteBuffers");
  LOAD_GL(BindBuffer, "glBindBuffer");
  LOAD_GL(BindBufferBase, "glBindBufferBase");
  LOAD_GL(BindBufferRange, "glBindBufferRange");
  LOAD_GL(BufferData, "glBufferData");
  LOAD_GL(BufferSubData, "glBufferSubData");
  LOAD_GL(GetBufferSubData, "glGetBufferSubData");
  LOAD_GL(CopyBufferSubData, "glCopyBufferSubData");
  LOAD_GL(MapBufferRange, "glMapBufferRange");
  LOAD_GL(UnmapBuffer, "glUnmapBuffer");

  LOAD_GL(GenVertexArrays, "glGenVertexArrays");
  LOAD_GL(DeleteVertexArrays, "glDeleteVertexArrays");
  LOAD_GL(BindVertexArray, "glBindVertexArray");
  LOAD_GL(EnableVertexAttribArray, "glEnableVertexAttribArray");
  LOAD_GL(VertexAttribPointer, "glVertexAttribPointer");
  LOAD_GL(VertexAttribIPointer, "glVertexAttribIPointer");

  LOAD_GL(MemoryBarrier, "glMemoryBarrier");
  LOAD_GL(DispatchCompute, "glDispatchCompute");

  LOAD_GL(GenFramebuffers, "glGenFramebuffers");
  LOAD_GL(DeleteFramebuffers, "glDeleteFramebuffers");
  LOAD_GL(BindFramebuffer, "glBindFramebuffer");
  LOAD_GL(FramebufferParameteri, "glFramebufferParameteri");
  LOAD_GL(GenRenderbuffers, "glGenRenderbuffers");
  LOAD_GL(DeleteRenderbuffers, "glDeleteRenderbuffers");
  LOAD_GL(BindRenderbuffer, "glBindRenderbuffer");
  LOAD_GL(RenderbufferStorage, "glRenderbufferStorage");
  LOAD_GL(FramebufferRenderbuffer, "glFramebufferRenderbuffer");
  LOAD_GL(CheckFramebufferStatus, "glCheckFramebufferStatus");

  LOAD_GL(CreateShader, "glCreateShader");
  LOAD_GL(DeleteShader, "glDeleteShader");
  LOAD_GL(ShaderSource, "glShaderSource");
  LOAD_GL(CompileShader, "glCompileShader");
  LOAD_GL(GetShaderiv, "glGetShaderiv");
  LOAD_GL(GetShaderInfoLog, "glGetShaderInfoLog");
  LOAD_GL(CreateProgram, "glCreateProgram");
  LOAD_GL(DeleteProgram, "glDeleteProgram");
  LOAD_GL(AttachShader, "glAttachShader");
  LOAD_GL(LinkProgram, "glLinkProgram");
  LOAD_GL(GetProgramiv, "glGetProgramiv");
  LOAD_GL(GetProgramInfoLog, "glGetProgramInfoLog");
  LOAD_GL(UseProgram, "glUseProgram");
  LOAD_GL(GetUniformLocation, "glGetUniformLocation");
  LOAD_GL(Uniform1i, "glUniform1i");
  LOAD_GL(Uniform1ui, "glUniform1ui");
  LOAD_GL(Uniform2f, "glUniform2f");
  LOAD_GL(Uniform1uiv, "glUniform1uiv");

  LOAD_GL(FenceSync, "glFenceSync");
  LOAD_GL(ClientWaitSync, "glClientWaitSync");
  LOAD_GL(DeleteSync, "glDeleteSync");

  LOAD_GL(GetStringi, "glGetStringi");
#undef LOAD_GL

  // Optional debug procs (do not fail if driver omits them).
  m_gl.DebugMessageCallback =
      reinterpret_cast<PFNGLDEBUGMESSAGECALLBACKPROC>(
          loadSymbol(m_useEgl, "glDebugMessageCallback"));
  m_gl.DebugMessageControl =
      reinterpret_cast<PFNGLDEBUGMESSAGECONTROLPROC>(
          loadSymbol(m_useEgl, "glDebugMessageControl"));
  return true;
}

bool GlContext::probeCapabilities() {
  GLint major = 0, minor = 0;
  glGetIntegerv(GL_MAJOR_VERSION, &major);
  glGetIntegerv(GL_MINOR_VERSION, &minor);
  if (major < 4 || (major == 4 && minor < 3)) return false;

  GLint maxFragSsbo = 0;
  glGetIntegerv(GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS, &maxFragSsbo);
  if (maxFragSsbo < kMinFragSsboBlocks) return false;

  GLint maxCompSsbo = 0;
  glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &maxCompSsbo);
  if (maxCompSsbo < kMinComputeSsboBlocks) return false;

  GLint maxBindings = 0;
  glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &maxBindings);
  if (maxBindings < kMinSsboBindings) return false;

  GLint maxInvocations = 0;
  glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &maxInvocations);
  if (maxInvocations < kMinComputeWorkGroupInvocations) return false;

  GLint maxShared = 0;
  glGetIntegerv(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE, &maxShared);
  if (maxShared < kMinComputeSharedBytes) return false;

  if (const auto* rend =
          reinterpret_cast<const char*>(glGetString(GL_RENDERER))) {
    m_rendererName = rend;
  }

  bool hasArb = false, hasNv = false, hasIntel = false;
  GLint numExts = 0;
  glGetIntegerv(GL_NUM_EXTENSIONS, &numExts);
  for (GLint i = 0; i < numExts; ++i) {
    const auto* ext =
        reinterpret_cast<const char*>(m_gl.GetStringi(GL_EXTENSIONS, i));
    if (!ext) continue;
    if (std::strcmp(ext, "GL_ARB_fragment_shader_interlock") == 0)
      hasArb = true;
    else if (std::strcmp(ext, "GL_NV_fragment_shader_interlock") == 0)
      hasNv = true;
    else if (std::strcmp(ext, "GL_INTEL_fragment_shader_ordering") == 0)
      hasIntel = true;
  }
  if (hasArb)
    m_interlock = InterlockMode::Arb;
  else if (hasNv)
    m_interlock = InterlockMode::Nv;
  else if (hasIntel)
    m_interlock = InterlockMode::Intel;
  else
    m_interlock = InterlockMode::Disabled;
  return true;
}

void GlContext::enableDebugOutputIfRequested() {
  if (!std::getenv("PS2X_GL_DEBUG")) return;
  if (!m_gl.DebugMessageCallback) return;
  glEnable(GL_DEBUG_OUTPUT);
  m_gl.DebugMessageCallback(glDebugCallback, nullptr);
  if (m_gl.DebugMessageControl) {
    m_gl.DebugMessageControl(GL_DONT_CARE, GL_DONT_CARE,
                             GL_DEBUG_SEVERITY_NOTIFICATION, 0, nullptr,
                             GL_FALSE);
  }
}

bool GlContext::releaseCurrent() {
  if (m_useEgl) {
    return m_eglDisplay &&
           eglMakeCurrent(static_cast<EGLDisplay>(m_eglDisplay), EGL_NO_SURFACE,
                          EGL_NO_SURFACE, EGL_NO_CONTEXT) == EGL_TRUE;
  }
  if (m_xDisplay) {
    return glXMakeContextCurrent(static_cast<Display*>(m_xDisplay), None, None,
                                 nullptr) == True;
  }
  return false;
}

bool GlContext::makeCurrent() {
  if (m_useEgl) {
    return m_eglDisplay &&
           eglMakeCurrent(static_cast<EGLDisplay>(m_eglDisplay),
                          static_cast<EGLSurface>(m_eglSurface),
                          static_cast<EGLSurface>(m_eglSurface),
                          static_cast<EGLContext>(m_eglContext)) == EGL_TRUE;
  }
  if (m_xDisplay) {
    return glXMakeContextCurrent(static_cast<Display*>(m_xDisplay),
                                 static_cast<GLXDrawable>(m_glxPbuffer),
                                 static_cast<GLXDrawable>(m_glxPbuffer),
                                 static_cast<GLXContext>(m_glxContext)) == True;
  }
  return false;
}

void GlContext::shutdown() {
  if (m_useEgl && m_eglDisplay) {
    auto dpy = static_cast<EGLDisplay>(m_eglDisplay);
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (m_eglContext) {
      eglDestroyContext(dpy, static_cast<EGLContext>(m_eglContext));
    }
    if (m_eglSurface) {
      eglDestroySurface(dpy, static_cast<EGLSurface>(m_eglSurface));
    }
    eglTerminate(dpy);
    m_eglDisplay = nullptr;
    m_eglContext = nullptr;
    m_eglSurface = nullptr;
  }
  if (m_xDisplay) {
    auto* dpy = static_cast<Display*>(m_xDisplay);
    glXMakeContextCurrent(dpy, None, None, nullptr);
    if (m_glxContext) {
      glXDestroyContext(dpy, static_cast<GLXContext>(m_glxContext));
    }
    if (m_glxPbuffer) {
      glXDestroyPbuffer(dpy, static_cast<GLXPbuffer>(m_glxPbuffer));
    }
    XCloseDisplay(dpy);
    m_xDisplay = nullptr;
    m_glxContext = nullptr;
    m_glxPbuffer = 0u;
  }
  m_ready = false;
}

}  // namespace ps2_gs_gl
