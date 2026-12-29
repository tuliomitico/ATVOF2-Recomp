#pragma once

#include <GL/gl.h>
#include <GL/glext.h>

#include <cstdint>
#include <string>

namespace ps2_gs_gl {

enum class InterlockMode : uint8_t {
  Disabled = 0,
  Arb,
  Nv,
  Intel,
};

// OpenGL 4.3 Core function table loaded directly from EGL/GLX so this headless
// context stays completely decoupled from raylib's GLAD/GLFW context.
struct GlProcs {
  PFNGLGENBUFFERSPROC GenBuffers = nullptr;
  PFNGLDELETEBUFFERSPROC DeleteBuffers = nullptr;
  PFNGLBINDBUFFERPROC BindBuffer = nullptr;
  PFNGLBINDBUFFERBASEPROC BindBufferBase = nullptr;
  PFNGLBINDBUFFERRANGEPROC BindBufferRange = nullptr;
  PFNGLBUFFERDATAPROC BufferData = nullptr;
  PFNGLBUFFERSUBDATAPROC BufferSubData = nullptr;
  PFNGLGETBUFFERSUBDATAPROC GetBufferSubData = nullptr;
  PFNGLCOPYBUFFERSUBDATAPROC CopyBufferSubData = nullptr;
  PFNGLMAPBUFFERRANGEPROC MapBufferRange = nullptr;
  PFNGLUNMAPBUFFERPROC UnmapBuffer = nullptr;

  PFNGLGENVERTEXARRAYSPROC GenVertexArrays = nullptr;
  PFNGLDELETEVERTEXARRAYSPROC DeleteVertexArrays = nullptr;
  PFNGLBINDVERTEXARRAYPROC BindVertexArray = nullptr;
  PFNGLENABLEVERTEXATTRIBARRAYPROC EnableVertexAttribArray = nullptr;
  PFNGLVERTEXATTRIBPOINTERPROC VertexAttribPointer = nullptr;
  PFNGLVERTEXATTRIBIPOINTERPROC VertexAttribIPointer = nullptr;

  PFNGLMEMORYBARRIERPROC MemoryBarrier = nullptr;
  PFNGLDISPATCHCOMPUTEPROC DispatchCompute = nullptr;

  PFNGLGENFRAMEBUFFERSPROC GenFramebuffers = nullptr;
  PFNGLDELETEFRAMEBUFFERSPROC DeleteFramebuffers = nullptr;
  PFNGLBINDFRAMEBUFFERPROC BindFramebuffer = nullptr;
  PFNGLFRAMEBUFFERPARAMETERIPROC FramebufferParameteri = nullptr;
  PFNGLGENRENDERBUFFERSPROC GenRenderbuffers = nullptr;
  PFNGLDELETERENDERBUFFERSPROC DeleteRenderbuffers = nullptr;
  PFNGLBINDRENDERBUFFERPROC BindRenderbuffer = nullptr;
  PFNGLRENDERBUFFERSTORAGEPROC RenderbufferStorage = nullptr;
  PFNGLFRAMEBUFFERRENDERBUFFERPROC FramebufferRenderbuffer = nullptr;
  PFNGLCHECKFRAMEBUFFERSTATUSPROC CheckFramebufferStatus = nullptr;

  PFNGLCREATESHADERPROC CreateShader = nullptr;
  PFNGLDELETESHADERPROC DeleteShader = nullptr;
  PFNGLSHADERSOURCEPROC ShaderSource = nullptr;
  PFNGLCOMPILESHADERPROC CompileShader = nullptr;
  PFNGLGETSHADERIVPROC GetShaderiv = nullptr;
  PFNGLGETSHADERINFOLOGPROC GetShaderInfoLog = nullptr;
  PFNGLCREATEPROGRAMPROC CreateProgram = nullptr;
  PFNGLDELETEPROGRAMPROC DeleteProgram = nullptr;
  PFNGLATTACHSHADERPROC AttachShader = nullptr;
  PFNGLLINKPROGRAMPROC LinkProgram = nullptr;
  PFNGLGETPROGRAMIVPROC GetProgramiv = nullptr;
  PFNGLGETPROGRAMINFOLOGPROC GetProgramInfoLog = nullptr;
  PFNGLUSEPROGRAMPROC UseProgram = nullptr;
  PFNGLGETUNIFORMLOCATIONPROC GetUniformLocation = nullptr;
  PFNGLUNIFORM1IPROC Uniform1i = nullptr;
  PFNGLUNIFORM1UIPROC Uniform1ui = nullptr;
  PFNGLUNIFORM2FPROC Uniform2f = nullptr;
  PFNGLUNIFORM1UIVPROC Uniform1uiv = nullptr;

  PFNGLFENCESYNCPROC FenceSync = nullptr;
  PFNGLCLIENTWAITSYNCPROC ClientWaitSync = nullptr;
  PFNGLDELETESYNCPROC DeleteSync = nullptr;

  PFNGLGETSTRINGIPROC GetStringi = nullptr;

  // Optional GL 4.3 debug output callbacks (enabled under PS2X_PERF_LOG=1).
  PFNGLDEBUGMESSAGECALLBACKPROC DebugMessageCallback = nullptr;
  PFNGLDEBUGMESSAGECONTROLPROC DebugMessageControl = nullptr;
};

class GlContext {
 public:
  GlContext() = default;
  ~GlContext();

  GlContext(const GlContext&) = delete;
  GlContext& operator=(const GlContext&) = delete;

  // Creates an OpenGL 4.3 Core headless context and binds it to the calling
  // thread.
  bool initialize();
  // Detaches from current thread (before handing off to another thread).
  bool releaseCurrent();
  // Binds context to calling thread.
  bool makeCurrent();
  void shutdown();

  bool isReady() const { return m_ready; }
  const GlProcs& gl() const { return m_gl; }
  InterlockMode interlockMode() const { return m_interlock; }
  const char* interlockModeName() const;
  const std::string& rendererName() const { return m_rendererName; }

 private:
  bool initEgl();
  bool initGlx();
  bool loadProcs();
  bool probeCapabilities();
  void enableDebugOutputIfRequested();

  bool m_ready = false;
  bool m_useEgl = false;
  InterlockMode m_interlock = InterlockMode::Disabled;
  std::string m_rendererName;
  GlProcs m_gl{};

  // Opaque platform handles (EGLDisplay/Context/Surface or
  // Display/GLXContext/GLXPbuffer)
  void* m_eglDisplay = nullptr;
  void* m_eglContext = nullptr;
  void* m_eglSurface = nullptr;
  void* m_xDisplay = nullptr;
  void* m_glxContext = nullptr;
  uint64_t m_glxPbuffer = 0u;
};

}  // namespace ps2_gs_gl
