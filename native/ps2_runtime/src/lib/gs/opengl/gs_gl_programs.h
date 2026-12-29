#pragma once

#include <GL/gl.h>

#include <string>

#include "gs_gl_context.h"

namespace ps2_gs_gl {

struct GlProgram {
  GLuint id = 0u;
  GLint uParams = -1;
  GLint uInvRenderSize = -1;
};

class GlPrograms {
 public:
  GlPrograms() = default;
  ~GlPrograms() = default;

  bool initialize(const GlContext& ctx);
  void shutdown(const GlProcs& gl);

  const GlProgram& raster() const { return m_raster; }
  const GlProgram& upload() const { return m_upload; }
  const GlProgram& clutLoad() const { return m_clutLoad; }
  const GlProgram& blitL2L() const { return m_blitL2L; }
  const GlProgram& clear() const { return m_clear; }
  const GlProgram& present() const { return m_present; }
  const GlProgram& readbackL2H() const { return m_readbackL2H; }

 private:
  GLuint compileShader(const GlProcs& gl, GLenum type,
                       const std::string& source);
  bool buildGraphicsProgram(const GlProcs& gl, const std::string& vertSrc,
                            const std::string& fragSrc, GlProgram& outProg);
  bool buildComputeProgram(const GlProcs& gl, const char* header,
                           const char* body, GlProgram& outProg);

  GlProgram m_raster{};
  GlProgram m_upload{};
  GlProgram m_clutLoad{};
  GlProgram m_blitL2L{};
  GlProgram m_clear{};
  GlProgram m_present{};
  GlProgram m_readbackL2H{};
};

}  // namespace ps2_gs_gl
