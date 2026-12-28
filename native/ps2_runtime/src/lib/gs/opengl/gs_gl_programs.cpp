#include "gs_gl_programs.h"

#include <iostream>
#include <string>
#include <vector>

#include "gs_gl_shaders.h"

namespace ps2_gs_gl {

namespace {

std::string buildInterlockPreamble(InterlockMode mode) {
  switch (mode) {
    case InterlockMode::Arb:
      return "#version 420 core\n"
             "#extension GL_ARB_fragment_shader_interlock : require\n"
             "layout(pixel_interlock_ordered) in;\n"
             "#define GS_BEGIN_INTERLOCK() beginInvocationInterlockARB()\n"
             "#define GS_END_INTERLOCK() endInvocationInterlockARB()\n";
    case InterlockMode::Nv:
      return "#version 420 core\n"
             "#extension GL_NV_fragment_shader_interlock : require\n"
             "layout(pixel_interlock_ordered) in;\n"
             "#define GS_BEGIN_INTERLOCK() beginInvocationInterlockNV()\n"
             "#define GS_END_INTERLOCK() endInvocationInterlockNV()\n";
    case InterlockMode::Intel:
      return "#version 420 core\n"
             "#extension GL_INTEL_fragment_shader_ordering : require\n"
             "#define GS_BEGIN_INTERLOCK() beginFragmentShaderOrderingINTEL()\n"
             "#define GS_END_INTERLOCK()\n";
    case InterlockMode::Disabled:
    default:
      return "#version 420 core\n"
             "#define GS_BEGIN_INTERLOCK()\n"
             "#define GS_END_INTERLOCK()\n";
  }
}

std::string wrapFrag(const char* body) {
  return std::string("#version 420 core\n") + shaders::kVramCommon + "\n" +
         body;
}

}  // namespace

GLuint GlPrograms::compileShader(const GlProcs& gl, GLenum type,
                                 const std::string& source) {
  GLuint sh = gl.CreateShader(type);
  if (sh == 0u) return 0u;
  const char* ptr = source.c_str();
  gl.ShaderSource(sh, 1, &ptr, nullptr);
  gl.CompileShader(sh);
  GLint ok = 0;
  gl.GetShaderiv(sh, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    GLint len = 0;
    gl.GetShaderiv(sh, GL_INFO_LOG_LENGTH, &len);
    std::vector<char> log(static_cast<size_t>(std::max(len, 1)), '\0');
    if (len > 1) gl.GetShaderInfoLog(sh, len, nullptr, log.data());
    std::cerr << "[GS-GL] shader compile error: " << log.data() << std::endl;
    gl.DeleteShader(sh);
    return 0u;
  }
  return sh;
}

bool GlPrograms::buildProgram(const GlProcs& gl, const std::string& vertSrc,
                              const std::string& fragSrc, GlProgram& outProg) {
  GLuint vs = compileShader(gl, GL_VERTEX_SHADER, vertSrc);
  GLuint fs = compileShader(gl, GL_FRAGMENT_SHADER, fragSrc);
  if (vs == 0u || fs == 0u) {
    if (vs) gl.DeleteShader(vs);
    if (fs) gl.DeleteShader(fs);
    return false;
  }
  GLuint prog = gl.CreateProgram();
  gl.AttachShader(prog, vs);
  gl.AttachShader(prog, fs);
  gl.LinkProgram(prog);
  gl.DeleteShader(vs);
  gl.DeleteShader(fs);

  GLint ok = 0;
  gl.GetProgramiv(prog, GL_LINK_STATUS, &ok);
  if (!ok) {
    GLint len = 0;
    gl.GetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
    std::vector<char> log(static_cast<size_t>(std::max(len, 1)), '\0');
    if (len > 1) gl.GetProgramInfoLog(prog, len, nullptr, log.data());
    std::cerr << "[GS-GL] program link error: " << log.data() << std::endl;
    gl.DeleteProgram(prog);
    return false;
  }
  outProg.id = prog;
  outProg.uParams = gl.GetUniformLocation(prog, "u_p");
  outProg.uInvRenderSize = gl.GetUniformLocation(prog, "u_invRenderSize");
  return true;
}

bool GlPrograms::initialize(const GlContext& ctx) {
  const GlProcs& gl = ctx.gl();
  const std::string rasterFrag = buildInterlockPreamble(ctx.interlockMode()) +
                                 shaders::kVramCommon + "\n" +
                                 shaders::kRasterFragBody;
  if (!buildProgram(gl, shaders::kRasterVert, rasterFrag, m_raster)) {
    return false;
  }
  if (!buildProgram(gl, shaders::kQuadVert, wrapFrag(shaders::kUploadFragBody),
                    m_upload)) {
    return false;
  }
  if (!buildProgram(gl, shaders::kQuadVert,
                    wrapFrag(shaders::kClutLoadFragBody), m_clutLoad)) {
    return false;
  }
  if (!buildProgram(gl, shaders::kQuadVert, wrapFrag(shaders::kBlitL2LFragBody),
                    m_blitL2L)) {
    return false;
  }
  if (!buildProgram(gl, shaders::kQuadVert, wrapFrag(shaders::kClearFragBody),
                    m_clear)) {
    return false;
  }
  if (!buildProgram(gl, shaders::kQuadVert, wrapFrag(shaders::kPresentFragBody),
                    m_present)) {
    return false;
  }
  if (!buildProgram(gl, shaders::kQuadVert,
                    wrapFrag(shaders::kReadbackL2HFragBody), m_readbackL2H)) {
    return false;
  }
  return true;
}

void GlPrograms::shutdown(const GlProcs& gl) {
  auto del = [&](GlProgram& p) {
    if (p.id != 0u) {
      gl.DeleteProgram(p.id);
      p.id = 0u;
    }
  };
  del(m_readbackL2H);
  del(m_present);
  del(m_clear);
  del(m_blitL2L);
  del(m_clutLoad);
  del(m_upload);
  del(m_raster);
}

}  // namespace ps2_gs_gl
