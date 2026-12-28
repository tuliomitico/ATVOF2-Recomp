#pragma once

#include <memory>

class GSRasterBackend;
struct GSRegisters;

// Creates an OpenGL 4.2 Core GPU-accelerated GSRasterBackend backed by a
// unified 4 MiB GL_TEXTURE_BUFFER (r32ui imageBuffer) VRAM. Uses
// GL_ARB/NV/INTEL fragment shader interlock when available, falling back to
// pure OpenGL 4.2 Core atomic writes otherwise. Returns nullptr if OpenGL 4.2
// headless context creation fails.
std::unique_ptr<GSRasterBackend> createOpenGLGSBackend(
    const GSRegisters* displayRegs);
