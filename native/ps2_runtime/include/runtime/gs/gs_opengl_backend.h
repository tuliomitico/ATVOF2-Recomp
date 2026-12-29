#pragma once

#include <memory>

class GSRasterBackend;
struct GSRegisters;

// Creates an OpenGL 4.3 Core GPU-accelerated GSRasterBackend backed by a
// unified 4 MiB SSBO VRAM, compute shaders (including batched shared-memory CLUT
// loads), and an attachmentless 2048x2048 FBO. Uses GL_ARB/NV/INTEL fragment
// shader interlock when available, falling back to pure OpenGL 4.3 Core atomic
// writes otherwise. Returns nullptr if OpenGL 4.3 hardware headless context
// creation fails.
std::unique_ptr<GSRasterBackend> createOpenGLGSBackend(
    const GSRegisters* displayRegs);
