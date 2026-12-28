#pragma once

#include <memory>

class GSRasterBackend;
struct GSRegisters;

// Creates the optimized GS CPU rasterizer backend with chunked staging,
// page-bitmask lazy TEXFLUSH, scanline-hoisted uploads, and optional async worker thread.
std::unique_ptr<GSRasterBackend> createFastAsyncGSBackend(const GSRegisters *displayRegs,
                                                          bool async);
