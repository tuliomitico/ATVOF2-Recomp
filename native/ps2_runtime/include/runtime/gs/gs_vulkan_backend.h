#pragma once

#include <memory>

class GSRasterBackend;
struct GSRegisters;

// Creates a Vulkan GPU-accelerated GSRasterBackend backed by a unified 4 MiB
// SSBO VRAM and VK_EXT_fragment_shader_interlock. Returns nullptr if Vulkan 1.3
// or pixel interlock is unavailable on this host so callers can fall back cleanly.
std::unique_ptr<GSRasterBackend> createVulkanGSBackend(
    const GSRegisters* displayRegs);
