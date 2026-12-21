#include <cstdint>

#include "ps2_runtime.h"
#include "runtime/ps2_memory.h"

// Standalone dense function table for unit-test binaries that link ps2_runtime
// without atv2_generated.
extern const uint32_t g_ps2RecompiledFunctionTableBase = 0x00000000u;
extern const uint32_t g_ps2RecompiledFunctionTableEnd = PS2_RAM_SIZE;
extern const uint32_t g_ps2RecompiledFunctionTableSlotCount =
    (g_ps2RecompiledFunctionTableEnd - g_ps2RecompiledFunctionTableBase) >> 2;

PS2Runtime::RecompiledFunction
    g_ps2RecompiledFunctionTable[g_ps2RecompiledFunctionTableSlotCount] = {};
