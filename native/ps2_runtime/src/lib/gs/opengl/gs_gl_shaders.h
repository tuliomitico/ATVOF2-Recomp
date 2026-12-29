#pragma once

namespace ps2_gs_gl::shaders {

// Shared PS2 GS VRAM swizzle (zero-LUT pure bit-op formulas), pixel storage,
// CLUT, and color-conversion helpers targeting OpenGL 4.3 Core SSBOs.
// Expects binding 0: layout(std430, binding = 0) coherent buffer VramBuf { uint vram[]; };
inline constexpr const char* kVramCommon = R"GLSL(
const uint GS_PSM_CT32  = 0u;
const uint GS_PSM_CT24  = 1u;
const uint GS_PSM_CT16  = 2u;
const uint GS_PSM_CT16S = 10u;
const uint GS_PSM_T8    = 19u;
const uint GS_PSM_T4    = 20u;
const uint GS_PSM_T8H   = 27u;
const uint GS_PSM_T4HL  = 36u;
const uint GS_PSM_T4HH  = 44u;
const uint GS_PSM_Z32   = 48u;
const uint GS_PSM_Z24   = 49u;
const uint GS_PSM_Z16   = 50u;
const uint GS_PSM_Z16S  = 58u;

uint blockC32(uint bx, uint by) {
    return (bx & 1u) | ((by & 1u) << 1u) | ((bx & 2u) << 1u) |
           ((by & 2u) << 2u) | ((bx & 4u) << 2u);
}

uint blockC16(uint bx, uint by) {
    return (by & 1u) | ((bx & 1u) << 1u) | ((by & 2u) << 1u) |
           ((bx & 2u) << 2u) | ((by & 4u) << 2u);
}

uint blockC16S(uint bx, uint by) {
    return (by & 1u) | ((bx & 1u) << 1u) | (by & 4u) |
           ((by & 2u) << 2u) | ((bx & 2u) << 3u);
}

uint colC32(uint cx, uint cy) {
    return (cx & 1u) | ((cy & 1u) << 1u) | ((cx & 6u) << 1u) | ((cy & 6u) << 3u);
}

uint colC16(uint cx, uint cy) {
    return ((cx & 8u) >> 3u) | ((cx & 1u) << 1u) | ((cy & 1u) << 2u) | ((cx & 6u) << 2u);
}

uint colT8(uint cx, uint cy) {
    uint x2 = ((cx >> 2u) ^ (cy >> 1u) ^ (cy >> 2u)) & 1u;
    return ((cy & 2u) >> 1u) | ((cx & 8u) >> 2u) | ((cx & 1u) << 2u) |
           ((cy & 1u) << 3u) | ((cx & 2u) << 3u) | (x2 << 5u) | ((cy & 12u) << 4u);
}

uint colT4(uint cx, uint cy) {
    uint x2 = ((cx >> 2u) ^ (cy >> 1u) ^ (cy >> 2u)) & 1u;
    return ((cy & 2u) >> 1u) | ((cx & 8u) >> 2u) | ((cx & 16u) >> 2u) |
           ((cx & 1u) << 3u) | ((cy & 1u) << 4u) | ((cx & 2u) << 4u) |
           (x2 << 6u) | ((cy & 12u) << 5u);
}

uint addrC32(uint bp, uint bw, uint x, uint y) {
    uint page = (bp >> 5u) + (y >> 5u) * bw + (x >> 6u);
    uint blk  = (bp & 31u) + blockC32((x >> 3u) & 7u, (y >> 3u) & 3u);
    return ((page << 13u) + (blk << 8u) + (colC32(x & 7u, y & 7u) << 2u)) & 0x3FFFFCu;
}

uint addrZ32(uint bp, uint bw, uint x, uint y) {
    uint page = (bp >> 5u) + (y >> 5u) * bw + (x >> 6u);
    uint blk  = (bp & 31u) + (blockC32((x >> 3u) & 7u, (y >> 3u) & 3u) ^ 0x18u);
    return ((page << 13u) + (blk << 8u) + (colC32(x & 7u, y & 7u) << 2u)) & 0x3FFFFCu;
}

uint addr16Family(uint psm, uint bp, uint bw, uint x, uint y) {
    uint page = (bp >> 5u) + (y >> 6u) * bw + (x >> 6u);
    uint bx = (x >> 4u) & 3u;
    uint by = (y >> 3u) & 7u;
    uint blkOff = 0u;
    if (psm == GS_PSM_CT16)       blkOff = blockC16(bx, by);
    else if (psm == GS_PSM_CT16S) blkOff = blockC16S(bx, by);
    else if (psm == GS_PSM_Z16)   blkOff = blockC16(bx, by) ^ 0x18u;
    else                          blkOff = blockC16S(bx, by) ^ 0x18u;
    uint blk = (bp & 31u) + blkOff;
    uint colOff = (((y >> 1u) & 3u) << 6u) + (colC16(x & 15u, y & 1u) << 1u);
    return ((page << 13u) + (blk << 8u) + colOff) & 0x3FFFFEu;
}

uint addrT8(uint bp, uint bw, uint x, uint y) {
    uint page = (bp >> 5u) + (y >> 6u) * (bw >> 1u) + (x >> 7u);
    uint blk  = (bp & 31u) + blockC32((x >> 4u) & 7u, (y >> 4u) & 3u);
    return ((page << 13u) + (blk << 8u) + colT8(x & 15u, y & 15u)) & 0x3FFFFFu;
}

uint addrT4Nib(uint bp, uint bw, uint x, uint y) {
    uint page = (bp >> 5u) + (y >> 7u) * (bw >> 1u) + (x >> 7u);
    uint blk  = (bp & 31u) + blockC16((x >> 5u) & 3u, (y >> 4u) & 7u);
    return ((page << 14u) + (blk << 9u) + colT4(x & 31u, y & 15u)) & 0x7FFFFFu;
}

void vramWriteMaskedAtomic(uint wordIdx, uint mask, uint valueShifted) {
    uint cur = vram[wordIdx];
    for (int iter = 0; iter < 64; ++iter) {
        uint next = (cur & ~mask) | (valueShifted & mask);
        uint prev = atomicCompSwap(vram[wordIdx], cur, next);
        if (prev == cur) break;
        cur = prev;
    }
}

uint vramReadPsm(uint psm, uint bp, uint bw, uint x, uint y) {
    if (psm == GS_PSM_CT32) {
        return vram[addrC32(bp, bw, x, y) >> 2u];
    } else if (psm == GS_PSM_CT24) {
        return vram[addrC32(bp, bw, x, y) >> 2u] & 0x00FFFFFFu;
    } else if (psm == GS_PSM_Z32) {
        return vram[addrZ32(bp, bw, x, y) >> 2u];
    } else if (psm == GS_PSM_Z24) {
        return vram[addrZ32(bp, bw, x, y) >> 2u] & 0x00FFFFFFu;
    } else if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S) {
        uint ba = addr16Family(psm, bp, bw, x, y);
        uint sh = (ba & 2u) * 8u;
        return (vram[ba >> 2u] >> sh) & 0xFFFFu;
    } else if (psm == GS_PSM_T8) {
        uint ba = addrT8(bp, bw, x, y);
        uint sh = (ba & 3u) * 8u;
        return (vram[ba >> 2u] >> sh) & 0xFFu;
    } else if (psm == GS_PSM_T4) {
        uint nib = addrT4Nib(bp, bw, x, y);
        uint sh = (nib & 7u) * 4u;
        return (vram[nib >> 3u] >> sh) & 0x0Fu;
    } else if (psm == GS_PSM_T8H) {
        return (vram[addrC32(bp, bw, x, y) >> 2u] >> 24u) & 0xFFu;
    } else if (psm == GS_PSM_T4HL) {
        return (vram[addrC32(bp, bw, x, y) >> 2u] >> 24u) & 0x0Fu;
    } else if (psm == GS_PSM_T4HH) {
        return (vram[addrC32(bp, bw, x, y) >> 2u] >> 28u) & 0x0Fu;
    }
    return 0xFFFF00FFu;
}

void vramWritePsm(uint psm, uint bp, uint bw, uint x, uint y, uint val) {
    if (psm == GS_PSM_CT32) {
        vram[addrC32(bp, bw, x, y) >> 2u] = val;
    } else if (psm == GS_PSM_CT24) {
        vramWriteMaskedAtomic(addrC32(bp, bw, x, y) >> 2u, 0x00FFFFFFu, val);
    } else if (psm == GS_PSM_Z32) {
        vram[addrZ32(bp, bw, x, y) >> 2u] = val;
    } else if (psm == GS_PSM_Z24) {
        vramWriteMaskedAtomic(addrZ32(bp, bw, x, y) >> 2u, 0x00FFFFFFu, val);
    } else if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S || psm == GS_PSM_Z16 || psm == GS_PSM_Z16S) {
        uint ba = addr16Family(psm, bp, bw, x, y);
        uint sh = (ba & 2u) * 8u;
        vramWriteMaskedAtomic(ba >> 2u, 0xFFFFu << sh, (val & 0xFFFFu) << sh);
    } else if (psm == GS_PSM_T8) {
        uint ba = addrT8(bp, bw, x, y);
        uint sh = (ba & 3u) * 8u;
        vramWriteMaskedAtomic(ba >> 2u, 0xFFu << sh, (val & 0xFFu) << sh);
    } else if (psm == GS_PSM_T4) {
        uint nib = addrT4Nib(bp, bw, x, y);
        uint sh = (nib & 7u) * 4u;
        vramWriteMaskedAtomic(nib >> 3u, 0x0Fu << sh, (val & 0x0Fu) << sh);
    } else if (psm == GS_PSM_T8H) {
        vramWriteMaskedAtomic(addrC32(bp, bw, x, y) >> 2u, 0xFF000000u, (val & 0xFFu) << 24u);
    } else if (psm == GS_PSM_T4HL) {
        vramWriteMaskedAtomic(addrC32(bp, bw, x, y) >> 2u, 0x0F000000u, (val & 0x0Fu) << 24u);
    } else if (psm == GS_PSM_T4HH) {
        vramWriteMaskedAtomic(addrC32(bp, bw, x, y) >> 2u, 0xF0000000u, (val & 0x0Fu) << 28u);
    }
}

uint rgba5551ToRgba8888(uint c) {
    uint r = ((c >> 0u) & 0x1Fu) << 3u;
    uint g = ((c >> 5u) & 0x1Fu) << 3u;
    uint b = ((c >> 10u) & 0x1Fu) << 3u;
    uint a = ((c >> 15u) & 0x01u) << 7u;
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

uint rgba8888ToRgba5551(uint c) {
    uint r = ((c >> 0u) & 0xFFu) >> 3u;
    uint g = ((c >> 8u) & 0xFFu) >> 3u;
    uint b = ((c >> 16u) & 0xFFu) >> 3u;
    uint a = ((c >> 24u) & 0xFFu) >> 7u;
    return r | (g << 5u) | (b << 10u) | (a << 15u);
}

uint applyTexa(uint ta0, uint ta1, bool aem, uint psm, uint texel) {
    if (psm == GS_PSM_CT32) return texel;
    uint r = texel & 0xFFu;
    uint g = (texel >> 8u) & 0xFFu;
    uint b = (texel >> 16u) & 0xFFu;
    bool rgbZero = (r == 0u && g == 0u && b == 0u);
    uint a = (texel >> 24u) & 0xFFu;
    if (psm == GS_PSM_CT24) {
        a = (aem && rgbZero) ? 0u : ta0;
    } else if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S) {
        if ((a & 0x80u) != 0u) a = ta1;
        else a = (aem && rgbZero) ? 0u : ta0;
    }
    return (texel & 0x00FFFFFFu) | (a << 24u);
}

uint swizzleClutIndexCsm1(uint idx) {
    return (idx & ~0x18u) | ((idx & 0x08u) << 1u) | ((idx & 0x10u) >> 1u);
}
)GLSL";

inline constexpr const char* kUploadCompHeader = R"GLSL(
#version 430 core
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) coherent buffer VramBuf { uint vram[]; };
layout(std430, binding = 5) readonly buffer UploadBuf { uint uploadWords[]; };
)GLSL";

inline constexpr const char* kUploadCompBody = R"GLSL(
uniform uint u_p[10]; // dbp,dbw,dpsm,dsax,dsay,rrw,startPixel,pixelCount,srcByteOffset,srcNibbleOffset

uint readSrcByte(uint byteIdx) {
    uint w = uploadWords[byteIdx >> 2u];
    return (w >> ((byteIdx & 3u) * 8u)) & 0xFFu;
}

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= u_p[7]) return;

    uint dbp = u_p[0], dbw = u_p[1], dpsm = u_p[2];
    uint dsax = u_p[3], dsay = u_p[4], rrw = u_p[5];
    uint pixel = u_p[6] + idx;
    uint x = dsax + (pixel % rrw);
    uint y = dsay + (pixel / rrw);
    uint srcByteOffset = u_p[8];
    uint srcNibbleOffset = u_p[9];

    uint val = 0u;
    if (dpsm == GS_PSM_CT32 || dpsm == GS_PSM_Z32) {
        uint bo = srcByteOffset + idx * 4u;
        if ((bo & 3u) == 0u) {
            val = uploadWords[bo >> 2u];
        } else {
            val = readSrcByte(bo) | (readSrcByte(bo + 1u) << 8u) |
                  (readSrcByte(bo + 2u) << 16u) | (readSrcByte(bo + 3u) << 24u);
        }
    } else if (dpsm == GS_PSM_CT24 || dpsm == GS_PSM_Z24) {
        uint bo = srcByteOffset + idx * 3u;
        val = readSrcByte(bo) | (readSrcByte(bo + 1u) << 8u) |
              (readSrcByte(bo + 2u) << 16u);
    } else if (dpsm == GS_PSM_CT16 || dpsm == GS_PSM_CT16S ||
               dpsm == GS_PSM_Z16 || dpsm == GS_PSM_Z16S) {
        uint bo = srcByteOffset + idx * 2u;
        val = readSrcByte(bo) | (readSrcByte(bo + 1u) << 8u);
    } else if (dpsm == GS_PSM_T8 || dpsm == GS_PSM_T8H) {
        val = readSrcByte(srcByteOffset + idx);
    } else if (dpsm == GS_PSM_T4 || dpsm == GS_PSM_T4HL || dpsm == GS_PSM_T4HH) {
        uint nib = srcNibbleOffset + idx;
        uint b = readSrcByte(srcByteOffset + (nib >> 1u));
        val = (b >> ((nib & 1u) * 4u)) & 0x0Fu;
    }

    vramWritePsm(dpsm, dbp, dbw, x, y, val);
}
)GLSL";

inline constexpr const char* kClutLoadCompHeader = R"GLSL(
#version 430 core
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

struct ClutLoadOp {
    uint cbp;
    uint cpsm;
    uint csm;
    uint csa;
    uint sourcePsm;
    uint cbw;
    uint cou;
    uint cov;
    uint dstSlot;
};

layout(std430, binding = 0) coherent buffer VramBuf { uint vram[]; };
layout(std430, binding = 2) coherent buffer HwClutBuf { uint hwClut[]; };
layout(std430, binding = 3) writeonly buffer ClutSnapBuf { uint clutSnapshots[]; };
layout(std430, binding = 7) readonly buffer ClutOpsBuf { ClutLoadOp ops[]; };
)GLSL";

inline constexpr const char* kClutLoadCompBody = R"GLSL(
uniform uint u_p[2]; // opStart, opCount

// Unpacked 512 x uint16 in shared memory: eliminates atomicCompSwap contention.
shared uint s_hwClut16[512];

void main() {
    uint entry = gl_LocalInvocationID.x;
    uint initWord = hwClut[entry];
    s_hwClut16[entry * 2u]      = initWord & 0xFFFFu;
    s_hwClut16[entry * 2u + 1u] = (initWord >> 16u) & 0xFFFFu;
    barrier();

    uint opStart = u_p[0];
    uint opCount = u_p[1];
    for (uint i = 0u; i < opCount; ++i) {
        ClutLoadOp op = ops[opStart + i];
        bool fourBit = (op.sourcePsm == GS_PSM_T4 || op.sourcePsm == GS_PSM_T4HL || op.sourcePsm == GS_PSM_T4HH);
        bool sixteenBit = (op.cpsm == GS_PSM_CT16 || op.cpsm == GS_PSM_CT16S);
        bool thirtyTwoBit = (op.cpsm == GS_PSM_CT32 || op.cpsm == GS_PSM_CT24);

        uint entryCount = fourBit ? 16u : 256u;
        uint csaMask = sixteenBit ? 0x1Fu : 0x0Fu;
        uint dstBase = (op.csa & csaMask) << 4u;
        bool loadCsm1Suffix = (op.csm == 0u) && thirtyTwoBit && !fourBit;
        uint firstEntry = loadCsm1Suffix ? dstBase : 0u;

        if ((sixteenBit || thirtyTwoBit) && entry >= firstEntry && entry < entryCount) {
            uint sx = 0u;
            uint sy = 0u;
            uint sw = 1u;
            if (op.csm == 0u) {
                uint srcIdx = swizzleClutIndexCsm1(entry);
                sx = srcIdx & 0x0Fu;
                sy = srcIdx >> 4u;
            } else {
                sw = (op.cbw != 0u) ? op.cbw : 1u;
                sx = (op.cou << 4u) + entry;
                sy = op.cov;
            }
            uint raw = vramReadPsm(op.cpsm, op.cbp, sw, sx, sy);
            uint dst = (loadCsm1Suffix ? entry : (dstBase + entry)) & (sixteenBit ? 0x1FFu : 0x0FFu);
            if (sixteenBit) {
                s_hwClut16[dst] = raw & 0xFFFFu;
            } else {
                s_hwClut16[dst]        = raw & 0xFFFFu;
                s_hwClut16[dst + 256u] = (raw >> 16u) & 0xFFFFu;
            }
        }
        barrier();

        clutSnapshots[op.dstSlot * 256u + entry] =
            (s_hwClut16[entry * 2u] & 0xFFFFu) |
            ((s_hwClut16[entry * 2u + 1u] & 0xFFFFu) << 16u);
        barrier();
    }

    hwClut[entry] = (s_hwClut16[entry * 2u] & 0xFFFFu) |
                    ((s_hwClut16[entry * 2u + 1u] & 0xFFFFu) << 16u);
}
)GLSL";

inline constexpr const char* kBlitL2LCompHeader = R"GLSL(
#version 430 core
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(std430, binding = 0) coherent buffer VramBuf { uint vram[]; };
layout(std430, binding = 1) coherent buffer ScratchBuf { uint scratch[]; };
)GLSL";

inline constexpr const char* kBlitL2LCompBody = R"GLSL(
uniform uint u_p[14]; // sbp,sbw,spsm,ssax,ssay,dbp,dbw,dpsm,dsax,dsay,rrw,rrh,dir,mode

void main() {
    uint lx = gl_GlobalInvocationID.x;
    uint ly = gl_GlobalInvocationID.y;
    uint rrw = u_p[10], rrh = u_p[11], dir = u_p[12], mode = u_p[13];
    if (lx >= rrw || ly >= rrh) return;

    uint x = ((dir & 2u) != 0u) ? (rrw - lx - 1u) : lx;
    uint y = ((dir & 1u) != 0u) ? (rrh - ly - 1u) : ly;
    uint flatIdx = y * rrw + x;

    if (mode == 0u) {
        uint val = vramReadPsm(u_p[2], u_p[0], u_p[1], x + u_p[3], y + u_p[4]);
        vramWritePsm(u_p[7], u_p[5], u_p[6], x + u_p[8], y + u_p[9], val);
    } else if (mode == 1u) {
        scratch[flatIdx] = vramReadPsm(u_p[2], u_p[0], u_p[1], x + u_p[3], y + u_p[4]);
    } else {
        vramWritePsm(u_p[7], u_p[5], u_p[6], x + u_p[8], y + u_p[9], scratch[flatIdx]);
    }
}
)GLSL";

inline constexpr const char* kClearCompHeader = R"GLSL(
#version 430 core
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(std430, binding = 0) coherent buffer VramBuf { uint vram[]; };
)GLSL";

inline constexpr const char* kClearCompBody = R"GLSL(
uniform uint u_p[9]; // fbp,fbw,fpsm,fbmsk,x0,y0,x1,y1,sourcePixel

void main() {
    uint x = u_p[4] + gl_GlobalInvocationID.x;
    uint y = u_p[5] + gl_GlobalInvocationID.y;
    if (x > u_p[6] || y > u_p[7]) return;

    uint pixel = u_p[8];
    uint fpsm = u_p[2];
    if (u_p[3] != 0u) {
        uint old = vramReadPsm(fpsm, u_p[0], u_p[1], x, y);
        pixel = (pixel & ~u_p[3]) | (old & u_p[3]);
    }
    if (fpsm == GS_PSM_CT16 || fpsm == GS_PSM_CT16S) {
        pixel &= 0xFFFFu;
    }
    vramWritePsm(fpsm, u_p[0], u_p[1], x, y, pixel);
}
)GLSL";

inline constexpr const char* kPresentCompHeader = R"GLSL(
#version 430 core
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(std430, binding = 0) coherent buffer VramBuf { uint vram[]; };
layout(std430, binding = 6) writeonly buffer PresentBuf { uint presentPixels[]; };
)GLSL";

inline constexpr const char* kPresentCompBody = R"GLSL(
uniform uint u_p[14];

const uint kHostFrameWidth = 640u;

uvec4 readDisplayPixel(uint fbpBlocks, uint fbw, uint psm, uint x, uint y, bool preserveAlpha) {
    uint effFbw = (fbw != 0u) ? fbw : (kHostFrameWidth / 64u);
    if (psm == GS_PSM_CT32 || psm == GS_PSM_CT24) {
        uint c = vramReadPsm(psm, fbpBlocks, effFbw, x, y);
        uint r = c & 0xFFu;
        uint g = (c >> 8u) & 0xFFu;
        uint b = (c >> 16u) & 0xFFu;
        uint a = (preserveAlpha && psm != GS_PSM_CT24) ? ((c >> 24u) & 0xFFu) : 255u;
        return uvec4(r, g, b, a);
    } else if (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S) {
        uint c = vramReadPsm(psm, fbpBlocks, effFbw, x, y);
        uint r = c & 31u;
        uint g = (c >> 5u) & 31u;
        uint b = (c >> 10u) & 31u;
        uint r8 = (r << 3u) | (r >> 2u);
        uint g8 = (g << 3u) | (g >> 2u);
        uint b8 = (b << 3u) | (b >> 2u);
        uint a8 = preserveAlpha ? (((c & 0x8000u) != 0u) ? 0x80u : 0u) : 255u;
        return uvec4(r8, g8, b8, a8);
    }
    return uvec4(0u, 0u, 0u, 255u);
}

uint blendChannel(uint src, uint dst, uint factor) {
    int delta = int(src) - int(dst);
    int res = int(dst) + ((delta * int(factor)) / 255);
    return uint(clamp(res, 0, 255));
}

void main() {
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    if (x >= u_p[0] || y >= u_p[1]) return;

    uint crtFlags = u_p[2];
    uint pmodeAlpBgRgb = u_p[3];
    bool valid1 = (crtFlags & 1u) != 0u;
    bool valid2 = (crtFlags & 2u) != 0u;
    uvec4 outColor = uvec4(0u, 0u, 0u, 255u);

    if (valid1 && valid2) {
        bool mmod = (crtFlags & 4u) != 0u;
        bool slbg = (crtFlags & 16u) != 0u;
        uint alp  = pmodeAlpBgRgb & 0xFFu;
        uvec4 dst = uvec4((pmodeAlpBgRgb >> 8u) & 0xFFu,
                          (pmodeAlpBgRgb >> 16u) & 0xFFu,
                          (pmodeAlpBgRgb >> 24u) & 0xFFu,
                          alp);
        uint w2 = u_p[13] & 0xFFFFu;
        uint h2 = u_p[13] >> 16u;
        if (!slbg && x < w2 && y < h2) {
            uint ox2 = u_p[12] & 0xFFFFu;
            uint oy2 = u_p[12] >> 16u;
            dst = readDisplayPixel(u_p[9], u_p[10], u_p[11], ox2 + x, oy2 + y, true);
        }
        uint w1 = u_p[8] & 0xFFFFu;
        uint h1 = u_p[8] >> 16u;
        if (x < w1 && y < h1) {
            uint ox1 = u_p[7] & 0xFFFFu;
            uint oy1 = u_p[7] >> 16u;
            uvec4 src = readDisplayPixel(u_p[4], u_p[5], u_p[6], ox1 + x, oy1 + y, true);
            uint factor = mmod ? alp : min(255u, src.a * 2u);
            outColor.r = blendChannel(src.r, dst.r, factor);
            outColor.g = blendChannel(src.g, dst.g, factor);
            outColor.b = blendChannel(src.b, dst.b, factor);
            outColor.a = 255u;
        } else {
            outColor = uvec4(dst.rgb, 255u);
        }
    } else if (valid1) {
        uint ox1 = u_p[7] & 0xFFFFu;
        uint oy1 = u_p[7] >> 16u;
        outColor = readDisplayPixel(u_p[4], u_p[5], u_p[6], ox1 + x, oy1 + y, false);
        outColor.a = 255u;
    } else if (valid2) {
        uint ox2 = u_p[12] & 0xFFFFu;
        uint oy2 = u_p[12] >> 16u;
        outColor = readDisplayPixel(u_p[9], u_p[10], u_p[11], ox2 + x, oy2 + y, false);
        outColor.a = 255u;
    }

    presentPixels[y * kHostFrameWidth + x] =
        (outColor.r & 0xFFu) |
        ((outColor.g & 0xFFu) << 8u) |
        ((outColor.b & 0xFFu) << 16u) |
        (0xFFu << 24u);
}
)GLSL";

inline constexpr const char* kReadbackL2HCompHeader = R"GLSL(
#version 430 core
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
layout(std430, binding = 0) coherent buffer VramBuf { uint vram[]; };
layout(std430, binding = 6) writeonly buffer ReadbackBuf { uint outPixels[]; };
)GLSL";

inline constexpr const char* kReadbackL2HCompBody = R"GLSL(
uniform uint u_p[7]; // sbp,sbw,spsm,ssax,ssay,rrw,rrh

void main() {
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    if (x >= u_p[5] || y >= u_p[6]) return;
    outPixels[y * u_p[5] + x] =
        vramReadPsm(u_p[2], u_p[0], u_p[1], u_p[3] + x, u_p[4] + y);
}
)GLSL";

inline constexpr const char* kRasterVert = R"GLSL(
#version 430 core

uniform vec2 u_invRenderSize;

layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec3 in_stq;
layout(location = 2) in float in_zDelta;
layout(location = 3) in uint in_zBase;
layout(location = 4) in uint in_rgba;
layout(location = 5) in uint in_drawIdFog;

noperspective out vec3 v_stq;
noperspective out vec4 v_rgba;
noperspective out float v_zDelta;
noperspective out float v_fog;
flat out uint v_zBase;
flat out uint v_drawId;

void main() {
    float ndcX = in_pos.x * u_invRenderSize.x * 2.0 - 1.0;
    float ndcY = in_pos.y * u_invRenderSize.y * 2.0 - 1.0;
    gl_Position = vec4(ndcX, ndcY, 0.0, 1.0);

    v_stq = in_stq;
    v_rgba = vec4(
        float(in_rgba & 0xFFu),
        float((in_rgba >> 8u) & 0xFFu),
        float((in_rgba >> 16u) & 0xFFu),
        float((in_rgba >> 24u) & 0xFFu)
    );
    v_zDelta = in_zDelta;
    v_fog = float((in_drawIdFog >> 24u) & 0xFFu);
    v_zBase = in_zBase;
    v_drawId = in_drawIdFog & 0x00FFFFFFu;
}
)GLSL";

inline constexpr const char* kRasterFragBindings = R"GLSL(
struct GpuDrawState {
    uint fbpFbwFpsm;
    uint fbmsk;
    uint zbpZpsmFlags;
    uint scissorXY0;
    uint scissorXY1;
    uint testLo;
    uint alphaFogRG;
    uint fogBTexaClut;
    uint tex0Geom;
    uint texSize;
    uint clampU;
    uint clampV;
    uint clutSlot;
    uint pad0;
    uint pad1;
    uint pad2;
};

layout(std430, binding = 0) coherent buffer VramBuf { uint vram[]; };
layout(std430, binding = 3) readonly buffer ClutSnapBuf { uint clutSnapshots[]; };
layout(std430, binding = 4) readonly buffer DrawStateBuf { GpuDrawState states[]; };
)GLSL";

inline constexpr const char* kRasterFragBody = R"GLSL(
noperspective in vec3 v_stq;
noperspective in vec4 v_rgba;
noperspective in float v_zDelta;
noperspective in float v_fog;
flat in uint v_zBase;
flat in uint v_drawId;

int wrapTexCoord(int coord, int texSize, uint mode, uint rMin, uint rMax) {
    if (mode == 0u) return int(uint(coord) & uint(texSize - 1));
    if (mode == 1u) return clamp(coord, 0, texSize - 1);
    if (mode == 2u) return clamp(coord, int(rMin), int(rMax));
    return int((uint(coord) & rMin) | rMax);
}

uint readClutU16(uint slot, uint idx) {
    uint w = clutSnapshots[slot * 256u + (idx >> 1u)];
    return (w >> ((idx & 1u) * 16u)) & 0xFFFFu;
}

uint convertTexel(GpuDrawState st, uint raw) {
    uint tpsm = (st.tex0Geom >> 20u) & 0x3Fu;
    uint ta0  = (st.fogBTexaClut >> 8u) & 0xFFu;
    uint ta1  = (st.fogBTexaClut >> 16u) & 0xFFu;
    bool aem  = (st.zbpZpsmFlags & (1u << 28u)) != 0u;

    bool fourBit  = (tpsm == GS_PSM_T4 || tpsm == GS_PSM_T4HL || tpsm == GS_PSM_T4HH);
    bool eightBit = (tpsm == GS_PSM_T8 || tpsm == GS_PSM_T8H);
    if (fourBit || eightBit) {
        uint cpsm = (st.fogBTexaClut >> 24u) & 0x3Fu;
        uint csm  = (st.fogBTexaClut >> 30u) & 0x1u;
        uint csa  = (st.tex0Geom >> 26u) & 0x1Fu;
        bool sixteenBit = (cpsm == GS_PSM_CT16 || cpsm == GS_PSM_CT16S);
        uint csaMask = sixteenBit ? 0x1Fu : 0x0Fu;
        uint clutBase = (csa & csaMask) << 4u;
        uint srcIdx = fourBit ? (raw & 0x0Fu) : (raw & 0xFFu);
        uint clutIdx = (clutBase + srcIdx) & (sixteenBit ? 0x1FFu : 0x0FFu);
        if (!sixteenBit && csm == 0u && eightBit) {
            uint blk = min((srcIdx & 0xF0u) + clutBase, 240u);
            clutIdx = blk + (srcIdx & 0x0Fu);
        }
        if (cpsm == GS_PSM_CT32) {
            uint c = readClutU16(st.clutSlot, clutIdx) | (readClutU16(st.clutSlot, clutIdx + 256u) << 16u);
            return applyTexa(ta0, ta1, aem, cpsm, c);
        } else if (cpsm == GS_PSM_CT24) {
            uint c = (readClutU16(st.clutSlot, clutIdx) | (readClutU16(st.clutSlot, clutIdx + 256u) << 16u)) & 0x00FFFFFFu;
            return applyTexa(ta0, ta1, aem, cpsm, c);
        } else if (sixteenBit) {
            return applyTexa(ta0, ta1, aem, cpsm, rgba5551ToRgba8888(readClutU16(st.clutSlot, clutIdx)));
        }
        return 0xFFFF00FFu;
    }

    if (tpsm == GS_PSM_CT32 || tpsm == GS_PSM_Z32 || tpsm == GS_PSM_CT24 || tpsm == GS_PSM_Z24) {
        return applyTexa(ta0, ta1, aem, tpsm, raw);
    }
    if (tpsm == GS_PSM_CT16 || tpsm == GS_PSM_CT16S || tpsm == GS_PSM_Z16 || tpsm == GS_PSM_Z16S) {
        return applyTexa(ta0, ta1, aem, tpsm, rgba5551ToRgba8888(raw));
    }
    return 0xFFFF00FFu;
}

uvec4 unpackRgba(uint c) {
    return uvec4(c & 0xFFu, (c >> 8u) & 0xFFu, (c >> 16u) & 0xFFu, (c >> 24u) & 0xFFu);
}

uvec4 sampleTexture(GpuDrawState st) {
    uint tbp0 = st.tex0Geom & 0x3FFFu;
    uint tbw  = max((st.tex0Geom >> 14u) & 0x3Fu, 1u);
    uint tpsm = (st.tex0Geom >> 20u) & 0x3Fu;
    int texW  = int(st.texSize & 0xFFFFu);
    int texH  = int(st.texSize >> 16u);

    bool fst    = (st.fbpFbwFpsm & (1u << 31u)) != 0u;
    bool linear = (st.zbpZpsmFlags & (1u << 23u)) != 0u;
    bool sprite = (st.zbpZpsmFlags & (1u << 24u)) != 0u;

    float texUf, texVf;
    if (fst) {
        if (sprite) {
            texUf = clamp(floor(v_stq.x + 0.5), 0.0, 65535.0) * 0.0625;
            texVf = clamp(floor(v_stq.y + 0.5), 0.0, 65535.0) * 0.0625;
        } else {
            texUf = clamp(floor(v_stq.x), 0.0, 65535.0) * 0.0625;
            texVf = clamp(floor(v_stq.y), 0.0, 65535.0) * 0.0625;
        }
    } else {
        float q = (abs(v_stq.z) > 1.0e-8) ? v_stq.z : 1.0;
        float invQ = 1.0 / q;
        texUf = v_stq.x * invQ * float(texW);
        texVf = v_stq.y * invQ * float(texH);
    }

    uint wrapU = st.clampU & 3u;
    uint minU  = (st.clampU >> 2u) & 0x3FFu;
    uint maxU  = (st.clampU >> 12u) & 0x3FFu;
    uint wrapV = st.clampV & 3u;
    uint minV  = (st.clampV >> 2u) & 0x3FFu;
    uint maxV  = (st.clampV >> 12u) & 0x3FFu;

    if (!linear) {
        int u0 = wrapTexCoord(int(texUf), texW, wrapU, minU, maxU);
        int v0 = wrapTexCoord(int(texVf), texH, wrapV, minV, maxV);
        return unpackRgba(convertTexel(st, vramReadPsm(tpsm, tbp0, tbw, uint(u0), uint(v0))));
    }

    float su = texUf - 0.5;
    float sv = texVf - 0.5;
    int iu0 = int(floor(su));
    int iv0 = int(floor(sv));
    float fx = su - float(iu0);
    float fy = sv - float(iv0);

    int u0 = wrapTexCoord(iu0, texW, wrapU, minU, maxU);
    int u1 = wrapTexCoord(iu0 + 1, texW, wrapU, minU, maxU);
    int v0 = wrapTexCoord(iv0, texH, wrapV, minV, maxV);
    int v1 = wrapTexCoord(iv0 + 1, texH, wrapV, minV, maxV);

    vec4 c00 = vec4(unpackRgba(convertTexel(st, vramReadPsm(tpsm, tbp0, tbw, uint(u0), uint(v0)))));
    vec4 c10 = vec4(unpackRgba(convertTexel(st, vramReadPsm(tpsm, tbp0, tbw, uint(u1), uint(v0)))));
    vec4 c01 = vec4(unpackRgba(convertTexel(st, vramReadPsm(tpsm, tbp0, tbw, uint(u0), uint(v1)))));
    vec4 c11 = vec4(unpackRgba(convertTexel(st, vramReadPsm(tpsm, tbp0, tbw, uint(u1), uint(v1)))));

    vec4 top = c00 + (c10 - c00) * fx;
    vec4 bot = c01 + (c11 - c01) * fx;
    vec4 val = top + (bot - top) * fy;
    return uvec4(clamp(floor(val + 0.5), 0.0, 255.0));
}

bool passesAlphaTest(uint testLo, uint alpha) {
    if ((testLo & 1u) == 0u) return true;
    uint atst = (testLo >> 1u) & 7u;
    uint aref = (testLo >> 4u) & 0xFFu;
    if (atst == 0u) return false;
    if (atst == 1u) return true;
    if (atst == 2u) return alpha < aref;
    if (atst == 3u) return alpha <= aref;
    if (atst == 4u) return alpha == aref;
    if (atst == 5u) return alpha >= aref;
    if (atst == 6u) return alpha > aref;
    return alpha != aref;
}

int pickBlendRgb(uint sel, int cs, int cd) {
    if (sel == 0u) return cs;
    if (sel == 1u) return cd;
    return 0;
}

void main() {
    GpuDrawState st = states[v_drawId];

    int px = int(gl_FragCoord.x);
    int py = int(gl_FragCoord.y);
    int scx0 = int(st.scissorXY0 & 0xFFFFu);
    int scy0 = int(st.scissorXY0 >> 16u);
    int scx1 = int(st.scissorXY1 & 0xFFFFu);
    int scy1 = int(st.scissorXY1 >> 16u);

    bool alive = (px >= scx0 && px <= scx1 && py >= scy0 && py <= scy1);
    uint fpsm = (st.fbpFbwFpsm >> 22u) & 0x3Fu;
    bool writeRgb = false, writeAlpha = false, writeDepth = false;
    uint r = 0u, g = 0u, b = 0u, a = 0u;
    uint zVal = v_zBase;

    if (alive) {
        uvec4 vc = uvec4(clamp(floor(v_rgba + 0.5), 0.0, 255.0));
        r = vc.r; g = vc.g; b = vc.b; a = vc.a;

        if ((st.fbpFbwFpsm & (1u << 28u)) != 0u) {
            uvec4 tc = sampleTexture(st);
            bool tcc = (st.zbpZpsmFlags & (1u << 25u)) != 0u;
            uint tfx = (st.zbpZpsmFlags >> 26u) & 3u;
            if (tfx == 0u) {
                r = min((tc.r * vc.r) >> 7u, 255u);
                g = min((tc.g * vc.g) >> 7u, 255u);
                b = min((tc.b * vc.b) >> 7u, 255u);
                a = tcc ? min((tc.a * vc.a) >> 7u, 255u) : vc.a;
            } else if (tfx == 1u) {
                r = tc.r; g = tc.g; b = tc.b;
                a = tcc ? tc.a : vc.a;
            } else if (tfx == 2u) {
                r = min(((tc.r * vc.r) >> 7u) + vc.a, 255u);
                g = min(((tc.g * vc.g) >> 7u) + vc.a, 255u);
                b = min(((tc.b * vc.b) >> 7u) + vc.a, 255u);
                a = tcc ? min(tc.a + vc.a, 255u) : vc.a;
            } else {
                r = min(((tc.r * vc.r) >> 7u) + vc.a, 255u);
                g = min(((tc.g * vc.g) >> 7u) + vc.a, 255u);
                b = min(((tc.b * vc.b) >> 7u) + vc.a, 255u);
                a = tcc ? tc.a : vc.a;
            }
        }

        if ((st.fbpFbwFpsm & (1u << 29u)) != 0u) {
            uint fog = uint(clamp(floor(v_fog + 0.5), 0.0, 255.0));
            uint invFog = 255u - fog;
            uint fogR = (st.alphaFogRG >> 16u) & 0xFFu;
            uint fogG = (st.alphaFogRG >> 24u) & 0xFFu;
            uint fogB = st.fogBTexaClut & 0xFFu;
            r = ((fog * r) >> 8u) + ((invFog * fogR) >> 8u);
            g = ((fog * g) >> 8u) + ((invFog * fogG) >> 8u);
            b = ((fog * b) >> 8u) + ((invFog * fogB) >> 8u);
        }

        if (passesAlphaTest(st.testLo, a)) {
            writeRgb = true; writeAlpha = true; writeDepth = true;
        } else {
            uint afail = (st.testLo >> 12u) & 3u;
            if (afail == 1u) { writeRgb = true; writeAlpha = true; }
            else if (afail == 2u) { writeDepth = true; }
            else if (afail == 3u) { writeRgb = true; writeAlpha = (fpsm != GS_PSM_CT32); }
        }

        if (!writeRgb && !writeAlpha && !writeDepth) {
            alive = false;
        } else {
            if (v_zDelta >= 0.0) {
                uint inc = uint(v_zDelta + 0.5);
                zVal = (inc > (0xFFFFFFFFu - v_zBase)) ? 0xFFFFFFFFu : (v_zBase + inc);
            } else {
                uint dec = uint(-v_zDelta + 0.5);
                zVal = (dec > v_zBase) ? 0u : (v_zBase - dec);
            }
        }
    }

    GS_BEGIN_INTERLOCK();
    if (alive) {
        uint fbp  = st.fbpFbwFpsm & 0x3FFFu;
        uint fbw  = max((st.fbpFbwFpsm >> 14u) & 0xFFu, 1u);
        uint zbp  = st.zbpZpsmFlags & 0x3FFFu;
        uint zpsm = (st.zbpZpsmFlags >> 14u) & 0x3Fu;

        bool fb16 = (fpsm == GS_PSM_CT16 || fpsm == GS_PSM_CT16S);
        bool abe  = (st.fbpFbwFpsm & (1u << 30u)) != 0u;
        bool pabe = (st.zbpZpsmFlags & (1u << 21u)) != 0u;
        bool fba  = (st.zbpZpsmFlags & (1u << 22u)) != 0u;
        bool zmask = (st.zbpZpsmFlags & (1u << 20u)) != 0u;

        bool dateEnabled = ((st.testLo >> 14u) & 1u) != 0u;
        bool dateNeedsRead = dateEnabled && (fpsm != GS_PSM_CT24);
        bool writesFb = writeRgb || writeAlpha;
        bool preserveDestAlpha = writeRgb && !writeAlpha && (fpsm == GS_PSM_CT32);
        bool needFbRead = dateNeedsRead || (writesFb && ((st.fbmsk != 0u) || abe || preserveDestAlpha));

        uint rawFb = 0u, fbRgba = 0u;
        if (needFbRead) {
            rawFb = vramReadPsm(fpsm, fbp, fbw, uint(px), uint(py));
            if (fb16) fbRgba = rgba5551ToRgba8888(rawFb);
            else if (fpsm == GS_PSM_CT24) fbRgba = rawFb | 0x80000000u;
            else fbRgba = rawFb;
        }

        bool passDate = true;
        if (dateNeedsRead) {
            bool datm = ((st.testLo >> 15u) & 1u) != 0u;
            uint bit = fb16 ? ((rawFb >> 15u) & 1u) : ((rawFb >> 31u) & 1u);
            passDate = (bit != 0u) == datm;
        }

        if (passDate) {
            bool zte = ((st.testLo >> 16u) & 1u) != 0u;
            uint ztst = zte ? ((st.testLo >> 17u) & 3u) : 1u;
            bool zpass = false;
            if (ztst == 0u) zpass = false;
            else if (ztst == 1u) zpass = true;
            else {
                uint storedZ = vramReadPsm(zpsm, zbp, fbw, uint(px), uint(py));
                zpass = (ztst == 2u) ? (zVal >= storedZ) : (zVal > storedZ);
            }

            if (zpass) {
                if (writesFb) {
                    if (abe && !(pabe && ((a & 0x80u) == 0u))) {
                        int dr = int(fbRgba & 0xFFu);
                        int dg = int((fbRgba >> 8u) & 0xFFu);
                        int db = int((fbRgba >> 16u) & 0xFFu);
                        int da = int((fbRgba >> 24u) & 0xFFu);

                        uint asel = st.alphaFogRG & 3u;
                        uint bsel = (st.alphaFogRG >> 2u) & 3u;
                        uint csel = (st.alphaFogRG >> 4u) & 3u;
                        uint dsel = (st.alphaFogRG >> 6u) & 3u;
                        int fix   = int((st.alphaFogRG >> 8u) & 0xFFu);
                        int cAlpha = (csel == 0u) ? int(a) : ((csel == 1u) ? da : fix);

                        int rr = (((pickBlendRgb(asel, int(r), dr) - pickBlendRgb(bsel, int(r), dr)) * cAlpha) >> 7) + pickBlendRgb(dsel, int(r), dr);
                        int gg = (((pickBlendRgb(asel, int(g), dg) - pickBlendRgb(bsel, int(g), dg)) * cAlpha) >> 7) + pickBlendRgb(dsel, int(g), dg);
                        int bb = (((pickBlendRgb(asel, int(b), db) - pickBlendRgb(bsel, int(b), db)) * cAlpha) >> 7) + pickBlendRgb(dsel, int(b), db);
                        r = uint(clamp(rr, 0, 255));
                        g = uint(clamp(gg, 0, 255));
                        b = uint(clamp(bb, 0, 255));
                    }

                    if (writeAlpha && fba && (fpsm != GS_PSM_CT24)) {
                        a |= 0x80u;
                    }

                    uint pixel = (r & 0xFFu) | ((g & 0xFFu) << 8u) | ((b & 0xFFu) << 16u) | ((a & 0xFFu) << 24u);
                    if (st.fbmsk != 0u) {
                        pixel = (pixel & ~st.fbmsk) | (fbRgba & st.fbmsk);
                    }
                    if (preserveDestAlpha) {
                        pixel = (pixel & 0x00FFFFFFu) | (fbRgba & 0xFF000000u);
                    }
                    if (fb16) pixel = rgba8888ToRgba5551(pixel);
                    vramWritePsm(fpsm, fbp, fbw, uint(px), uint(py), pixel);
                }

                if (writeDepth && !zmask) {
                    vramWritePsm(zpsm, zbp, fbw, uint(px), uint(py), zVal);
                }
            }
        }
    }
    GS_END_INTERLOCK();
}
)GLSL";

}  // namespace ps2_gs_gl::shaders
