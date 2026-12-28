// Shared PS2 GS VRAM swizzle (zero-LUT pure bit-op formulas), pixel storage,
// CLUT, and color-conversion helpers.
// Expects binding 0: layout(std430, set = 0, binding = 0) coherent buffer VramBuf { uint vram[]; };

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
    while (true) {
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
