#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_ARB_fragment_shader_interlock : require

layout(pixel_interlock_ordered) in;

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

layout(std430, set = 0, binding = 0) coherent buffer VramBuf { uint vram[]; };
layout(std430, set = 0, binding = 3) readonly buffer ClutSnapBuf { uint clutSnapshots[]; };
layout(std430, set = 0, binding = 4) readonly buffer DrawStateBuf { GpuDrawState states[]; };

#include "gs_vram_common.glsl"

layout(location = 0) noperspective in vec3 v_stq;
layout(location = 1) noperspective in vec4 v_rgba;
layout(location = 2) noperspective in float v_zDelta;
layout(location = 3) noperspective in float v_fog;
layout(location = 4) flat in uint v_zBase;
layout(location = 5) flat in uint v_drawId;

int wrapTexCoord(int coord, int texSize, uint mode, uint rMin, uint rMax) {
    if (mode == 0u) {
        return int(uint(coord) & uint(texSize - 1));
    } else if (mode == 1u) {
        return clamp(coord, 0, texSize - 1);
    } else if (mode == 2u) {
        return clamp(coord, int(rMin), int(rMax));
    } else {
        return int((uint(coord) & rMin) | rMax);
    }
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
            float fixedU = clamp(floor(v_stq.x + 0.5), 0.0, 65535.0);
            float fixedV = clamp(floor(v_stq.y + 0.5), 0.0, 65535.0);
            texUf = fixedU * 0.0625;
            texVf = fixedV * 0.0625;
        } else {
            float fixedU = clamp(floor(v_stq.x), 0.0, 65535.0);
            float fixedV = clamp(floor(v_stq.y), 0.0, 65535.0);
            texUf = fixedU * 0.0625;
            texVf = fixedV * 0.0625;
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
        uint raw = vramReadPsm(tpsm, tbp0, tbw, uint(u0), uint(v0));
        return unpackRgba(convertTexel(st, raw));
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
    bool writeRgb = false;
    bool writeAlpha = false;
    bool writeDepth = false;
    uint r = 0u, g = 0u, b = 0u, a = 0u;
    uint zVal = v_zBase;

    if (alive) {
        uvec4 vc = uvec4(clamp(floor(v_rgba + 0.5), 0.0, 255.0));
        r = vc.r;
        g = vc.g;
        b = vc.b;
        a = vc.a;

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
                r = tc.r;
                g = tc.g;
                b = tc.b;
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
            writeRgb = true;
            writeAlpha = true;
            writeDepth = true;
        } else {
            uint afail = (st.testLo >> 12u) & 3u;
            if (afail == 1u) {
                writeRgb = true;
                writeAlpha = true;
            } else if (afail == 2u) {
                writeDepth = true;
            } else if (afail == 3u) {
                writeRgb = true;
                writeAlpha = (fpsm != GS_PSM_CT32);
            }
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

    // Critical section: strictly ordered per (px, py) across overlapping primitives.
    beginInvocationInterlockARB();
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

        uint rawFb = 0u;
        uint fbRgba = 0u;
        if (needFbRead) {
            rawFb = vramReadPsm(fpsm, fbp, fbw, uint(px), uint(py));
            if (fb16) {
                fbRgba = rgba5551ToRgba8888(rawFb);
            } else if (fpsm == GS_PSM_CT24) {
                fbRgba = rawFb | 0x80000000u;
            } else {
                fbRgba = rawFb;
            }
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
            if (ztst == 0u) {
                zpass = false;
            } else if (ztst == 1u) {
                zpass = true;
            } else {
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
                    if (fb16) {
                        pixel = rgba8888ToRgba5551(pixel);
                    }
                    vramWritePsm(fpsm, fbp, fbw, uint(px), uint(py), pixel);
                }

                if (writeDepth && !zmask) {
                    vramWritePsm(zpsm, zbp, fbw, uint(px), uint(py), zVal);
                }
            }
        }
    }
    endInvocationInterlockARB();
}
