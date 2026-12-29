#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "runtime/gs/gs_types.h"

namespace ps2_gs_vk {

constexpr uint32_t kVramBytes = 4u * 1024u * 1024u;
constexpr uint32_t kVramPageCount = 512u;
constexpr uint32_t kHostFrameWidth = 640u;
constexpr uint32_t kHostFrameHeight = 512u;
constexpr uint32_t kPresentBufBytes = kHostFrameWidth * kHostFrameHeight * 4u;
constexpr uint32_t kHwClutWords = 256u;  // 512 x uint16 packed in 256 uint32
constexpr uint32_t kFramesInFlight = 4u;
constexpr uint32_t kClutsPerFrame = 4096u;
constexpr uint32_t kMaxClutSnapshots = kFramesInFlight * kClutsPerFrame;
constexpr uint32_t kMaxL2HFastPixels = kHostFrameWidth * kHostFrameHeight;

// Per-frame staging capacities (generous for 33k+ primitive menu/gameplay frames)
constexpr uint32_t kMaxVerticesPerFrame = 524288u;   // ~18.9 MiB
constexpr uint32_t kMaxDrawStatesPerFrame = 65536u;  // 4 MiB
constexpr uint32_t kUploadStagingBytes = 16u * 1024u * 1024u;

// Compact 36-byte vertex matching gs_raster.vert input attributes.
struct GpuVertex {
  float px;
  float py;
  float s;
  float t;
  float q;
  float zDelta;
  uint32_t zBase;
  uint32_t rgba;
  uint32_t drawIdFog;  // bits 0..23: drawStateIdx, bits 24..31: fog (0..255)
};
static_assert(sizeof(GpuVertex) == 36u);

// 64-byte std430 draw state matching gs_raster.frag DrawState SSBO.
struct GpuDrawState {
  uint32_t fbpFbwFpsm;     // fbp(0..13 block), fbw(14..21), fpsm(22..27),
                           // tme(28), fge(29), abe(30), fst(31)
  uint32_t fbmsk;          // raw 32-bit FBMSK
  uint32_t zbpZpsmFlags;   // zbp(0..13 block), zpsm(14..19), zmask(20),
                           // pabe(21), fba(22), linear(23), isSprite(24),
                           // tcc(25), tfx(26..27), aem(28)
  uint32_t scissorXY0;     // x0 | (y0 << 16)
  uint32_t scissorXY1;     // x1 | (y1 << 16)
  uint32_t testLo;         // low 32 bits of TEST register
  uint32_t alphaFogRG;     // A..D(0..7), FIX(8..15), fogR(16..23), fogG(24..31)
  uint32_t fogBTexaClut;   // fogB(0..7), ta0(8..15), ta1(16..23),
                           // cpsm(24..29), csm(30)
  uint32_t tex0Geom;       // tbp0(0..13), tbw(14..19), tpsm(20..25),
                           // csa(26..30)
  uint32_t texSize;        // texW | (texH << 16)
  uint32_t clampU;         // wrapU(0..1), minU(2..11), maxU(12..21)
  uint32_t clampV;         // wrapV(0..1), minV(2..11), maxV(12..21)
  uint32_t clutSlot;       // index into clut_snapshots[]
  uint32_t pad0;
  uint32_t pad1;
  uint32_t pad2;
};
static_assert(sizeof(GpuDrawState) == 64u);

struct RasterPushConstants {
  float invRenderW;
  float invRenderH;
};

struct UploadPushConstants {
  uint32_t dbp;
  uint32_t dbw;
  uint32_t dpsm;
  uint32_t dsax;
  uint32_t dsay;
  uint32_t rrw;
  uint32_t startPixel;
  uint32_t pixelCount;
  uint32_t srcByteOffset;
  uint32_t srcNibbleOffset;
};

struct ClutLoadOp {
  uint32_t cbp;
  uint32_t cpsm;
  uint32_t csm;
  uint32_t csa;
  uint32_t sourcePsm;
  uint32_t cbw;
  uint32_t cou;
  uint32_t cov;
  uint32_t dstSlot;
};

struct ClutBatchPushConstants {
  uint32_t opStart;
  uint32_t opCount;
};

struct BlitL2LPushConstants {
  uint32_t sbp;
  uint32_t sbw;
  uint32_t spsm;
  uint32_t ssax;
  uint32_t ssay;
  uint32_t dbp;
  uint32_t dbw;
  uint32_t dpsm;
  uint32_t dsax;
  uint32_t dsay;
  uint32_t rrw;
  uint32_t rrh;
  uint32_t dir;
  uint32_t mode;  // 0=direct, 1=src->scratch, 2=scratch->dst
};

struct ClearPushConstants {
  uint32_t fbp;
  uint32_t fbw;
  uint32_t fpsm;
  uint32_t fbmsk;
  uint32_t x0;
  uint32_t y0;
  uint32_t x1;
  uint32_t y1;
  uint32_t sourcePixel;
};

struct PresentPushConstants {
  uint32_t width;
  uint32_t height;
  uint32_t crtFlags;  // bit0=valid1, bit1=valid2, bit2=mmod, bit3=amod,
                      // bit4=slbg, bit5=base1IsBlocks, bit6=base2IsBlocks
  uint32_t pmodeAlpBgRgb;  // alp(0..7), bgR(8..15), bgG(16..23), bgB(24..31)
  uint32_t fbp1;
  uint32_t fbw1;
  uint32_t psm1;
  uint32_t origin1XY;  // x | (y << 16)
  uint32_t size1WH;    // w | (h << 16)
  uint32_t fbp2;
  uint32_t fbw2;
  uint32_t psm2;
  uint32_t origin2XY;
  uint32_t size2WH;
};

struct ReadbackL2HPushConstants {
  uint32_t sbp;
  uint32_t sbw;
  uint32_t spsm;
  uint32_t ssax;
  uint32_t ssay;
  uint32_t rrw;
  uint32_t rrh;
};

struct PageSpan {
  uint32_t first = 0u;
  uint32_t count = 0u;
};

inline void psmPageShift(uint32_t psm, uint32_t& widthShift,
                         uint32_t& heightShift) {
  switch (psm) {
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
      widthShift = 6u;
      heightShift = 6u;
      break;
    case GS_PSM_T8:
      widthShift = 7u;
      heightShift = 6u;
      break;
    case GS_PSM_T4:
      widthShift = 7u;
      heightShift = 7u;
      break;
    default:
      widthShift = 6u;
      heightShift = 5u;
      break;
  }
}

inline PageSpan computePageSpan(uint32_t baseBlock, uint32_t bw, uint32_t psm,
                                uint32_t x, uint32_t y, uint32_t maxX,
                                uint32_t maxY) {
  uint32_t wShift = 6u;
  uint32_t hShift = 5u;
  psmPageShift(psm, wShift, hShift);
  const uint64_t effBw = std::max<uint64_t>(bw, 1u);
  const uint64_t stride = std::max<uint64_t>((effBw * 64u) >> wShift, 1u);
  const uint64_t first =
      baseBlock / 32u + (y >> hShift) * stride + (x >> wShift);
  const uint64_t last = baseBlock / 32u + (maxY >> hShift) * stride +
                        (maxX >> wShift) +
                        ((baseBlock % 32u) != 0u ? 1u : 0u);
  PageSpan span{};
  span.first = static_cast<uint32_t>(first % kVramPageCount);
  span.count = static_cast<uint32_t>(
      std::min<uint64_t>(last - first + 1u, kVramPageCount));
  return span;
}

inline bool spanHasPage(const PageSpan& span, uint32_t page) {
  return ((page + kVramPageCount - span.first) % kVramPageCount) < span.count;
}

inline bool spansOverlap(const PageSpan& a, const PageSpan& b) {
  if (a.count == 0u || b.count == 0u) return false;
  return a.count + b.count > kVramPageCount || spanHasPage(a, b.first) ||
         spanHasPage(b, a.first);
}

struct PageBitmask {
  uint64_t words[8]{};

  void clear() { std::memset(words, 0, sizeof(words)); }
  void setAll() { std::memset(words, 0xFF, sizeof(words)); }
  bool any() const {
    return (words[0] | words[1] | words[2] | words[3] | words[4] | words[5] |
            words[6] | words[7]) != 0ull;
  }

  void markSpan(const PageSpan& span) {
    if (span.count == 0u) return;
    if (span.count >= kVramPageCount) {
      setAll();
      return;
    }
    uint32_t start = span.first;
    uint32_t rem = span.count;
    while (rem > 0u) {
      const uint32_t w = start >> 6u;
      const uint32_t b = start & 63u;
      const uint32_t take = std::min(rem, 64u - b);
      const uint64_t m = (take == 64u) ? ~0ull : (((1ull << take) - 1ull) << b);
      words[w] |= m;
      start = (start + take) & (kVramPageCount - 1u);
      rem -= take;
    }
  }

  bool overlapsSpan(const PageSpan& span) const {
    if (span.count == 0u) return false;
    if (span.count >= kVramPageCount) return any();
    uint32_t start = span.first;
    uint32_t rem = span.count;
    while (rem > 0u) {
      const uint32_t w = start >> 6u;
      const uint32_t b = start & 63u;
      const uint32_t take = std::min(rem, 64u - b);
      const uint64_t m = (take == 64u) ? ~0ull : (((1ull << take) - 1ull) << b);
      if ((words[w] & m) != 0ull) return true;
      start = (start + take) & (kVramPageCount - 1u);
      rem -= take;
    }
    return false;
  }
};

struct TargetLayout {
  uint32_t bp = 0u;
  uint32_t bw = 0u;
  uint8_t psm = 0u;

  bool operator==(const TargetLayout& other) const {
    return bp == other.bp && bw == other.bw && psm == other.psm;
  }
  bool operator!=(const TargetLayout& other) const {
    return !(*this == other);
  }
};

struct DrawHazardCheck {
  bool flushBefore = false;
  bool flushAfter = false;
};

struct SegmentDrawInfo {
  TargetLayout frameLayout{};
  TargetLayout depthLayout{};
  PageSpan frameSpan{};
  PageSpan zSpan{};
  PageSpan texSpan{};
  uint32_t scx1 = 0u;
  uint32_t scy1 = 0u;
  uint32_t tbp0 = 0u;
  uint32_t tbw = 0u;
  uint32_t extU = 0u;
  uint32_t extV = 0u;
  uint8_t tpsm = 0u;
  bool tme = false;
  bool depthRead = false;
  bool depthWrite = false;
  bool selfAlias = false;
};

inline uint32_t clampTextureExtentVk(uint64_t clamp, uint32_t shift,
                                     uint32_t texSize) {
  const uint8_t mode = static_cast<uint8_t>((clamp >> (shift * 2u)) & 0x3u);
  if (mode == 2u) {
    const uint32_t regMax =
        static_cast<uint32_t>((clamp >> (14u + shift * 20u)) & 0x3FFu);
    return regMax + 1u;
  }
  if (mode == 3u) {
    const uint32_t regMin =
        static_cast<uint32_t>((clamp >> (4u + shift * 20u)) & 0x3FFu);
    const uint32_t regMax =
        static_cast<uint32_t>((clamp >> (14u + shift * 20u)) & 0x3FFu);
    return (regMin | regMax) + 1u;
  }
  return std::max<uint32_t>(texSize, 1u);
}

// Tracks per-segment VRAM page hazards so RAW, WAR, target-layout aliasing,
// Z-reads, and self-aliasing feedback draws flush between render passes.
struct SegmentHazardTracker {
  PageBitmask uploadPages{};
  PageBitmask clutReadPages{};
  PageBitmask texReadPages{};
  PageBitmask zReadPages{};
  PageBitmask frameWritePages{};
  PageBitmask depthWritePages{};
  PageBitmask drawWritePages{};

  bool segHasFrame = false;
  bool segHasDepth = false;
  TargetLayout segFrameLayout{};
  TargetLayout segDepthLayout{};

  bool hasLast = false;
  SegmentDrawInfo last{};

  void clear() {
    uploadPages.clear();
    clutReadPages.clear();
    texReadPages.clear();
    zReadPages.clear();
    frameWritePages.clear();
    depthWritePages.clear();
    drawWritePages.clear();
    segHasFrame = false;
    segHasDepth = false;
    hasLast = false;
  }

  SegmentDrawInfo classifyDraw(const GSDrawState& st) const {
    const auto& ctx = st.context;
    const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
    const bool ate = (ctx.test & 1ull) != 0ull;
    const uint32_t atst = static_cast<uint32_t>((ctx.test >> 1u) & 7u);
    const uint32_t afail = static_cast<uint32_t>((ctx.test >> 12u) & 3u);
    const bool zte = ((ctx.test >> 16u) & 1ull) != 0ull;
    const uint32_t ztst = zte ? static_cast<uint32_t>((ctx.test >> 17u) & 3u)
                              : 1u;

    SegmentDrawInfo info{};
    info.frameLayout = {ctx.frame.fbp, fbw, ctx.frame.psm};
    info.depthLayout = {ctx.zbuf.zbp, fbw, ctx.zbuf.psm};
    info.scx1 = ctx.scissor.x1;
    info.scy1 = ctx.scissor.y1;
    info.tme = st.prim.tme;
    info.depthRead = (ztst >= 2u);
    info.depthWrite =
        !ctx.zbuf.zmask &&
        !(ate && atst == 0u && (afail == 1u || afail == 3u)) && (ztst != 0u);

    info.frameSpan = computePageSpan(ctx.frame.fbp * 32u, fbw, ctx.frame.psm,
                                     0u, 0u, info.scx1, info.scy1);
    if (info.depthRead || info.depthWrite) {
      info.zSpan = computePageSpan(ctx.zbuf.zbp * 32u, fbw, ctx.zbuf.psm, 0u,
                                   0u, info.scx1, info.scy1);
    }
    if (info.tme) {
      const auto& tex = ctx.tex0;
      info.tbp0 = tex.tbp0;
      info.tbw = std::max<uint8_t>(tex.tbw, 1u);
      info.tpsm = tex.psm;
      info.extU = clampTextureExtentVk(ctx.clamp, 0u, st.textureWidth);
      info.extV = clampTextureExtentVk(ctx.clamp, 1u, st.textureHeight);
      info.texSpan = computePageSpan(info.tbp0, info.tbw, info.tpsm, 0u, 0u,
                                     info.extU - 1u, info.extV - 1u);
    }
    const bool depthActive = info.depthRead || info.depthWrite;
    info.selfAlias =
        (info.tme && spansOverlap(info.texSpan, info.frameSpan)) ||
        (info.tme && info.depthWrite &&
         spansOverlap(info.texSpan, info.zSpan)) ||
        (depthActive && spansOverlap(info.frameSpan, info.zSpan));
    return info;
  }

  bool isSameAsLast(const GSDrawState& st) const {
    if (!hasLast || last.selfAlias) return false;
    const auto& ctx = st.context;
    const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
    if (last.frameLayout.bp != ctx.frame.fbp || last.frameLayout.bw != fbw ||
        last.frameLayout.psm != ctx.frame.psm || last.scx1 != ctx.scissor.x1 ||
        last.scy1 != ctx.scissor.y1 || last.tme != st.prim.tme) {
      return false;
    }
    const bool ate = (ctx.test & 1ull) != 0ull;
    const uint32_t atst = static_cast<uint32_t>((ctx.test >> 1u) & 7u);
    const uint32_t afail = static_cast<uint32_t>((ctx.test >> 12u) & 3u);
    const bool zte = ((ctx.test >> 16u) & 1ull) != 0ull;
    const uint32_t ztst = zte ? static_cast<uint32_t>((ctx.test >> 17u) & 3u)
                              : 1u;
    const bool depthRead = (ztst >= 2u);
    const bool depthWrite =
        !ctx.zbuf.zmask &&
        !(ate && atst == 0u && (afail == 1u || afail == 3u)) && (ztst != 0u);
    if (depthRead != last.depthRead || depthWrite != last.depthWrite) {
      return false;
    }
    if ((depthRead || depthWrite) &&
        (last.depthLayout.bp != ctx.zbuf.zbp ||
         last.depthLayout.psm != ctx.zbuf.psm)) {
      return false;
    }
    if (!st.prim.tme) return true;
    const auto& tex = ctx.tex0;
    const uint32_t tbw = std::max<uint8_t>(tex.tbw, 1u);
    const uint32_t extU = clampTextureExtentVk(ctx.clamp, 0u, st.textureWidth);
    const uint32_t extV = clampTextureExtentVk(ctx.clamp, 1u, st.textureHeight);
    return last.tbp0 == tex.tbp0 && last.tbw == tbw && last.tpsm == tex.psm &&
           last.extU == extU && last.extV == extV;
  }

  DrawHazardCheck checkDraw(const SegmentDrawInfo& info) const {
    if (info.selfAlias) {
      return {true, true};
    }
    const bool rawHazard =
        info.tme && drawWritePages.overlapsSpan(info.texSpan);
    const bool warHazard =
        texReadPages.overlapsSpan(info.frameSpan) ||
        clutReadPages.overlapsSpan(info.frameSpan) ||
        (info.depthWrite && (texReadPages.overlapsSpan(info.zSpan) ||
                             clutReadPages.overlapsSpan(info.zSpan)));
    const bool depthActive = info.depthRead || info.depthWrite;
    const bool targetLayoutHazard =
        (segHasFrame && info.frameLayout != segFrameLayout) ||
        (segHasDepth && depthActive && info.depthLayout != segDepthLayout) ||
        (depthActive && frameWritePages.overlapsSpan(info.zSpan)) ||
        depthWritePages.overlapsSpan(info.frameSpan) ||
        zReadPages.overlapsSpan(info.frameSpan);
    return {rawHazard || warHazard || targetLayoutHazard, false};
  }

  void recordDraw(const SegmentDrawInfo& info) {
    frameWritePages.markSpan(info.frameSpan);
    drawWritePages.markSpan(info.frameSpan);
    segHasFrame = true;
    segFrameLayout = info.frameLayout;
    if (info.depthWrite) {
      depthWritePages.markSpan(info.zSpan);
      drawWritePages.markSpan(info.zSpan);
    }
    if (info.depthRead) {
      zReadPages.markSpan(info.zSpan);
    }
    if (info.depthRead || info.depthWrite) {
      segHasDepth = true;
      segDepthLayout = info.depthLayout;
    }
    if (info.tme) {
      texReadPages.markSpan(info.texSpan);
    }
    last = info;
    hasLast = true;
  }
};

}  // namespace ps2_gs_vk
