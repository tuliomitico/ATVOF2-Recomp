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

}  // namespace ps2_gs_vk
