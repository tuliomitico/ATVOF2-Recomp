#include "runtime/gs/gs_vulkan_backend.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "ThreadNaming.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/ps2_gs_common.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "runtime/ps2_memory.h"
#include "vulkan/gs_vk_context.h"
#include "vulkan/gs_vk_pipelines.h"
#include "vulkan/gs_vk_types.h"

namespace {

using namespace ps2_gs_vk;

constexpr uint32_t kRenderExtent = 2048u;
constexpr float kInvRenderExtent = 1.0f / static_cast<float>(kRenderExtent);
constexpr uint32_t kDefaultDisplayWidth = 640u;
constexpr uint32_t kDefaultDisplayHeight = 448u;
constexpr size_t kStageBatchSize = 256u;
constexpr size_t kStageWakeSize = 16u;
constexpr size_t kMaxQueuedChunks = 1024u;  // ~256k prims max backpressure

constexpr VkShaderStageFlags kAllPushStages =
    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
    VK_SHADER_STAGE_COMPUTE_BIT;

bool isFourBitIndexedPsm(uint8_t psm) {
  return psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
}

bool isEightBitIndexedPsm(uint8_t psm) {
  return psm == GS_PSM_T8 || psm == GS_PSM_T8H;
}

inline uint32_t packRgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  return static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8u) |
         (static_cast<uint32_t>(b) << 16u) | (static_cast<uint32_t>(a) << 24u);
}

uint16_t encodeFramePixelPSMCT16(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
  return static_cast<uint16_t>(((r >> 3) & 0x1Fu) | (((g >> 3) & 0x1Fu) << 5) |
                               (((b >> 3) & 0x1Fu) << 10) |
                               ((a >= 0x40u) ? 0x8000u : 0u));
}

uint32_t clampTextureExtent(uint64_t clamp, uint32_t shift, uint32_t texSize) {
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

inline bool shouldCullPrimitive(const GSPrimitiveBatch& batch) {
  const uint32_t type = batch.state.prim.type;
  if (type != GS_PRIM_TRIANGLE && type != GS_PRIM_TRISTRIP &&
      type != GS_PRIM_TRIFAN && type != GS_PRIM_SPRITE) {
    return false;
  }
  const uint32_t count = std::min<uint32_t>(batch.vertexCount, 3u);
  if (count == 0u) return true;

  float minX = batch.vertices[0].x;
  float maxX = minX;
  float minY = batch.vertices[0].y;
  float maxY = minY;
  for (uint32_t i = 1u; i < count; ++i) {
    minX = std::min(minX, batch.vertices[i].x);
    maxX = std::max(maxX, batch.vertices[i].x);
    minY = std::min(minY, batch.vertices[i].y);
    maxY = std::max(maxY, batch.vertices[i].y);
  }
  if (std::isnan(minX) || std::isnan(maxX) || std::isnan(minY) ||
      std::isnan(maxY)) {
    return false;
  }
  const auto& ctx = batch.state.context;
  const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
  const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
  const float sx0 = static_cast<float>(ctx.scissor.x0);
  const float sx1 = static_cast<float>(ctx.scissor.x1) + 1.0f;
  const float sy0 = static_cast<float>(ctx.scissor.y0);
  const float sy1 = static_cast<float>(ctx.scissor.y1) + 1.0f;
  if ((maxX - ofx < sx0) || (minX - ofx > sx1) || (maxY - ofy < sy0) ||
      (minY - ofy > sy1)) {
    return true;
  }
  if (type == GS_PRIM_SPRITE) {
    return count >= 2u && (batch.vertices[0].x == batch.vertices[1].x ||
                           batch.vertices[0].y == batch.vertices[1].y);
  }
  if (count == 3u) {
    const float fx0 = batch.vertices[0].x - ofx;
    const float fy0 = batch.vertices[0].y - ofy;
    const float fx1 = batch.vertices[1].x - ofx;
    const float fy1 = batch.vertices[1].y - ofy;
    const float fx2 = batch.vertices[2].x - ofx;
    const float fy2 = batch.vertices[2].y - ofy;
    const float denom = (fy1 - fy2) * (fx0 - fx2) + (fx2 - fx1) * (fy0 - fy2);
    if (std::fabs(denom) < 0.001f) return true;
  }
  return false;
}

GpuDrawState packDrawState(const GSDrawState& s, uint32_t clutSlot) {
  const auto& ctx = s.context;
  const auto& tex = ctx.tex0;
  GpuDrawState out{};

  const uint32_t fbpBlocks = GSInternal::framePageBaseToBlock(ctx.frame.fbp);
  const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
  const uint32_t zbpBlocks = GSInternal::framePageBaseToBlock(ctx.zbuf.zbp);
  const bool isSprite = (s.prim.type == GS_PRIM_SPRITE);

  out.fbpFbwFpsm = (fbpBlocks & 0x3FFFu) | ((fbw & 0xFFu) << 14u) |
                   ((static_cast<uint32_t>(ctx.frame.psm) & 0x3Fu) << 22u) |
                   (s.prim.tme ? (1u << 28u) : 0u) |
                   (s.prim.fge ? (1u << 29u) : 0u) |
                   (s.prim.abe ? (1u << 30u) : 0u) |
                   (s.prim.fst ? (1u << 31u) : 0u);
  out.fbmsk = ctx.frame.fbmsk;
  out.zbpZpsmFlags = (zbpBlocks & 0x3FFFu) |
                     ((static_cast<uint32_t>(ctx.zbuf.psm) & 0x3Fu) << 14u) |
                     (ctx.zbuf.zmask ? (1u << 20u) : 0u) |
                     (s.pabe ? (1u << 21u) : 0u) |
                     (((ctx.fba & 1ull) != 0ull) ? (1u << 22u) : 0u) |
                     (s.linearFilter ? (1u << 23u) : 0u) |
                     (isSprite ? (1u << 24u) : 0u) |
                     ((tex.tcc != 0u) ? (1u << 25u) : 0u) |
                     ((static_cast<uint32_t>(tex.tfx) & 3u) << 26u) |
                     (s.texa.aem ? (1u << 28u) : 0u);
  out.scissorXY0 = static_cast<uint32_t>(ctx.scissor.x0) |
                   (static_cast<uint32_t>(ctx.scissor.y0) << 16u);
  out.scissorXY1 = static_cast<uint32_t>(ctx.scissor.x1) |
                   (static_cast<uint32_t>(ctx.scissor.y1) << 16u);
  out.testLo = static_cast<uint32_t>(ctx.test & 0xFFFFFFFFull);
  out.alphaFogRG = static_cast<uint32_t>(ctx.alpha & 0xFFu) |
                   (static_cast<uint32_t>((ctx.alpha >> 32u) & 0xFFu) << 8u) |
                   (static_cast<uint32_t>(s.fogR) << 16u) |
                   (static_cast<uint32_t>(s.fogG) << 24u);
  out.fogBTexaClut = static_cast<uint32_t>(s.fogB) |
                     (static_cast<uint32_t>(s.texa.ta0) << 8u) |
                     (static_cast<uint32_t>(s.texa.ta1) << 16u) |
                     ((static_cast<uint32_t>(tex.cpsm) & 0x3Fu) << 24u) |
                     ((static_cast<uint32_t>(tex.csm) & 1u) << 30u);
  out.tex0Geom = (tex.tbp0 & 0x3FFFu) |
                 ((static_cast<uint32_t>(std::max<uint8_t>(tex.tbw, 1u)) & 0x3Fu)
                  << 14u) |
                 ((static_cast<uint32_t>(tex.psm) & 0x3Fu) << 20u) |
                 ((static_cast<uint32_t>(tex.csa) & 0x1Fu) << 26u);
  out.texSize = static_cast<uint32_t>(std::max<uint16_t>(s.textureWidth, 1u)) |
                (static_cast<uint32_t>(std::max<uint16_t>(s.textureHeight, 1u))
                 << 16u);

  const uint32_t wrapU = static_cast<uint32_t>(ctx.clamp & 3u);
  const uint32_t wrapV = static_cast<uint32_t>((ctx.clamp >> 2u) & 3u);
  const uint32_t minU = static_cast<uint32_t>((ctx.clamp >> 4u) & 0x3FFu);
  const uint32_t maxU = static_cast<uint32_t>((ctx.clamp >> 14u) & 0x3FFu);
  const uint32_t minV = static_cast<uint32_t>((ctx.clamp >> 24u) & 0x3FFu);
  const uint32_t maxV = static_cast<uint32_t>((ctx.clamp >> 34u) & 0x3FFu);
  out.clampU = wrapU | (minU << 2u) | (maxU << 12u);
  out.clampV = wrapV | (minV << 2u) | (maxV << 12u);
  out.clutSlot = clutSlot;
  return out;
}

GSFrameReg decodeDisplayFrame(uint64_t dispfb64) {
  GSFrameReg frame{};
  frame.fbp = static_cast<uint32_t>(dispfb64 & 0x1FFu);
  frame.fbw = static_cast<uint32_t>((dispfb64 >> 9u) & 0x3Fu);
  frame.psm = static_cast<uint8_t>((dispfb64 >> 15u) & 0x1Fu);
  return frame;
}

void decodeDisplaySize(uint64_t display64, uint32_t& outW, uint32_t& outH) {
  const uint32_t dw = static_cast<uint32_t>((display64 >> 32u) & 0x0FFFu);
  const uint32_t dh = static_cast<uint32_t>((display64 >> 44u) & 0x07FFu);
  const uint32_t magh = static_cast<uint32_t>((display64 >> 23u) & 0x0Fu);
  outW = (dw + 1u) / (magh + 1u);
  outH = dh + 1u;
  if (outW < 64u || outH < 64u) {
    outW = kDefaultDisplayWidth;
    outH = kDefaultDisplayHeight;
  }
  outW = std::min<uint32_t>(outW, kHostFrameWidth);
  outH = std::min<uint32_t>(outH, kHostFrameHeight);
}

bool hasDisplaySetup(uint64_t display64, const GSFrameReg& frame) {
  const uint32_t dw = static_cast<uint32_t>((display64 >> 32u) & 0x0FFFu);
  const uint32_t dh = static_cast<uint32_t>((display64 >> 44u) & 0x07FFu);
  const uint32_t magh = static_cast<uint32_t>((display64 >> 23u) & 0x0Fu);
  return frame.fbw != 0u || dw != 0u || dh != 0u || magh != 0u;
}

uint32_t readVramHost(uint8_t* vram, uint32_t psm, uint32_t base, uint32_t bw,
                      uint32_t x, uint32_t y) {
  switch (psm & 0x3Fu) {
    case GS_PSM_CT32: return GSMem::ReadCT32(vram, base, bw, x, y);
    case GS_PSM_CT24: return GSMem::ReadCT24(vram, base, bw, x, y);
    case GS_PSM_CT16: return GSMem::ReadCT16(vram, base, bw, x, y);
    case GS_PSM_CT16S: return GSMem::ReadCT16S(vram, base, bw, x, y);
    case GS_PSM_T8: return GSMem::ReadP8(vram, base, bw, x, y);
    case GS_PSM_T8H: return GSMem::ReadP8H(vram, base, bw, x, y);
    case GS_PSM_T4: return GSMem::ReadP4(vram, base, bw, x, y);
    case GS_PSM_T4HL: return GSMem::ReadP4HL(vram, base, bw, x, y);
    case GS_PSM_T4HH: return GSMem::ReadP4HH(vram, base, bw, x, y);
    case GS_PSM_Z32: return GSMem::ReadZ32(vram, base, bw, x, y);
    case GS_PSM_Z24: return GSMem::ReadZ24(vram, base, bw, x, y);
    case GS_PSM_Z16: return GSMem::ReadZ16(vram, base, bw, x, y);
    case GS_PSM_Z16S: return GSMem::ReadZ16S(vram, base, bw, x, y);
    default: return 0u;
  }
}

class GSVulkanBackend final : public GSRasterBackend {
 public:
  explicit GSVulkanBackend(const GSRegisters* displayRegs)
      : m_displayRegs(displayRegs),
        m_async(displayRegs != nullptr),
        m_perfLog(std::getenv("PS2X_PERF_LOG") != nullptr) {
    static std::once_flag lutOnce;
    std::call_once(lutOnce, []() { GSMem::InitLookupTables(); });
    m_segUploads.reserve(256u);
    m_segDraws.reserve(256u);
    m_localChunk.cmds.reserve(kStageBatchSize + 8u);
    m_localChunk.uploadBytes.reserve(65536u);
    m_statLastReport = std::chrono::steady_clock::now();
  }

  ~GSVulkanBackend() override {
    stopWorker();
    std::lock_guard<std::mutex> lock(m_recordMutex);
    if (m_ctx.isReady()) {
      vkDeviceWaitIdle(m_ctx.device());
      m_pipelines.shutdown(m_ctx.device());
      m_ctx.shutdown();
    }
  }

  bool initVulkan() {
    if (!m_ctx.initialize()) return false;
    if (!m_pipelines.initialize(m_ctx)) {
      m_ctx.shutdown();
      return false;
    }
    if (m_displayRegs) {
      m_prodLastVSync =
          m_displayRegs->vsyncTick.load(std::memory_order_acquire);
    }
    if (m_async) {
      m_worker = std::thread([this]() { runWorker(); });
    }
    return true;
  }

  void Initialize(uint8_t* vram, uint32_t vramSize) override {
    waitForWorker();
    std::lock_guard<std::mutex> lock(m_recordMutex);
    waitAllSlotsLocked();
    m_hostVram = vram;
    m_hostVramSize = vramSize;
    resetTrackingLocked();

    beginSlotLocked();
    FrameSlot& s = m_ctx.slot(m_curSlot);
    if (vram && vramSize > 0u) {
      const uint32_t copyBytes = std::min(vramSize, kVramBytes);
      std::memcpy(m_ctx.vramTransferBuf().mapped, vram, copyBytes);
      if (copyBytes < kVramBytes) {
        std::memset(
            static_cast<uint8_t*>(m_ctx.vramTransferBuf().mapped) + copyBytes,
            0, kVramBytes - copyBytes);
      }
      m_ctx.flushMappedRange(m_ctx.vramTransferBuf(), 0u, kVramBytes);
      VkBufferCopy region{0u, 0u, kVramBytes};
      vkCmdCopyBuffer(s.cmdBuf, m_ctx.vramTransferBuf().buffer,
                      m_ctx.vramBuf().buffer, 1u, &region);
    } else {
      vkCmdFillBuffer(s.cmdBuf, m_ctx.vramBuf().buffer, 0u, kVramBytes, 0u);
    }
    vkCmdFillBuffer(s.cmdBuf, m_ctx.hwClutBuf().buffer, 0u,
                    kHwClutWords * sizeof(uint32_t), 0u);
    vkCmdFillBuffer(s.cmdBuf, m_ctx.clutSnapshotsBuf().buffer, 0u,
                    kHwClutWords * sizeof(uint32_t), 0u);
    emitBarrierLocked(VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                      VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                      VK_ACCESS_2_MEMORY_READ_BIT |
                          VK_ACCESS_2_MEMORY_WRITE_BIT);
    submitSlotLocked(true);
  }

  void Reset() override {
    waitForWorker();
    std::lock_guard<std::mutex> lock(m_recordMutex);
    waitAllSlotsLocked();
    resetTrackingLocked();

    beginSlotLocked();
    FrameSlot& s = m_ctx.slot(m_curSlot);
    vkCmdFillBuffer(s.cmdBuf, m_ctx.vramBuf().buffer, 0u, kVramBytes, 0u);
    vkCmdFillBuffer(s.cmdBuf, m_ctx.hwClutBuf().buffer, 0u,
                    kHwClutWords * sizeof(uint32_t), 0u);
    vkCmdFillBuffer(s.cmdBuf, m_ctx.clutSnapshotsBuf().buffer, 0u,
                    kHwClutWords * sizeof(uint32_t), 0u);
    emitBarrierLocked(VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                      VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                      VK_ACCESS_2_MEMORY_READ_BIT |
                          VK_ACCESS_2_MEMORY_WRITE_BIT);
    submitSlotLocked(true);
  }

  void Submit(const GSPrimitiveBatch& batch) override {
    if (batch.vertexCount == 0u || shouldCullPrimitive(batch)) return;
    if (!m_async) {
      std::lock_guard<std::mutex> lock(m_recordMutex);
      m_workerDrawState = batch.state;
      m_workerDrawStateValid = true;
      submitPrimLocked(batch.vertices, batch.vertexCount);
      return;
    }

    const bool flushNow = checkVsyncProducer();
    if (!m_prodStateValid ||
        std::memcmp(&batch.state, &m_prodLastState, sizeof(GSDrawState)) != 0) {
      m_prodLastState = batch.state;
      m_prodStateValid = true;
      QueuedCmd stCmd{};
      stCmd.kind = QueuedCmd::Kind::SetState;
      stCmd.payload.state = batch.state;
      m_localChunk.cmds.push_back(stCmd);
    }
    QueuedCmd cmd{};
    cmd.kind = QueuedCmd::Kind::SubmitPrim;
    cmd.payload.prim.vertices = batch.vertices;
    cmd.payload.prim.vertexCount = batch.vertexCount;
    m_localChunk.cmds.push_back(cmd);
    maybeFlushProducerChunk(flushNow);
  }

  void LoadClut(const GSTex0Reg& tex0, const GSTexClutReg& texclut) override {
    if (!isFourBitIndexedPsm(tex0.psm) && !isEightBitIndexedPsm(tex0.psm)) {
      return;
    }
    const bool validCpsm =
        (tex0.cpsm == GS_PSM_CT16 || tex0.cpsm == GS_PSM_CT16S ||
         tex0.cpsm == GS_PSM_CT32 || tex0.cpsm == GS_PSM_CT24);
    if (!validCpsm) return;

    if (!m_async) {
      std::lock_guard<std::mutex> lock(m_recordMutex);
      loadClutLocked(tex0, texclut);
      return;
    }

    // Filter no-op CLD modes on producer to avoid useless queue traffic.
    switch (tex0.cld) {
      case 0u:
      case 6u:
      case 7u:
        return;
      case 1u:
        break;
      case 2u:
        m_prodClutCbp[0] = tex0.cbp;
        break;
      case 3u:
        m_prodClutCbp[1] = tex0.cbp;
        break;
      case 4u:
        if (m_prodClutCbp[0] == tex0.cbp) return;
        m_prodClutCbp[0] = tex0.cbp;
        break;
      case 5u:
        if (m_prodClutCbp[1] == tex0.cbp) return;
        m_prodClutCbp[1] = tex0.cbp;
        break;
      default:
        return;
    }

    const bool flushNow = checkVsyncProducer();
    QueuedCmd cmd{};
    cmd.kind = QueuedCmd::Kind::LoadClut;
    cmd.payload.clut = {tex0, texclut};
    // Force cld=1 on worker since producer already validated cld cache.
    cmd.payload.clut.tex0.cld = 1u;
    m_localChunk.cmds.push_back(cmd);
    maybeFlushProducerChunk(flushNow);
  }

  void BeginTransfer(const GSTransferCommand& command) override {
    if (!m_async) {
      std::lock_guard<std::mutex> lock(m_recordMutex);
      beginTransferLocked(command);
      return;
    }
    if (command.direction == 1u) {
      // Local->Host requires draining prior commands and reading back pixels.
      const auto t0 = m_perfLog ? std::chrono::steady_clock::now()
                                : std::chrono::steady_clock::time_point{};
      waitForWorker();
      std::lock_guard<std::mutex> lock(m_recordMutex);
      beginTransferLocked(command);
      if (m_perfLog) {
        const auto t1 = std::chrono::steady_clock::now();
        m_statL2HWaitNs.fetch_add(
            static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
                    .count()),
            std::memory_order_relaxed);
      }
      return;
    }
    const bool flushNow = checkVsyncProducer();
    QueuedCmd cmd{};
    cmd.kind = QueuedCmd::Kind::BeginTransfer;
    cmd.payload.transfer = command;
    m_localChunk.cmds.push_back(cmd);
    maybeFlushProducerChunk(flushNow);
  }

  void UploadImage(const uint8_t* data, uint32_t sizeBytes) override {
    if (!data || sizeBytes == 0u) return;
    if (!m_async) {
      std::lock_guard<std::mutex> lock(m_recordMutex);
      uploadImageLocked(data, sizeBytes);
      return;
    }
    const bool flushNow = checkVsyncProducer();
    const uint32_t off =
        static_cast<uint32_t>(m_localChunk.uploadBytes.size());
    m_localChunk.uploadBytes.resize(off + sizeBytes);
    std::memcpy(m_localChunk.uploadBytes.data() + off, data, sizeBytes);
    QueuedCmd cmd{};
    cmd.kind = QueuedCmd::Kind::UploadImage;
    cmd.payload.upload = {off, sizeBytes};
    m_localChunk.cmds.push_back(cmd);
    maybeFlushProducerChunk(flushNow ||
                            m_localChunk.uploadBytes.size() >= 262144u);
  }

  void Flush() override {
    if (m_async) return;
    std::lock_guard<std::mutex> lock(m_recordMutex);
    if (!m_cmdOpen) return;
    submitSlotLocked(true);
  }

  void TextureFlush() override {
    if (!m_async) {
      std::lock_guard<std::mutex> lock(m_recordMutex);
      if (m_dirtyDrawPages.any()) m_texFlushPending = true;
      return;
    }
    const bool flushNow = checkVsyncProducer();
    QueuedCmd cmd{};
    cmd.kind = QueuedCmd::Kind::TextureFlush;
    m_localChunk.cmds.push_back(cmd);
    maybeFlushProducerChunk(flushNow);
  }

  void Sync(GSSyncReason reason) override {
    if (reason == GSSyncReason::Presentation) return;
    if (m_async && reason == GSSyncReason::Finish) {
      checkVsyncProducer();
      flushProducerChunk(true);
      return;
    }
    waitForWorker();
    std::lock_guard<std::mutex> lock(m_recordMutex);
    if (m_cmdOpen) {
      submitSlotLocked(true);
    }
    waitAllSlotsLocked();
  }

  PresentationFrame Present(const GSPresentationRequest& request) override {
    if (m_displayRegs) {
      for (int attempt = 0; attempt < 2; ++attempt) {
        int32_t slotIdx = -1;
        uint64_t seq = 0u;
        {
          std::lock_guard<std::mutex> plock(m_presentMutex);
          slotIdx = m_lastSubmittedPresentSlot;
          seq = m_lastSubmittedPresentSeq;
        }
        if (slotIdx < 0) break;
        if (seq == m_cachedPresentSeq && m_cachedPresentFrame) {
          return m_cachedPresentFrame;
        }
        std::lock_guard<std::mutex> flock(
            m_slotFenceMutex[static_cast<size_t>(slotIdx)]);
        FrameSlot& s = m_ctx.slot(static_cast<uint32_t>(slotIdx));
        if (s.hasPresent && s.presentSeq == seq) {
          vkWaitForFences(m_ctx.device(), 1u, &s.fence, VK_TRUE, UINT64_MAX);
          m_ctx.invalidateMappedRange(s.presentReadbackBuf, 0u,
                                      kPresentBufBytes);
          PresentationFrame out{};
          out.width = s.presentWidth;
          out.height = s.presentHeight;
          out.displayFbp = s.presentDisplayFbp;
          out.sourceFbp = s.presentSourceFbp;
          out.usedPreferred = s.presentUsedPreferred;
          out.pixels.resize(kPresentBufBytes);
          std::memcpy(out.pixels.data(), s.presentReadbackBuf.mapped,
                      kPresentBufBytes);
          m_cachedPresentFrame = out;
          m_cachedPresentSeq = seq;
          return out;
        }
      }
      if (m_cachedPresentFrame) {
        return m_cachedPresentFrame;
      }
    }

    // Synchronous fallback (unit tests or very first frame before first VSync).
    if (m_async) {
      waitForWorker();
    }
    std::lock_guard<std::mutex> lock(m_recordMutex);
    ++m_statPresentFallback;
    beginSlotLocked();
    PresentationFrame meta{};
    if (!recordPresentLocked(request, meta)) return {};
    const uint32_t doneSlot = m_curSlot;
    submitSlotLocked(true);
    FrameSlot& s = m_ctx.slot(doneSlot);
    m_ctx.invalidateMappedRange(s.presentReadbackBuf, 0u, kPresentBufBytes);
    meta.pixels.resize(kPresentBufBytes);
    std::memcpy(meta.pixels.data(), s.presentReadbackBuf.mapped,
                kPresentBufBytes);

    if (!meta.usedPreferred && meta.displayFbp == 0u &&
        isFrameAllBlack(meta.pixels, meta.width, meta.height)) {
      for (const GSFrameReg& cand : request.contextFrames) {
        if (cand.fbp == meta.sourceFbp || cand.fbw == 0u) continue;
        beginSlotLocked();
        if (recordSingleFramePresentLocked(cand, meta.width, meta.height, 0u,
                                           0u, true)) {
          const uint32_t altSlot = m_curSlot;
          submitSlotLocked(true);
          FrameSlot& as = m_ctx.slot(altSlot);
          m_ctx.invalidateMappedRange(as.presentReadbackBuf, 0u,
                                      kPresentBufBytes);
          std::vector<uint8_t> altPx(kPresentBufBytes);
          std::memcpy(altPx.data(), as.presentReadbackBuf.mapped,
                      kPresentBufBytes);
          if (!isFrameAllBlack(altPx, meta.width, meta.height)) {
            meta.pixels.swap(altPx);
            meta.sourceFbp = cand.fbp;
            break;
          }
        }
      }
    }
    return meta;
  }

  bool ClearFramebuffer(const GSContext& context, uint32_t rgba) override {
    const uint8_t psm = context.frame.psm;
    const bool valid =
        context.frame.fbw != 0u &&
        (psm == GS_PSM_CT32 || psm == GS_PSM_CT24 || psm == GS_PSM_CT16 ||
         psm == GS_PSM_CT16S);
    if (!valid) return false;
    if (!m_async) {
      std::lock_guard<std::mutex> lock(m_recordMutex);
      return clearFramebufferLocked(context, rgba);
    }
    const bool flushNow = checkVsyncProducer();
    QueuedCmd cmd{};
    cmd.kind = QueuedCmd::Kind::ClearFramebuffer;
    cmd.payload.clear = {context, rgba};
    m_localChunk.cmds.push_back(cmd);
    maybeFlushProducerChunk(flushNow);
    return true;
  }

  uint32_t ConsumeLocalToHostBytes(uint8_t* dst, uint32_t maxBytes) override {
    waitForWorker();
    std::lock_guard<std::mutex> lock(m_recordMutex);
    if (!dst || maxBytes == 0u ||
        m_localToHostReadPos >= m_localToHostBuffer.size()) {
      return 0u;
    }
    const size_t count = std::min<size_t>(
        maxBytes, m_localToHostBuffer.size() - m_localToHostReadPos);
    std::memcpy(dst, m_localToHostBuffer.data() + m_localToHostReadPos, count);
    m_localToHostReadPos += count;
    m_transferState.localToHostPendingBytes =
        m_localToHostBuffer.size() - m_localToHostReadPos;
    return static_cast<uint32_t>(count);
  }

  uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x,
                    uint32_t y) const override {
    std::vector<uint8_t> snap;
    SnapshotVram(snap);
    if (snap.size() < kVramBytes) return 0u;
    return readVramHost(snap.data(), psm, base, bw, x, y);
  }

  void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x,
                 uint32_t y, uint32_t value) override {
    if (!m_async) {
      std::lock_guard<std::mutex> lock(m_recordMutex);
      writeVramLocked(psm, base, bw, x, y, value);
      return;
    }
    const bool flushNow = checkVsyncProducer();
    QueuedCmd cmd{};
    cmd.kind = QueuedCmd::Kind::WriteVram;
    cmd.payload.writeArgs[0] = psm;
    cmd.payload.writeArgs[1] = base;
    cmd.payload.writeArgs[2] = bw;
    cmd.payload.writeArgs[3] = x;
    cmd.payload.writeArgs[4] = y;
    cmd.payload.writeArgs[5] = value;
    m_localChunk.cmds.push_back(cmd);
    maybeFlushProducerChunk(flushNow);
  }

  void SnapshotVram(std::vector<uint8_t>& out) const override {
    auto* self = const_cast<GSVulkanBackend*>(this);
    self->waitForWorker();
    std::lock_guard<std::mutex> lock(self->m_recordMutex);
    self->downloadVramToHostLocked(out);
  }

  GSTransferSnapshot GetTransferSnapshot() const override {
    auto* self = const_cast<GSVulkanBackend*>(this);
    self->waitForWorker();
    std::lock_guard<std::mutex> lock(self->m_recordMutex);
    return m_transferState;
  }

 private:
  struct DrawRange {
    uint32_t firstVert = 0u;
    uint32_t vertCount = 0u;
    bool isLine = false;
    VkRect2D scissor{};
  };

  struct QueuedCmd {
    enum class Kind : uint8_t {
      SetState,
      SubmitPrim,
      LoadClut,
      BeginTransfer,
      UploadImage,
      TextureFlush,
      ClearFramebuffer,
      WriteVram,
      CaptureFrame,
    };
    struct PrimArgs {
      std::array<GSVertex, 3> vertices;
      uint8_t vertexCount;
    };
    struct ClutArgs {
      GSTex0Reg tex0;
      GSTexClutReg texclut;
    };
    struct UploadArgs {
      uint32_t byteOffset;
      uint32_t sizeBytes;
    };
    struct ClearArgs {
      GSContext context;
      uint32_t rgba;
    };
    union Payload {
      GSDrawState state;
      PrimArgs prim;
      ClutArgs clut;
      GSTransferCommand transfer;
      UploadArgs upload;
      ClearArgs clear;
      uint32_t writeArgs[6];
      GSPresentationRequest display;
      Payload() {}
    };
    Kind kind = Kind::SubmitPrim;
    Payload payload;
  };

  struct CmdChunk {
    std::vector<QueuedCmd> cmds;
    std::vector<uint8_t> uploadBytes;
  };

  // --- Producer-side async staging (called only on GameThread) ---

  bool checkVsyncProducer() {
    if (!m_displayRegs) return false;
    const uint64_t tick =
        m_displayRegs->vsyncTick.load(std::memory_order_acquire);
    if (tick == m_prodLastVSync) return false;
    m_prodLastVSync = tick;
    QueuedCmd cap{};
    cap.kind = QueuedCmd::Kind::CaptureFrame;
    cap.payload.display.pmode = m_displayRegs->pmode;
    cap.payload.display.smode2 = m_displayRegs->smode2;
    cap.payload.display.dispfb1 = m_displayRegs->dispfb1;
    cap.payload.display.display1 = m_displayRegs->display1;
    cap.payload.display.dispfb2 = m_displayRegs->dispfb2;
    cap.payload.display.display2 = m_displayRegs->display2;
    cap.payload.display.bgcolor = m_displayRegs->bgcolor;
    cap.payload.display.vsyncTick = tick;
    m_localChunk.cmds.push_back(cap);
    return true;
  }

  void maybeFlushProducerChunk(bool force) {
    if (!force) {
      const size_t threshold = m_queueEmpty.load(std::memory_order_relaxed)
                                   ? kStageWakeSize
                                   : kStageBatchSize;
      if (m_localChunk.cmds.size() < threshold) return;
    }
    flushProducerChunk(true);
  }

  void flushProducerChunk(bool blockIfFull) {
    if (m_localChunk.cmds.empty()) return;
    std::unique_lock<std::mutex> qlock(m_queueMutex);
    if (blockIfFull) {
      m_queueProgress.wait(
          qlock, [this]() { return m_queue.size() < kMaxQueuedChunks; });
    }
    m_queue.push_back(std::move(m_localChunk));
    m_localChunk.cmds.clear();
    m_localChunk.uploadBytes.clear();
    m_localChunk.cmds.reserve(kStageBatchSize + 8u);
    ++m_chunksSubmitted;
    m_queueEmpty.store(false, std::memory_order_relaxed);
    qlock.unlock();
    m_queueReady.notify_one();
  }

  void waitForWorker() {
    if (!m_async) return;
    flushProducerChunk(true);
    std::unique_lock<std::mutex> qlock(m_queueMutex);
    const uint64_t target = m_chunksSubmitted;
    m_queueProgress.wait(
        qlock, [this, target]() { return m_chunksCompleted >= target; });
  }

  void stopWorker() {
    if (!m_async || !m_worker.joinable()) return;
    waitForWorker();
    {
      std::lock_guard<std::mutex> qlock(m_queueMutex);
      m_workerStop = true;
    }
    m_queueReady.notify_all();
    m_worker.join();
  }

  void runWorker() {
    ThreadNaming::SetCurrentThreadName("VkGSThread");
    std::vector<CmdChunk> batch;
    batch.reserve(64u);
    for (;;) {
      {
        std::unique_lock<std::mutex> qlock(m_queueMutex);
        m_queueReady.wait(
            qlock, [this]() { return m_workerStop || !m_queue.empty(); });
        if (m_queue.empty()) return;
        batch.swap(m_queue);
        m_queueEmpty.store(true, std::memory_order_relaxed);
      }
      m_queueProgress.notify_all();

      {
        std::lock_guard<std::mutex> rlock(m_recordMutex);
        for (CmdChunk& chunk : batch) {
          for (const QueuedCmd& cmd : chunk.cmds) {
            executeCmdLocked(cmd, chunk.uploadBytes);
          }
        }
      }

      const uint64_t done = static_cast<uint64_t>(batch.size());
      batch.clear();
      {
        std::lock_guard<std::mutex> qlock(m_queueMutex);
        m_chunksCompleted += done;
      }
      m_queueProgress.notify_all();
    }
  }

  void executeCmdLocked(const QueuedCmd& cmd,
                        const std::vector<uint8_t>& uploadArena) {
    switch (cmd.kind) {
      case QueuedCmd::Kind::SetState:
        m_workerDrawState = cmd.payload.state;
        m_workerDrawStateValid = true;
        break;
      case QueuedCmd::Kind::SubmitPrim:
        if (m_workerDrawStateValid) {
          submitPrimLocked(cmd.payload.prim.vertices,
                           cmd.payload.prim.vertexCount);
        }
        break;
      case QueuedCmd::Kind::LoadClut:
        loadClutLocked(cmd.payload.clut.tex0, cmd.payload.clut.texclut);
        break;
      case QueuedCmd::Kind::BeginTransfer:
        beginTransferLocked(cmd.payload.transfer);
        break;
      case QueuedCmd::Kind::UploadImage:
        uploadImageLocked(uploadArena.data() + cmd.payload.upload.byteOffset,
                          cmd.payload.upload.sizeBytes);
        break;
      case QueuedCmd::Kind::TextureFlush:
        if (m_dirtyDrawPages.any()) m_texFlushPending = true;
        break;
      case QueuedCmd::Kind::ClearFramebuffer:
        (void)clearFramebufferLocked(cmd.payload.clear.context,
                                     cmd.payload.clear.rgba);
        break;
      case QueuedCmd::Kind::WriteVram:
        writeVramLocked(cmd.payload.writeArgs[0], cmd.payload.writeArgs[1],
                        cmd.payload.writeArgs[2], cmd.payload.writeArgs[3],
                        cmd.payload.writeArgs[4], cmd.payload.writeArgs[5]);
        break;
      case QueuedCmd::Kind::CaptureFrame:
        captureFrameLocked(cmd.payload.display);
        break;
    }
  }

  // --- Worker-side Vulkan recording (always under m_recordMutex) ---

  void submitPrimLocked(const std::array<GSVertex, 3>& vertices,
                        uint8_t vertexCount) {
    const GSDrawState& st = m_workerDrawState;
    const uint8_t primType = st.prim.type;
    const bool isLine =
        (primType == GS_PRIM_LINE || primType == GS_PRIM_LINESTRIP);
    const uint32_t vertsNeeded =
        (primType == GS_PRIM_SPRITE || primType == GS_PRIM_POINT)
            ? 6u
            : (isLine ? 2u : 3u);

    ensureSlotCapacityLocked(vertsNeeded, 1u, 0u, 0u);
    beginSlotLocked();

    const auto& ctx = st.context;
    if (st.prim.tme) {
      const auto& tex = ctx.tex0;
      const uint32_t extU = clampTextureExtent(ctx.clamp, 0u, st.textureWidth);
      const uint32_t extV = clampTextureExtent(ctx.clamp, 1u, st.textureHeight);
      const uint64_t tkey =
          (static_cast<uint64_t>(tex.tbp0) << 0u) ^
          (static_cast<uint64_t>(tex.tbw) << 16u) ^
          (static_cast<uint64_t>(tex.psm) << 24u) ^
          (static_cast<uint64_t>(extU) << 32u) ^
          (static_cast<uint64_t>(extV) << 44u);
      if (tkey != m_lastTexKey || m_texFlushPending) {
        const PageSpan texSpan = computePageSpan(
            tex.tbp0, std::max<uint8_t>(tex.tbw, 1u), tex.psm, 0u, 0u,
            extU - 1u, extV - 1u);
        if (m_texFlushPending && m_dirtyDrawPages.overlapsSpan(texSpan)) {
          flushSegmentLocked();
        }
        m_segTexReadPages.markSpan(texSpan);
        m_lastTexKey = tkey;
      }
    }

    uint32_t drawStateIdx = m_lastDrawStateIdx;
    const bool sameSourceState =
        m_hasLastDrawState && m_lastSourceClutSlot == m_curClutSlot &&
        std::memcmp(&st, &m_lastSourceState, sizeof(GSDrawState)) == 0;
    if (!sameSourceState) {
      const GpuDrawState gpuState = packDrawState(st, m_curClutSlot);
      if (!m_hasLastDrawState ||
          std::memcmp(&gpuState, &m_lastDrawState, sizeof(GpuDrawState)) != 0) {
        FrameSlot& s = m_ctx.slot(m_curSlot);
        auto* states = static_cast<GpuDrawState*>(s.drawStateBuf.mapped);
        drawStateIdx = m_drawStateCount++;
        states[drawStateIdx] = gpuState;
        m_lastDrawState = gpuState;
        m_lastDrawStateIdx = drawStateIdx;
      }
      m_lastSourceState = st;
      m_lastSourceClutSlot = m_curClutSlot;
      m_hasLastDrawState = true;
    }

    FrameSlot& s = m_ctx.slot(m_curSlot);
    auto* vbuf = static_cast<GpuVertex*>(s.vertexBuf.mapped);
    const uint32_t vertStart = m_vertexCount;
    emitPrimitiveVertices(st, vertices, vertexCount, drawStateIdx,
                          vbuf + vertStart);
    m_vertexCount += vertsNeeded;
    ++m_statPrims;

    const VkRect2D sc = makeScissorRect(ctx.scissor);
    if (!m_segDraws.empty() && m_segDraws.back().isLine == isLine &&
        m_segDraws.back().scissor.offset.x == sc.offset.x &&
        m_segDraws.back().scissor.offset.y == sc.offset.y &&
        m_segDraws.back().scissor.extent.width == sc.extent.width &&
        m_segDraws.back().scissor.extent.height == sc.extent.height &&
        m_segDraws.back().firstVert + m_segDraws.back().vertCount == vertStart) {
      m_segDraws.back().vertCount += vertsNeeded;
    } else {
      m_segDraws.push_back({vertStart, vertsNeeded, isLine, sc});
    }

    const bool ate = (ctx.test & 1ull) != 0ull;
    const uint32_t atst = static_cast<uint32_t>((ctx.test >> 1u) & 7u);
    const uint32_t afail = static_cast<uint32_t>((ctx.test >> 12u) & 3u);
    const bool depthWriteDisabled =
        ctx.zbuf.zmask || (ate && atst == 0u && (afail == 1u || afail == 3u));
    const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
    const uint64_t targetKey =
        (static_cast<uint64_t>(ctx.frame.fbp) << 0u) ^
        (static_cast<uint64_t>(fbw) << 10u) ^
        (static_cast<uint64_t>(ctx.frame.psm) << 18u) ^
        (static_cast<uint64_t>(ctx.zbuf.zbp) << 26u) ^
        (static_cast<uint64_t>(ctx.zbuf.psm) << 36u) ^
        (static_cast<uint64_t>(depthWriteDisabled ? 1u : 0u) << 44u) ^
        (static_cast<uint64_t>(ctx.scissor.x1) << 45u) ^
        (static_cast<uint64_t>(ctx.scissor.y1) << 55u);
    if (targetKey != m_lastTargetKey) {
      m_lastTargetKey = targetKey;
      const PageSpan frameSpan =
          computePageSpan(ctx.frame.fbp * 32u, fbw, ctx.frame.psm, 0u, 0u,
                          ctx.scissor.x1, ctx.scissor.y1);
      m_dirtyDrawPages.markSpan(frameSpan);
      m_segDrawPages.markSpan(frameSpan);
      if (!depthWriteDisabled) {
        const PageSpan zSpan =
            computePageSpan(ctx.zbuf.zbp * 32u, fbw, ctx.zbuf.psm, 0u, 0u,
                            ctx.scissor.x1, ctx.scissor.y1);
        m_dirtyDrawPages.markSpan(zSpan);
        m_segDrawPages.markSpan(zSpan);
      }
    }
  }

  void loadClutLocked(const GSTex0Reg& tex0, const GSTexClutReg& texclut) {
    switch (tex0.cld) {
      case 0u:
      case 6u:
      case 7u:
        return;
      case 1u:
        break;
      case 2u:
        m_clutCbp[0] = tex0.cbp;
        break;
      case 3u:
        m_clutCbp[1] = tex0.cbp;
        break;
      case 4u:
        if (m_clutCbp[0] == tex0.cbp) return;
        m_clutCbp[0] = tex0.cbp;
        break;
      case 5u:
        if (m_clutCbp[1] == tex0.cbp) return;
        m_clutCbp[1] = tex0.cbp;
        break;
      default:
        return;
    }

    ensureSlotCapacityLocked(0u, 0u, 0u, 1u);
    beginSlotLocked();

    const uint32_t srcW =
        (tex0.csm == 0u) ? 1u : std::max<uint32_t>(texclut.cbw, 1u);
    const uint32_t maxX =
        (tex0.csm == 0u) ? 15u
                         : (static_cast<uint32_t>(texclut.cou) << 4u) + 255u;
    const uint32_t maxY = (tex0.csm == 0u) ? 15u : texclut.cov;
    const PageSpan clutSpan =
        computePageSpan(tex0.cbp, srcW, tex0.cpsm, 0u, 0u, maxX, maxY);

    if (m_segDrawPages.overlapsSpan(clutSpan)) {
      flushSegmentLocked();
    }

    ++m_localClutOffset;
    m_curClutSlot = m_curSlot * kClutsPerFrame + m_localClutOffset;

    ClutLoadOp op{};
    op.cbp = tex0.cbp;
    op.cpsm = tex0.cpsm;
    op.csm = tex0.csm;
    op.csa = tex0.csa;
    op.sourcePsm = tex0.psm;
    op.cbw = texclut.cbw;
    op.cou = texclut.cou;
    op.cov = texclut.cov;
    op.dstSlot = m_curClutSlot;

    FrameSlot& s = m_ctx.slot(m_curSlot);
    auto* ops = static_cast<ClutLoadOp*>(s.clutOpsBuf.mapped);
    if (m_segClutsCount == 0u) {
      m_segClutsStart = m_clutOpsCount;
    }
    ops[m_clutOpsCount++] = op;
    ++m_segClutsCount;
    m_segClutReadPages.markSpan(clutSpan);
    ++m_statCluts;
  }

  void beginTransferLocked(const GSTransferCommand& command) {
    ++m_transferSeq;
    m_transfer = command;
    m_transferState = {};
    m_transferState.direction = command.direction;
    m_transferState.x =
        (command.direction == 0u) ? command.trxpos.dsax : command.trxpos.ssax;
    m_transferState.y =
        (command.direction == 0u) ? command.trxpos.dsay : command.trxpos.ssay;
    m_transferState.totalPixels = static_cast<uint32_t>(command.trxreg.rrw) *
                                  static_cast<uint32_t>(command.trxreg.rrh);
    m_uploadCarryBytes = 0u;
    m_t4PendingNibble = false;

    if (command.direction == 2u) {
      dispatchLocalToLocalLocked();
    } else if (command.direction == 1u) {
      performLocalToHostLocked();
    }
  }

  void uploadImageLocked(const uint8_t* data, uint32_t sizeBytes) {
    if (m_transfer.direction != 0u || m_transfer.trxreg.rrw == 0u ||
        m_transferState.copiedPixels >= m_transferState.totalPixels) {
      return;
    }
    const uint8_t dpsm = m_transfer.bitbltbuf.dpsm;
    const uint32_t remPixels =
        m_transferState.totalPixels - m_transferState.copiedPixels;

    if (dpsm == GS_PSM_T4 || dpsm == GS_PSM_T4HL || dpsm == GS_PSM_T4HH) {
      uploadNibblesLocked(data, sizeBytes, remPixels);
      return;
    }

    const uint32_t bppBytes = psmPackedBytes(dpsm);
    if (bppBytes == 0u) return;

    const uint32_t totalAvail = m_uploadCarryBytes + sizeBytes;
    const uint32_t availPixels = totalAvail / bppBytes;
    const uint32_t pixels = std::min(availPixels, remPixels);
    const uint32_t consumedBytes = pixels * bppBytes;

    if (pixels == 0u) {
      std::memcpy(m_uploadCarry.data() + m_uploadCarryBytes, data, sizeBytes);
      m_uploadCarryBytes += sizeBytes;
      return;
    }

    const uint32_t alignedBytes = (consumedBytes + 3u) & ~3u;
    ensureSlotCapacityLocked(0u, 0u, alignedBytes, 0u);
    beginSlotLocked();
    FrameSlot& s = m_ctx.slot(m_curSlot);

    const uint32_t srcOffset = m_uploadBytesUsed;
    uint8_t* dst =
        static_cast<uint8_t*>(s.uploadStagingBuf.mapped) + srcOffset;
    if (m_uploadCarryBytes > 0u) {
      std::memcpy(dst, m_uploadCarry.data(), m_uploadCarryBytes);
      std::memcpy(dst + m_uploadCarryBytes, data,
                  consumedBytes - m_uploadCarryBytes);
    } else {
      std::memcpy(dst, data, consumedBytes);
    }
    m_uploadBytesUsed += alignedBytes;

    const uint32_t dataConsumed = consumedBytes - m_uploadCarryBytes;
    const uint32_t trailing = sizeBytes - dataConsumed;
    if (m_transferState.copiedPixels + pixels < m_transferState.totalPixels &&
        trailing > 0u && trailing < bppBytes) {
      std::memcpy(m_uploadCarry.data(), data + dataConsumed, trailing);
      m_uploadCarryBytes = trailing;
    } else {
      m_uploadCarryBytes = 0u;
    }

    queueUploadLocked(m_transferState.copiedPixels, pixels, srcOffset, 0u);
    m_transferState.copiedPixels += pixels;
    m_transferState.x =
        m_transfer.trxpos.dsax +
        (m_transferState.copiedPixels % m_transfer.trxreg.rrw);
    m_transferState.y =
        m_transfer.trxpos.dsay +
        (m_transferState.copiedPixels / m_transfer.trxreg.rrw);
  }

  bool clearFramebufferLocked(const GSContext& context, uint32_t rgba) {
    const uint8_t psm = context.frame.psm;
    beginSlotLocked();
    flushSegmentLocked();

    emitBarrierLocked(
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

    const uint32_t x0 = context.scissor.x0;
    const uint32_t x1 = std::max<uint32_t>(x0, context.scissor.x1);
    const uint32_t y0 = context.scissor.y0;
    const uint32_t y1 = std::max<uint32_t>(y0, context.scissor.y1);
    uint8_t r = static_cast<uint8_t>(rgba);
    uint8_t g = static_cast<uint8_t>(rgba >> 8u);
    uint8_t b = static_cast<uint8_t>(rgba >> 16u);
    uint8_t a = static_cast<uint8_t>(rgba >> 24u);
    if ((context.fba & 1ull) != 0ull && psm != GS_PSM_CT24) {
      a |= 0x80u;
    }
    const bool sixteen = (psm == GS_PSM_CT16 || psm == GS_PSM_CT16S);
    ClearPushConstants pc{};
    pc.fbp = GSInternal::framePageBaseToBlock(context.frame.fbp);
    pc.fbw = std::max<uint32_t>(context.frame.fbw, 1u);
    pc.fpsm = psm;
    pc.fbmsk = sixteen ? static_cast<uint16_t>(context.frame.fbmsk)
                       : context.frame.fbmsk;
    pc.x0 = x0;
    pc.y0 = y0;
    pc.x1 = x1;
    pc.y1 = y1;
    pc.sourcePixel =
        sixteen ? encodeFramePixelPSMCT16(r, g, b, a) : packRgba(r, g, b, a);

    FrameSlot& s = m_ctx.slot(m_curSlot);
    vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                      m_pipelines.clearPipeline());
    vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                       sizeof(pc), &pc);
    vkCmdDispatch(s.cmdBuf, (x1 - x0 + 16u) / 16u, (y1 - y0 + 16u) / 16u, 1u);

    emitBarrierLocked(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT);

    const PageSpan span =
        computePageSpan(pc.fbp, pc.fbw, psm, x0, y0, x1, y1);
    m_dirtyDrawPages.markSpan(span);
    return true;
  }

  void writeVramLocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x,
                       uint32_t y, uint32_t value) {
    ensureSlotCapacityLocked(0u, 0u, 4u, 0u);
    beginSlotLocked();
    flushSegmentLocked();

    FrameSlot& s = m_ctx.slot(m_curSlot);
    const uint32_t srcOffset = m_uploadBytesUsed;
    std::memcpy(static_cast<uint8_t*>(s.uploadStagingBuf.mapped) + srcOffset,
                &value, 4u);
    m_uploadBytesUsed += 4u;

    emitBarrierLocked(
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

    UploadPushConstants pc{};
    pc.dbp = base;
    pc.dbw = std::max(bw, 1u);
    pc.dpsm = psm & 0x3Fu;
    pc.dsax = x;
    pc.dsay = y;
    pc.rrw = 1u;
    pc.startPixel = 0u;
    pc.pixelCount = 1u;
    pc.srcByteOffset = srcOffset;
    pc.srcNibbleOffset = 0u;
    vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                      m_pipelines.uploadPipeline());
    vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                       sizeof(pc), &pc);
    vkCmdDispatch(s.cmdBuf, 1u, 1u, 1u);

    emitBarrierLocked(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT);
  }

  void captureFrameLocked(const GSPresentationRequest& req) {
    beginSlotLocked();
    PresentationFrame meta{};
    if (recordPresentLocked(req, meta)) {
      const uint32_t capSlot = m_curSlot;
      const uint64_t nextSeq = m_lastSubmittedPresentSeq + 1u;
      submitSlotLocked(false, &meta, req.vsyncTick, nextSeq);
      std::lock_guard<std::mutex> plock(m_presentMutex);
      m_lastSubmittedPresentSlot = static_cast<int32_t>(capSlot);
      m_lastSubmittedPresentSeq = nextSeq;
    } else if (m_cmdOpen) {
      submitSlotLocked(false);
    }
  }

  static uint32_t psmPackedBytes(uint8_t psm) {
    switch (psm) {
      case GS_PSM_CT32:
      case GS_PSM_Z32:
        return 4u;
      case GS_PSM_CT24:
      case GS_PSM_Z24:
        return 3u;
      case GS_PSM_CT16:
      case GS_PSM_CT16S:
      case GS_PSM_Z16:
      case GS_PSM_Z16S:
        return 2u;
      case GS_PSM_T8:
      case GS_PSM_T8H:
        return 1u;
      default:
        return 0u;
    }
  }

  static inline VkRect2D makeScissorRect(const GSScissorReg& sc) {
    const uint32_t x0 = std::min<uint32_t>(sc.x0, kRenderExtent - 1u);
    const uint32_t y0 = std::min<uint32_t>(sc.y0, kRenderExtent - 1u);
    const uint32_t x1 = std::min<uint32_t>(sc.x1, kRenderExtent - 1u);
    const uint32_t y1 = std::min<uint32_t>(sc.y1, kRenderExtent - 1u);
    if (x1 < x0 || y1 < y0) {
      return {{0, 0}, {0u, 0u}};
    }
    return {{static_cast<int32_t>(x0), static_cast<int32_t>(y0)},
            {x1 - x0 + 1u, y1 - y0 + 1u}};
  }

  static bool isFrameAllBlack(const std::vector<uint8_t>& px, uint32_t w,
                              uint32_t h) {
    for (uint32_t y = 0u; y < h; ++y) {
      const uint8_t* row = px.data() + y * kHostFrameWidth * 4u;
      for (uint32_t x = 0u; x < w; ++x) {
        if (row[x * 4u] != 0u || row[x * 4u + 1u] != 0u ||
            row[x * 4u + 2u] != 0u) {
          return false;
        }
      }
    }
    return true;
  }

  static inline void emitPrimitiveVertices(
      const GSDrawState& st, const std::array<GSVertex, 3>& vertices,
      uint8_t /*vertexCount*/, uint32_t drawId, GpuVertex* out) {
    const auto& ctx = st.context;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
    const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
    const uint8_t prim = st.prim.type;

    if (prim == GS_PRIM_SPRITE) {
      const GSVertex& v0 = vertices[0];
      const GSVertex& v1 = vertices[1];
      int x0 = static_cast<int>(v0.x) - (ctx.xyoffset.ofx >> 4);
      int y0 = static_cast<int>(v0.y) - (ctx.xyoffset.ofy >> 4);
      int x1 = static_cast<int>(v1.x) - (ctx.xyoffset.ofx >> 4);
      int y1 = static_cast<int>(v1.y) - (ctx.xyoffset.ofy >> 4);
      if (x0 > x1) std::swap(x0, x1);
      if (y0 > y1) std::swap(y0, y1);
      const float fx0 = static_cast<float>(x0);
      const float fy0 = static_cast<float>(y0);
      const float fx1 = static_cast<float>(x0 + std::max(1, x1 - x0));
      const float fy1 = static_cast<float>(y0 + std::max(1, y1 - y0));

      float s0 = 0.0f, t0 = 0.0f, s1 = 0.0f, t1 = 0.0f;
      if (st.prim.tme) {
        if (st.prim.fst) {
          s0 = static_cast<float>((v0.u >> 4) << 4);
          t0 = static_cast<float>((v0.v >> 4) << 4);
          s1 = static_cast<float>((v1.u >> 4) << 4);
          t1 = static_cast<float>((v1.v >> 4) << 4);
        } else {
          const float q0 = (std::fabs(v0.q) > 1.0e-8f) ? v0.q : 1.0f;
          const float q1 = (std::fabs(v1.q) > 1.0e-8f) ? v1.q : 1.0f;
          s0 = v0.s / q0;
          t0 = v0.t / q0;
          s1 = v1.s / q1;
          t1 = v1.t / q1;
        }
      }

      const uint32_t zBase = static_cast<uint32_t>(v1.z);
      const uint32_t col = packRgba(v1.r, v1.g, v1.b, v1.a);
      const uint32_t idFog =
          (drawId & 0x00FFFFFFu) | (static_cast<uint32_t>(v1.fog) << 24u);

      const GpuVertex tl{fx0, fy0, s0, t0, 1.0f, 0.0f, zBase, col, idFog};
      const GpuVertex tr{fx1, fy0, s1, t0, 1.0f, 0.0f, zBase, col, idFog};
      const GpuVertex bl{fx0, fy1, s0, t1, 1.0f, 0.0f, zBase, col, idFog};
      const GpuVertex br{fx1, fy1, s1, t1, 1.0f, 0.0f, zBase, col, idFog};
      out[0] = tl;
      out[1] = tr;
      out[2] = br;
      out[3] = tl;
      out[4] = br;
      out[5] = bl;
      return;
    }

    if (prim == GS_PRIM_POINT) {
      const GSVertex& v = vertices[0];
      const float x0 = static_cast<float>(static_cast<int>(v.x) -
                                          (ctx.xyoffset.ofx >> 4));
      const float y0 = static_cast<float>(static_cast<int>(v.y) -
                                          (ctx.xyoffset.ofy >> 4));
      const uint32_t zBase = static_cast<uint32_t>(v.z);
      const uint32_t col = packRgba(v.r, v.g, v.b, v.a);
      const uint32_t idFog =
          (drawId & 0x00FFFFFFu) | (static_cast<uint32_t>(v.fog) << 24u);
      const float s = st.prim.fst ? static_cast<float>(v.u) : v.s;
      const float t = st.prim.fst ? static_cast<float>(v.v) : v.t;
      const float q = st.prim.fst ? 1.0f : v.q;
      const GpuVertex tl{x0, y0, s, t, q, 0.0f, zBase, col, idFog};
      const GpuVertex tr{x0 + 1.0f, y0, s, t, q, 0.0f, zBase, col, idFog};
      const GpuVertex bl{x0, y0 + 1.0f, s, t, q, 0.0f, zBase, col, idFog};
      const GpuVertex br{x0 + 1.0f, y0 + 1.0f, s, t, q, 0.0f, zBase, col,
                         idFog};
      out[0] = tl;
      out[1] = tr;
      out[2] = br;
      out[3] = tl;
      out[4] = br;
      out[5] = bl;
      return;
    }

    if (prim == GS_PRIM_LINE || prim == GS_PRIM_LINESTRIP) {
      const GSVertex& v0 = vertices[0];
      const GSVertex& v1 = vertices[1];
      const uint32_t zBase = static_cast<uint32_t>(v0.z);
      const uint32_t flatCol = packRgba(v1.r, v1.g, v1.b, v1.a);
      for (int i = 0; i < 2; ++i) {
        const GSVertex& v = vertices[static_cast<size_t>(i)];
        out[i] = {
            static_cast<float>(static_cast<int>(v.x) - (ctx.xyoffset.ofx >> 4)) +
                0.5f,
            static_cast<float>(static_cast<int>(v.y) - (ctx.xyoffset.ofy >> 4)) +
                0.5f,
            st.prim.fst ? static_cast<float>(v.u) : v.s,
            st.prim.fst ? static_cast<float>(v.v) : v.t,
            st.prim.fst ? 1.0f : v.q,
            static_cast<float>(v.z - static_cast<double>(zBase)),
            zBase,
            st.prim.iip ? packRgba(v.r, v.g, v.b, v.a) : flatCol,
            (drawId & 0x00FFFFFFu) | (static_cast<uint32_t>(v.fog) << 24u),
        };
      }
      return;
    }

    const GSVertex& v0 = vertices[0];
    const GSVertex& v2 = vertices[2];
    const uint32_t zBase = static_cast<uint32_t>(v0.z);
    const uint32_t flatCol = packRgba(v2.r, v2.g, v2.b, v2.a);
    const uint32_t idBase = drawId & 0x00FFFFFFu;
    const bool fst = st.prim.fst;
    const bool iip = st.prim.iip;
    for (int i = 0; i < 3; ++i) {
      const GSVertex& v = vertices[static_cast<size_t>(i)];
      out[i] = {
          v.x - ofx,
          v.y - ofy,
          fst ? static_cast<float>(v.u) : v.s,
          fst ? static_cast<float>(v.v) : v.t,
          fst ? 1.0f : v.q,
          static_cast<float>(v.z - static_cast<double>(zBase)),
          zBase,
          iip ? packRgba(v.r, v.g, v.b, v.a) : flatCol,
          idBase | (static_cast<uint32_t>(v.fog) << 24u),
      };
    }
  }

  void clearSegmentTrackingLocked() {
    m_segUploads.clear();
    m_segDraws.clear();
    m_segClutsStart = 0u;
    m_segClutsCount = 0u;
    m_segUploadPages.clear();
    m_segClutReadPages.clear();
    m_segTexReadPages.clear();
    m_segDrawPages.clear();
    m_segLastUploadSeq = 0u;
    m_lastTargetKey = UINT64_MAX;
    m_lastTexKey = UINT64_MAX;
  }

  void resetTrackingLocked() {
    m_curSlot = 0u;
    m_cmdOpen = false;
    m_vertexCount = 0u;
    m_drawStateCount = 0u;
    m_uploadBytesUsed = 0u;
    m_clutOpsCount = 0u;
    m_hasLastDrawState = false;
    m_prodStateValid = false;
    m_workerDrawStateValid = false;
    m_localClutOffset = 0u;
    m_curClutSlot = 0u;
    m_clutCbp = {UINT32_MAX, UINT32_MAX};
    m_prodClutCbp = {UINT32_MAX, UINT32_MAX};
    m_dirtyDrawPages.clear();
    m_texFlushPending = false;
    clearSegmentTrackingLocked();
    m_transfer = {};
    m_transferState = {};
    m_uploadCarryBytes = 0u;
    m_t4PendingNibble = false;
    m_localToHostBuffer.clear();
    m_localToHostReadPos = 0u;
    {
      std::lock_guard<std::mutex> plock(m_presentMutex);
      m_lastSubmittedPresentSlot = -1;
      m_lastSubmittedPresentSeq = 0u;
    }
    m_cachedPresentSeq = 0u;
    m_cachedPresentFrame = {};
  }

  void waitAllSlotsLocked() {
    for (uint32_t i = 0u; i < kFramesInFlight; ++i) {
      std::lock_guard<std::mutex> flock(m_slotFenceMutex[i]);
      FrameSlot& s = m_ctx.slot(i);
      if (s.submitted) {
        vkWaitForFences(m_ctx.device(), 1u, &s.fence, VK_TRUE, UINT64_MAX);
        s.submitted = false;
      }
    }
  }

  void beginSlotLocked() {
    if (m_cmdOpen) return;
    FrameSlot& s = m_ctx.slot(m_curSlot);
    {
      std::lock_guard<std::mutex> flock(m_slotFenceMutex[m_curSlot]);
      if (vkGetFenceStatus(m_ctx.device(), s.fence) == VK_NOT_READY) {
        ++m_statFenceWaits;
        vkWaitForFences(m_ctx.device(), 1u, &s.fence, VK_TRUE, UINT64_MAX);
      }
      vkResetFences(m_ctx.device(), 1u, &s.fence);
      s.submitted = false;
      s.hasPresent = false;
    }

    vkResetCommandPool(m_ctx.device(), s.cmdPool, 0u);
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(s.cmdBuf, &beginInfo);

    vkCmdBindDescriptorSets(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                            m_pipelines.layout(), 0u, 1u, &s.descSet, 0u,
                            nullptr);
    vkCmdBindDescriptorSets(s.cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m_pipelines.layout(), 0u, 1u, &s.descSet, 0u,
                            nullptr);

    const uint32_t prevClutSlot = m_curClutSlot;
    m_localClutOffset = 0u;
    m_curClutSlot = m_curSlot * kClutsPerFrame;
    if (prevClutSlot != m_curClutSlot) {
      VkBufferCopy cpy{};
      cpy.srcOffset =
          static_cast<VkDeviceSize>(prevClutSlot) * kHwClutWords * 4u;
      cpy.dstOffset =
          static_cast<VkDeviceSize>(m_curClutSlot) * kHwClutWords * 4u;
      cpy.size = kHwClutWords * 4u;
      vkCmdCopyBuffer(s.cmdBuf, m_ctx.clutSnapshotsBuf().buffer,
                      m_ctx.clutSnapshotsBuf().buffer, 1u, &cpy);
      emitBarrierLocked(VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_READ_BIT);
    }

    m_vertexCount = 0u;
    m_drawStateCount = 0u;
    m_uploadBytesUsed = 0u;
    m_clutOpsCount = 0u;
    m_hasLastDrawState = false;
    clearSegmentTrackingLocked();
    m_cmdOpen = true;
  }

  void ensureSlotCapacityLocked(uint32_t extraVerts, uint32_t extraStates,
                                uint32_t extraUploadBytes,
                                uint32_t extraCluts) {
    if (!m_cmdOpen) return;
    if (m_vertexCount + extraVerts > kMaxVerticesPerFrame ||
        m_drawStateCount + extraStates > kMaxDrawStatesPerFrame ||
        m_uploadBytesUsed + extraUploadBytes > kUploadStagingBytes ||
        m_localClutOffset + extraCluts >= kClutsPerFrame) {
      ++m_statCapOverflows;
      submitSlotLocked(false);
    }
  }

  void emitBarrierLocked(VkPipelineStageFlags2 srcStage,
                         VkAccessFlags2 srcAccess,
                         VkPipelineStageFlags2 dstStage,
                         VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(m_ctx.slot(m_curSlot).cmdBuf, &dep);
  }

  void flushSegmentLocked() {
    if (!m_cmdOpen) return;
    if (m_segUploads.empty() && m_segClutsCount == 0u && m_segDraws.empty()) {
      return;
    }

    FrameSlot& s = m_ctx.slot(m_curSlot);
    ++m_statSegments;

    if (!m_segUploads.empty()) {
      vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                        m_pipelines.uploadPipeline());
      for (const UploadPushConstants& pc : m_segUploads) {
        vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                           sizeof(pc), &pc);
        vkCmdDispatch(s.cmdBuf, (pc.pixelCount + 255u) / 256u, 1u, 1u);
      }
      emitBarrierLocked(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_READ_BIT |
                            VK_ACCESS_2_SHADER_WRITE_BIT);
    }

    if (m_segClutsCount > 0u) {
      ClutBatchPushConstants pc{m_segClutsStart, m_segClutsCount};
      vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                        m_pipelines.clutLoadPipeline());
      vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                         sizeof(pc), &pc);
      vkCmdDispatch(s.cmdBuf, 1u, 1u, 1u);
      emitBarrierLocked(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_READ_BIT);
    }

    if (!m_segDraws.empty()) {
      VkRenderingInfo renderInfo{};
      renderInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
      renderInfo.renderArea = {{0, 0}, {kRenderExtent, kRenderExtent}};
      renderInfo.layerCount = 1u;
      renderInfo.colorAttachmentCount = 0u;
      vkCmdBeginRendering(s.cmdBuf, &renderInfo);

      VkViewport vp{0.0f,
                    0.0f,
                    static_cast<float>(kRenderExtent),
                    static_cast<float>(kRenderExtent),
                    0.0f,
                    1.0f};
      vkCmdSetViewport(s.cmdBuf, 0u, 1u, &vp);

      const VkDeviceSize voff = 0u;
      vkCmdBindVertexBuffers(s.cmdBuf, 0u, 1u, &s.vertexBuf.buffer, &voff);

      RasterPushConstants pc{kInvRenderExtent, kInvRenderExtent};
      vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                         sizeof(pc), &pc);

      VkPipeline boundPipe = VK_NULL_HANDLE;
      VkRect2D boundScissor{{0, 0}, {UINT32_MAX, UINT32_MAX}};
      for (const DrawRange& dr : m_segDraws) {
        const VkPipeline wantPipe = dr.isLine
                                        ? m_pipelines.rasterLinePipeline()
                                        : m_pipelines.rasterTriPipeline();
        if (boundPipe != wantPipe) {
          vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            wantPipe);
          boundPipe = wantPipe;
        }
        if (boundScissor.offset.x != dr.scissor.offset.x ||
            boundScissor.offset.y != dr.scissor.offset.y ||
            boundScissor.extent.width != dr.scissor.extent.width ||
            boundScissor.extent.height != dr.scissor.extent.height) {
          vkCmdSetScissor(s.cmdBuf, 0u, 1u, &dr.scissor);
          boundScissor = dr.scissor;
        }
        vkCmdDraw(s.cmdBuf, dr.vertCount, 1u, dr.firstVert, 0u);
      }

      vkCmdEndRendering(s.cmdBuf);
      emitBarrierLocked(
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
          VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
      // The full FRAGMENT WRITE -> FRAGMENT READ barrier above already makes
      // all prior draw writes visible to subsequent texture reads.
      m_dirtyDrawPages.clear();
      m_texFlushPending = false;
    }

    clearSegmentTrackingLocked();
  }

  void submitSlotLocked(bool wait,
                        const PresentationFrame* presentMeta = nullptr,
                        uint64_t presentTick = 0u, uint64_t presentSeq = 0u) {
    if (!m_cmdOpen) return;
    flushSegmentLocked();

    FrameSlot& s = m_ctx.slot(m_curSlot);
    if (m_vertexCount > 0u) {
      m_ctx.flushMappedRange(s.vertexBuf, 0u,
                             m_vertexCount * sizeof(GpuVertex));
    }
    if (m_drawStateCount > 0u) {
      m_ctx.flushMappedRange(s.drawStateBuf, 0u,
                             m_drawStateCount * sizeof(GpuDrawState));
    }
    if (m_uploadBytesUsed > 0u) {
      m_ctx.flushMappedRange(s.uploadStagingBuf, 0u, m_uploadBytesUsed);
    }
    if (m_clutOpsCount > 0u) {
      m_ctx.flushMappedRange(s.clutOpsBuf, 0u,
                             m_clutOpsCount * sizeof(ClutLoadOp));
    }

    vkEndCommandBuffer(s.cmdBuf);

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1u;
    submit.pCommandBuffers = &s.cmdBuf;

    const uint32_t submittedSlot = m_curSlot;
    {
      std::lock_guard<std::mutex> flock(m_slotFenceMutex[submittedSlot]);
      vkQueueSubmit(m_ctx.queue(), 1u, &submit, s.fence);
      s.submitted = true;
      if (presentMeta) {
        s.presentWidth = presentMeta->width;
        s.presentHeight = presentMeta->height;
        s.presentDisplayFbp = presentMeta->displayFbp;
        s.presentSourceFbp = presentMeta->sourceFbp;
        s.presentUsedPreferred = presentMeta->usedPreferred;
        s.presentVsyncTick = presentTick;
        s.presentSeq = presentSeq;
        s.hasPresent = true;
      }
      if (wait) {
        vkWaitForFences(m_ctx.device(), 1u, &s.fence, VK_TRUE, UINT64_MAX);
        s.submitted = false;
      }
    }

    ++m_statSubmits;
    m_cmdOpen = false;
    m_curSlot = (m_curSlot + 1u) % kFramesInFlight;
    maybeReportPerfStatsLocked();
  }

  void maybeReportPerfStatsLocked() {
    if (!m_perfLog) return;
    const auto now = std::chrono::steady_clock::now();
    const double secs =
        std::chrono::duration<double>(now - m_statLastReport).count();
    if (secs < 5.0) return;
    const double inv = 1.0 / secs;
    const uint64_t l2hWaitNs =
        m_statL2HWaitNs.exchange(0u, std::memory_order_relaxed);
    const double l2hMsPerSec = (static_cast<double>(l2hWaitNs) * 1e-6) * inv;
    const double l2hAvgPx =
        m_statL2H > 0u ? (static_cast<double>(m_statL2HPixels) / m_statL2H)
                       : 0.0;
    std::fprintf(stderr,
                 "[vkgs] prims/s=%.0f cluts/s=%.0f uploads/s=%.0f "
                 "segments/s=%.1f submits/s=%.1f l2h/s=%.1f "
                 "l2h_ms/s=%.1f l2h_avg_px=%.0f l2h_max=%ux%u "
                 "cap_ovf/s=%.1f present_fb/s=%.1f fence_waits/s=%.1f\n",
                 m_statPrims * inv, m_statCluts * inv, m_statUploads * inv,
                 m_statSegments * inv, m_statSubmits * inv, m_statL2H * inv,
                 l2hMsPerSec, l2hAvgPx, m_statL2HMaxW, m_statL2HMaxH,
                 m_statCapOverflows * inv, m_statPresentFallback * inv,
                 m_statFenceWaits * inv);
    m_statPrims = m_statCluts = m_statUploads = m_statSegments =
        m_statSubmits = m_statL2H = m_statCapOverflows =
            m_statPresentFallback = m_statFenceWaits = m_statL2HPixels = 0u;
    m_statL2HMaxW = m_statL2HMaxH = 0u;
    m_statLastReport = now;
  }

  void uploadNibblesLocked(const uint8_t* data, uint32_t sizeBytes,
                           uint32_t remPixels) {
    const uint32_t startOffset = m_t4PendingNibble ? 1u : 0u;
    const uint32_t totalNibbles = startOffset + sizeBytes * 2u;
    const uint32_t pixels = std::min(totalNibbles, remPixels);
    const uint32_t outBytes = (pixels + 1u) / 2u;
    const uint32_t alignedBytes = (outBytes + 3u) & ~3u;
    ensureSlotCapacityLocked(0u, 0u, alignedBytes, 0u);
    beginSlotLocked();
    FrameSlot& s = m_ctx.slot(m_curSlot);
    const uint32_t srcOffset = m_uploadBytesUsed;
    uint8_t* dst =
        static_cast<uint8_t*>(s.uploadStagingBuf.mapped) + srcOffset;

    if (!m_t4PendingNibble) {
      std::memcpy(dst, data, outBytes);
    } else {
      uint8_t prev = m_t4CarryNibble;
      for (uint32_t i = 0u; i < outBytes; ++i) {
        const uint8_t cur = (i < sizeBytes) ? data[i] : 0u;
        dst[i] = static_cast<uint8_t>((prev & 0x0Fu) | ((cur & 0x0Fu) << 4u));
        prev = (cur >> 4u) & 0x0Fu;
      }
    }
    m_uploadBytesUsed += alignedBytes;

    if (m_transferState.copiedPixels + pixels < m_transferState.totalPixels &&
        (pixels & 1u) != 0u && totalNibbles > pixels) {
      m_t4PendingNibble = true;
      const uint32_t lastByteIdx = (pixels - startOffset) / 2u;
      m_t4CarryNibble =
          (lastByteIdx < sizeBytes) ? ((data[lastByteIdx] >> 4u) & 0x0Fu) : 0u;
    } else {
      m_t4PendingNibble = false;
    }

    queueUploadLocked(m_transferState.copiedPixels, pixels, srcOffset, 0u);
    m_transferState.copiedPixels += pixels;
    m_transferState.x =
        m_transfer.trxpos.dsax +
        (m_transferState.copiedPixels % m_transfer.trxreg.rrw);
    m_transferState.y =
        m_transfer.trxpos.dsay +
        (m_transferState.copiedPixels / m_transfer.trxreg.rrw);
  }

  void queueUploadLocked(uint32_t startPixel, uint32_t pixelCount,
                         uint32_t srcByteOffset, uint32_t srcNibbleOffset) {
    const uint32_t dbw = std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u);
    const PageSpan dstSpan = computePageSpan(
        m_transfer.bitbltbuf.dbp, dbw, m_transfer.bitbltbuf.dpsm,
        m_transfer.trxpos.dsax, m_transfer.trxpos.dsay,
        m_transfer.trxpos.dsax + m_transfer.trxreg.rrw - 1u,
        m_transfer.trxpos.dsay + m_transfer.trxreg.rrh - 1u);

    const bool differentTransfer = (m_transferSeq != m_segLastUploadSeq);
    if (m_segDrawPages.overlapsSpan(dstSpan) ||
        m_segTexReadPages.overlapsSpan(dstSpan) ||
        m_segClutReadPages.overlapsSpan(dstSpan) ||
        (differentTransfer && m_segUploadPages.overlapsSpan(dstSpan))) {
      flushSegmentLocked();
    }

    UploadPushConstants pc{};
    pc.dbp = m_transfer.bitbltbuf.dbp;
    pc.dbw = dbw;
    pc.dpsm = m_transfer.bitbltbuf.dpsm;
    pc.dsax = m_transfer.trxpos.dsax;
    pc.dsay = m_transfer.trxpos.dsay;
    pc.rrw = m_transfer.trxreg.rrw;
    pc.startPixel = startPixel;
    pc.pixelCount = pixelCount;
    pc.srcByteOffset = srcByteOffset;
    pc.srcNibbleOffset = srcNibbleOffset;

    m_segUploads.push_back(pc);
    m_segUploadPages.markSpan(dstSpan);
    m_segLastUploadSeq = m_transferSeq;
    ++m_statUploads;
  }

  void dispatchLocalToLocalLocked() {
    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t rrh = m_transfer.trxreg.rrh;
    if (rrw == 0u || rrh == 0u) {
      m_transferState.direction = 3u;
      return;
    }
    beginSlotLocked();
    flushSegmentLocked();

    emitBarrierLocked(
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

    const uint32_t sbw = std::max<uint32_t>(m_transfer.bitbltbuf.sbw, 1u);
    const uint32_t dbw = std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u);
    const PageSpan srcSpan = computePageSpan(
        m_transfer.bitbltbuf.sbp, sbw, m_transfer.bitbltbuf.spsm,
        m_transfer.trxpos.ssax, m_transfer.trxpos.ssay,
        m_transfer.trxpos.ssax + rrw - 1u, m_transfer.trxpos.ssay + rrh - 1u);
    const PageSpan dstSpan = computePageSpan(
        m_transfer.bitbltbuf.dbp, dbw, m_transfer.bitbltbuf.dpsm,
        m_transfer.trxpos.dsax, m_transfer.trxpos.dsay,
        m_transfer.trxpos.dsax + rrw - 1u, m_transfer.trxpos.dsay + rrh - 1u);

    BlitL2LPushConstants pc{};
    pc.sbp = m_transfer.bitbltbuf.sbp;
    pc.sbw = sbw;
    pc.spsm = m_transfer.bitbltbuf.spsm;
    pc.ssax = m_transfer.trxpos.ssax;
    pc.ssay = m_transfer.trxpos.ssay;
    pc.dbp = m_transfer.bitbltbuf.dbp;
    pc.dbw = dbw;
    pc.dpsm = m_transfer.bitbltbuf.dpsm;
    pc.dsax = m_transfer.trxpos.dsax;
    pc.dsay = m_transfer.trxpos.dsay;
    pc.rrw = rrw;
    pc.rrh = rrh;
    pc.dir = m_transfer.trxpos.dir;

    const uint32_t gx = (rrw + 15u) / 16u;
    const uint32_t gy = (rrh + 15u) / 16u;
    FrameSlot& s = m_ctx.slot(m_curSlot);
    vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                      m_pipelines.blitL2LPipeline());

    if (!spansOverlap(srcSpan, dstSpan)) {
      pc.mode = 0u;
      vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                         sizeof(pc), &pc);
      vkCmdDispatch(s.cmdBuf, gx, gy, 1u);
    } else {
      pc.mode = 1u;
      vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                         sizeof(pc), &pc);
      vkCmdDispatch(s.cmdBuf, gx, gy, 1u);

      emitBarrierLocked(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_READ_BIT);

      pc.mode = 2u;
      vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                         sizeof(pc), &pc);
      vkCmdDispatch(s.cmdBuf, gx, gy, 1u);
    }

    emitBarrierLocked(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_SHADER_WRITE_BIT);
    m_transferState.copiedPixels = rrw * rrh;
    m_transferState.direction = 3u;
  }

  void downloadVramToHostLocked(std::vector<uint8_t>& out) {
    beginSlotLocked();
    flushSegmentLocked();
    emitBarrierLocked(
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy region{0u, 0u, kVramBytes};
    vkCmdCopyBuffer(m_ctx.slot(m_curSlot).cmdBuf, m_ctx.vramBuf().buffer,
                    m_ctx.vramTransferBuf().buffer, 1u, &region);
    submitSlotLocked(true);
    m_ctx.invalidateMappedRange(m_ctx.vramTransferBuf(), 0u, kVramBytes);
    out.resize(kVramBytes);
    std::memcpy(out.data(), m_ctx.vramTransferBuf().mapped, kVramBytes);
  }

  void performLocalToHostLocked() {
    ++m_statL2H;
    m_localToHostBuffer.clear();
    m_localToHostReadPos = 0u;

    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t rrh = m_transfer.trxreg.rrh;
    const uint32_t sbw = std::max<uint32_t>(m_transfer.bitbltbuf.sbw, 1u);
    const uint8_t spsm = m_transfer.bitbltbuf.spsm;
    const uint32_t bpp = static_cast<uint32_t>(
        GSMem::BitsPerPixel(static_cast<GSMem::PixelStorageMode>(spsm)));
    const uint32_t total = rrw * rrh;
    m_statL2HPixels += total;
    if (rrw > m_statL2HMaxW) m_statL2HMaxW = rrw;
    if (rrh > m_statL2HMaxH) m_statL2HMaxH = rrh;
    if (total == 0u) return;

    m_localToHostBuffer.reserve((static_cast<size_t>(total) * bpp + 7u) / 8u);

    // Fast path: read ONLY the requested rrw x rrh pixels via compute shader
    // instead of downloading all 4 MiB of VRAM over PCIe.
    if (total <= kMaxL2HFastPixels) {
      beginSlotLocked();
      flushSegmentLocked();
      emitBarrierLocked(
          VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
          VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
          VK_ACCESS_2_SHADER_READ_BIT);

      ReadbackL2HPushConstants pc{};
      pc.sbp = m_transfer.bitbltbuf.sbp;
      pc.sbw = sbw;
      pc.spsm = spsm;
      pc.ssax = m_transfer.trxpos.ssax;
      pc.ssay = m_transfer.trxpos.ssay;
      pc.rrw = rrw;
      pc.rrh = rrh;

      const uint32_t doneSlot = m_curSlot;
      FrameSlot& s = m_ctx.slot(doneSlot);
      vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                        m_pipelines.readbackL2HPipeline());
      vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                         sizeof(pc), &pc);
      vkCmdDispatch(s.cmdBuf, (rrw + 15u) / 16u, (rrh + 15u) / 16u, 1u);
      emitBarrierLocked(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_HOST_BIT,
                        VK_ACCESS_2_HOST_READ_BIT);
      submitSlotLocked(true);

      const VkDeviceSize readBytes = static_cast<VkDeviceSize>(total) * 4u;
      m_ctx.invalidateMappedRange(s.presentReadbackBuf, 0u, readBytes);
      const auto* vals =
          static_cast<const uint32_t*>(s.presentReadbackBuf.mapped);
      packL2HPixels(vals, total, bpp);
    } else {
      std::vector<uint8_t> vram;
      downloadVramToHostLocked(vram);
      std::vector<uint32_t> vals(total);
      for (uint32_t p = 0u; p < total; ++p) {
        vals[p] = readVramHost(vram.data(), spsm, m_transfer.bitbltbuf.sbp, sbw,
                               (p % rrw) + m_transfer.trxpos.ssax,
                               (p / rrw) + m_transfer.trxpos.ssay);
      }
      packL2HPixels(vals.data(), total, bpp);
    }

    m_transferState.copiedPixels = total;
    m_transferState.localToHostPendingBytes = m_localToHostBuffer.size();
  }

  void packL2HPixels(const uint32_t* vals, uint32_t total, uint32_t bpp) {
    for (uint32_t pixel = 0u; pixel < total; ++pixel) {
      const uint32_t value = vals[pixel];
      switch (bpp) {
        case 32:
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 8u));
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 16u));
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 24u));
          break;
        case 24:
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 8u));
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 16u));
          break;
        case 16:
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value >> 8u));
          break;
        case 8:
          m_localToHostBuffer.push_back(static_cast<uint8_t>(value));
          break;
        case 4: {
          if ((pixel & 1u) != 0u) break;
          const uint32_t next = (pixel + 1u < total) ? vals[pixel + 1u] : 0u;
          m_localToHostBuffer.push_back(
              static_cast<uint8_t>((value & 0x0Fu) | ((next & 0x0Fu) << 4u)));
          break;
        }
        default:
          break;
      }
    }
  }

  bool recordSingleFramePresentLocked(const GSFrameReg& frame, uint32_t width,
                                      uint32_t height, uint32_t ox, uint32_t oy,
                                      bool baseIsPages) {
    flushSegmentLocked();
    emitBarrierLocked(
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT);

    PresentPushConstants pc{};
    pc.width = width;
    pc.height = height;
    pc.crtFlags = 1u;
    pc.fbp1 = baseIsPages ? GSInternal::framePageBaseToBlock(frame.fbp)
                          : frame.fbp;
    pc.fbw1 = frame.fbw;
    pc.psm1 = frame.psm;
    pc.origin1XY = ox | (oy << 16u);
    pc.size1WH = width | (height << 16u);

    FrameSlot& s = m_ctx.slot(m_curSlot);
    vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                      m_pipelines.presentPipeline());
    vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                       sizeof(pc), &pc);
    vkCmdDispatch(s.cmdBuf, (width + 15u) / 16u, (height + 15u) / 16u, 1u);
    emitBarrierLocked(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    return true;
  }

  bool recordPresentLocked(const GSPresentationRequest& req,
                           PresentationFrame& outMeta) {
    const bool enable1 = (req.pmode & 1ull) != 0ull;
    const bool enable2 = (req.pmode & 2ull) != 0ull;
    const bool mmod = ((req.pmode >> 5u) & 1ull) != 0ull;
    const bool amod = ((req.pmode >> 6u) & 1ull) != 0ull;
    const bool slbg = ((req.pmode >> 7u) & 1ull) != 0ull;
    const uint32_t alp = static_cast<uint32_t>((req.pmode >> 8u) & 0xFFu);

    const GSFrameReg f1 = decodeDisplayFrame(req.dispfb1);
    const GSFrameReg f2 = decodeDisplayFrame(req.dispfb2);
    const uint32_t ox1 = static_cast<uint32_t>((req.dispfb1 >> 32u) & 0x7FFu);
    const uint32_t oy1 = static_cast<uint32_t>((req.dispfb1 >> 43u) & 0x7FFu);
    const uint32_t ox2 = static_cast<uint32_t>((req.dispfb2 >> 32u) & 0x7FFu);
    const uint32_t oy2 = static_cast<uint32_t>((req.dispfb2 >> 43u) & 0x7FFu);
    uint32_t w1 = 0u, h1 = 0u, w2 = 0u, h2 = 0u;
    decodeDisplaySize(req.display1, w1, h1);
    decodeDisplaySize(req.display2, w2, h2);
    const bool valid1 = enable1 && hasDisplaySetup(req.display1, f1);
    const bool valid2 = enable2 && hasDisplaySetup(req.display2, f2);
    if (!valid1 && !valid2) return false;

    PresentPushConstants pc{};
    if (valid1 && valid2) {
      pc.width = std::max(w1, w2);
      pc.height = std::max(h1, h2);
      pc.crtFlags = 3u | (mmod ? 4u : 0u) | (amod ? 8u : 0u) |
                    (slbg ? 16u : 0u);
      pc.pmodeAlpBgRgb =
          alp | (static_cast<uint32_t>(req.bgcolor & 0xFFFFFFu) << 8u);
      pc.fbp1 = GSInternal::framePageBaseToBlock(f1.fbp);
      pc.fbw1 = f1.fbw;
      pc.psm1 = f1.psm;
      pc.origin1XY = ox1 | (oy1 << 16u);
      pc.size1WH = w1 | (h1 << 16u);
      pc.fbp2 = GSInternal::framePageBaseToBlock(f2.fbp);
      pc.fbw2 = f2.fbw;
      pc.psm2 = f2.psm;
      pc.origin2XY = ox2 | (oy2 << 16u);
      pc.size2WH = w2 | (h2 << 16u);
      outMeta.displayFbp = f1.fbp;
      outMeta.sourceFbp = f1.fbp;
      outMeta.usedPreferred = false;
    } else {
      const GSFrameReg& df = valid1 ? f1 : f2;
      const uint32_t ox = valid1 ? ox1 : ox2;
      const uint32_t oy = valid1 ? oy1 : oy2;
      pc.width = valid1 ? w1 : w2;
      pc.height = valid1 ? h1 : h2;
      pc.crtFlags = 1u;

      const bool usePref =
          req.hasPreferredSource && req.preferredDestFbp == df.fbp &&
          (req.preferredSource.fbw != 0u || req.preferredSource.fbp != df.fbp);
      if (usePref) {
        pc.fbp1 = req.preferredSource.fbp;
        pc.fbw1 = req.preferredSource.fbw;
        pc.psm1 = req.preferredSource.psm;
        pc.origin1XY = 0u;
        outMeta.sourceFbp = req.preferredSource.fbp;
        outMeta.usedPreferred = true;
      } else {
        pc.fbp1 = GSInternal::framePageBaseToBlock(df.fbp);
        pc.fbw1 = df.fbw;
        pc.psm1 = df.psm;
        pc.origin1XY = ox | (oy << 16u);
        outMeta.sourceFbp = df.fbp;
        outMeta.usedPreferred = false;
      }
      pc.size1WH = pc.width | (pc.height << 16u);
      outMeta.displayFbp = df.fbp;
    }

    outMeta.width = pc.width;
    outMeta.height = pc.height;

    flushSegmentLocked();
    emitBarrierLocked(
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT);

    FrameSlot& s = m_ctx.slot(m_curSlot);
    vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE,
                      m_pipelines.presentPipeline());
    vkCmdPushConstants(s.cmdBuf, m_pipelines.layout(), kAllPushStages, 0u,
                       sizeof(pc), &pc);
    vkCmdDispatch(s.cmdBuf, (pc.width + 15u) / 16u, (pc.height + 15u) / 16u,
                  1u);
    emitBarrierLocked(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    return true;
  }

  VkContext m_ctx;
  VkPipelines m_pipelines;
  const GSRegisters* m_displayRegs = nullptr;
  bool m_async = false;
  bool m_perfLog = false;
  uint8_t* m_hostVram = nullptr;
  uint32_t m_hostVramSize = 0u;

  // Producer-only staging state (accessed only on GameThread)
  CmdChunk m_localChunk;
  bool m_prodStateValid = false;
  GSDrawState m_prodLastState{};
  std::array<uint32_t, 2> m_prodClutCbp{UINT32_MAX, UINT32_MAX};
  uint64_t m_prodLastVSync = 0u;

  // Async producer -> VkGSThread queue
  mutable std::mutex m_queueMutex;
  mutable std::condition_variable m_queueReady;
  mutable std::condition_variable m_queueProgress;
  std::vector<CmdChunk> m_queue;
  std::atomic<bool> m_queueEmpty{true};
  uint64_t m_chunksSubmitted = 0u;
  uint64_t m_chunksCompleted = 0u;
  bool m_workerStop = false;
  std::thread m_worker;

  // Worker-side Vulkan recording state
  mutable std::mutex m_recordMutex;
  mutable std::array<std::mutex, kFramesInFlight> m_slotFenceMutex;

  bool m_workerDrawStateValid = false;
  GSDrawState m_workerDrawState{};

  uint32_t m_curSlot = 0u;
  bool m_cmdOpen = false;

  uint32_t m_vertexCount = 0u;
  uint32_t m_drawStateCount = 0u;
  uint32_t m_uploadBytesUsed = 0u;
  uint32_t m_clutOpsCount = 0u;

  std::vector<UploadPushConstants> m_segUploads;
  std::vector<DrawRange> m_segDraws;
  uint32_t m_segClutsStart = 0u;
  uint32_t m_segClutsCount = 0u;
  PageBitmask m_segUploadPages{};
  PageBitmask m_segClutReadPages{};
  PageBitmask m_segTexReadPages{};
  PageBitmask m_segDrawPages{};
  uint64_t m_transferSeq = 0u;
  uint64_t m_segLastUploadSeq = 0u;

  bool m_hasLastDrawState = false;
  GSDrawState m_lastSourceState{};
  uint32_t m_lastSourceClutSlot = UINT32_MAX;
  GpuDrawState m_lastDrawState{};
  uint32_t m_lastDrawStateIdx = 0u;
  uint64_t m_lastTargetKey = UINT64_MAX;
  uint64_t m_lastTexKey = UINT64_MAX;

  uint32_t m_localClutOffset = 0u;
  uint32_t m_curClutSlot = 0u;
  std::array<uint32_t, 2> m_clutCbp{UINT32_MAX, UINT32_MAX};

  PageBitmask m_dirtyDrawPages{};
  bool m_texFlushPending = false;

  GSTransferCommand m_transfer{};
  GSTransferSnapshot m_transferState{};
  std::array<uint8_t, 4> m_uploadCarry{};
  uint32_t m_uploadCarryBytes = 0u;
  bool m_t4PendingNibble = false;
  uint8_t m_t4CarryNibble = 0u;
  std::vector<uint8_t> m_localToHostBuffer;
  size_t m_localToHostReadPos = 0u;

  mutable std::mutex m_presentMutex;
  int32_t m_lastSubmittedPresentSlot = -1;
  uint64_t m_lastSubmittedPresentSeq = 0u;
  uint64_t m_cachedPresentSeq = 0u;
  PresentationFrame m_cachedPresentFrame{};

  uint64_t m_statPrims = 0u;
  uint64_t m_statCluts = 0u;
  uint64_t m_statUploads = 0u;
  uint64_t m_statSegments = 0u;
  uint64_t m_statSubmits = 0u;
  uint64_t m_statL2H = 0u;
  uint64_t m_statL2HPixels = 0u;
  uint32_t m_statL2HMaxW = 0u;
  uint32_t m_statL2HMaxH = 0u;
  std::atomic<uint64_t> m_statL2HWaitNs{0u};
  uint64_t m_statCapOverflows = 0u;
  uint64_t m_statPresentFallback = 0u;
  uint64_t m_statFenceWaits = 0u;
  std::chrono::steady_clock::time_point m_statLastReport{};
};

}  // namespace

std::unique_ptr<GSRasterBackend> createVulkanGSBackend(
    const GSRegisters* displayRegs) {
  auto backend = std::make_unique<GSVulkanBackend>(displayRegs);
  if (!backend->initVulkan()) {
    return nullptr;
  }
  return backend;
}
