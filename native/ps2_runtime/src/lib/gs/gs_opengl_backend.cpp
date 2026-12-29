#include "runtime/gs/gs_opengl_backend.h"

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
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "ThreadNaming.h"
#include "opengl/gs_gl_context.h"
#include "opengl/gs_gl_programs.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/ps2_gs_common.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "runtime/ps2_memory.h"
#include "vulkan/gs_vk_types.h"

namespace {

using namespace ps2_gs_gl;
using ps2_gs_vk::ClutLoadOp;
using ps2_gs_vk::DrawHazardCheck;
using ps2_gs_vk::GpuDrawState;
using ps2_gs_vk::GpuVertex;
using ps2_gs_vk::PageBitmask;
using ps2_gs_vk::PageSpan;
using ps2_gs_vk::SegmentDrawInfo;
using ps2_gs_vk::SegmentHazardTracker;
using ps2_gs_vk::computePageSpan;
using ps2_gs_vk::spansOverlap;

static_assert(sizeof(ClutLoadOp) == 36u,
              "ClutLoadOp layout must match GLSL std430 struct");

constexpr uint32_t kVramBytes = ps2_gs_vk::kVramBytes;
constexpr uint32_t kHostFrameWidth = ps2_gs_vk::kHostFrameWidth;
constexpr uint32_t kHostFrameHeight = ps2_gs_vk::kHostFrameHeight;
constexpr uint32_t kPresentBufBytes = ps2_gs_vk::kPresentBufBytes;
constexpr uint32_t kRenderExtent = 2048u;
constexpr float kInvRenderExtent = 1.0f / static_cast<float>(kRenderExtent);
constexpr uint32_t kDefaultDisplayWidth = 640u;
constexpr uint32_t kDefaultDisplayHeight = 448u;
constexpr uint32_t kGlClutSlots = 4096u;
constexpr uint32_t kGlClutSlotBytes = 1024u;  // 256 x uint32

// Streaming ring sizing (~30 MiB total across all 3 slots, safe on 512 MiB GPUs).
constexpr uint32_t kRingSlots = 3u;
constexpr uint32_t kMaxVerticesPerSlice = 131072u;  // ~4.5 MiB / slice
constexpr uint32_t kMaxDrawStatesPerSlice = 16384u;  // 1 MiB / slice
constexpr uint32_t kUploadStagingPerSlice = 4u * 1024u * 1024u;
constexpr uint32_t kMaxClutOpsPerSlice = 4096u;
constexpr uint32_t kPresentRingSlots = 2u;

// SSBO binding indices shared across all GLSL 430 Core shaders.
constexpr GLuint kBindVram = 0u;
constexpr GLuint kBindScratch = 1u;
constexpr GLuint kBindHwClut = 2u;
constexpr GLuint kBindClutSnaps = 3u;
constexpr GLuint kBindDrawStates = 4u;
constexpr GLuint kBindUpload = 5u;
constexpr GLuint kBindOutput = 6u;
constexpr GLuint kBindClutOps = 7u;

constexpr size_t kStageBatchSize = 256u;
constexpr size_t kStageWakeSize = 16u;
constexpr size_t kMaxQueuedChunks = 1024u;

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

class GSOpenGLBackend final : public GSRasterBackend {
 public:
  explicit GSOpenGLBackend(const GSRegisters* displayRegs)
      : m_displayRegs(displayRegs),
        m_async(displayRegs != nullptr),
        m_perfLog(std::getenv("PS2X_PERF_LOG") != nullptr) {
    static std::once_flag lutOnce;
    std::call_once(lutOnce, []() { GSMem::InitLookupTables(); });
    m_cpuVerts.reserve(65536u);
    m_cpuDrawStates.reserve(4096u);
    m_cpuUploadStaging.reserve(262144u);
    m_segUploads.reserve(256u);
    m_segCluts.reserve(256u);
    m_segDraws.reserve(256u);
    m_localChunk.cmds.reserve(kStageBatchSize + 8u);
    m_localChunk.uploadBytes.reserve(65536u);
    m_statLastReport = std::chrono::steady_clock::now();
  }

  ~GSOpenGLBackend() override {
    if (m_async && m_worker.joinable()) {
      {
        std::lock_guard<std::mutex> qlock(m_queueMutex);
        m_workerStop = true;
      }
      m_queueReady.notify_all();
      m_worker.join();
    } else if (m_ctx.isReady()) {
      destroyGlResources();
      m_ctx.shutdown();
    }
  }

  bool initOpenGL() {
    if (m_displayRegs) {
      m_prodLastVSync =
          m_displayRegs->vsyncTick.load(std::memory_order_acquire);
    }
    if (!m_async) {
      if (!initContextAndResourcesOnCurrentThread()) return false;
      return true;
    }

    // Create and keep the OpenGL 4.3 Core context strictly on GlGSThread so
    // the caller's raylib GL context on MainThread is never touched.
    std::promise<bool> readyPromise;
    std::future<bool> readyFuture = readyPromise.get_future();
    m_worker = std::thread(
        [this, p = std::move(readyPromise)]() mutable { runWorker(std::move(p)); });
    if (!readyFuture.get()) {
      m_worker.join();
      return false;
    }
    return true;
  }

  void Initialize(uint8_t* vram, uint32_t vramSize) override {
    runSyncOnWorker([this, vram, vramSize]() {
      resetTrackingOnGlThread();
      const GlProcs& gl = m_ctx.gl();
      std::vector<uint8_t> initBuf(kVramBytes, 0u);
      if (vram && vramSize > 0u) {
        std::memcpy(initBuf.data(), vram, std::min(vramSize, kVramBytes));
      }
      gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, m_vramBuf);
      gl.BufferSubData(GL_SHADER_STORAGE_BUFFER, 0, kVramBytes, initBuf.data());
      std::vector<uint8_t> zeroClut(kGlClutSlotBytes, 0u);
      gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, m_hwClutBuf);
      gl.BufferSubData(GL_SHADER_STORAGE_BUFFER, 0, kGlClutSlotBytes,
                       zeroClut.data());
      gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, m_clutSnapBuf);
      gl.BufferSubData(GL_SHADER_STORAGE_BUFFER, 0, kGlClutSlotBytes,
                       zeroClut.data());
      gl.MemoryBarrier(GL_ALL_BARRIER_BITS);
      glFinish();
    });
  }

  void Reset() override {
    runSyncOnWorker([this]() {
      resetTrackingOnGlThread();
      const GlProcs& gl = m_ctx.gl();
      std::vector<uint8_t> zeroVram(kVramBytes, 0u);
      gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, m_vramBuf);
      gl.BufferSubData(GL_SHADER_STORAGE_BUFFER, 0, kVramBytes,
                       zeroVram.data());
      gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, m_hwClutBuf);
      gl.BufferSubData(GL_SHADER_STORAGE_BUFFER, 0, kGlClutSlotBytes,
                       zeroVram.data());
      gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, m_clutSnapBuf);
      gl.BufferSubData(GL_SHADER_STORAGE_BUFFER, 0, kGlClutSlotBytes,
                       zeroVram.data());
      gl.MemoryBarrier(GL_ALL_BARRIER_BITS);
      glFinish();
    });
  }

  void Submit(const GSPrimitiveBatch& batch) override {
    if (batch.vertexCount == 0u || shouldCullPrimitive(batch)) return;
    if (!m_async) {
      m_workerDrawState = batch.state;
      m_workerDrawStateValid = true;
      submitPrimOnGlThread(batch.vertices, batch.vertexCount);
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
      loadClutOnGlThread(tex0, texclut);
      return;
    }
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
    cmd.payload.clut.tex0.cld = 1u;
    m_localChunk.cmds.push_back(cmd);
    maybeFlushProducerChunk(flushNow);
  }

  void BeginTransfer(const GSTransferCommand& command) override {
    if (!m_async) {
      beginTransferOnGlThread(command);
      return;
    }
    if (command.direction == 1u) {
      runSyncOnWorker([this, command]() { beginTransferOnGlThread(command); });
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
      uploadImageOnGlThread(data, sizeBytes);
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
    flushSegmentOnGlThread();
    glFinish();
  }

  void TextureFlush() override {
    if (!m_async) {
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
    runSyncOnWorker([this]() {
      flushSegmentOnGlThread();
      glFinish();
    });
  }

  PresentationFrame Present(const GSPresentationRequest& request) override {
    if (m_async) {
      // Never touch GameThread's m_localChunk from MainThread. Return the
      // latest frame latched asynchronously by GlGSThread.
      std::lock_guard<std::mutex> plock(m_presentMutex);
      return m_latestPresent;
    }
    return presentSyncOnGlThread(request);
  }

  bool ClearFramebuffer(const GSContext& context, uint32_t rgba) override {
    const uint8_t psm = context.frame.psm;
    const bool valid =
        context.frame.fbw != 0u &&
        (psm == GS_PSM_CT32 || psm == GS_PSM_CT24 || psm == GS_PSM_CT16 ||
         psm == GS_PSM_CT16S);
    if (!valid) return false;
    if (!m_async) {
      clearFramebufferOnGlThread(context, rgba);
      return true;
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
    uint32_t copied = 0u;
    runSyncOnWorker([this, dst, maxBytes, &copied]() {
      if (!dst || maxBytes == 0u ||
          m_localToHostReadPos >= m_localToHostBuffer.size()) {
        return;
      }
      const size_t count = std::min<size_t>(
          maxBytes, m_localToHostBuffer.size() - m_localToHostReadPos);
      std::memcpy(dst, m_localToHostBuffer.data() + m_localToHostReadPos,
                  count);
      m_localToHostReadPos += count;
      m_transferState.localToHostPendingBytes =
          m_localToHostBuffer.size() - m_localToHostReadPos;
      copied = static_cast<uint32_t>(count);
    });
    return copied;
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
      writeVramOnGlThread(psm, base, bw, x, y, value);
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
    auto* self = const_cast<GSOpenGLBackend*>(this);
    self->runSyncOnWorker([self, &out]() {
      self->flushSegmentOnGlThread();
      const GlProcs& gl = self->m_ctx.gl();
      gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT |
                       GL_SHADER_STORAGE_BARRIER_BIT);
      out.resize(kVramBytes);
      gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, self->m_vramBuf);
      gl.GetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, kVramBytes, out.data());
    });
  }

  GSTransferSnapshot GetTransferSnapshot() const override {
    auto* self = const_cast<GSOpenGLBackend*>(this);
    GSTransferSnapshot snap{};
    self->runSyncOnWorker([self, &snap]() { snap = self->m_transferState; });
    return snap;
  }

 private:
  struct ScissorRect {
    int32_t x = 0;
    int32_t y = 0;
    int32_t w = 0;
    int32_t h = 0;
  };
  struct DrawRange {
    uint32_t firstVert = 0u;
    uint32_t vertCount = 0u;
    bool isLine = false;
    ScissorRect scissor{};
  };
  struct UploadOp {
    uint32_t params[10];
  };
  struct PresentReadbackSlot {
    GLuint buf = 0u;
    GLsync fence = nullptr;
    bool pending = false;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t displayFbp = 0u;
    uint32_t sourceFbp = 0u;
    bool usedPreferred = false;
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

  bool initContextAndResourcesOnCurrentThread() {
    if (!m_ctx.initialize()) return false;
    if (!m_programs.initialize(m_ctx) || !createGlResources()) {
      destroyGlResources();
      m_ctx.shutdown();
      return false;
    }
    if (m_perfLog) {
      std::fprintf(stderr, "[glgs] OpenGL 4.3 Core ready: renderer=\"%s\" interlock=%s\n",
                   m_ctx.rendererName().c_str(), m_ctx.interlockModeName());
    }
    return true;
  }

  bool createGlResources() {
    const GlProcs& gl = m_ctx.gl();

    // Prefer attachmentless FBO (core in OpenGL 4.3); fall back to dummy R8 RBO
    // only if a quirky driver reports incomplete status.
    gl.GenFramebuffers(1, &m_fbo);
    gl.BindFramebuffer(GL_FRAMEBUFFER, m_fbo);
    gl.FramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH,
                             kRenderExtent);
    gl.FramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_HEIGHT,
                             kRenderExtent);
    if (gl.CheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
      gl.GenRenderbuffers(1, &m_fallbackRbo);
      gl.BindRenderbuffer(GL_RENDERBUFFER, m_fallbackRbo);
      gl.RenderbufferStorage(GL_RENDERBUFFER, GL_R8, kRenderExtent,
                             kRenderExtent);
      gl.FramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                 GL_RENDERBUFFER, m_fallbackRbo);
      if (gl.CheckFramebufferStatus(GL_FRAMEBUFFER) !=
          GL_FRAMEBUFFER_COMPLETE) {
        return false;
      }
    }

    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);

    auto makeSsbo = [&](GLuint& buf, GLsizeiptr bytes, GLenum usage) {
      gl.GenBuffers(1, &buf);
      gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
      gl.BufferData(GL_SHADER_STORAGE_BUFFER, bytes, nullptr, usage);
    };

    makeSsbo(m_vramBuf, kVramBytes, GL_DYNAMIC_COPY);
    makeSsbo(m_scratchBuf, kVramBytes, GL_DYNAMIC_COPY);
    makeSsbo(m_hwClutBuf, kGlClutSlotBytes, GL_DYNAMIC_COPY);
    makeSsbo(m_clutSnapBuf,
             static_cast<GLsizeiptr>(kGlClutSlots) * kGlClutSlotBytes,
             GL_DYNAMIC_COPY);
    makeSsbo(m_drawStateBuf,
             static_cast<GLsizeiptr>(kRingSlots) * kMaxDrawStatesPerSlice *
                 sizeof(GpuDrawState),
             GL_STREAM_DRAW);
    makeSsbo(m_uploadBuf,
             static_cast<GLsizeiptr>(kRingSlots) * kUploadStagingPerSlice,
             GL_STREAM_DRAW);
    makeSsbo(m_clutOpsBuf,
             static_cast<GLsizeiptr>(kRingSlots) * kMaxClutOpsPerSlice *
                 sizeof(ClutLoadOp),
             GL_STREAM_DRAW);
    // Device-local compute output SSBO (never mapped/read directly by CPU)
    // plus separate host-pinned staging buffers (never bound as SSBO) so
    // drivers like NVIDIA do not migrate SSBOs between VRAM and host RAM.
    makeSsbo(m_readbackGpuBuf, kPresentBufBytes, GL_DYNAMIC_COPY);
    gl.GenBuffers(1, &m_readbackHostBuf);
    gl.BindBuffer(GL_COPY_WRITE_BUFFER, m_readbackHostBuf);
    gl.BufferData(GL_COPY_WRITE_BUFFER, kPresentBufBytes, nullptr,
                  GL_STREAM_READ);

    for (auto& slot : m_presentRing) {
      gl.GenBuffers(1, &slot.buf);
      gl.BindBuffer(GL_COPY_WRITE_BUFFER, slot.buf);
      gl.BufferData(GL_COPY_WRITE_BUFFER, kPresentBufBytes, nullptr,
                    GL_STREAM_READ);
      slot.fence = nullptr;
      slot.pending = false;
    }

    gl.GenVertexArrays(1, &m_rasterVao);
    gl.GenBuffers(1, &m_vertexBuf);
    gl.BindVertexArray(m_rasterVao);
    gl.BindBuffer(GL_ARRAY_BUFFER, m_vertexBuf);
    gl.BufferData(GL_ARRAY_BUFFER,
                  static_cast<GLsizeiptr>(kRingSlots) * kMaxVerticesPerSlice *
                      sizeof(GpuVertex),
                  nullptr, GL_STREAM_DRAW);

    const GLsizei stride = static_cast<GLsizei>(sizeof(GpuVertex));
    gl.EnableVertexAttribArray(0);
    gl.VertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride,
                           reinterpret_cast<const void*>(offsetof(GpuVertex, px)));
    gl.EnableVertexAttribArray(1);
    gl.VertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                           reinterpret_cast<const void*>(offsetof(GpuVertex, s)));
    gl.EnableVertexAttribArray(2);
    gl.VertexAttribPointer(
        2, 1, GL_FLOAT, GL_FALSE, stride,
        reinterpret_cast<const void*>(offsetof(GpuVertex, zDelta)));
    gl.EnableVertexAttribArray(3);
    gl.VertexAttribIPointer(
        3, 1, GL_UNSIGNED_INT, stride,
        reinterpret_cast<const void*>(offsetof(GpuVertex, zBase)));
    gl.EnableVertexAttribArray(4);
    gl.VertexAttribIPointer(
        4, 1, GL_UNSIGNED_INT, stride,
        reinterpret_cast<const void*>(offsetof(GpuVertex, rgba)));
    gl.EnableVertexAttribArray(5);
    gl.VertexAttribIPointer(
        5, 1, GL_UNSIGNED_INT, stride,
        reinterpret_cast<const void*>(offsetof(GpuVertex, drawIdFog)));
    gl.BindVertexArray(0);

    // Bind persistent SSBO slots once.
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, kBindVram, m_vramBuf);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, kBindScratch, m_scratchBuf);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, kBindHwClut, m_hwClutBuf);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, kBindClutSnaps, m_clutSnapBuf);
    gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, kBindOutput, m_readbackGpuBuf);
    return glGetError() == GL_NO_ERROR;
  }

  void destroyGlResources() {
    if (!m_ctx.isReady()) return;
    const GlProcs& gl = m_ctx.gl();
    for (auto& f : m_ringFences) {
      if (f) {
        gl.DeleteSync(f);
        f = nullptr;
      }
    }
    for (auto& slot : m_presentRing) {
      if (slot.fence) {
        gl.DeleteSync(slot.fence);
        slot.fence = nullptr;
      }
      if (slot.buf) {
        gl.DeleteBuffers(1, &slot.buf);
        slot.buf = 0u;
      }
      slot.pending = false;
    }
    m_programs.shutdown(gl);
    auto delBuf = [&](GLuint& b) {
      if (b) {
        gl.DeleteBuffers(1, &b);
        b = 0u;
      }
    };
    delBuf(m_vertexBuf);
    delBuf(m_readbackHostBuf);
    delBuf(m_readbackGpuBuf);
    delBuf(m_clutOpsBuf);
    delBuf(m_uploadBuf);
    delBuf(m_drawStateBuf);
    delBuf(m_clutSnapBuf);
    delBuf(m_hwClutBuf);
    delBuf(m_scratchBuf);
    delBuf(m_vramBuf);
    if (m_rasterVao) {
      gl.DeleteVertexArrays(1, &m_rasterVao);
      m_rasterVao = 0u;
    }
    if (m_fallbackRbo) {
      gl.DeleteRenderbuffers(1, &m_fallbackRbo);
      m_fallbackRbo = 0u;
    }
    if (m_fbo) {
      gl.DeleteFramebuffers(1, &m_fbo);
      m_fbo = 0u;
    }
  }

  void waitAndClearFence(GLsync& fence) {
    if (!fence) return;
    const GlProcs& gl = m_ctx.gl();
    gl.ClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, UINT64_MAX);
    gl.DeleteSync(fence);
    fence = nullptr;
  }

  void uploadRingSlice(GLuint buf, GLintptr sliceOffset, const void* src,
                       GLsizeiptr bytes) {
    if (bytes <= 0) return;
    const GlProcs& gl = m_ctx.gl();
    gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    void* dst = gl.MapBufferRange(
        GL_SHADER_STORAGE_BUFFER, sliceOffset, bytes,
        GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT);
    if (dst) {
      std::memcpy(dst, src, static_cast<size_t>(bytes));
      gl.UnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    } else {
      gl.BufferSubData(GL_SHADER_STORAGE_BUFFER, sliceOffset, bytes, src);
    }
  }

  // --- Async thread plumbing ---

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
    m_queueEmpty.store(false, std::memory_order_relaxed);
    qlock.unlock();
    m_queueReady.notify_one();
  }

  void runSyncOnWorker(std::function<void()> fn) {
    if (!m_async) {
      fn();
      return;
    }
    flushProducerChunk(true);
    std::unique_lock<std::mutex> qlock(m_queueMutex);
    m_syncWaiters.wait(qlock, [this]() { return !m_syncPending; });
    m_syncTask = std::move(fn);
    m_syncPending = true;
    m_syncDone = false;
    m_queueReady.notify_one();
    m_syncWaiters.wait(qlock, [this]() { return m_syncDone; });
    m_syncPending = false;
    m_syncWaiters.notify_all();
  }

  void runWorker(std::promise<bool> readyPromise) {
    ThreadNaming::SetCurrentThreadName("GlGSThread");
    if (!initContextAndResourcesOnCurrentThread()) {
      readyPromise.set_value(false);
      return;
    }
    readyPromise.set_value(true);

    std::vector<CmdChunk> batch;
    batch.reserve(64u);
    for (;;) {
      std::function<void()> syncFn;
      {
        std::unique_lock<std::mutex> qlock(m_queueMutex);
        m_queueReady.wait(qlock, [this]() {
          return m_workerStop || !m_queue.empty() ||
                 (m_syncPending && !m_syncDone);
        });
        if (!m_queue.empty()) {
          batch.swap(m_queue);
          m_queueEmpty.store(true, std::memory_order_relaxed);
        } else if (m_syncPending && !m_syncDone) {
          syncFn = std::move(m_syncTask);
        } else if (m_workerStop) {
          break;
        }
      }
      if (!batch.empty()) {
        m_queueProgress.notify_all();
        for (CmdChunk& chunk : batch) {
          for (const QueuedCmd& cmd : chunk.cmds) {
            executeCmdOnGlThread(cmd, chunk.uploadBytes);
          }
        }
        batch.clear();
      }
      if (syncFn) {
        syncFn();
        std::lock_guard<std::mutex> qlock(m_queueMutex);
        m_syncDone = true;
        m_syncWaiters.notify_all();
      }
    }

    destroyGlResources();
    m_ctx.shutdown();
  }

  void executeCmdOnGlThread(const QueuedCmd& cmd,
                            const std::vector<uint8_t>& uploadArena) {
    switch (cmd.kind) {
      case QueuedCmd::Kind::SetState:
        m_workerDrawState = cmd.payload.state;
        m_workerDrawStateValid = true;
        break;
      case QueuedCmd::Kind::SubmitPrim:
        if (m_workerDrawStateValid) {
          submitPrimOnGlThread(cmd.payload.prim.vertices,
                               cmd.payload.prim.vertexCount);
        }
        break;
      case QueuedCmd::Kind::LoadClut:
        loadClutOnGlThread(cmd.payload.clut.tex0, cmd.payload.clut.texclut);
        break;
      case QueuedCmd::Kind::BeginTransfer:
        beginTransferOnGlThread(cmd.payload.transfer);
        break;
      case QueuedCmd::Kind::UploadImage:
        uploadImageOnGlThread(uploadArena.data() + cmd.payload.upload.byteOffset,
                              cmd.payload.upload.sizeBytes);
        break;
      case QueuedCmd::Kind::TextureFlush:
        if (m_dirtyDrawPages.any()) m_texFlushPending = true;
        break;
      case QueuedCmd::Kind::ClearFramebuffer:
        clearFramebufferOnGlThread(cmd.payload.clear.context,
                                   cmd.payload.clear.rgba);
        break;
      case QueuedCmd::Kind::WriteVram:
        writeVramOnGlThread(cmd.payload.writeArgs[0], cmd.payload.writeArgs[1],
                            cmd.payload.writeArgs[2], cmd.payload.writeArgs[3],
                            cmd.payload.writeArgs[4], cmd.payload.writeArgs[5]);
        break;
      case QueuedCmd::Kind::CaptureFrame:
        captureFrameAsyncOnGlThread(cmd.payload.display);
        maybeReportPerfStats();
        break;
    }
  }

  // --- GL thread execution ---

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

  static ScissorRect makeScissorRect(const GSScissorReg& sc) {
    const int32_t x0 =
        static_cast<int32_t>(std::min<uint32_t>(sc.x0, kRenderExtent - 1u));
    const int32_t y0 =
        static_cast<int32_t>(std::min<uint32_t>(sc.y0, kRenderExtent - 1u));
    const int32_t x1 =
        static_cast<int32_t>(std::min<uint32_t>(sc.x1, kRenderExtent - 1u));
    const int32_t y1 =
        static_cast<int32_t>(std::min<uint32_t>(sc.y1, kRenderExtent - 1u));
    if (x1 < x0 || y1 < y0) return {0, 0, 0, 0};
    return {x0, y0, x1 - x0 + 1, y1 - y0 + 1};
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

  static void emitPrimitiveVertices(const GSDrawState& st,
                                    const std::array<GSVertex, 3>& vertices,
                                    uint32_t drawId, GpuVertex* out) {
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
            static_cast<float>(static_cast<int>(v.x) -
                               (ctx.xyoffset.ofx >> 4)) +
                0.5f,
            static_cast<float>(static_cast<int>(v.y) -
                               (ctx.xyoffset.ofy >> 4)) +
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

  void clearSegmentTracking() {
    m_segUploads.clear();
    m_segCluts.clear();
    m_segDraws.clear();
    m_cpuVerts.clear();
    m_cpuDrawStates.clear();
    m_cpuUploadStaging.clear();
    m_hasLastDrawState = false;
    m_segHazards.clear();
    m_segLastUploadSeq = 0u;
  }

  void resetTrackingOnGlThread() {
    clearSegmentTracking();
    m_curClutSlot = 0u;
    m_clutCbp = {UINT32_MAX, UINT32_MAX};
    m_prodClutCbp = {UINT32_MAX, UINT32_MAX};
    m_prodStateValid = false;
    m_workerDrawStateValid = false;
    m_dirtyDrawPages.clear();
    m_texFlushPending = false;
    m_transfer = {};
    m_transferState = {};
    m_uploadCarryBytes = 0u;
    m_t4PendingNibble = false;
    m_localToHostBuffer.clear();
    m_localToHostReadPos = 0u;
    for (auto& slot : m_presentRing) {
      waitAndClearFence(slot.fence);
      slot.pending = false;
    }
    {
      std::lock_guard<std::mutex> plock(m_presentMutex);
      m_latestPresent = {};
    }
  }

  void flushSegmentOnGlThread() {
    if (m_segUploads.empty() && m_segCluts.empty() && m_segDraws.empty()) {
      return;
    }
    const GlProcs& gl = m_ctx.gl();
    const uint32_t ring = m_ringIdx;
    waitAndClearFence(m_ringFences[ring]);
    ++m_statSegments;

    // Phase 1: hoisted Host->Local uploads via compute shader.
    if (!m_segUploads.empty()) {
      const GLintptr sliceOff =
          static_cast<GLintptr>(ring) * kUploadStagingPerSlice;
      const GLsizeiptr bytes =
          static_cast<GLsizeiptr>(m_cpuUploadStaging.size());
      uploadRingSlice(m_uploadBuf, sliceOff, m_cpuUploadStaging.data(), bytes);
      gl.BindBufferRange(GL_SHADER_STORAGE_BUFFER, kBindUpload, m_uploadBuf,
                         sliceOff, kUploadStagingPerSlice);
      gl.UseProgram(m_programs.upload().id);
      for (const UploadOp& op : m_segUploads) {
        const GLuint groups = (op.params[7] + 255u) / 256u;
        gl.Uniform1uiv(m_programs.upload().uParams, 10, op.params);
        gl.DispatchCompute(groups, 1u, 1u);
      }
      gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    // Phase 2: all CLUT loads in 1 batched compute dispatch with shared memory.
    if (!m_segCluts.empty()) {
      const GLintptr sliceBytes =
          static_cast<GLintptr>(kMaxClutOpsPerSlice) * sizeof(ClutLoadOp);
      const GLintptr sliceOff = static_cast<GLintptr>(ring) * sliceBytes;
      const GLsizeiptr bytes =
          static_cast<GLsizeiptr>(m_segCluts.size() * sizeof(ClutLoadOp));
      uploadRingSlice(m_clutOpsBuf, sliceOff, m_segCluts.data(), bytes);
      gl.BindBufferRange(GL_SHADER_STORAGE_BUFFER, kBindClutOps, m_clutOpsBuf,
                         sliceOff, sliceBytes);
      gl.UseProgram(m_programs.clutLoad().id);
      const uint32_t batchParams[2] = {
          0u, static_cast<uint32_t>(m_segCluts.size())};
      gl.Uniform1uiv(m_programs.clutLoad().uParams, 2, batchParams);
      gl.DispatchCompute(1u, 1u, 1u);
      gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    // Phase 3: raster pass on attachmentless 2048x2048 FBO.
    if (!m_segDraws.empty()) {
      const GLintptr vertSliceVerts =
          static_cast<GLintptr>(ring) * kMaxVerticesPerSlice;
      const GLintptr vertSliceOff = vertSliceVerts * sizeof(GpuVertex);
      const GLsizeiptr vertBytes =
          static_cast<GLsizeiptr>(m_cpuVerts.size() * sizeof(GpuVertex));
      gl.BindBuffer(GL_ARRAY_BUFFER, m_vertexBuf);
      void* vdst = gl.MapBufferRange(
          GL_ARRAY_BUFFER, vertSliceOff, vertBytes,
          GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT);
      if (vdst) {
        std::memcpy(vdst, m_cpuVerts.data(), static_cast<size_t>(vertBytes));
        gl.UnmapBuffer(GL_ARRAY_BUFFER);
      } else {
        gl.BufferSubData(GL_ARRAY_BUFFER, vertSliceOff, vertBytes,
                         m_cpuVerts.data());
      }

      const GLintptr stateSliceBytes =
          static_cast<GLintptr>(kMaxDrawStatesPerSlice) * sizeof(GpuDrawState);
      const GLintptr stateSliceOff =
          static_cast<GLintptr>(ring) * stateSliceBytes;
      const GLsizeiptr stateBytes =
          static_cast<GLsizeiptr>(m_cpuDrawStates.size() * sizeof(GpuDrawState));
      uploadRingSlice(m_drawStateBuf, stateSliceOff, m_cpuDrawStates.data(),
                      stateBytes);
      gl.BindBufferRange(GL_SHADER_STORAGE_BUFFER, kBindDrawStates,
                         m_drawStateBuf, stateSliceOff, stateSliceBytes);

      gl.UseProgram(m_programs.raster().id);
      gl.Uniform2f(m_programs.raster().uInvRenderSize, kInvRenderExtent,
                   kInvRenderExtent);
      gl.BindFramebuffer(GL_FRAMEBUFFER, m_fbo);
      glViewport(0, 0, kRenderExtent, kRenderExtent);
      glEnable(GL_SCISSOR_TEST);
      gl.BindVertexArray(m_rasterVao);

      ScissorRect boundSc{0, 0, -1, -1};
      for (const DrawRange& dr : m_segDraws) {
        if (boundSc.x != dr.scissor.x || boundSc.y != dr.scissor.y ||
            boundSc.w != dr.scissor.w || boundSc.h != dr.scissor.h) {
          glScissor(dr.scissor.x, dr.scissor.y, dr.scissor.w, dr.scissor.h);
          boundSc = dr.scissor;
        }
        glDrawArrays(dr.isLine ? GL_LINES : GL_TRIANGLES,
                     static_cast<GLint>(vertSliceVerts + dr.firstVert),
                     static_cast<GLsizei>(dr.vertCount));
      }
      glDisable(GL_SCISSOR_TEST);
      gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
      m_dirtyDrawPages.clear();
      m_texFlushPending = false;
    }

    m_ringFences[ring] = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    m_ringIdx = (m_ringIdx + 1u) % kRingSlots;
    clearSegmentTracking();
  }

  void submitPrimOnGlThread(const std::array<GSVertex, 3>& vertices,
                            uint8_t /*vertexCount*/) {
    const GSDrawState& st = m_workerDrawState;
    const uint8_t primType = st.prim.type;
    const bool isLine =
        (primType == GS_PRIM_LINE || primType == GS_PRIM_LINESTRIP);
    const uint32_t vertsNeeded =
        (primType == GS_PRIM_SPRITE || primType == GS_PRIM_POINT)
            ? 6u
            : (isLine ? 2u : 3u);

    if (m_cpuVerts.size() + vertsNeeded > kMaxVerticesPerSlice ||
        m_cpuDrawStates.size() + 1u > kMaxDrawStatesPerSlice) {
      flushSegmentOnGlThread();
    }

    bool flushAfter = false;
    if (!m_segHazards.isSameAsLast(st)) {
      const SegmentDrawInfo info = m_segHazards.classifyDraw(st);
      const DrawHazardCheck haz = m_segHazards.checkDraw(info);
      if (haz.flushBefore) {
        flushSegmentOnGlThread();
      }
      m_segHazards.recordDraw(info);
      flushAfter = haz.flushAfter;
    }

    uint32_t drawStateIdx = m_lastDrawStateIdx;
    const bool sameSourceState =
        m_hasLastDrawState && m_lastSourceClutSlot == m_curClutSlot &&
        std::memcmp(&st, &m_lastSourceState, sizeof(GSDrawState)) == 0;
    if (!sameSourceState) {
      const GpuDrawState gpuState = packDrawState(st, m_curClutSlot);
      if (!m_hasLastDrawState ||
          std::memcmp(&gpuState, &m_lastDrawState, sizeof(GpuDrawState)) != 0) {
        drawStateIdx = static_cast<uint32_t>(m_cpuDrawStates.size());
        m_cpuDrawStates.push_back(gpuState);
        m_lastDrawState = gpuState;
        m_lastDrawStateIdx = drawStateIdx;
      }
      m_lastSourceState = st;
      m_lastSourceClutSlot = m_curClutSlot;
      m_hasLastDrawState = true;
    }

    const uint32_t vertStart = static_cast<uint32_t>(m_cpuVerts.size());
    m_cpuVerts.resize(vertStart + vertsNeeded);
    emitPrimitiveVertices(st, vertices, drawStateIdx,
                          m_cpuVerts.data() + vertStart);
    ++m_statPrims;

    const auto& ctx = st.context;
    const ScissorRect sc = makeScissorRect(ctx.scissor);
    if (!m_segDraws.empty() && m_segDraws.back().isLine == isLine &&
        m_segDraws.back().scissor.x == sc.x &&
        m_segDraws.back().scissor.y == sc.y &&
        m_segDraws.back().scissor.w == sc.w &&
        m_segDraws.back().scissor.h == sc.h &&
        m_segDraws.back().firstVert + m_segDraws.back().vertCount ==
            vertStart) {
      m_segDraws.back().vertCount += vertsNeeded;
    } else {
      m_segDraws.push_back({vertStart, vertsNeeded, isLine, sc});
    }

    if (flushAfter) {
      flushSegmentOnGlThread();
    }
  }

  void loadClutOnGlThread(const GSTex0Reg& tex0, const GSTexClutReg& texclut) {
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

    const uint32_t srcW =
        (tex0.csm == 0u) ? 1u : std::max<uint32_t>(texclut.cbw, 1u);
    const uint32_t maxX =
        (tex0.csm == 0u) ? 15u
                         : (static_cast<uint32_t>(texclut.cou) << 4u) + 255u;
    const uint32_t maxY = (tex0.csm == 0u) ? 15u : texclut.cov;
    const PageSpan clutSpan =
        computePageSpan(tex0.cbp, srcW, tex0.cpsm, 0u, 0u, maxX, maxY);

    if (m_segHazards.drawWritePages.overlapsSpan(clutSpan) ||
        m_segCluts.size() >= kMaxClutOpsPerSlice ||
        m_curClutSlot + 1u >= kGlClutSlots) {
      flushSegmentOnGlThread();
      if (m_curClutSlot + 1u >= kGlClutSlots) {
        const GlProcs& gl = m_ctx.gl();
        gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT |
                         GL_SHADER_STORAGE_BARRIER_BIT);
        gl.BindBuffer(GL_COPY_READ_BUFFER, m_hwClutBuf);
        gl.BindBuffer(GL_COPY_WRITE_BUFFER, m_clutSnapBuf);
        gl.CopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0,
                             kGlClutSlotBytes);
        m_curClutSlot = 0u;
      }
    }

    ++m_curClutSlot;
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
    m_segCluts.push_back(op);
    m_segHazards.clutReadPages.markSpan(clutSpan);
    ++m_statCluts;
  }

  void beginTransferOnGlThread(const GSTransferCommand& command) {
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
      dispatchLocalToLocalOnGlThread();
    } else if (command.direction == 1u) {
      performLocalToHostOnGlThread();
    }
  }

  void uploadImageOnGlThread(const uint8_t* data, uint32_t sizeBytes) {
    if (m_transfer.direction != 0u || m_transfer.trxreg.rrw == 0u ||
        m_transferState.copiedPixels >= m_transferState.totalPixels) {
      return;
    }
    const uint8_t dpsm = m_transfer.bitbltbuf.dpsm;
    const uint32_t remPixels =
        m_transferState.totalPixels - m_transferState.copiedPixels;

    if (dpsm == GS_PSM_T4 || dpsm == GS_PSM_T4HL || dpsm == GS_PSM_T4HH) {
      const uint32_t startOffset = m_t4PendingNibble ? 1u : 0u;
      const uint32_t totalNibbles = startOffset + sizeBytes * 2u;
      const uint32_t pixels = std::min(totalNibbles, remPixels);
      const uint32_t outBytes = (pixels + 1u) / 2u;
      const uint32_t alignedBytes = (outBytes + 3u) & ~3u;
      if (m_cpuUploadStaging.size() + alignedBytes > kUploadStagingPerSlice) {
        flushSegmentOnGlThread();
      }
      const uint32_t srcOffset =
          static_cast<uint32_t>(m_cpuUploadStaging.size());
      m_cpuUploadStaging.resize(srcOffset + alignedBytes, 0u);
      uint8_t* dst = m_cpuUploadStaging.data() + srcOffset;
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
      if (m_transferState.copiedPixels + pixels < m_transferState.totalPixels &&
          (pixels & 1u) != 0u && totalNibbles > pixels) {
        m_t4PendingNibble = true;
        const uint32_t lastByteIdx = (pixels - startOffset) / 2u;
        m_t4CarryNibble =
            (lastByteIdx < sizeBytes) ? ((data[lastByteIdx] >> 4u) & 0x0Fu)
                                      : 0u;
      } else {
        m_t4PendingNibble = false;
      }
      queueUploadOnGlThread(m_transferState.copiedPixels, pixels, srcOffset,
                            0u);
      m_transferState.copiedPixels += pixels;
      m_transferState.x =
          m_transfer.trxpos.dsax +
          (m_transferState.copiedPixels % m_transfer.trxreg.rrw);
      m_transferState.y =
          m_transfer.trxpos.dsay +
          (m_transferState.copiedPixels / m_transfer.trxreg.rrw);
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
    if (m_cpuUploadStaging.size() + alignedBytes > kUploadStagingPerSlice) {
      flushSegmentOnGlThread();
    }
    const uint32_t srcOffset = static_cast<uint32_t>(m_cpuUploadStaging.size());
    m_cpuUploadStaging.resize(srcOffset + alignedBytes, 0u);
    uint8_t* dst = m_cpuUploadStaging.data() + srcOffset;
    if (m_uploadCarryBytes > 0u) {
      std::memcpy(dst, m_uploadCarry.data(), m_uploadCarryBytes);
      std::memcpy(dst + m_uploadCarryBytes, data,
                  consumedBytes - m_uploadCarryBytes);
    } else {
      std::memcpy(dst, data, consumedBytes);
    }
    const uint32_t dataConsumed = consumedBytes - m_uploadCarryBytes;
    const uint32_t trailing = sizeBytes - dataConsumed;
    if (m_transferState.copiedPixels + pixels < m_transferState.totalPixels &&
        trailing > 0u && trailing < bppBytes) {
      std::memcpy(m_uploadCarry.data(), data + dataConsumed, trailing);
      m_uploadCarryBytes = trailing;
    } else {
      m_uploadCarryBytes = 0u;
    }
    queueUploadOnGlThread(m_transferState.copiedPixels, pixels, srcOffset, 0u);
    m_transferState.copiedPixels += pixels;
    m_transferState.x =
        m_transfer.trxpos.dsax +
        (m_transferState.copiedPixels % m_transfer.trxreg.rrw);
    m_transferState.y =
        m_transfer.trxpos.dsay +
        (m_transferState.copiedPixels / m_transfer.trxreg.rrw);
  }

  void queueUploadOnGlThread(uint32_t startPixel, uint32_t pixelCount,
                             uint32_t srcByteOffset, uint32_t srcNibbleOffset) {
    const uint32_t dbw = std::max<uint32_t>(m_transfer.bitbltbuf.dbw, 1u);
    const PageSpan dstSpan = computePageSpan(
        m_transfer.bitbltbuf.dbp, dbw, m_transfer.bitbltbuf.dpsm,
        m_transfer.trxpos.dsax, m_transfer.trxpos.dsay,
        m_transfer.trxpos.dsax + m_transfer.trxreg.rrw - 1u,
        m_transfer.trxpos.dsay + m_transfer.trxreg.rrh - 1u);

    const bool differentTransfer = (m_transferSeq != m_segLastUploadSeq);
    if (m_segHazards.drawWritePages.overlapsSpan(dstSpan) ||
        m_segHazards.texReadPages.overlapsSpan(dstSpan) ||
        m_segHazards.clutReadPages.overlapsSpan(dstSpan) ||
        m_segHazards.zReadPages.overlapsSpan(dstSpan) ||
        (differentTransfer && m_segHazards.uploadPages.overlapsSpan(dstSpan))) {
      std::vector<uint8_t> saved(m_cpuUploadStaging.begin() + srcByteOffset,
                                 m_cpuUploadStaging.end());
      m_cpuUploadStaging.resize(srcByteOffset);
      flushSegmentOnGlThread();
      m_cpuUploadStaging.swap(saved);
      srcByteOffset = 0u;
    }

    UploadOp op{};
    op.params[0] = m_transfer.bitbltbuf.dbp;
    op.params[1] = dbw;
    op.params[2] = m_transfer.bitbltbuf.dpsm;
    op.params[3] = m_transfer.trxpos.dsax;
    op.params[4] = m_transfer.trxpos.dsay;
    op.params[5] = m_transfer.trxreg.rrw;
    op.params[6] = startPixel;
    op.params[7] = pixelCount;
    op.params[8] = srcByteOffset;
    op.params[9] = srcNibbleOffset;
    m_segUploads.push_back(op);
    m_segHazards.uploadPages.markSpan(dstSpan);
    m_segLastUploadSeq = m_transferSeq;
    ++m_statUploads;
  }

  void dispatchLocalToLocalOnGlThread() {
    const uint32_t rrw = m_transfer.trxreg.rrw;
    const uint32_t rrh = m_transfer.trxreg.rrh;
    if (rrw == 0u || rrh == 0u) {
      m_transferState.direction = 3u;
      return;
    }
    flushSegmentOnGlThread();
    const GlProcs& gl = m_ctx.gl();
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

    uint32_t p[14] = {
        m_transfer.bitbltbuf.sbp,  sbw,
        m_transfer.bitbltbuf.spsm, m_transfer.trxpos.ssax,
        m_transfer.trxpos.ssay,    m_transfer.bitbltbuf.dbp,
        dbw,                       m_transfer.bitbltbuf.dpsm,
        m_transfer.trxpos.dsax,    m_transfer.trxpos.dsay,
        rrw,                       rrh,
        m_transfer.trxpos.dir,     0u,
    };

    const GLuint gx = (rrw + 15u) / 16u;
    const GLuint gy = (rrh + 15u) / 16u;
    gl.UseProgram(m_programs.blitL2L().id);
    if (!spansOverlap(srcSpan, dstSpan)) {
      p[13] = 0u;
      gl.Uniform1uiv(m_programs.blitL2L().uParams, 14, p);
      gl.DispatchCompute(gx, gy, 1u);
    } else {
      p[13] = 1u;
      gl.Uniform1uiv(m_programs.blitL2L().uParams, 14, p);
      gl.DispatchCompute(gx, gy, 1u);
      gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
      p[13] = 2u;
      gl.Uniform1uiv(m_programs.blitL2L().uParams, 14, p);
      gl.DispatchCompute(gx, gy, 1u);
    }
    gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    m_transferState.copiedPixels = rrw * rrh;
    m_transferState.direction = 3u;
  }

  void performLocalToHostOnGlThread() {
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
    if (total == 0u) return;

    flushSegmentOnGlThread();
    const GlProcs& gl = m_ctx.gl();
    m_localToHostBuffer.reserve((static_cast<size_t>(total) * bpp + 7u) / 8u);

    std::vector<uint32_t> vals(total);
    if (total <= ps2_gs_vk::kMaxL2HFastPixels && rrw <= kRenderExtent &&
        rrh <= kRenderExtent) {
      uint32_t p[7] = {m_transfer.bitbltbuf.sbp, sbw, spsm,
                       m_transfer.trxpos.ssax, m_transfer.trxpos.ssay, rrw,
                       rrh};
      gl.UseProgram(m_programs.readbackL2H().id);
      gl.Uniform1uiv(m_programs.readbackL2H().uParams, 7, p);
      gl.DispatchCompute((rrw + 15u) / 16u, (rrh + 15u) / 16u, 1u);
      gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
      const GLsizeiptr copyBytes = static_cast<GLsizeiptr>(total) * 4;
      gl.BindBuffer(GL_COPY_READ_BUFFER, m_readbackGpuBuf);
      gl.BindBuffer(GL_COPY_WRITE_BUFFER, m_readbackHostBuf);
      gl.CopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0,
                           copyBytes);
      gl.GetBufferSubData(GL_COPY_WRITE_BUFFER, 0, copyBytes, vals.data());
    } else {
      std::vector<uint8_t> vram(kVramBytes);
      gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT |
                       GL_SHADER_STORAGE_BARRIER_BIT);
      gl.BindBuffer(GL_SHADER_STORAGE_BUFFER, m_vramBuf);
      gl.GetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, kVramBytes, vram.data());
      for (uint32_t i = 0u; i < total; ++i) {
        vals[i] = readVramHost(vram.data(), spsm, m_transfer.bitbltbuf.sbp, sbw,
                               (i % rrw) + m_transfer.trxpos.ssax,
                               (i / rrw) + m_transfer.trxpos.ssay);
      }
    }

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
    m_transferState.copiedPixels = total;
    m_transferState.localToHostPendingBytes = m_localToHostBuffer.size();
  }

  void clearFramebufferOnGlThread(const GSContext& context, uint32_t rgba) {
    flushSegmentOnGlThread();
    const GlProcs& gl = m_ctx.gl();
    const uint8_t psm = context.frame.psm;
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
    const uint32_t fbp = GSInternal::framePageBaseToBlock(context.frame.fbp);
    const uint32_t fbw = std::max<uint32_t>(context.frame.fbw, 1u);
    uint32_t p[9] = {
        fbp,
        fbw,
        psm,
        sixteen ? static_cast<uint16_t>(context.frame.fbmsk)
                : context.frame.fbmsk,
        x0,
        y0,
        x1,
        y1,
        sixteen ? encodeFramePixelPSMCT16(r, g, b, a) : packRgba(r, g, b, a),
    };
    const uint32_t w = x1 - x0 + 1u;
    const uint32_t h = y1 - y0 + 1u;
    gl.UseProgram(m_programs.clear().id);
    gl.Uniform1uiv(m_programs.clear().uParams, 9, p);
    gl.DispatchCompute((w + 15u) / 16u, (h + 15u) / 16u, 1u);
    gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    m_dirtyDrawPages.markSpan(computePageSpan(fbp, fbw, psm, x0, y0, x1, y1));
  }

  void writeVramOnGlThread(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x,
                           uint32_t y, uint32_t value) {
    flushSegmentOnGlThread();
    const GlProcs& gl = m_ctx.gl();
    const uint32_t ring = m_ringIdx;
    waitAndClearFence(m_ringFences[ring]);
    const GLintptr sliceOff =
        static_cast<GLintptr>(ring) * kUploadStagingPerSlice;
    uploadRingSlice(m_uploadBuf, sliceOff, &value, 4);
    gl.BindBufferRange(GL_SHADER_STORAGE_BUFFER, kBindUpload, m_uploadBuf,
                       sliceOff, kUploadStagingPerSlice);
    uint32_t p[10] = {base, std::max(bw, 1u), psm & 0x3Fu, x, y, 1u,
                      0u,   1u,               0u,          0u};
    gl.UseProgram(m_programs.upload().id);
    gl.Uniform1uiv(m_programs.upload().uParams, 10, p);
    gl.DispatchCompute(1u, 1u, 1u);
    gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    m_ringFences[ring] = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    m_ringIdx = (m_ringIdx + 1u) % kRingSlots;
  }

  bool buildPresentParams(const GSPresentationRequest& req,
                          uint32_t (&p)[14], PresentationFrame& out) {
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

    std::memset(p, 0, sizeof(p));
    out = {};
    if (valid1 && valid2) {
      p[0] = std::max(w1, w2);
      p[1] = std::max(h1, h2);
      p[2] = 3u | (mmod ? 4u : 0u) | (amod ? 8u : 0u) | (slbg ? 16u : 0u);
      p[3] = alp | (static_cast<uint32_t>(req.bgcolor & 0xFFFFFFu) << 8u);
      p[4] = GSInternal::framePageBaseToBlock(f1.fbp);
      p[5] = f1.fbw;
      p[6] = f1.psm;
      p[7] = ox1 | (oy1 << 16u);
      p[8] = w1 | (h1 << 16u);
      p[9] = GSInternal::framePageBaseToBlock(f2.fbp);
      p[10] = f2.fbw;
      p[11] = f2.psm;
      p[12] = ox2 | (oy2 << 16u);
      p[13] = w2 | (h2 << 16u);
      out.displayFbp = f1.fbp;
      out.sourceFbp = f1.fbp;
    } else {
      const GSFrameReg& df = valid1 ? f1 : f2;
      const uint32_t ox = valid1 ? ox1 : ox2;
      const uint32_t oy = valid1 ? oy1 : oy2;
      p[0] = valid1 ? w1 : w2;
      p[1] = valid1 ? h1 : h2;
      p[2] = 1u;
      const bool usePref =
          req.hasPreferredSource && req.preferredDestFbp == df.fbp &&
          (req.preferredSource.fbw != 0u || req.preferredSource.fbp != df.fbp);
      if (usePref) {
        p[4] = req.preferredSource.fbp;
        p[5] = req.preferredSource.fbw;
        p[6] = req.preferredSource.psm;
        p[7] = 0u;
        out.sourceFbp = req.preferredSource.fbp;
        out.usedPreferred = true;
      } else {
        p[4] = GSInternal::framePageBaseToBlock(df.fbp);
        p[5] = df.fbw;
        p[6] = df.psm;
        p[7] = ox | (oy << 16u);
        out.sourceFbp = df.fbp;
      }
      p[8] = p[0] | (p[1] << 16u);
      out.displayFbp = df.fbp;
    }
    out.width = p[0];
    out.height = p[1];
    return true;
  }

  void harvestPresentSlot(PresentReadbackSlot& slot) {
    if (!slot.pending) return;
    waitAndClearFence(slot.fence);
    const GlProcs& gl = m_ctx.gl();
    PresentationFrame frame{};
    frame.width = slot.width;
    frame.height = slot.height;
    frame.displayFbp = slot.displayFbp;
    frame.sourceFbp = slot.sourceFbp;
    frame.usedPreferred = slot.usedPreferred;
    frame.pixels.assign(kPresentBufBytes, 0u);
    const GLsizeiptr copyBytes =
        static_cast<GLsizeiptr>(frame.height) * kHostFrameWidth * 4;
    gl.BindBuffer(GL_COPY_WRITE_BUFFER, slot.buf);
    void* mapped =
        gl.MapBufferRange(GL_COPY_WRITE_BUFFER, 0, copyBytes, GL_MAP_READ_BIT);
    if (mapped) {
      std::memcpy(frame.pixels.data(), mapped, static_cast<size_t>(copyBytes));
      gl.UnmapBuffer(GL_COPY_WRITE_BUFFER);
    } else {
      gl.GetBufferSubData(GL_COPY_WRITE_BUFFER, 0, copyBytes,
                          frame.pixels.data());
    }
    slot.pending = false;
    {
      std::lock_guard<std::mutex> plock(m_presentMutex);
      m_latestPresent = std::move(frame);
    }
  }

  void captureFrameAsyncOnGlThread(const GSPresentationRequest& req) {
    // First harvest the next ring slot if it has a completed prior capture.
    PresentReadbackSlot& slot = m_presentRing[m_presentRingIdx];
    if (slot.pending) {
      harvestPresentSlot(slot);
    }

    uint32_t p[14]{};
    PresentationFrame meta{};
    if (!buildPresentParams(req, p, meta)) return;

    flushSegmentOnGlThread();
    const GlProcs& gl = m_ctx.gl();
    gl.UseProgram(m_programs.present().id);
    gl.Uniform1uiv(m_programs.present().uParams, 14, p);
    gl.DispatchCompute((meta.width + 15u) / 16u, (meta.height + 15u) / 16u, 1u);
    gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    const GLsizeiptr copyBytes =
        static_cast<GLsizeiptr>(meta.height) * kHostFrameWidth * 4;
    gl.BindBuffer(GL_COPY_READ_BUFFER, m_readbackGpuBuf);
    gl.BindBuffer(GL_COPY_WRITE_BUFFER, slot.buf);
    gl.CopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0,
                         copyBytes);

    slot.width = meta.width;
    slot.height = meta.height;
    slot.displayFbp = meta.displayFbp;
    slot.sourceFbp = meta.sourceFbp;
    slot.usedPreferred = meta.usedPreferred;
    slot.fence = gl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    slot.pending = true;
    ++m_statPresents;

    // On the very first frame, harvest immediately so MainThread has an image
    // right away instead of showing a blank/magenta startup frame.
    bool hasLatest = false;
    {
      std::lock_guard<std::mutex> plock(m_presentMutex);
      hasLatest = static_cast<bool>(m_latestPresent);
    }
    if (!hasLatest) {
      harvestPresentSlot(slot);
    }
    m_presentRingIdx = (m_presentRingIdx + 1u) % kPresentRingSlots;
  }

  PresentationFrame presentSyncOnGlThread(const GSPresentationRequest& req) {
    uint32_t p[14]{};
    PresentationFrame out{};
    if (!buildPresentParams(req, p, out)) return {};

    flushSegmentOnGlThread();
    const GlProcs& gl = m_ctx.gl();
    const GLsizeiptr copyBytes =
        static_cast<GLsizeiptr>(out.height) * kHostFrameWidth * 4;
    gl.UseProgram(m_programs.present().id);
    gl.Uniform1uiv(m_programs.present().uParams, 14, p);
    gl.DispatchCompute((out.width + 15u) / 16u, (out.height + 15u) / 16u, 1u);
    gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    out.pixels.assign(kPresentBufBytes, 0u);
    gl.BindBuffer(GL_COPY_READ_BUFFER, m_readbackGpuBuf);
    gl.BindBuffer(GL_COPY_WRITE_BUFFER, m_readbackHostBuf);
    gl.CopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0,
                         copyBytes);
    gl.GetBufferSubData(GL_COPY_WRITE_BUFFER, 0, copyBytes, out.pixels.data());

    if (!out.usedPreferred && out.displayFbp == 0u &&
        isFrameAllBlack(out.pixels, out.width, out.height)) {
      for (const GSFrameReg& cand : req.contextFrames) {
        if (cand.fbp == out.sourceFbp || cand.fbw == 0u) continue;
        uint32_t ap[14]{};
        ap[0] = out.width;
        ap[1] = out.height;
        ap[2] = 1u;
        ap[4] = GSInternal::framePageBaseToBlock(cand.fbp);
        ap[5] = cand.fbw;
        ap[6] = cand.psm;
        ap[8] = out.width | (out.height << 16u);
        gl.Uniform1uiv(m_programs.present().uParams, 14, ap);
        gl.DispatchCompute((out.width + 15u) / 16u, (out.height + 15u) / 16u,
                           1u);
        gl.MemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        std::vector<uint8_t> altPx(kPresentBufBytes, 0u);
        gl.BindBuffer(GL_COPY_READ_BUFFER, m_readbackGpuBuf);
        gl.BindBuffer(GL_COPY_WRITE_BUFFER, m_readbackHostBuf);
        gl.CopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0,
                             copyBytes);
        gl.GetBufferSubData(GL_COPY_WRITE_BUFFER, 0, copyBytes, altPx.data());
        if (!isFrameAllBlack(altPx, out.width, out.height)) {
          out.pixels.swap(altPx);
          out.sourceFbp = cand.fbp;
          break;
        }
      }
    }
    ++m_statPresents;
    return out;
  }

  void maybeReportPerfStats() {
    if (!m_perfLog) return;
    const auto now = std::chrono::steady_clock::now();
    const double secs =
        std::chrono::duration<double>(now - m_statLastReport).count();
    if (secs < 5.0) return;
    const double inv = 1.0 / secs;
    std::fprintf(stderr,
                 "[glgs] prims/s=%.0f cluts/s=%.0f uploads/s=%.0f "
                 "segments/s=%.1f presents/s=%.1f l2h/s=%.1f\n",
                 m_statPrims * inv, m_statCluts * inv, m_statUploads * inv,
                 m_statSegments * inv, m_statPresents * inv, m_statL2H * inv);
    m_statPrims = m_statCluts = m_statUploads = m_statSegments =
        m_statPresents = m_statL2H = 0u;
    m_statLastReport = now;
  }

  GlContext m_ctx;
  GlPrograms m_programs;
  const GSRegisters* m_displayRegs = nullptr;
  bool m_async = false;
  bool m_perfLog = false;

  GLuint m_fbo = 0u;
  GLuint m_fallbackRbo = 0u;
  GLuint m_rasterVao = 0u;
  GLuint m_vertexBuf = 0u;
  GLuint m_vramBuf = 0u;
  GLuint m_scratchBuf = 0u;
  GLuint m_hwClutBuf = 0u;
  GLuint m_clutSnapBuf = 0u;
  GLuint m_drawStateBuf = 0u;
  GLuint m_uploadBuf = 0u;
  GLuint m_clutOpsBuf = 0u;
  GLuint m_readbackGpuBuf = 0u;
  GLuint m_readbackHostBuf = 0u;

  std::array<GLsync, kRingSlots> m_ringFences{};
  uint32_t m_ringIdx = 0u;
  std::array<PresentReadbackSlot, kPresentRingSlots> m_presentRing{};
  uint32_t m_presentRingIdx = 0u;

  // Producer staging (GameThread only)
  CmdChunk m_localChunk;
  bool m_prodStateValid = false;
  GSDrawState m_prodLastState{};
  std::array<uint32_t, 2> m_prodClutCbp{UINT32_MAX, UINT32_MAX};
  uint64_t m_prodLastVSync = 0u;

  // Async queue + sync task handoff
  std::mutex m_queueMutex;
  std::condition_variable m_queueReady;
  std::condition_variable m_queueProgress;
  std::condition_variable m_syncWaiters;
  std::vector<CmdChunk> m_queue;
  std::atomic<bool> m_queueEmpty{true};
  std::function<void()> m_syncTask;
  bool m_syncPending = false;
  bool m_syncDone = false;
  bool m_workerStop = false;
  std::thread m_worker;

  // Worker-side GL thread state
  bool m_workerDrawStateValid = false;
  GSDrawState m_workerDrawState{};
  std::vector<GpuVertex> m_cpuVerts;
  std::vector<GpuDrawState> m_cpuDrawStates;
  std::vector<uint8_t> m_cpuUploadStaging;
  std::vector<UploadOp> m_segUploads;
  std::vector<ClutLoadOp> m_segCluts;
  std::vector<DrawRange> m_segDraws;
  SegmentHazardTracker m_segHazards{};
  uint64_t m_transferSeq = 0u;
  uint64_t m_segLastUploadSeq = 0u;

  bool m_hasLastDrawState = false;
  GSDrawState m_lastSourceState{};
  uint32_t m_lastSourceClutSlot = UINT32_MAX;
  GpuDrawState m_lastDrawState{};
  uint32_t m_lastDrawStateIdx = 0u;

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

  std::mutex m_presentMutex;
  PresentationFrame m_latestPresent{};

  uint64_t m_statPrims = 0u;
  uint64_t m_statCluts = 0u;
  uint64_t m_statUploads = 0u;
  uint64_t m_statSegments = 0u;
  uint64_t m_statPresents = 0u;
  uint64_t m_statL2H = 0u;
  std::chrono::steady_clock::time_point m_statLastReport{};
};

}  // namespace

std::unique_ptr<GSRasterBackend> createOpenGLGSBackend(
    const GSRegisters* displayRegs) {
  auto backend = std::make_unique<GSOpenGLBackend>(displayRegs);
  if (!backend->initOpenGL()) {
    return nullptr;
  }
  return backend;
}
