#include "runtime/gs/gs_fast_async_backend.h"

#include <algorithm>
#include <atomic>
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

#include "ps2_runtime.h"
#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/ps2_gs_psmct16.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/gs/ps2_gs_psmt4.h"
#include "runtime/gs/ps2_gs_psmt8.h"
#include "runtime/ps2_memory.h"

namespace {

constexpr uint32_t kVramPageCount = 512u;
constexpr uint32_t kVramByteMask = (4u * 1024u * 1024u) - 1u;
constexpr size_t kMaxQueuedCommands = 32768u;
constexpr size_t kStageBatchSize = 128u;
constexpr size_t kStageWakeSize = 16u;

struct PageSpan {
  uint32_t first = 0u;
  uint32_t count = 0u;
};

void psm_page_shift(uint32_t psm, uint32_t& width_shift,
                    uint32_t& height_shift) {
  switch (psm) {
    case GS_PSM_CT16:
    case GS_PSM_CT16S:
    case GS_PSM_Z16:
    case GS_PSM_Z16S:
      width_shift = 6u;
      height_shift = 6u;
      break;
    case GS_PSM_T8:
      width_shift = 7u;
      height_shift = 6u;
      break;
    case GS_PSM_T4:
      width_shift = 7u;
      height_shift = 7u;
      break;
    default:
      width_shift = 6u;
      height_shift = 5u;
      break;
  }
}

PageSpan compute_page_span(uint32_t base_block, uint32_t bw, uint32_t psm,
                           uint32_t x, uint32_t y, uint32_t max_x,
                           uint32_t max_y) {
  uint32_t w_shift = 6u;
  uint32_t h_shift = 5u;
  psm_page_shift(psm, w_shift, h_shift);
  const uint64_t stride = (static_cast<uint64_t>(bw) * 64u) >> w_shift;
  const uint64_t first =
      base_block / 32u + (y >> h_shift) * stride + (x >> w_shift);
  const uint64_t last = base_block / 32u + (max_y >> h_shift) * stride +
                        (max_x >> w_shift) +
                        ((base_block % 32u) != 0u ? 1u : 0u);
  PageSpan span{};
  span.first = static_cast<uint32_t>(first % kVramPageCount);
  span.count = static_cast<uint32_t>(
      std::min<uint64_t>(last - first + 1u, kVramPageCount));
  return span;
}

bool span_has_page(const PageSpan& span, uint32_t page) {
  return ((page + kVramPageCount - span.first) % kVramPageCount) < span.count;
}

bool spans_overlap(const PageSpan& a, const PageSpan& b) {
  if (a.count == 0u || b.count == 0u) return false;
  return a.count + b.count > kVramPageCount || span_has_page(a, b.first) ||
         span_has_page(b, a.first);
}

struct PageBitmask {
  uint64_t words[8]{};

  void clear() { std::memset(words, 0, sizeof(words)); }
  void set_all() { std::memset(words, 0xFF, sizeof(words)); }
  bool any() const {
    return (words[0] | words[1] | words[2] | words[3] | words[4] | words[5] |
            words[6] | words[7]) != 0ull;
  }

  void mark_span(const PageSpan& span) {
    if (span.count == 0u) return;
    if (span.count >= kVramPageCount) {
      set_all();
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

  bool overlaps_span(const PageSpan& span) const {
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

enum class CullResult : uint8_t {
  Keep = 0,
  Offscreen,
  Degenerate,
};

CullResult classify_primitive_cull(const GSPrimitiveBatch& batch) {
  const uint32_t type = batch.state.prim.type;
  if (type != GS_PRIM_TRIANGLE && type != GS_PRIM_TRISTRIP &&
      type != GS_PRIM_TRIFAN && type != GS_PRIM_SPRITE) {
    return CullResult::Keep;
  }
  const uint32_t count = std::min<uint32_t>(batch.vertexCount, 3u);
  if (count == 0u) return CullResult::Degenerate;

  float min_x = batch.vertices[0].x;
  float max_x = min_x;
  float min_y = batch.vertices[0].y;
  float max_y = min_y;
  for (uint32_t i = 1u; i < count; ++i) {
    min_x = std::min(min_x, batch.vertices[i].x);
    max_x = std::max(max_x, batch.vertices[i].x);
    min_y = std::min(min_y, batch.vertices[i].y);
    max_y = std::max(max_y, batch.vertices[i].y);
  }
  if (std::isnan(min_x) || std::isnan(max_x) || std::isnan(min_y) ||
      std::isnan(max_y)) {
    return CullResult::Keep;
  }
  const auto& ctx = batch.state.context;
  const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
  const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
  const float sx0 = static_cast<float>(ctx.scissor.x0);
  const float sx1 = static_cast<float>(ctx.scissor.x1) + 1.0f;
  const float sy0 = static_cast<float>(ctx.scissor.y0);
  const float sy1 = static_cast<float>(ctx.scissor.y1) + 1.0f;
  if ((max_x - ofx < sx0) || (min_x - ofx > sx1) || (max_y - ofy < sy0) ||
      (min_y - ofy > sy1)) {
    return CullResult::Offscreen;
  }
  if (type == GS_PRIM_SPRITE) {
    if (count >= 2u && (batch.vertices[0].x == batch.vertices[1].x ||
                        batch.vertices[0].y == batch.vertices[1].y)) {
      return CullResult::Degenerate;
    }
    return CullResult::Keep;
  }
  if (count == 3u) {
    const float fx0 = batch.vertices[0].x - ofx;
    const float fy0 = batch.vertices[0].y - ofy;
    const float fx1 = batch.vertices[1].x - ofx;
    const float fy1 = batch.vertices[1].y - ofy;
    const float fx2 = batch.vertices[2].x - ofx;
    const float fy2 = batch.vertices[2].y - ofy;
    const float denom = (fy1 - fy2) * (fx0 - fx2) + (fx2 - fx1) * (fy0 - fy2);
    if (std::fabs(denom) < 0.001f) {
      return CullResult::Degenerate;
    }
  }
  return CullResult::Keep;
}

uint32_t clamp_texture_extent(uint64_t clamp, uint32_t shift,
                              uint32_t tex_size) {
  const uint8_t mode = static_cast<uint8_t>((clamp >> (shift * 2u)) & 0x3u);
  if (mode == 2u) {
    const uint32_t reg_max =
        static_cast<uint32_t>((clamp >> (14u + shift * 20u)) & 0x3FFu);
    return reg_max + 1u;
  }
  if (mode == 3u) {
    const uint32_t reg_min =
        static_cast<uint32_t>((clamp >> (4u + shift * 20u)) & 0x3FFu);
    const uint32_t reg_max =
        static_cast<uint32_t>((clamp >> (14u + shift * 20u)) & 0x3FFu);
    return (reg_min | reg_max) + 1u;
  }
  return std::max<uint32_t>(tex_size, 1u);
}

// Rebinds unused ZBUF on depth-free Z-aliasing textured primitives so
// GSCpuBackend::QueuePrimitive batches them across worker bands instead of
// forcing single-threaded DrawPrimitive ("alone").
void optimize_depth_free_zbuf_alias(GSPrimitiveBatch& batch) {
  const GSDrawState& state = batch.state;
  if (!state.prim.tme) return;

  auto& ctx = batch.state.context;
  const uint32_t ztst = static_cast<uint32_t>((ctx.test >> 17) & 3u);
  if (ztst != 1u) return;  // Must be ZTST=ALWAYS so depth is never read.

  const bool ate = (ctx.test & 1ull) != 0ull;
  const uint32_t atst = static_cast<uint32_t>((ctx.test >> 1) & 7u);
  const uint32_t afail = static_cast<uint32_t>((ctx.test >> 12) & 3u);
  const bool depth_write_disabled =
      (ctx.zbuf.zmask != 0u) ||
      (ate && atst == 0u && (afail == 1u || afail == 3u));
  if (!depth_write_disabled) return;

  const uint32_t max_x = ctx.scissor.x1;
  const uint32_t max_y = ctx.scissor.y1;
  const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
  const PageSpan frame = compute_page_span(ctx.frame.fbp * 32u, fbw,
                                           ctx.frame.psm, 0u, 0u, max_x, max_y);
  const PageSpan depth = compute_page_span(ctx.zbuf.zbp * 32u, fbw,
                                           ctx.zbuf.psm, 0u, 0u, max_x, max_y);

  const auto& tex = ctx.tex0;
  const uint32_t extent_u =
      clamp_texture_extent(ctx.clamp, 0u, state.textureWidth);
  const uint32_t extent_v =
      clamp_texture_extent(ctx.clamp, 1u, state.textureHeight);
  const PageSpan texture = compute_page_span(tex.tbp0, tex.tbw, tex.psm, 0u, 0u,
                                             extent_u - 1u, extent_v - 1u);

  if (!spans_overlap(texture, depth) && !spans_overlap(frame, depth)) {
    return;
  }
  if (spans_overlap(frame, texture)) {
    return;
  }

  auto try_candidate = [&](uint32_t cand_zbp) -> bool {
    const PageSpan cand = compute_page_span(cand_zbp * 32u, fbw, ctx.zbuf.psm,
                                            0u, 0u, max_x, max_y);
    if (!spans_overlap(cand, frame) && !spans_overlap(cand, texture)) {
      ctx.zbuf.zbp = cand_zbp;
      ctx.zbuf.zmask = 1u;
      return true;
    }
    return false;
  };

  if (try_candidate(0u) || try_candidate(140u) || try_candidate(280u)) {
    return;
  }
  for (uint32_t cand_zbp = 16u; cand_zbp < kVramPageCount; cand_zbp += 16u) {
    if (try_candidate(cand_zbp)) return;
  }
}

bool is_fast_upload_psm(uint8_t psm) {
  return psm == GS_PSM_T8 || psm == GS_PSM_T4 || psm == GS_PSM_CT32 ||
         psm == GS_PSM_CT16 || psm == GS_PSM_CT16S;
}

// Asynchronous GSRasterBackend wrapper around a synchronous GSCpuBackend:
// 1. Rebinds unused ZBUF on depth-free Z-aliasing textured primitives so they
//    rasterize in parallel across worker bands instead of single-threaded
//    "alone".
// 2. Drops strictly offscreen primitives before enqueuing.
// 3. Uses producer-side chunked batching (128 cmds/lock) and a 32K command
// queue.
// 4. Pipelines GS_REG_FINISH with a 1-frame fence so GameThread (VU1) and
//    GSThread (rasterization + uploads) overlap cleanly without unbounded lag.
// 5. Fast-paths Host-to-Local PSM_T8/PSM_T4/PSM_CT32 texture uploads with
//    scanline-hoisted direct VRAM swizzle writes (avoiding per-pixel indirect
//    calls and pageSpan checks).
class FastAsyncGSBackend final : public GSRasterBackend {
 public:
  explicit FastAsyncGSBackend(const GSRegisters* display_regs,
                              bool async_enabled)
      : m_displayRegs(display_regs), m_async(async_enabled) {
    m_inner.SetAsync(false);
    m_localStage.reserve(kStageBatchSize + 8u);
    m_queue.reserve(4096u);
    if (m_displayRegs) {
      m_lastQueuedVSync =
          m_displayRegs->vsyncTick.load(std::memory_order_acquire);
    }
    if (m_async) {
      m_gsThread = std::thread([this]() { run_queue(); });
    }
  }

  ~FastAsyncGSBackend() override {
    if (m_async) {
      wait_for_queue();
      {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        m_queueStop = true;
      }
      m_queueReady.notify_all();
      if (m_gsThread.joinable()) {
        m_gsThread.join();
      }
    }
  }

  void Initialize(uint8_t* vram, uint32_t vramSize) override {
    wait_for_queue();
    m_vram = vram;
    m_vramSize = vramSize;
    m_fastUploadActive = false;
    m_prevFinishTarget = 0u;
    m_dirtyDrawPages.clear();
    m_dirtyUploadPages.clear();
    m_pendingDrawPages.clear();
    m_pendingTexReadPages.clear();
    m_texFlushPending = false;
    m_lastDrawTargetKey = UINT64_MAX;
    m_lastPendingDrawTargetKey = UINT64_MAX;
    m_lastTexReadKey = UINT64_MAX;
    m_inner.Initialize(vram, vramSize);
    std::lock_guard<std::mutex> lock(m_captureMutex);
    m_capturedVram.clear();
  }

  void Reset() override {
    wait_for_queue();
    m_fastUploadActive = false;
    m_prevFinishTarget = 0u;
    m_dirtyDrawPages.clear();
    m_dirtyUploadPages.clear();
    m_pendingDrawPages.clear();
    m_pendingTexReadPages.clear();
    m_texFlushPending = false;
    m_lastDrawTargetKey = UINT64_MAX;
    m_lastPendingDrawTargetKey = UINT64_MAX;
    m_lastTexReadKey = UINT64_MAX;
    m_inner.Reset();
    std::lock_guard<std::mutex> lock(m_captureMutex);
    m_capturedVram.clear();
  }

  void Submit(const GSPrimitiveBatch& batch) override {
    if (batch.vertexCount == 0u) return;
    if (classify_primitive_cull(batch) != CullResult::Keep) {
      return;
    }

    if (!m_async) {
      GSPrimitiveBatch modified = batch;
      optimize_depth_free_zbuf_alias(modified);
      submit_inner_now(modified);
      return;
    }
    const bool should_flush = check_vsync_capture();
    m_localStage.emplace_back();
    Command& cmd = m_localStage.back();
    cmd.kind = Command::Kind::Submit;
    cmd.payload.batch = batch;
    if (cmd.payload.batch.state.prim.tme &&
        ((cmd.payload.batch.state.context.test >> 17) & 3u) == 1u) {
      optimize_depth_free_zbuf_alias(cmd.payload.batch);
    }
    maybe_flush_local_stage(should_flush);
  }

  void LoadClut(const GSTex0Reg& tex0, const GSTexClutReg& texclut) override {
    if (!m_async) {
      load_clut_inner_now(tex0, texclut);
      return;
    }
    const bool should_flush = check_vsync_capture();
    m_localStage.emplace_back();
    Command& cmd = m_localStage.back();
    cmd.kind = Command::Kind::LoadClut;
    cmd.payload.clut.tex0 = tex0;
    cmd.payload.clut.texclut = texclut;
    maybe_flush_local_stage(should_flush);
  }

  void BeginTransfer(const GSTransferCommand& command) override {
    if (!m_async) {
      begin_transfer_now(command);
      return;
    }
    const bool should_flush = check_vsync_capture();
    m_localStage.emplace_back();
    Command& cmd = m_localStage.back();
    cmd.kind = Command::Kind::BeginTransfer;
    cmd.payload.transfer = command;
    maybe_flush_local_stage(should_flush);
  }

  void UploadImage(const uint8_t* data, uint32_t sizeBytes) override {
    if (!data || sizeBytes == 0u) return;
    if (!m_async) {
      upload_image_now(data, sizeBytes);
      return;
    }
    const bool should_flush = check_vsync_capture();
    m_localStage.emplace_back();
    Command& cmd = m_localStage.back();
    cmd.kind = Command::Kind::UploadImage;
    cmd.data.assign(data, data + sizeBytes);
    maybe_flush_local_stage(should_flush);
  }

  void Flush() override {
    if (!m_async) {
      m_inner.Flush();
    }
  }

  void TextureFlush() override {
    if (!m_async) {
      texture_flush_inner_now();
      return;
    }
    const bool should_flush = check_vsync_capture();
    m_localStage.emplace_back();
    Command& cmd = m_localStage.back();
    cmd.kind = Command::Kind::TextureFlush;
    maybe_flush_local_stage(should_flush);
  }

  void Sync(GSSyncReason reason) override {
    if (m_async && reason == GSSyncReason::Presentation) {
      return;
    }
    if (m_async && reason == GSSyncReason::Finish) {
      // 1-frame pipelined fence: wait for the PREVIOUS Finish barrier to
      // complete so latency stays <= 1 frame, then kick an async Flush on
      // GSThread and immediately return so GameThread starts the next frame.
      const uint64_t prev_target = m_prevFinishTarget;
      if (prev_target > 0u) {
        wait_for_target(prev_target);
      }
      m_localStage.emplace_back();
      m_localStage.back().kind = Command::Kind::FlushPending;
      flush_local_stage(true);
      {
        std::lock_guard<std::mutex> q_lock(m_queueMutex);
        m_prevFinishTarget = m_queueSubmitted;
      }
      return;
    }
    wait_for_queue();
    m_inner.Sync(reason);
  }

  PresentationFrame Present(const GSPresentationRequest& request) override {
    if (!m_async) {
      return m_inner.Present(request);
    }

    thread_local std::vector<uint8_t> snapshot;
    GSPresentationRequest shown = request;
    bool behind = false;
    {
      std::lock_guard<std::mutex> lock(m_queueMutex);
      behind = m_queueCompleted < m_queueSubmitted;
    }

    bool captured = false;
    {
      std::lock_guard<std::mutex> lock(m_captureMutex);
      const bool capture_current =
          !m_capturedVram.empty() &&
          m_capturedDisplay.vsyncTick == request.vsyncTick;
      if (!m_capturedVram.empty() && (capture_current || behind)) {
        snapshot = m_capturedVram;
        shown.pmode = m_capturedDisplay.pmode;
        shown.smode2 = m_capturedDisplay.smode2;
        shown.dispfb1 = m_capturedDisplay.dispfb1;
        shown.display1 = m_capturedDisplay.display1;
        shown.dispfb2 = m_capturedDisplay.dispfb2;
        shown.display2 = m_capturedDisplay.display2;
        shown.bgcolor = m_capturedDisplay.bgcolor;
        shown.vsyncTick = m_capturedDisplay.vsyncTick;
        captured = true;
      }
    }
    if (!captured) {
      m_inner.SnapshotVram(snapshot);
    }
    if (snapshot.empty()) {
      return {};
    }

    thread_local GSCpuBackend snapshot_backend;
    snapshot_backend.Initialize(snapshot.data(),
                                static_cast<uint32_t>(snapshot.size()));
    return snapshot_backend.Present(shown);
  }

  bool ClearFramebuffer(const GSContext& context, uint32_t rgba) override {
    if (!m_async) {
      return m_inner.ClearFramebuffer(context, rgba);
    }
    const uint8_t psm = context.frame.psm;
    const bool clears = m_vram != nullptr && context.frame.fbw != 0u &&
                        (psm == GS_PSM_CT32 || psm == GS_PSM_CT24 ||
                         psm == GS_PSM_CT16 || psm == GS_PSM_CT16S);
    const bool should_flush = check_vsync_capture();
    m_localStage.emplace_back();
    Command& cmd = m_localStage.back();
    cmd.kind = Command::Kind::ClearFramebuffer;
    cmd.payload.clear.context = context;
    cmd.payload.clear.rgba = rgba;
    maybe_flush_local_stage(should_flush);
    return clears;
  }

  uint32_t ConsumeLocalToHostBytes(uint8_t* dst, uint32_t maxBytes) override {
    wait_for_queue();
    return m_inner.ConsumeLocalToHostBytes(dst, maxBytes);
  }

  uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x,
                    uint32_t y) const override {
    wait_for_queue();
    return m_inner.ReadVram(psm, base, bw, x, y);
  }

  void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x,
                 uint32_t y, uint32_t value) override {
    if (!m_async) {
      m_inner.WriteVram(psm, base, bw, x, y, value);
      return;
    }
    const bool should_flush = check_vsync_capture();
    m_localStage.emplace_back();
    Command& cmd = m_localStage.back();
    cmd.kind = Command::Kind::WriteVram;
    cmd.payload.writeArgs[0] = psm;
    cmd.payload.writeArgs[1] = base;
    cmd.payload.writeArgs[2] = bw;
    cmd.payload.writeArgs[3] = x;
    cmd.payload.writeArgs[4] = y;
    cmd.payload.writeArgs[5] = value;
    maybe_flush_local_stage(should_flush);
  }

  void SnapshotVram(std::vector<uint8_t>& out) const override {
    wait_for_queue();
    m_inner.SnapshotVram(out);
  }

  GSTransferSnapshot GetTransferSnapshot() const override {
    wait_for_queue();
    if (m_fastUploadActive) {
      GSTransferSnapshot snap{};
      snap.direction = 0u;
      snap.x = m_fastTransfer.trxpos.dsax + m_fastCol;
      snap.y = m_fastTransfer.trxpos.dsay + m_fastRow;
      snap.totalPixels = m_fastTotal;
      snap.copiedPixels = m_fastCopied;
      return snap;
    }
    return m_inner.GetTransferSnapshot();
  }

 private:
  struct Command {
    enum class Kind : uint8_t {
      Submit,
      LoadClut,
      BeginTransfer,
      UploadImage,
      TextureFlush,
      FlushPending,
      ClearFramebuffer,
      WriteVram,
      CaptureFrame,
    };
    struct ClutArgs {
      GSTex0Reg tex0;
      GSTexClutReg texclut;
    };
    struct ClearArgs {
      GSContext context;
      uint32_t rgba;
    };
    union Payload {
      GSPrimitiveBatch batch;
      ClutArgs clut;
      GSTransferCommand transfer;
      ClearArgs clear;
      uint32_t writeArgs[6];
      GSPresentationRequest display;
      Payload() {}
    };
    Kind kind = Kind::Submit;
    Payload payload;
    std::vector<uint8_t> data;
  };

  void flush_texture_cache_now() {
    m_inner.TextureFlush();
    m_dirtyDrawPages.clear();
    m_dirtyUploadPages.clear();
    m_pendingDrawPages.clear();
    m_pendingTexReadPages.clear();
    m_texFlushPending = false;
    m_lastDrawTargetKey = UINT64_MAX;
    m_lastPendingDrawTargetKey = UINT64_MAX;
    m_lastTexReadKey = UINT64_MAX;
  }

  void texture_flush_inner_now() {
    if (m_dirtyDrawPages.any() || m_dirtyUploadPages.any()) {
      m_texFlushPending = true;
    }
  }

  void submit_inner_now(const GSPrimitiveBatch& batch) {
    const GSDrawState& state = batch.state;
    const auto& ctx = state.context;
    if (state.prim.tme) {
      const auto& tex = ctx.tex0;
      const uint32_t extent_u =
          clamp_texture_extent(ctx.clamp, 0u, state.textureWidth);
      const uint32_t extent_v =
          clamp_texture_extent(ctx.clamp, 1u, state.textureHeight);
      const uint64_t tkey = (static_cast<uint64_t>(tex.tbp0) << 0u) ^
                            (static_cast<uint64_t>(tex.tbw) << 16u) ^
                            (static_cast<uint64_t>(tex.psm) << 24u) ^
                            (static_cast<uint64_t>(extent_u) << 32u) ^
                            (static_cast<uint64_t>(extent_v) << 44u);
      if (tkey != m_lastTexReadKey || m_texFlushPending ||
          m_dirtyUploadPages.any()) {
        const PageSpan tex_span = compute_page_span(
            tex.tbp0, tex.tbw, tex.psm, 0u, 0u, extent_u - 1u, extent_v - 1u);
        if (m_dirtyUploadPages.overlaps_span(tex_span) ||
            (m_texFlushPending && m_dirtyDrawPages.overlaps_span(tex_span))) {
          flush_texture_cache_now();
        }
        m_pendingTexReadPages.mark_span(tex_span);
        m_lastTexReadKey = tkey;
      }
    }
    m_inner.Submit(batch);

    const uint32_t fbw = std::max<uint32_t>(ctx.frame.fbw, 1u);
    const uint64_t key =
        (static_cast<uint64_t>(ctx.frame.fbp) << 0u) ^
        (static_cast<uint64_t>(fbw) << 10u) ^
        (static_cast<uint64_t>(ctx.frame.psm) << 18u) ^
        (static_cast<uint64_t>(ctx.zbuf.zbp) << 26u) ^
        (static_cast<uint64_t>(ctx.zbuf.psm) << 36u) ^
        (static_cast<uint64_t>(ctx.zbuf.zmask ? 1u : 0u) << 44u) ^
        (static_cast<uint64_t>(ctx.scissor.x1) << 45u) ^
        (static_cast<uint64_t>(ctx.scissor.y1) << 55u);
    if (key != m_lastDrawTargetKey || key != m_lastPendingDrawTargetKey) {
      const PageSpan frame =
          compute_page_span(ctx.frame.fbp * 32u, fbw, ctx.frame.psm, 0u, 0u,
                            ctx.scissor.x1, ctx.scissor.y1);
      PageSpan depth{};
      if (ctx.zbuf.zmask == 0u) {
        depth = compute_page_span(ctx.zbuf.zbp * 32u, fbw, ctx.zbuf.psm, 0u, 0u,
                                  ctx.scissor.x1, ctx.scissor.y1);
      }
      if (key != m_lastDrawTargetKey) {
        m_lastDrawTargetKey = key;
        m_dirtyDrawPages.mark_span(frame);
        if (ctx.zbuf.zmask == 0u) m_dirtyDrawPages.mark_span(depth);
      }
      if (key != m_lastPendingDrawTargetKey) {
        m_lastPendingDrawTargetKey = key;
        m_pendingDrawPages.mark_span(frame);
        if (ctx.zbuf.zmask == 0u) m_pendingDrawPages.mark_span(depth);
      }
    }
  }

  void load_clut_inner_now(const GSTex0Reg& tex0, const GSTexClutReg& texclut) {
    if (m_texFlushPending || m_dirtyUploadPages.any()) {
      const uint32_t src_w =
          tex0.csm == 0u ? 1u : std::max<uint32_t>(texclut.cbw, 1u);
      const uint32_t max_x =
          tex0.csm == 0u ? 15u
                         : (static_cast<uint32_t>(texclut.cou) << 4u) + 255u;
      const uint32_t max_y = tex0.csm == 0u ? 15u : texclut.cov;
      const PageSpan clut_span =
          compute_page_span(tex0.cbp, src_w, tex0.cpsm, 0u, 0u, max_x, max_y);
      if (m_dirtyUploadPages.overlaps_span(clut_span) ||
          (m_texFlushPending && m_dirtyDrawPages.overlaps_span(clut_span))) {
        flush_texture_cache_now();
      }
    }
    m_inner.LoadClut(tex0, texclut);
  }

  void begin_transfer_now(const GSTransferCommand& command) {
    if (command.direction == 0u && m_vram &&
        m_vramSize >= (4u * 1024u * 1024u) &&
        is_fast_upload_psm(command.bitbltbuf.dpsm) && command.trxreg.rrw > 0u &&
        command.trxreg.rrh > 0u) {
      const uint32_t dbw = std::max<uint32_t>(command.bitbltbuf.dbw, 1u);
      const PageSpan dst_span =
          compute_page_span(command.bitbltbuf.dbp, dbw, command.bitbltbuf.dpsm,
                            command.trxpos.dsax, command.trxpos.dsay,
                            command.trxpos.dsax + command.trxreg.rrw - 1u,
                            command.trxpos.dsay + command.trxreg.rrh - 1u);
      if (m_pendingDrawPages.overlaps_span(dst_span) ||
          m_pendingTexReadPages.overlaps_span(dst_span)) {
        m_inner.Flush();
        m_pendingDrawPages.clear();
        m_pendingTexReadPages.clear();
        m_lastPendingDrawTargetKey = UINT64_MAX;
        m_lastTexReadKey = UINT64_MAX;
      }
      m_dirtyUploadPages.mark_span(dst_span);
      m_fastUploadActive = true;
      m_fastTransfer = command;
      m_fastTotal = static_cast<uint32_t>(command.trxreg.rrw) *
                    static_cast<uint32_t>(command.trxreg.rrh);
      m_fastCopied = 0u;
      m_fastCol = 0u;
      m_fastRow = 0u;
      m_fastCarryBytes = 0u;
      return;
    }
    m_fastUploadActive = false;
    m_dirtyUploadPages.set_all();
    m_inner.BeginTransfer(command);
  }

  void upload_image_now(const uint8_t* data, uint32_t sizeBytes) {
    if (!m_fastUploadActive) {
      m_inner.UploadImage(data, sizeBytes);
      return;
    }
    if (!data || sizeBytes == 0u || !m_vram) return;

    const uint32_t dbp = m_fastTransfer.bitbltbuf.dbp;
    const uint32_t dbw = std::max<uint32_t>(m_fastTransfer.bitbltbuf.dbw, 1u);
    const uint8_t dpsm = m_fastTransfer.bitbltbuf.dpsm;
    const uint32_t rrw = m_fastTransfer.trxreg.rrw;
    const uint32_t dsax = m_fastTransfer.trxpos.dsax;
    const uint32_t dsay = m_fastTransfer.trxpos.dsay;
    const uint32_t base_page = dbp >> 5u;
    const uint32_t base_blk = dbp & 0x1Fu;
    uint8_t* const vram = m_vram;

    if (dpsm == GS_PSM_T8) {
      const uint32_t pages_per_row = dbw >> 1u;
      uint32_t offset = 0u;
      while (offset < sizeBytes && m_fastCopied < m_fastTotal) {
        const uint32_t y = dsay + m_fastRow;
        const uint32_t page_row = base_page + (y >> 6u) * pages_per_row;
        const uint8_t* const blk_row = GSPSMT8::blockTable8[(y >> 4u) & 3u];
        const uint8_t* const col_row = GSPSMT8::columnTable8[y & 0xFu];
        const uint32_t rem_row = rrw - m_fastCol;
        const uint32_t rem_total = m_fastTotal - m_fastCopied;
        const uint32_t rem_data = sizeBytes - offset;
        const uint32_t count = std::min(rem_row, std::min(rem_total, rem_data));
        uint32_t x = dsax + m_fastCol;
        const uint8_t* src = data + offset;
        for (uint32_t i = 0u; i < count; ++i, ++x) {
          const uint32_t page = page_row + (x >> 7u);
          const uint32_t blk = base_blk + blk_row[(x >> 4u) & 7u];
          const uint32_t addr =
              ((page << 13u) + (blk << 8u) + col_row[x & 0xFu]) & kVramByteMask;
          vram[addr] = src[i];
        }
        offset += count;
        m_fastCopied += count;
        m_fastCol += count;
        if (m_fastCol >= rrw) {
          m_fastCol = 0u;
          ++m_fastRow;
        }
      }
      if (m_fastCopied >= m_fastTotal) {
        m_fastUploadActive = false;
      }
      return;
    }

    if (dpsm == GS_PSM_T4) {
      const uint32_t pages_per_row = dbw >> 1u;
      auto write_nibble = [&](uint32_t x, uint32_t y, uint8_t val) {
        const uint32_t page = base_page + (y >> 7u) * pages_per_row + (x >> 7u);
        const uint32_t blk =
            base_blk + GSPSMT4::blockTable4[(y >> 4u) & 7u][(x >> 5u) & 3u];
        const uint32_t nib = (page << 14u) + (blk << 9u) +
                             GSPSMT4::columnTable4[y & 0xFu][x & 0x1Fu];
        const uint32_t byte_addr = (nib >> 1u) & kVramByteMask;
        const uint32_t shift = (nib & 1u) << 2u;
        vram[byte_addr] = static_cast<uint8_t>(
            (vram[byte_addr] & ~(0x0Fu << shift)) | ((val & 0x0Fu) << shift));
      };
      uint32_t offset = 0u;
      while (offset < sizeBytes && m_fastCopied < m_fastTotal) {
        const uint32_t y = dsay + m_fastRow;
        const uint32_t rem_row = rrw - m_fastCol;
        const uint32_t rem_total = m_fastTotal - m_fastCopied;
        const uint32_t rem_pairs = std::min(rem_row, rem_total) >> 1u;
        const uint32_t avail = sizeBytes - offset;
        const uint32_t pairs = std::min(rem_pairs, avail);
        if (pairs > 0u) {
          const uint32_t page_row = base_page + (y >> 7u) * pages_per_row;
          const uint8_t* const blk_row = GSPSMT4::blockTable4[(y >> 4u) & 7u];
          const uint16_t* const col_row = GSPSMT4::columnTable4[y & 0xFu];
          uint32_t x = dsax + m_fastCol;
          const uint8_t* src = data + offset;
          for (uint32_t i = 0u; i < pairs; ++i) {
            const uint8_t packed = src[i];
            {
              const uint32_t page = page_row + (x >> 7u);
              const uint32_t blk = base_blk + blk_row[(x >> 5u) & 3u];
              const uint32_t nib =
                  (page << 14u) + (blk << 9u) + col_row[x & 0x1Fu];
              const uint32_t ba = (nib >> 1u) & kVramByteMask;
              const uint32_t sh = (nib & 1u) << 2u;
              vram[ba] = static_cast<uint8_t>((vram[ba] & ~(0x0Fu << sh)) |
                                              ((packed & 0x0Fu) << sh));
            }
            ++x;
            {
              const uint32_t page = page_row + (x >> 7u);
              const uint32_t blk = base_blk + blk_row[(x >> 5u) & 3u];
              const uint32_t nib =
                  (page << 14u) + (blk << 9u) + col_row[x & 0x1Fu];
              const uint32_t ba = (nib >> 1u) & kVramByteMask;
              const uint32_t sh = (nib & 1u) << 2u;
              vram[ba] = static_cast<uint8_t>((vram[ba] & ~(0x0Fu << sh)) |
                                              (((packed >> 4u) & 0x0Fu) << sh));
            }
            ++x;
          }
          offset += pairs;
          m_fastCopied += pairs * 2u;
          m_fastCol += pairs * 2u;
          if (m_fastCol >= rrw) {
            m_fastCol = 0u;
            ++m_fastRow;
          }
        } else {
          const uint8_t packed = data[offset++];
          write_nibble(dsax + m_fastCol, dsay + m_fastRow, packed & 0x0Fu);
          ++m_fastCopied;
          if (++m_fastCol >= rrw) {
            m_fastCol = 0u;
            ++m_fastRow;
          }
          if (m_fastCopied < m_fastTotal) {
            write_nibble(dsax + m_fastCol, dsay + m_fastRow,
                         (packed >> 4u) & 0x0Fu);
            ++m_fastCopied;
            if (++m_fastCol >= rrw) {
              m_fastCol = 0u;
              ++m_fastRow;
            }
          }
        }
      }
      if (m_fastCopied >= m_fastTotal) {
        m_fastUploadActive = false;
      }
      return;
    }

    if (dpsm == GS_PSM_CT32) {
      constexpr uint32_t kMask32 = (4u * 1024u * 1024u) - 4u;
      uint32_t offset = 0u;
      auto write_px32 = [&](uint32_t x, uint32_t y, uint32_t val) {
        const uint32_t page = base_page + (y >> 5u) * dbw + (x >> 6u);
        const uint32_t blk =
            base_blk + GSPSMCT32::blockTable32[(y >> 3u) & 3u][(x >> 3u) & 7u];
        const uint32_t addr =
            ((page << 13u) + (blk << 8u) +
             (static_cast<uint32_t>(GSPSMCT32::columnTable32[y & 7u][x & 7u])
              << 2u)) &
            kMask32;
        std::memcpy(vram + addr, &val, 4u);
      };

      if (m_fastCarryBytes > 0u) {
        const uint32_t take = std::min(4u - m_fastCarryBytes, sizeBytes);
        std::memcpy(m_fastCarry + m_fastCarryBytes, data, take);
        m_fastCarryBytes += take;
        offset = take;
        if (m_fastCarryBytes < 4u) return;
        m_fastCarryBytes = 0u;
        uint32_t val = 0u;
        std::memcpy(&val, m_fastCarry, 4u);
        write_px32(dsax + m_fastCol, dsay + m_fastRow, val);
        ++m_fastCopied;
        if (++m_fastCol >= rrw) {
          m_fastCol = 0u;
          ++m_fastRow;
        }
      }

      while (sizeBytes - offset >= 4u && m_fastCopied < m_fastTotal) {
        const uint32_t y = dsay + m_fastRow;
        const uint32_t page_row = base_page + (y >> 5u) * dbw;
        const uint8_t* const blk_row = GSPSMCT32::blockTable32[(y >> 3u) & 3u];
        const uint8_t* const col_row = GSPSMCT32::columnTable32[y & 7u];
        const uint32_t rem_row = rrw - m_fastCol;
        const uint32_t rem_total = m_fastTotal - m_fastCopied;
        const uint32_t avail_px = (sizeBytes - offset) >> 2u;
        const uint32_t count = std::min(rem_row, std::min(rem_total, avail_px));
        uint32_t x = dsax + m_fastCol;
        const uint8_t* src = data + offset;
        for (uint32_t i = 0u; i < count; ++i, ++x, src += 4u) {
          const uint32_t page = page_row + (x >> 6u);
          const uint32_t blk = base_blk + blk_row[(x >> 3u) & 7u];
          const uint32_t addr =
              ((page << 13u) + (blk << 8u) +
               (static_cast<uint32_t>(col_row[x & 7u]) << 2u)) &
              kMask32;
          std::memcpy(vram + addr, src, 4u);
        }
        offset += count * 4u;
        m_fastCopied += count;
        m_fastCol += count;
        if (m_fastCol >= rrw) {
          m_fastCol = 0u;
          ++m_fastRow;
        }
      }

      if (m_fastCopied >= m_fastTotal) {
        m_fastUploadActive = false;
        m_fastCarryBytes = 0u;
      } else if (offset < sizeBytes) {
        m_fastCarryBytes = sizeBytes - offset;
        std::memcpy(m_fastCarry, data + offset, m_fastCarryBytes);
      }
      return;
    }

    if (dpsm == GS_PSM_CT16 || dpsm == GS_PSM_CT16S) {
      constexpr uint32_t kMask16 = (4u * 1024u * 1024u) - 2u;
      const auto& blockTable = (dpsm == GS_PSM_CT16)
                                   ? GSPSMCT16::blockTable16
                                   : GSPSMCT16::blockTable16S;
      uint32_t offset = 0u;
      auto write_px16 = [&](uint32_t x, uint32_t y, uint16_t val) {
        const uint32_t page = base_page + (y >> 6u) * dbw + (x >> 6u);
        const uint32_t blk =
            base_blk + blockTable[(y >> 3u) & 7u][(x >> 4u) & 3u];
        const uint32_t col_off = ((y >> 1u) & 3u) * 64u;
        const uint32_t addr =
            ((page << 13u) + (blk << 8u) + col_off +
             (static_cast<uint32_t>(GSPSMCT16::columnTable16[y & 1u][x & 0xFu])
              << 1u)) &
            kMask16;
        std::memcpy(vram + addr, &val, 2u);
      };

      if (m_fastCarryBytes > 0u) {
        m_fastCarry[1] = data[0];
        offset = 1u;
        m_fastCarryBytes = 0u;
        uint16_t val = 0u;
        std::memcpy(&val, m_fastCarry, 2u);
        write_px16(dsax + m_fastCol, dsay + m_fastRow, val);
        ++m_fastCopied;
        if (++m_fastCol >= rrw) {
          m_fastCol = 0u;
          ++m_fastRow;
        }
      }

      while (sizeBytes - offset >= 2u && m_fastCopied < m_fastTotal) {
        const uint32_t y = dsay + m_fastRow;
        const uint32_t page_row = base_page + (y >> 6u) * dbw;
        const uint8_t* const blk_row = blockTable[(y >> 3u) & 7u];
        const uint32_t col_off = ((y >> 1u) & 3u) * 64u;
        const uint8_t* const col_row = GSPSMCT16::columnTable16[y & 1u];
        const uint32_t rem_row = rrw - m_fastCol;
        const uint32_t rem_total = m_fastTotal - m_fastCopied;
        const uint32_t avail_px = (sizeBytes - offset) >> 1u;
        const uint32_t count = std::min(rem_row, std::min(rem_total, avail_px));
        uint32_t x = dsax + m_fastCol;
        const uint8_t* src = data + offset;
        for (uint32_t i = 0u; i < count; ++i, ++x, src += 2u) {
          const uint32_t page = page_row + (x >> 6u);
          const uint32_t blk = base_blk + blk_row[(x >> 4u) & 3u];
          const uint32_t addr =
              ((page << 13u) + (blk << 8u) + col_off +
               (static_cast<uint32_t>(col_row[x & 0xFu]) << 1u)) &
              kMask16;
          std::memcpy(vram + addr, src, 2u);
        }
        offset += count * 2u;
        m_fastCopied += count;
        m_fastCol += count;
        if (m_fastCol >= rrw) {
          m_fastCol = 0u;
          ++m_fastRow;
        }
      }

      if (m_fastCopied >= m_fastTotal) {
        m_fastUploadActive = false;
        m_fastCarryBytes = 0u;
      } else if (offset < sizeBytes) {
        m_fastCarryBytes = 1u;
        m_fastCarry[0] = data[offset];
      }
    }
  }

  bool check_vsync_capture() {
    if (!m_displayRegs) return false;
    const uint64_t tick =
        m_displayRegs->vsyncTick.load(std::memory_order_acquire);
    if (tick == m_lastQueuedVSync) return false;
    m_lastQueuedVSync = tick;
    m_localStage.emplace_back();
    Command& capture = m_localStage.back();
    capture.kind = Command::Kind::CaptureFrame;
    capture.payload.display.pmode = m_displayRegs->pmode;
    capture.payload.display.smode2 = m_displayRegs->smode2;
    capture.payload.display.dispfb1 = m_displayRegs->dispfb1;
    capture.payload.display.display1 = m_displayRegs->display1;
    capture.payload.display.dispfb2 = m_displayRegs->dispfb2;
    capture.payload.display.display2 = m_displayRegs->display2;
    capture.payload.display.bgcolor = m_displayRegs->bgcolor;
    capture.payload.display.vsyncTick = tick;
    return true;
  }

  void maybe_flush_local_stage(bool force_flush) {
    if (!force_flush) {
      const size_t threshold = m_queueEmpty.load(std::memory_order_relaxed)
                                   ? kStageWakeSize
                                   : kStageBatchSize;
      if (m_localStage.size() < threshold) {
        return;
      }
    }
    flush_local_stage(true);
  }

  void flush_local_stage(bool block_if_full) const {
    if (m_localStage.empty()) return;

    std::unique_lock<std::mutex> q_lock(m_queueMutex);
    if (block_if_full) {
      m_queueProgress.wait(
          q_lock, [this]() { return m_queue.size() < kMaxQueuedCommands; });
    } else if (m_queue.size() >= kMaxQueuedCommands) {
      return;
    }

    const size_t n = m_localStage.size();
    if (m_queue.empty()) {
      m_queue.swap(m_localStage);
    } else {
      m_queue.reserve(m_queue.size() + n);
      for (auto& c : m_localStage) {
        m_queue.push_back(std::move(c));
      }
      m_localStage.clear();
    }
    m_queueSubmitted += n;
    m_queueEmpty.store(false, std::memory_order_relaxed);
    q_lock.unlock();
    m_queueReady.notify_one();
  }

  void wait_for_target(uint64_t target) const {
    if (!m_async || target == 0u) return;
    std::unique_lock<std::mutex> lock(m_queueMutex);
    m_queueProgress.wait(
        lock, [this, target]() { return m_queueCompleted >= target; });
  }

  void wait_for_queue() const {
    if (!m_async) return;
    flush_local_stage(true);
    std::unique_lock<std::mutex> lock(m_queueMutex);
    const uint64_t target = m_queueSubmitted;
    m_queueProgress.wait(
        lock, [this, target]() { return m_queueCompleted >= target; });
  }

  void execute(Command& cmd) {
    switch (cmd.kind) {
      case Command::Kind::Submit:
        submit_inner_now(cmd.payload.batch);
        break;
      case Command::Kind::LoadClut:
        load_clut_inner_now(cmd.payload.clut.tex0, cmd.payload.clut.texclut);
        break;
      case Command::Kind::BeginTransfer:
        begin_transfer_now(cmd.payload.transfer);
        break;
      case Command::Kind::UploadImage:
        upload_image_now(cmd.data.data(),
                         static_cast<uint32_t>(cmd.data.size()));
        break;
      case Command::Kind::TextureFlush:
        texture_flush_inner_now();
        break;
      case Command::Kind::FlushPending:
        m_inner.Flush();
        m_pendingDrawPages.clear();
        m_pendingTexReadPages.clear();
        m_lastPendingDrawTargetKey = UINT64_MAX;
        m_lastTexReadKey = UINT64_MAX;
        break;
      case Command::Kind::ClearFramebuffer: {
        (void)m_inner.ClearFramebuffer(cmd.payload.clear.context,
                                       cmd.payload.clear.rgba);
        const uint32_t fbw =
            std::max<uint32_t>(cmd.payload.clear.context.frame.fbw, 1u);
        const PageSpan frame =
            compute_page_span(cmd.payload.clear.context.frame.fbp * 32u, fbw,
                              cmd.payload.clear.context.frame.psm, 0u, 0u,
                              cmd.payload.clear.context.scissor.x1,
                              cmd.payload.clear.context.scissor.y1);
        m_dirtyDrawPages.mark_span(frame);
        m_pendingDrawPages.mark_span(frame);
        break;
      }
      case Command::Kind::WriteVram:
        m_inner.WriteVram(cmd.payload.writeArgs[0], cmd.payload.writeArgs[1],
                          cmd.payload.writeArgs[2], cmd.payload.writeArgs[3],
                          cmd.payload.writeArgs[4], cmd.payload.writeArgs[5]);
        m_dirtyUploadPages.set_all();
        break;
      case Command::Kind::CaptureFrame:
        m_inner.Flush();
        m_pendingDrawPages.clear();
        m_pendingTexReadPages.clear();
        m_lastPendingDrawTargetKey = UINT64_MAX;
        m_lastTexReadKey = UINT64_MAX;
        m_inner.SnapshotVram(m_captureScratch);
        if (!m_captureScratch.empty()) {
          std::lock_guard<std::mutex> cap_lock(m_captureMutex);
          m_capturedVram.swap(m_captureScratch);
          m_capturedDisplay = cmd.payload.display;
        }
        break;
    }
  }

  void run_queue() {
    std::vector<Command> work;
    work.reserve(4096u);
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(m_queueMutex);
        m_queueReady.wait(lock,
                          [this]() { return m_queueStop || !m_queue.empty(); });
        if (m_queue.empty()) {
          return;
        }
        work.swap(m_queue);
        m_queueEmpty.store(true, std::memory_order_relaxed);
      }
      m_queueProgress.notify_all();

      for (Command& cmd : work) {
        try {
          execute(cmd);
        } catch (const std::exception& error) {
          std::cerr << "[GS] command " << static_cast<int>(cmd.kind)
                    << " failed on GS thread: " << error.what() << std::endl;
        }
      }
      const size_t done_count = work.size();
      work.clear();

      {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        m_queueCompleted += done_count;
      }
      m_queueProgress.notify_all();
    }
  }

  GSCpuBackend m_inner;
  const GSRegisters* m_displayRegs = nullptr;
  uint8_t* m_vram = nullptr;
  uint32_t m_vramSize = 0u;
  bool m_async = true;

  // Fast host-to-local upload state (accessed only on GSThread / after
  // wait_for_queue)
  bool m_fastUploadActive = false;
  GSTransferCommand m_fastTransfer{};
  uint32_t m_fastTotal = 0u;
  uint32_t m_fastCopied = 0u;
  uint32_t m_fastCol = 0u;
  uint32_t m_fastRow = 0u;
  uint32_t m_fastCarryBytes = 0u;
  uint8_t m_fastCarry[4]{};

  // Lazy TextureFlush dirty-page tracking (accessed only on GSThread / sync
  // mode)
  PageBitmask m_dirtyDrawPages{};
  PageBitmask m_dirtyUploadPages{};
  PageBitmask m_pendingDrawPages{};
  PageBitmask m_pendingTexReadPages{};
  bool m_texFlushPending = false;
  uint64_t m_lastDrawTargetKey = UINT64_MAX;
  uint64_t m_lastPendingDrawTargetKey = UINT64_MAX;
  uint64_t m_lastTexReadKey = UINT64_MAX;

  mutable std::vector<Command> m_localStage;
  uint64_t m_lastQueuedVSync = 0u;
  uint64_t m_prevFinishTarget = 0u;

  mutable std::mutex m_queueMutex;
  mutable std::condition_variable m_queueReady;
  mutable std::condition_variable m_queueProgress;
  mutable std::vector<Command> m_queue;
  mutable std::atomic<bool> m_queueEmpty{true};
  mutable uint64_t m_queueSubmitted = 0u;
  mutable uint64_t m_queueCompleted = 0u;
  bool m_queueStop = false;
  std::thread m_gsThread;

  mutable std::mutex m_captureMutex;
  std::vector<uint8_t> m_captureScratch;
  std::vector<uint8_t> m_capturedVram;
  GSPresentationRequest m_capturedDisplay{};
};

}  // namespace

std::unique_ptr<GSRasterBackend> createFastAsyncGSBackend(
    const GSRegisters* displayRegs, bool async) {
  return std::make_unique<FastAsyncGSBackend>(displayRegs, async);
}
