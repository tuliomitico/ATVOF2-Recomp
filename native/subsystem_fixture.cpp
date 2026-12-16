#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "audio/spu2_dsp.hpp"
#include "gpu/gs_gif_decoder.hpp"
#include "gpu/vulkan_renderer.hpp"
#include "hle/ee_kernel.hpp"
#include "hle/ee_timers.hpp"
#include "hle/sif_iop_hle.hpp"
#include "ps2_runtime.h"
#include "runtime/enhancement_hooks.hpp"

#ifndef ATV2_SHADER_DIR
#define ATV2_SHADER_DIR "build/shaders"
#endif

namespace {

int g_failures = 0;

void check(bool cond, const char* name) {
  if (!cond) {
    std::cerr << "[FAIL] " << name << "\n";
    ++g_failures;
  } else {
    std::cout << "[PASS] " << name << "\n";
  }
}

void write_u32_le(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
  std::memcpy(buf.data() + off, &v, 4);
}

void write_u64_le(std::vector<uint8_t>& buf, size_t off, uint64_t v) {
  std::memcpy(buf.data() + off, &v, 8);
}

void test_ee_kernel() {
  atv2::hle::EeKernel k;
  atv2::hle::SyscallRegs regs{};
  std::vector<uint8_t> ram(0x02000000U, 0);

  // SetupThread
  regs.gpr[5] = 0xFFFFFFFFULL;
  check(k.dispatch_syscall(0x3C, regs, ram.data(),
                           static_cast<uint32_t>(ram.size())),
        "EeKernel SetupThread");
  check(static_cast<uint32_t>(regs.gpr[2]) == 0x01FEFF00U,
        "EeKernel SetupThread stack pointer");

  // EndOfHeap
  check(k.dispatch_syscall(0x3E, regs, ram.data(),
                           static_cast<uint32_t>(ram.size())),
        "EeKernel EndOfHeap");
  check(static_cast<uint32_t>(regs.gpr[2]) == k.heap_end(),
        "EeKernel EndOfHeap value");

  // CreateThread + StartThread
  const uint32_t param_addr = 0x00600000U;
  write_u32_le(ram, param_addr + 0x04, 0x00100010U);
  write_u32_le(ram, param_addr + 0x08, 0x01F00000U);
  write_u32_le(ram, param_addr + 0x0C, 0x00010000U);
  write_u32_le(ram, param_addr + 0x10, 0x00419EC0U);
  write_u32_le(ram, param_addr + 0x14, 32U);
  regs.gpr[4] = param_addr;
  check(k.dispatch_syscall(0x20, regs, ram.data(),
                           static_cast<uint32_t>(ram.size())),
        "EeKernel CreateThread");
  const int32_t tid = static_cast<int32_t>(regs.gpr[2]);
  check(tid >= 2, "EeKernel CreateThread id >= 2");
  regs.gpr[4] = static_cast<uint64_t>(tid);
  check(k.dispatch_syscall(0x22, regs, ram.data(),
                           static_cast<uint32_t>(ram.size())),
        "EeKernel StartThread");

  // CreateSema + SignalSema + PollSema
  const uint32_t sema_addr = 0x00600100U;
  write_u32_le(ram, sema_addr + 0x00, 0U);  // init_count
  write_u32_le(ram, sema_addr + 0x04, 4U);  // max_count
  regs.gpr[4] = sema_addr;
  check(k.dispatch_syscall(0x40, regs, ram.data(),
                           static_cast<uint32_t>(ram.size())),
        "EeKernel CreateSema");
  const int32_t sid = static_cast<int32_t>(regs.gpr[2]);
  regs.gpr[4] = static_cast<uint64_t>(sid);
  check(k.dispatch_syscall(0x42, regs, ram.data(),
                           static_cast<uint32_t>(ram.size())),
        "EeKernel SignalSema");
  check(k.dispatch_syscall(0x45, regs, ram.data(),
                           static_cast<uint32_t>(ram.size())),
        "EeKernel PollSema");
  check(static_cast<int32_t>(regs.gpr[2]) == sid,
        "EeKernel PollSema returns sid");

  // AddIntcHandler + GsSetImr
  regs.gpr[4] = 2U;
  regs.gpr[5] = 0x00156590U;
  regs.gpr[6] = 0U;
  regs.gpr[7] = 0x1234U;
  check(k.dispatch_syscall(0x10, regs, ram.data(),
                           static_cast<uint32_t>(ram.size())),
        "EeKernel AddIntcHandler");
  check(k.intc_handlers().size() == 1U, "EeKernel intc handler recorded");

  regs.gpr[4] = 0x0000AA00U;
  check(k.dispatch_syscall(0x71, regs, ram.data(),
                           static_cast<uint32_t>(ram.size())),
        "EeKernel GsPutIMR");
  check(k.gs_imr() == 0x0000AA00U, "EeKernel GsPutIMR stored");
}

void test_ee_timers_and_sif() {
  atv2::hle::EeTimers t;
  t.reset();
  // Write compare and enable count with CMPE + ZRET + CUE
  t.write32(0x10000020U, 100U);
  t.write32(0x10000010U, 0x01C0U);  // CLKS=0, ZRET=1, CUE=1, CMPE=1
  t.step_cycles(120U);
  check(t.take_timer_irq(0), "EeTimers T0 compare IRQ fires");
  check((t.read32(0x10000010U) & (1U << 10)) != 0U, "EeTimers EQUF bit set");
  t.write32(0x10000010U, 0x05C0U);  // W1C bit 10 while keeping 0x1C0
  check((t.read32(0x10000010U) & (1U << 10)) == 0U,
        "EeTimers EQUF cleared by W1C");
  check((t.read32(0x10000010U) & 0x3FFU) == 0x01C0U,
        "EeTimers config mask preserved");

  t.advance_vblank();
  check(t.vblank_count() == 1U, "EeTimers vblank count increments");

  atv2::hle::SifIopHle sif;
  sif.reset();
  sif.set_pad_state(0U, 0x4000U, 100U, 128U, 140U, 128U);
  uint8_t pad_buf[32]{};
  check(sif.handle_rpc(atv2::hle::SifIopHle::kSidPad, 1U, nullptr, 0U, pad_buf,
                       sizeof(pad_buf)),
        "SifIopHle pad RPC");
  check(pad_buf[1] == 0x73U, "SifIopHle DualShock2 mode byte 0x73");
  const uint16_t active_low =
      static_cast<uint16_t>((pad_buf[2] << 8) | pad_buf[3]);
  check(static_cast<uint16_t>(active_low ^ 0xFFFFU) == 0x4000U,
        "SifIopHle pad bitmask encoded");
}

void test_gs_gif_and_vulkan() {
  atv2::gpu::GsGifDecoder gs;
  gs.reset();
  gs.begin_frame();

  // Build a 1-triangle PACKED GIF packet: PRIM(3=Triangle) + 3*(RGBAQ + XYZ2)
  // => 7 qwords = 112 bytes.
  std::vector<uint8_t> gif(8 * 16, 0);
  // GIFtag: NLOOP=3, EOP=1, FLG=0 (PACKED), NREG=2, REGS=[0x1(RGBAQ),
  // 0x5(XYZ2)]
  uint64_t tag_lo = 3ULL | (1ULL << 15) | (2ULL << 60);
  uint64_t tag_hi = 0x51ULL;
  // Actually use 1 qword PRIM first via REGLIST or AD (0x0E) NLOOP=1 NREG=1
  std::vector<uint8_t> pkt(2 * 16 + 7 * 16, 0);
  // First GIFtag: NLOOP=1, EOP=0, NREG=1, REG0=0x0E (A+D)
  write_u64_le(pkt, 0, 1ULL | (1ULL << 60));
  write_u64_le(pkt, 8, 0x0EULL);
  write_u64_le(pkt, 16, 3ULL);  // PRIM = 3 (Triangle)
  write_u64_le(pkt, 24, 0x00ULL);
  // Second GIFtag: NLOOP=3, EOP=1, FLG=0 (PACKED), NREG=2, REGS=(RGBAQ=1,
  // XYZ2=5)
  write_u64_le(pkt, 32, tag_lo);
  write_u64_le(pkt, 40, tag_hi);
  for (int i = 0; i < 3; ++i) {
    const size_t base = 48 + static_cast<size_t>(i) * 32;
    write_u64_le(pkt, base + 0, 0xFF804020ULL);
    write_u64_le(pkt, base + 8, 0x3F800000ULL);
    write_u64_le(pkt, base + 16, static_cast<uint64_t>((2000 + i * 20) << 4));
    write_u64_le(pkt, base + 24, static_cast<uint64_t>((2000 + i * 20) << 4));
  }
  gs.submit_gif_packet(pkt.data(), static_cast<uint32_t>(pkt.size()));
  check(gs.batches().size() == 1U, "GsGifDecoder produced 1 draw batch");
  check(gs.vertices().size() == 3U, "GsGifDecoder decoded 3 vertices");

  // Test VIF1 DIRECT packet wrapper (cmd = 0x50 | 2 qwords)
  std::vector<uint8_t> vif(4 + 32, 0);
  write_u32_le(vif, 0, (0x50U << 24) | 2U);
  std::memcpy(vif.data() + 4, pkt.data(), 32);
  gs.submit_vif1_packet(vif.data(), static_cast<uint32_t>(vif.size()));
  check((gs.state().prim & 7ULL) == 3ULL,
        "GsGifDecoder VIF1 DIRECT updated PRIM");

  // Test texture PSMCT32 & PSMCT24 & PSMT8 CLUT readback from VRAM
  auto& vram = gs.vram_mut();
  vram[0] = 0x11;
  vram[1] = 0x22;
  vram[2] = 0x33;
  vram[3] = 0x80;
  auto rgba32 = gs.decode_texture_rgba8(0U, 1U, 0x00U, 2U, 2U);
  check(rgba32.size() == 16U && rgba32[0] == 0x11 && rgba32[3] == 0x80,
        "GsGifDecoder PSMCT32 decode");
  auto rgba24 = gs.decode_texture_rgba8(0U, 1U, 0x01U, 2U, 2U);
  check(rgba24.size() == 16U && rgba24[0] == 0x11 && rgba24[3] == 0xFF,
        "GsGifDecoder PSMCT24 opaque alpha");
  vram[0x100] = 0x02U;  // index 2
  vram[0x200 + 8] = 0xAA;
  vram[0x200 + 9] = 0xBB;
  vram[0x200 + 10] = 0xCC;
  vram[0x200 + 11] = 0xDD;
  auto rgba_pal = gs.decode_texture_rgba8(1U, 1U, 0x13U, 1U, 1U, 2U, 0x00U);
  check(rgba_pal.size() == 4U && rgba_pal[0] == 0xAA && rgba_pal[2] == 0xCC,
        "GsGifDecoder PSMT8 CLUT decode");

  // Vulkan renderer shader load + Hor+ push constants
  atv2::gpu::VulkanRenderer vk;
  const bool vk_ok = vk.initialize(ATV2_SHADER_DIR, 640U, 448U);
  if (vk_ok) {
    check(vk.has_device() && vk.shaders_loaded(),
          "VulkanRenderer headless device & SPIR-V shaders loaded");
  } else {
    std::cout << "[INFO] Vulkan headless device unavailable in environment, "
                 "testing push constant math\n";
  }
  atv2::runtime::EnhancementConfig cfg{};
  cfg.widescreen_hor_plus = false;
  vk.render_batches(gs, cfg, 1.0f);
  check(std::fabs(vk.last_push_constants().hor_plus_scale - 1.0f) < 1e-6f,
        "VulkanRenderer A/B OFF Hor+ scale == 1.0");
  cfg.widescreen_hor_plus = true;
  vk.render_batches(gs, cfg, 0.5f);
  check(std::fabs(vk.last_push_constants().hor_plus_scale - (4.0f / 3.0f)) <
            1e-6f,
        "VulkanRenderer A/B ON Hor+ scale == 4/3");
}

void test_spu2_dsp() {
  atv2::audio::Spu2Dsp spu;
  spu.reset();

  // Build a deterministic 16-byte PS-ADPCM block (shift=2, filter=1,
  // loop/end=0).
  uint8_t blk[16]{};
  blk[0] = 0x12U;  // filter=1, shift=2
  blk[1] = 0x00U;
  for (int i = 2; i < 16; ++i) {
    blk[i] = static_cast<uint8_t>(0x35U + i);
  }
  int32_t p1 = 0, p2 = 0;
  int16_t decoded[28]{};
  uint8_t flags = 0;
  atv2::audio::Spu2Dsp::decode_adpcm_block(blk, p1, p2, decoded, flags);
  bool nonzero = false;
  for (int16_t s : decoded) {
    if (s != 0) nonzero = true;
  }
  check(nonzero, "Spu2Dsp PS-ADPCM decodes non-zero PCM samples");

  spu.write_ram(0x1000U, blk, sizeof(blk));
  spu.key_on(0, 0x1000U, 0x1000U, 0x3FFF, 0x3FFF);
  std::vector<int16_t> pcm(128 * 2, 0);
  spu.mix_frames(pcm.data(), 128U);
  check(spu.mixed_sample_count() == 128ULL, "Spu2Dsp mixed 128 frames");
  spu.key_off(0);
  check(spu.voice(0).env_phase == atv2::audio::AdsrPhase::Release,
        "Spu2Dsp key_off enters Release");
}

void test_ab_hooks() {
  R5900Context ctx{};
  std::vector<uint8_t> rdram(0x02000000U, 0);
  std::vector<uint8_t> rdram_copy = rdram;

  atv2::runtime::g_enhancements = {false, false};
  atv2::runtime::reset_host_presentation();
  atv2_hook_widescreen_projection(&ctx);
  atv2_hook_subtick_render_snapshot(1u, &ctx, rdram.data());
  atv2_hook_subtick_render_snapshot(2u, &ctx, rdram.data());
  check(atv2::runtime::g_host_presentation.widescreen_hook_hits == 0ULL &&
            atv2::runtime::g_host_presentation.subtick_camera_hits == 0ULL &&
            atv2::runtime::g_host_presentation.subtick_vehicle_hits == 0ULL,
        "Enhancement hooks do zero work when A/B disabled");

  const uint32_t cam_ptr = 0x00800000U;
  const float cam_x = 12.5f;
  std::memcpy(rdram.data() + cam_ptr + 0x180U, &cam_x, 4);
  rdram_copy = rdram;
  atv2::runtime::g_enhancements = {true, true};
  atv2::runtime::reset_host_presentation();
  ctx.r[4] = _mm_set_epi64x(0, cam_ptr);
  atv2_hook_widescreen_projection(&ctx);
  atv2_hook_subtick_render_snapshot(1u, &ctx, rdram.data());
  check(std::fabs(atv2::runtime::g_host_presentation.hor_plus_aspect_scale -
                  (4.0f / 3.0f)) < 1e-6f &&
            std::fabs(atv2::runtime::g_host_presentation.camera_pose.curr_x -
                      12.5f) < 1e-6f &&
            rdram == rdram_copy,
        "Enhancement hooks update host presentation without mutating guest "
        "RDRAM");
}

}  // namespace

int main() {
  test_ee_kernel();
  test_ee_timers_and_sif();
  test_gs_gif_and_vulkan();
  test_spu2_dsp();
  test_ab_hooks();
  std::cout << "Subsystem tests completed: failures=" << g_failures << "\n";
  return g_failures == 0 ? 0 : 1;
}
