#ifndef ATV2_RUNTIME_ENHANCEMENT_HOOKS_HPP
#define ATV2_RUNTIME_ENHANCEMENT_HOOKS_HPP

#include <cstdint>

struct R5900Context;

namespace atv2::runtime {

struct EnhancementConfig {
  bool widescreen_hor_plus = false;
  bool subtick_interp = false;
};

struct PoseSnapshot {
  float prev_x = 0.0f;
  float prev_y = 0.0f;
  float prev_z = 0.0f;
  float curr_x = 0.0f;
  float curr_y = 0.0f;
  float curr_z = 0.0f;
  uint32_t ptr = 0;
};

struct HostPresentationState {
  float hor_plus_aspect_scale =
      1.0f;  // 1.0 (4:3) when OFF, 4.0/3.0 (16:9 Hor+) when ON
  uint64_t widescreen_hook_hits = 0;
  uint64_t subtick_camera_hits = 0;
  uint64_t subtick_vehicle_hits = 0;
  PoseSnapshot camera_pose{};
  PoseSnapshot vehicle_pose{};
};

extern EnhancementConfig g_enhancements;
extern HostPresentationState g_host_presentation;

void reset_host_presentation();

}  // namespace atv2::runtime

extern "C" {

void atv2_hook_widescreen_projection(const R5900Context* ctx);
void atv2_hook_subtick_render_snapshot(uint32_t tag, const R5900Context* ctx,
                                       const uint8_t* rdram);

}  // extern "C"

#endif
