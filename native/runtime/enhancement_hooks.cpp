#include "enhancement_hooks.hpp"
#include "ps2_runtime.h"

#include <cstring>

namespace atv2::runtime {

EnhancementConfig g_enhancements{};
HostPresentationState g_host_presentation{};

namespace {

constexpr uint32_t kRamSize = 0x02000000U;

inline float read_guest_f32(const uint8_t* rdram, uint32_t addr) {
    if (!rdram || addr + 4U > kRamSize) {
        return 0.0f;
    }
    float v = 0.0f;
    std::memcpy(&v, rdram + addr, 4);
    return v;
}

}  // namespace

void reset_host_presentation() {
    g_host_presentation = HostPresentationState{};
}

}  // namespace atv2::runtime

extern "C" {

void atv2_hook_widescreen_projection(const R5900Context* ctx) {
    (void)ctx;
    if (!atv2::runtime::g_enhancements.widescreen_hor_plus) {
        return;  // A/B OFF: zero side effects
    }
    atv2::runtime::g_host_presentation.hor_plus_aspect_scale = 4.0f / 3.0f;
    ++atv2::runtime::g_host_presentation.widescreen_hook_hits;
}

void atv2_hook_subtick_render_snapshot(uint32_t tag, const R5900Context* ctx, const uint8_t* rdram) {
    if (!atv2::runtime::g_enhancements.subtick_interp || !ctx || !rdram) {
        return;  // A/B OFF: zero side effects
    }
    const uint32_t obj_ptr = getRegU32(ctx, 4) & 0x01FFFFFFU;  // $a0 = `this`
    if (obj_ptr < 0x00100000U || obj_ptr + 0x800U > atv2::runtime::kRamSize) {
        return;
    }
    if (tag == 1U) {
        // Camera::Tick (0x0011a9b0): pos at +0x180..+0x188, prev_pos at +0x1b0..+0x1b8
        auto& snap = atv2::runtime::g_host_presentation.camera_pose;
        snap.ptr = obj_ptr;
        snap.curr_x = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x180U);
        snap.curr_y = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x184U);
        snap.curr_z = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x188U);
        snap.prev_x = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x1B0U);
        snap.prev_y = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x1B4U);
        snap.prev_z = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x1B8U);
        ++atv2::runtime::g_host_presentation.subtick_camera_hits;
    } else if (tag == 2U) {
        // QuadzillaVehicle::Tick (0x001e5260): pos at +0x720..+0x728, prev_pos at +0x730..+0x738
        auto& snap = atv2::runtime::g_host_presentation.vehicle_pose;
        snap.ptr = obj_ptr;
        snap.curr_x = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x720U);
        snap.curr_y = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x724U);
        snap.curr_z = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x728U);
        snap.prev_x = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x730U);
        snap.prev_y = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x734U);
        snap.prev_z = atv2::runtime::read_guest_f32(rdram, obj_ptr + 0x738U);
        ++atv2::runtime::g_host_presentation.subtick_vehicle_hits;
    }
}

}  // extern "C"
