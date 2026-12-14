#include "sif_iop_hle.hpp"

#include <algorithm>
#include <cstring>

namespace atv2::hle {

void SifIopHle::reset() {
    pads_[0] = PadPortState{};
    pads_[1] = PadPortState{};
    rpc_count_ = 0;
}

void SifIopHle::set_pad_state(uint32_t port, uint16_t active_high_mask, uint8_t lx, uint8_t ly, uint8_t rx, uint8_t ry) {
    if (port >= pads_.size()) {
        return;
    }
    pads_[port].active_high_mask = active_high_mask;
    pads_[port].lx = lx;
    pads_[port].ly = ly;
    pads_[port].rx = rx;
    pads_[port].ry = ry;
}

void SifIopHle::fill_sce_pad_buffer(uint32_t port, uint8_t* dst, uint32_t max_len) const {
    if (!dst || max_len < 8U || port >= pads_.size()) {
        return;
    }
    std::memset(dst, 0, max_len);
    // scePadRead format matching PSXJoystickDevice::Poll (0x00153e38..0x00153e5c):
    // byte 0 = 0x00 (valid), byte 1 = 0x73 (DualShock2 analog), bytes 2..3 = active-low big-endian buttons
    const uint16_t active_low = static_cast<uint16_t>(pads_[port].active_high_mask ^ 0xFFFFU);
    dst[0] = 0x00U;
    dst[1] = 0x73U;
    dst[2] = static_cast<uint8_t>((active_low >> 8) & 0xFFU);
    dst[3] = static_cast<uint8_t>(active_low & 0xFFU);
    dst[4] = pads_[port].rx;
    dst[5] = pads_[port].ry;
    dst[6] = pads_[port].lx;
    dst[7] = pads_[port].ly;
}

bool SifIopHle::handle_rpc(uint32_t sid, uint32_t rpc_id, const uint8_t* send_buf, uint32_t send_size,
                           uint8_t* recv_buf, uint32_t recv_size) {
    (void)send_buf;
    (void)send_size;
    ++rpc_count_;
    if (recv_buf && recv_size > 0U) {
        std::memset(recv_buf, 0, recv_size);
    }

    switch (sid) {
        case kSidPad:
            if (recv_buf && recv_size >= 32U) {
                fill_sce_pad_buffer(0U, recv_buf, 32U);
            }
            return true;
        case kSidCdvd:
            if (recv_buf && recv_size >= 4U) {
                const uint32_t status_ok = (rpc_id == 0U) ? 1U : 0U;
                std::memcpy(recv_buf, &status_ok, 4);
            }
            return true;
        case kSidMc:
        case kSidSpu2:
            if (recv_buf && recv_size >= 4U) {
                const int32_t ok = 0;
                std::memcpy(recv_buf, &ok, 4);
            }
            return true;
        default:
            return false;
    }
}

}  // namespace atv2::hle
