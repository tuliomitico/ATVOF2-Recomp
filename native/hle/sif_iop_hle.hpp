#ifndef ATV2_HLE_SIF_IOP_HLE_HPP
#define ATV2_HLE_SIF_IOP_HLE_HPP

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace atv2::hle {

// Deterministic SIF RPC / IOP HLE covering Pad, CDVD, SPU2/PS2SOUND, and MemoryCard.
class SifIopHle {
public:
    static constexpr uint32_t kSidCdvd = 0x80000592U;
    static constexpr uint32_t kSidPad = 0x80000100U;
    static constexpr uint32_t kSidMc = 0x80000400U;
    static constexpr uint32_t kSidSpu2 = 0x80000600U;

    void reset();
    void set_pad_state(uint32_t port, uint16_t active_high_mask, uint8_t lx = 128, uint8_t ly = 128, uint8_t rx = 128, uint8_t ry = 128);
    void fill_sce_pad_buffer(uint32_t port, uint8_t* dst, uint32_t max_len) const;

    bool handle_rpc(uint32_t sid, uint32_t rpc_id, const uint8_t* send_buf, uint32_t send_size,
                    uint8_t* recv_buf, uint32_t recv_size);

    uint32_t rpc_count() const { return rpc_count_; }

private:
    struct PadPortState {
        uint16_t active_high_mask = 0;
        uint8_t lx = 128;
        uint8_t ly = 128;
        uint8_t rx = 128;
        uint8_t ry = 128;
    };

    std::array<PadPortState, 2> pads_{};
    uint32_t rpc_count_ = 0;
};

}  // namespace atv2::hle

#endif
