#include "runtime/mpeg_audio_demux.hpp"

#include "Stubs/MPEG.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace atv2::runtime {
namespace {

constexpr uint32_t kAddrSceMpegDemuxPssRing = 0x00357538u;
constexpr uint32_t kAddrSceMpegAddStrCallback = 0x00357850u;
constexpr uint32_t kAddrSceMpegInit = 0x003580B8u;
constexpr uint32_t kAddrSceMpegCreate = 0x00358160u;
constexpr uint32_t kAddrSceMpegIsEnd = 0x003584B0u;
constexpr uint32_t kAddrSceMpegReset = 0x003584D0u;
constexpr uint32_t kAddrGifEmitAdReg = 0x001874C0u;

constexpr uint32_t kGsRegTest1 = 0x47u;
constexpr uint32_t kGsRegTest2 = 0x48u;
constexpr uint64_t kGsTestZteBit = 1ull << 16u;
constexpr uint64_t kGsTestZtstMask = 3ull << 17u;
constexpr uint64_t kGsTestZtstAlways = 1ull << 17u;

constexpr uint32_t kSceMpegStrPcm = 2u;
constexpr uint32_t kSceMpegStrAdpcm = 3u;
constexpr uint32_t kMpegCbDataSize = 0x20u;
constexpr uint32_t kMaxDirectCallbackSteps = 4096u;

constexpr uint8_t kStreamProgramEnd = 0xB9u;
constexpr uint8_t kStreamPackHeader = 0xBAu;
constexpr uint8_t kStreamSystemHeader = 0xBBu;
constexpr uint8_t kStreamPrivate1 = 0xBDu;
constexpr uint64_t kPtsWrapMask = (1ull << 33u) - 1ull;

struct RegisteredAudioCallback {
    uint32_t stream_type = 0u;
    uint32_t stream_id = 0u;
    uint32_t func = 0u;
    uint32_t user_data = 0u;
};

struct PesHeaderInfo {
    size_t payload_offset = 0u;
    int64_t pts90k = -1;
    int64_t dts90k = -1;
};

struct DemuxView {
    uint8_t* rdram = nullptr;
    PS2Runtime* runtime = nullptr;
    uint32_t mpeg_addr = 0u;
    uint32_t data_addr = 0u;
    uint32_t available_bytes = 0u;
    uint32_t ring_base_addr = 0u;
    uint32_t ring_size = 0u;
    bool use_ring = false;

    uint32_t guest_addr_at(size_t offset) const noexcept {
        if (use_ring) {
            const uint32_t base_phys = ring_base_addr & PS2_RAM_MASK;
            const uint32_t data_phys = data_addr & PS2_RAM_MASK;
            const uint32_t start_off = (data_phys - base_phys) & PS2_RAM_MASK;
            const uint32_t ring_off = static_cast<uint32_t>((static_cast<uint64_t>(start_off) + offset) % ring_size);
            return ring_base_addr + ring_off;
        }
        return data_addr + static_cast<uint32_t>(offset);
    }

    uint8_t read_byte(size_t offset) const noexcept {
        const uint32_t phys = guest_addr_at(offset) & PS2_RAM_MASK;
        return phys < PS2_RAM_SIZE ? rdram[phys] : 0u;
    }

    uint16_t read_be16(size_t offset) const noexcept {
        return static_cast<uint16_t>((static_cast<uint16_t>(read_byte(offset)) << 8u) |
                                     static_cast<uint16_t>(read_byte(offset + 1u)));
    }

    bool is_contiguous(size_t offset, size_t len) const noexcept {
        if (len == 0u) {
            return true;
        }
        const uint32_t start_phys = guest_addr_at(offset) & PS2_RAM_MASK;
        if (start_phys + len > PS2_RAM_SIZE) {
            return false;
        }
        if (use_ring) {
            const uint32_t base_phys = ring_base_addr & PS2_RAM_MASK;
            const uint32_t ring_off = (start_phys - base_phys) & PS2_RAM_MASK;
            if (ring_off + len > ring_size) {
                return false;
            }
        }
        return true;
    }
};

std::mutex g_audio_cb_mutex;
std::unordered_map<uint32_t, std::vector<RegisteredAudioCallback>> g_audio_callbacks;
std::unordered_set<uint32_t> g_ended_mpegs;
PS2Runtime::RecompiledFunction g_orig_gif_emit_ad_reg = nullptr;

bool is_audio_stream_id(uint8_t stream_id) noexcept {
    return stream_id == kStreamPrivate1 || (stream_id >= 0xC0u && stream_id <= 0xDFu);
}

bool is_video_stream_id(uint8_t stream_id) noexcept {
    return stream_id >= 0xE0u && stream_id <= 0xEFu;
}

bool is_length_prefixed_header(uint8_t stream_id) noexcept {
    switch (stream_id) {
    case kStreamSystemHeader:
    case 0xBCu:
    case 0xBEu:
    case 0xBFu:
    case 0xF0u:
    case 0xF1u:
    case 0xF2u:
    case 0xF8u:
    case 0xFFu:
        return true;
    default:
        return false;
    }
}

uint32_t read_abi_arg4(const uint8_t* rdram, const R5900Context* ctx) noexcept {
    const uint32_t reg_arg = getRegU32(ctx, 8);
    if (reg_arg != 0u) {
        return reg_arg;
    }
    const uint32_t sp = getRegU32(ctx, 29);
    const uint32_t phys = (sp + 0x10u) & PS2_RAM_MASK;
    if (!rdram || phys + 4u > PS2_RAM_SIZE) {
        return 0u;
    }
    uint32_t val = 0u;
    std::memcpy(&val, rdram + phys, sizeof(val));
    return val;
}

int64_t decode_pes_timestamp90k(const DemuxView& view, size_t pos, size_t end) noexcept {
    if (pos + 5u > end) {
        return -1;
    }
    const uint64_t b0 = view.read_byte(pos + 0u);
    const uint64_t b1 = view.read_byte(pos + 1u);
    const uint64_t b2 = view.read_byte(pos + 2u);
    const uint64_t b3 = view.read_byte(pos + 3u);
    const uint64_t b4 = view.read_byte(pos + 4u);
    const uint64_t value =
        (((b0 >> 1u) & 0x07u) << 30u) |
        (b1 << 22u) |
        (((b2 >> 1u) & 0x7Fu) << 15u) |
        (b3 << 7u) |
        ((b4 >> 1u) & 0x7Fu);
    return static_cast<int64_t>(value & kPtsWrapMask);
}

PesHeaderInfo parse_pes_header(const DemuxView& view, size_t pkt_start, size_t pkt_end) noexcept {
    PesHeaderInfo info{};
    const size_t pkt_size = pkt_end - pkt_start;
    info.payload_offset = pkt_end;
    if (pkt_size <= 6u) {
        return info;
    }

    size_t pos = pkt_start + 6u;
    if (pkt_size >= 9u && (view.read_byte(pos) & 0xC0u) == 0x80u) {
        const uint8_t pts_dts_flags = view.read_byte(pos + 1u) & 0xC0u;
        const size_t hdr_len = static_cast<size_t>(view.read_byte(pos + 2u));
        const size_t opt_start = pkt_start + 9u;
        const size_t opt_end = std::min(pkt_end, opt_start + hdr_len);
        if ((pts_dts_flags == 0x80u || pts_dts_flags == 0xC0u) && opt_end >= opt_start + 5u) {
            info.pts90k = decode_pes_timestamp90k(view, opt_start, opt_end);
        }
        if (pts_dts_flags == 0xC0u && opt_end >= opt_start + 10u) {
            info.dts90k = decode_pes_timestamp90k(view, opt_start + 5u, opt_end);
        }
        info.payload_offset = opt_end;
        return info;
    }

    // MPEG-1 PES fallback.
    while (pos < pkt_end && view.read_byte(pos) == 0xFFu) {
        ++pos;
    }
    if (pos + 1u < pkt_end && (view.read_byte(pos) & 0xC0u) == 0x40u) {
        pos += 2u;
    }
    if (pos >= pkt_end) {
        return info;
    }
    const uint8_t marker = view.read_byte(pos) & 0xF0u;
    if (marker == 0x20u && pos + 5u <= pkt_end) {
        info.pts90k = decode_pes_timestamp90k(view, pos, pkt_end);
        pos += 5u;
    } else if (marker == 0x30u && pos + 10u <= pkt_end) {
        info.pts90k = decode_pes_timestamp90k(view, pos, pkt_end);
        info.dts90k = decode_pes_timestamp90k(view, pos + 5u, pkt_end);
        pos += 10u;
    } else if (view.read_byte(pos) == 0x0Fu) {
        ++pos;
    }
    info.payload_offset = std::min(pkt_end, pos);
    return info;
}

size_t find_start_code(const DemuxView& view, size_t from, size_t limit) noexcept {
    if (limit < 4u || from + 3u >= limit) {
        return limit;
    }
    for (size_t i = from; i + 3u < limit; ++i) {
        if (view.read_byte(i) == 0x00u &&
            view.read_byte(i + 1u) == 0x00u &&
            view.read_byte(i + 2u) == 0x01u) {
            return i;
        }
    }
    return limit;
}

int32_t call_stub_demux(const DemuxView& view,
                        size_t slice_offset,
                        uint32_t slice_len,
                        const R5900Context& parent_ctx) {
    if (slice_len == 0u) {
        return 0;
    }
    R5900Context sub_ctx = parent_ctx;
    SET_GPR_U32(&sub_ctx, 4, view.mpeg_addr);
    SET_GPR_U32(&sub_ctx, 5, view.guest_addr_at(slice_offset));
    SET_GPR_U32(&sub_ctx, 6, slice_len);
    SET_GPR_U32(&sub_ctx, 7, view.use_ring ? view.ring_base_addr : 0u);
    SET_GPR_U32(&sub_ctx, 8, view.use_ring ? view.ring_size : 0xFFFFFFFFu);
    ps2_stubs::sceMpegDemuxPssRing(view.rdram, &sub_ctx, view.runtime);
    return static_cast<int32_t>(getRegU32(&sub_ctx, 2));
}

bool callback_matches_packet(const RegisteredAudioCallback& cb,
                             const DemuxView& view,
                             uint8_t stream_id,
                             size_t payload_start,
                             size_t payload_len) noexcept {
    if (stream_id == kStreamPrivate1 && payload_len >= 4u && view.read_byte(payload_start) == 0xFFu) {
        const uint8_t sub = view.read_byte(payload_start + 1u);
        const uint32_t ch = static_cast<uint32_t>(sub & 0x0Fu);
        if ((sub & 0xF0u) == 0xA0u) {
            return cb.stream_type == kSceMpegStrPcm && cb.stream_id == ch;
        }
        if ((sub & 0xF0u) == 0x00u) {
            return cb.stream_type == kSceMpegStrAdpcm && cb.stream_id == ch;
        }
    }
    return true;
}

// Invokes a guest audio stream callback directly on a scratch stack frame below parent_ctx's $sp.
// Avoids EeDispatcherTransfer exception overhead when the game's demux loop retries on a full ring.
int32_t invoke_audio_callback_direct(const DemuxView& view,
                                     const R5900Context& parent_ctx,
                                     const RegisteredAudioCallback& cb,
                                     size_t payload_start,
                                     size_t payload_len,
                                     int64_t pts90k,
                                     int64_t dts90k) {
    auto fn = view.runtime->lookupFunction(cb.func);
    if (!fn) {
        return 1;
    }

    const uint32_t parent_sp = getRegU32(&parent_ctx, 29);
    const uint32_t cb_data_addr = (parent_sp - 0x40u) & ~0xFu;
    const uint32_t cb_sp = (cb_data_addr - 0x20u) & ~0xFu;
    const uint32_t cb_data_phys = cb_data_addr & PS2_RAM_MASK;
    if (cb_data_phys + kMpegCbDataSize > PS2_RAM_SIZE) {
        return 0;
    }

    uint32_t bounce_addr = 0u;
    uint32_t payload_guest_addr = 0u;
    if (view.is_contiguous(payload_start, payload_len)) {
        payload_guest_addr = view.guest_addr_at(payload_start);
    } else {
        bounce_addr = view.runtime->guestMalloc(static_cast<uint32_t>(payload_len), 16u);
        if (bounce_addr == 0u) {
            return 0;
        }
        const uint32_t dst_phys = bounce_addr & PS2_RAM_MASK;
        for (size_t i = 0; i < payload_len; ++i) {
            view.rdram[dst_phys + i] = view.read_byte(payload_start + i);
        }
        payload_guest_addr = bounce_addr;
    }

    uint8_t* cb_mem = view.rdram + cb_data_phys;
    std::memset(cb_mem, 0, kMpegCbDataSize);
    const uint32_t type_val = cb.stream_type;
    const uint32_t len_val = static_cast<uint32_t>(payload_len);
    const uint64_t pts_val = pts90k >= 0 ? static_cast<uint64_t>(pts90k) : 0xFFFFFFFFFFFFFFFFull;
    const uint64_t dts_val = dts90k >= 0 ? static_cast<uint64_t>(dts90k) : 0xFFFFFFFFFFFFFFFFull;
    std::memcpy(cb_mem + 0x00u, &type_val, sizeof(type_val));
    std::memcpy(cb_mem + 0x08u, &payload_guest_addr, sizeof(payload_guest_addr));
    std::memcpy(cb_mem + 0x0Cu, &len_val, sizeof(len_val));
    std::memcpy(cb_mem + 0x10u, &pts_val, sizeof(pts_val));
    std::memcpy(cb_mem + 0x18u, &dts_val, sizeof(dts_val));

    R5900Context cb_ctx = parent_ctx;
    SET_GPR_U32(&cb_ctx, 4, view.mpeg_addr);
    SET_GPR_U32(&cb_ctx, 5, cb_data_addr);
    SET_GPR_U32(&cb_ctx, 6, cb.user_data);
    SET_GPR_U32(&cb_ctx, 7, 0u);
    SET_GPR_U32(&cb_ctx, 29, cb_sp);
    SET_GPR_U32(&cb_ctx, 31, 0u);
    cb_ctx.pc = cb.func;
    cb_ctx.in_delay_slot = false;

    for (uint32_t step = 0u; cb_ctx.pc != 0u && step < kMaxDirectCallbackSteps; ++step) {
        auto step_fn = view.runtime->lookupFunction(cb_ctx.pc);
        if (!step_fn) {
            break;
        }
        step_fn(view.rdram, &cb_ctx, view.runtime);
    }

    if (bounce_addr != 0u) {
        view.runtime->guestFree(bounce_addr);
    }
    return static_cast<int32_t>(getRegU32(&cb_ctx, 2));
}

void atv2_sceMpegInit_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    ctx->pc = getRegU32(ctx, 31);
    {
        std::lock_guard<std::mutex> lock(g_audio_cb_mutex);
        g_audio_callbacks.clear();
        g_ended_mpegs.clear();
    }
    ps2_stubs::sceMpegInit(rdram, ctx, runtime);
}

void atv2_sceMpegCreate_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    ctx->pc = getRegU32(ctx, 31);
    const uint32_t mpeg_addr = getRegU32(ctx, 4);
    {
        std::lock_guard<std::mutex> lock(g_audio_cb_mutex);
        g_audio_callbacks.erase(mpeg_addr);
        g_ended_mpegs.erase(mpeg_addr);
    }
    ps2_stubs::sceMpegCreate(rdram, ctx, runtime);
}

void atv2_sceMpegIsEnd_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    ctx->pc = getRegU32(ctx, 31);
    ps2_stubs::sceMpegIsEnd(rdram, ctx, runtime);
}

void atv2_sceMpegReset_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    ctx->pc = getRegU32(ctx, 31);
    const uint32_t mpeg_addr = getRegU32(ctx, 4);
    {
        std::lock_guard<std::mutex> lock(g_audio_cb_mutex);
        g_ended_mpegs.erase(mpeg_addr);
    }
    ps2_stubs::sceMpegReset(rdram, ctx, runtime);
}

void atv2_sceMpegAddStrCallback_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    ctx->pc = getRegU32(ctx, 31);
    const uint32_t mpeg_addr = getRegU32(ctx, 4);
    const uint32_t stream_type = getRegU32(ctx, 5);
    const uint32_t stream_id = getRegU32(ctx, 6);
    const uint32_t callback_func = getRegU32(ctx, 7);
    const uint32_t callback_data = read_abi_arg4(rdram, ctx);

    if (stream_type == kSceMpegStrPcm || stream_type == kSceMpegStrAdpcm) {
        std::lock_guard<std::mutex> lock(g_audio_cb_mutex);
        auto& list = g_audio_callbacks[mpeg_addr];
        auto it = std::find_if(list.begin(), list.end(), [&](const RegisteredAudioCallback& existing) {
            return existing.stream_type == stream_type && existing.stream_id == stream_id;
        });
        const RegisteredAudioCallback entry{stream_type, stream_id, callback_func, callback_data};
        if (it != list.end()) {
            *it = entry;
        } else {
            list.push_back(entry);
        }
        setReturnU32(ctx, 0u);
        return;
    }

    ps2_stubs::sceMpegAddStrCallback(rdram, ctx, runtime);
}

void atv2_sceMpegDemuxPssRing_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    ctx->pc = getRegU32(ctx, 31);
    const uint32_t mpeg_addr = getRegU32(ctx, 4);
    const uint32_t data_addr = getRegU32(ctx, 5);
    const uint32_t available_bytes = getRegU32(ctx, 6);
    const uint32_t ring_base_addr = getRegU32(ctx, 7);
    const uint32_t ring_size = read_abi_arg4(rdram, ctx);

    std::vector<RegisteredAudioCallback> callbacks;
    bool stream_ended = false;
    {
        std::lock_guard<std::mutex> lock(g_audio_cb_mutex);
        stream_ended = (g_ended_mpegs.find(mpeg_addr) != g_ended_mpegs.end());
        auto it = g_audio_callbacks.find(mpeg_addr);
        if (it != g_audio_callbacks.end()) {
            callbacks = it->second;
        }
    }

    if (stream_ended || !rdram || !runtime || available_bytes == 0u) {
        ps2_stubs::sceMpegDemuxPssRing(rdram, ctx, runtime);
        return;
    }

    DemuxView view{};
    view.rdram = rdram;
    view.runtime = runtime;
    view.mpeg_addr = mpeg_addr;
    view.data_addr = data_addr;
    view.available_bytes = available_bytes;
    view.ring_base_addr = ring_base_addr;
    view.ring_size = ring_size;
    view.use_ring = (ring_base_addr != 0u && ring_size != 0u && ring_size <= PS2_RAM_SIZE);

    size_t cursor = 0u;
    while (cursor < view.available_bytes) {
        size_t scan = cursor;
        bool found_audio = false;
        bool incomplete_audio = false;
        bool saw_program_end = false;
        uint8_t audio_stream_id = 0u;
        size_t pkt_start = view.available_bytes;
        size_t pkt_end = view.available_bytes;

        while (scan < view.available_bytes) {
            const size_t sc_pos = find_start_code(view, scan, view.available_bytes);
            if (sc_pos >= view.available_bytes) {
                scan = view.available_bytes;
                break;
            }
            const uint8_t stream_id = view.read_byte(sc_pos + 3u);
            if (stream_id == kStreamProgramEnd) {
                scan = sc_pos + 4u;
                saw_program_end = true;
                break;
            }
            if (stream_id == kStreamPackHeader) {
                if (sc_pos + 12u > view.available_bytes) {
                    scan = view.available_bytes;
                    break;
                }
                size_t pack_size = 12u;
                if ((view.read_byte(sc_pos + 4u) & 0xC0u) == 0x40u) {
                    if (sc_pos + 14u > view.available_bytes) {
                        scan = view.available_bytes;
                        break;
                    }
                    pack_size = 14u + static_cast<size_t>(view.read_byte(sc_pos + 13u) & 0x07u);
                }
                if (sc_pos + pack_size > view.available_bytes) {
                    scan = view.available_bytes;
                    break;
                }
                scan = sc_pos + pack_size;
                continue;
            }
            if (sc_pos + 6u > view.available_bytes) {
                scan = view.available_bytes;
                break;
            }
            const uint16_t pkt_len = view.read_be16(sc_pos + 4u);
            if (is_length_prefixed_header(stream_id)) {
                const size_t next = sc_pos + 6u + static_cast<size_t>(pkt_len);
                if (next > view.available_bytes) {
                    scan = view.available_bytes;
                    break;
                }
                scan = next;
                continue;
            }
            if (!callbacks.empty() && is_audio_stream_id(stream_id)) {
                if (pkt_len == 0u || sc_pos + 6u + static_cast<size_t>(pkt_len) > view.available_bytes) {
                    pkt_start = sc_pos;
                    incomplete_audio = true;
                    break;
                }
                pkt_start = sc_pos;
                pkt_end = sc_pos + 6u + static_cast<size_t>(pkt_len);
                audio_stream_id = stream_id;
                found_audio = true;
                break;
            }
            if (is_video_stream_id(stream_id)) {
                if (pkt_len != 0u) {
                    const size_t next = sc_pos + 6u + static_cast<size_t>(pkt_len);
                    if (next > view.available_bytes) {
                        scan = view.available_bytes;
                        break;
                    }
                    scan = next;
                    continue;
                }
                scan = find_start_code(view, sc_pos + 6u, view.available_bytes);
                continue;
            }
            if (pkt_len != 0u && sc_pos + 6u + static_cast<size_t>(pkt_len) <= view.available_bytes) {
                scan = sc_pos + 6u + static_cast<size_t>(pkt_len);
            } else {
                scan = sc_pos + 3u;
            }
        }

        size_t prefix_end = view.available_bytes;
        if (found_audio || (incomplete_audio && pkt_start > cursor)) {
            prefix_end = pkt_start;
        } else if (saw_program_end) {
            prefix_end = scan;
        }

        if (prefix_end > cursor) {
            const uint32_t prefix_len = static_cast<uint32_t>(prefix_end - cursor);
            const int32_t sub_consumed = call_stub_demux(view, cursor, prefix_len, *ctx);
            if (sub_consumed <= 0) {
                setReturnS32(ctx, static_cast<int32_t>(cursor));
                return;
            }
            cursor += static_cast<size_t>(sub_consumed);
            if (static_cast<uint32_t>(sub_consumed) < prefix_len) {
                setReturnS32(ctx, static_cast<int32_t>(cursor));
                return;
            }
        }

        if (saw_program_end) {
            {
                std::lock_guard<std::mutex> lock(g_audio_cb_mutex);
                g_ended_mpegs.insert(mpeg_addr);
            }
            ps2_stubs::notifyMpegCdStreamEof(runtime);
            break;
        }

        if (!found_audio) {
            break;
        }

        const PesHeaderInfo pes = parse_pes_header(view, pkt_start, pkt_end);
        const size_t payload_start = pes.payload_offset;
        const size_t payload_len = (payload_start < pkt_end) ? (pkt_end - payload_start) : 0u;
        bool accepted = true;
        if (payload_len > 0u) {
            for (const auto& cb : callbacks) {
                if (!callback_matches_packet(cb, view, audio_stream_id, payload_start, payload_len)) {
                    continue;
                }
                const int32_t cb_ret = invoke_audio_callback_direct(
                    view,
                    *ctx,
                    cb,
                    payload_start,
                    payload_len,
                    pes.pts90k,
                    pes.dts90k);
                if (cb_ret == 0) {
                    accepted = false;
                    break;
                }
            }
        }

        if (!accepted) {
            setReturnS32(ctx, static_cast<int32_t>(cursor));
            return;
        }

        (void)call_stub_demux(view, pkt_start, static_cast<uint32_t>(pkt_end - pkt_start), *ctx);
        cursor = pkt_end;
    }

    setReturnS32(ctx, static_cast<int32_t>(cursor));
}

void atv2_gif_emit_ad_reg_hle(uint8_t* rdram, R5900Context* ctx, PS2Runtime* runtime) {
    if (ctx->pc == kAddrGifEmitAdReg) {
        const uint32_t reg = getRegU32(ctx, 5);
        if (reg == kGsRegTest1 || reg == kGsRegTest2) {
            const uint64_t val = GPR_U64(ctx, 6);
            if ((val & kGsTestZteBit) == 0ull) {
                // PS2Recomp's GSCpuBackend::MakePixelPipeline ignores TEST.ZTE (bit 16)
                // and reads ZTST directly. ATV2's movie sprite builder (sub_0018BDC0)
                // writes TEST_1 = 0x1001 (ATE=1, ATST=NEVER, AFAIL=FB_ONLY, ZTE=0, ZTST=NEVER),
                // causing every movie pixel to fail ZTST=NEVER. Normalize ZTE=0 to
                // ZTE=1 | ZTST=ALWAYS (0x31001), matching real GS behavior and all other
                // ATV2 2D sprites without modifying third_party/PS2Recomp.
                SET_GPR_U64(ctx, 6, (val & ~kGsTestZtstMask) | kGsTestZteBit | kGsTestZtstAlways);
            }
        }
    }
    if (g_orig_gif_emit_ad_reg != nullptr) {
        g_orig_gif_emit_ad_reg(rdram, ctx, runtime);
    }
}

}  // namespace

void install_mpeg_audio_demux_overrides(PS2Runtime& runtime) {
    runtime.replaceFunction(kAddrSceMpegInit, atv2_sceMpegInit_hle);
    runtime.replaceFunction(kAddrSceMpegCreate, atv2_sceMpegCreate_hle);
    runtime.replaceFunction(kAddrSceMpegAddStrCallback, atv2_sceMpegAddStrCallback_hle);
    runtime.replaceFunction(kAddrSceMpegDemuxPssRing, atv2_sceMpegDemuxPssRing_hle);
    runtime.replaceFunction(kAddrSceMpegIsEnd, atv2_sceMpegIsEnd_hle);
    runtime.replaceFunction(kAddrSceMpegReset, atv2_sceMpegReset_hle);
    const PS2Runtime::RecompiledFunction cur_gif_emit = runtime.lookupFunction(kAddrGifEmitAdReg);
    if (cur_gif_emit != nullptr && cur_gif_emit != atv2_gif_emit_ad_reg_hle) {
        g_orig_gif_emit_ad_reg = cur_gif_emit;
        runtime.replaceFunction(kAddrGifEmitAdReg, atv2_gif_emit_ad_reg_hle);
    }
}

}  // namespace atv2::runtime
