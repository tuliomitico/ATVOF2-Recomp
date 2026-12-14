#include "gs_gif_decoder.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace atv2::gpu {

namespace {

inline uint64_t rd64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

inline uint32_t rd32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

inline float bits_to_f32(uint32_t b) {
    return std::bit_cast<float>(b);
}

inline uint32_t rgba16_to_rgba8(uint16_t c) {
    const uint32_t r = ((c >> 0) & 0x1FU) << 3;
    const uint32_t g = ((c >> 5) & 0x1FU) << 3;
    const uint32_t b = ((c >> 10) & 0x1FU) << 3;
    const uint32_t a = ((c >> 15) & 1U) ? 0xFFU : 0x00U;
    return r | (g << 8) | (b << 16) | (a << 24);
}

}  // namespace

void GsGifDecoder::reset() {
    vram_.assign(kGsVramBytes, 0);
    state_ = GsState{};
    vertices_.clear();
    prim_queue_.clear();
    batches_.clear();
    img_x_ = 0;
    img_y_ = 0;
}

void GsGifDecoder::begin_frame() {
    vertices_.clear();
    prim_queue_.clear();
    batches_.clear();
}

uint32_t GsGifDecoder::read_vram32(uint32_t word_addr) const {
    const uint32_t byte_addr = (word_addr * 4U) & (kGsVramBytes - 1U);
    uint32_t v = 0;
    std::memcpy(&v, vram_.data() + byte_addr, 4);
    return v;
}

void GsGifDecoder::write_vram32(uint32_t word_addr, uint32_t val) {
    const uint32_t byte_addr = (word_addr * 4U) & (kGsVramBytes - 1U);
    std::memcpy(vram_.data() + byte_addr, &val, 4);
}

void GsGifDecoder::write_gs_reg(uint8_t reg, uint64_t val, bool packed_mode) {
    (void)packed_mode;
    switch (reg) {
        case 0x00:  // PRIM
            flush_prim_vertices();
            state_.prim = val;
            break;
        case 0x01:  // RGBAQ
            state_.rgbaq = val;
            break;
        case 0x02:  // ST
            state_.st = val;
            break;
        case 0x03:  // UV
            state_.uv = val;
            break;
        case 0x04:  // XYZF2
            state_.xyz2 = val;
            push_vertex(true);
            break;
        case 0x05:  // XYZ2
            state_.xyz2 = val;
            push_vertex(true);
            break;
        case 0x06:  // TEX0_1
            state_.tex0_1 = val;
            break;
        case 0x08:  // CLAMP_1
            state_.clamp_1 = val;
            break;
        case 0x0A:  // FOG
            break;
        case 0x0C:  // XYZF3 (no kick)
        case 0x0D:  // XYZ3 (no kick)
            state_.xyz2 = val;
            push_vertex(false);
            break;
        case 0x18:  // XYOFFSET_1
            state_.xyoffset_1 = val;
            break;
        case 0x3F:  // TEXFLUSH
            ++state_.texflush_count;
            break;
        case 0x40:  // SCISSOR_1
            state_.scissor_1 = val;
            break;
        case 0x42:  // ALPHA_1
            state_.alpha_1 = val;
            break;
        case 0x47:  // TEST_1
            state_.test_1 = val;
            break;
        case 0x4C:  // FRAME_1
            state_.frame_1 = val;
            break;
        case 0x4E:  // ZBUF_1
            state_.zbuf_1 = val;
            break;
        case 0x50:  // BITBLTBUF
            state_.bitbltbuf = val;
            break;
        case 0x51:  // TRXPOS
            state_.trxpos = val;
            img_x_ = static_cast<uint32_t>((val >> 32) & 0x7FFU);
            img_y_ = static_cast<uint32_t>((val >> 48) & 0x7FFU);
            break;
        case 0x52:  // TRXREG
            state_.trxreg = val;
            break;
        case 0x53:  // TRXDIR
            state_.trxdir = val;
            break;
        default:
            break;
    }
}

void GsGifDecoder::push_vertex(bool kick_drawing) {
    const int32_t xoff = static_cast<int32_t>(state_.xyoffset_1 & 0xFFFFU);
    const int32_t yoff = static_cast<int32_t>((state_.xyoffset_1 >> 32) & 0xFFFFU);
    const int32_t raw_x = static_cast<int32_t>(state_.xyz2 & 0xFFFFU);
    const int32_t raw_y = static_cast<int32_t>((state_.xyz2 >> 16) & 0xFFFFU);
    const uint32_t raw_z = static_cast<uint32_t>((state_.xyz2 >> 32) & 0xFFFFFFFFU);

    GsVertex v{};
    v.x = static_cast<float>(raw_x - xoff) / 16.0f;
    v.y = static_cast<float>(raw_y - yoff) / 16.0f;
    v.z = static_cast<float>(raw_z & 0x00FFFFFFU) / static_cast<float>(0x01000000U);

    const bool fst = ((state_.prim >> 4) & 1ULL) != 0ULL;
    if (fst) {
        const uint32_t u14 = static_cast<uint32_t>(state_.uv & 0x3FFFU);
        const uint32_t v14 = static_cast<uint32_t>((state_.uv >> 16) & 0x3FFFU);
        const uint32_t tw = 1U << static_cast<uint32_t>((state_.tex0_1 >> 26) & 0xFU);
        const uint32_t th = 1U << static_cast<uint32_t>((state_.tex0_1 >> 30) & 0xFU);
        v.u = static_cast<float>(u14) / (16.0f * static_cast<float>(tw ? tw : 1U));
        v.v = static_cast<float>(v14) / (16.0f * static_cast<float>(th ? th : 1U));
        v.q = 1.0f;
    } else {
        v.u = bits_to_f32(static_cast<uint32_t>(state_.st & 0xFFFFFFFFU));
        v.v = bits_to_f32(static_cast<uint32_t>(state_.st >> 32));
        v.q = bits_to_f32(static_cast<uint32_t>(state_.rgbaq >> 32));
        if (v.q == 0.0f) {
            v.q = 1.0f;
        }
    }

    v.r = static_cast<float>(state_.rgbaq & 0xFFU) / 255.0f;
    v.g = static_cast<float>((state_.rgbaq >> 8) & 0xFFU) / 255.0f;
    v.b = static_cast<float>((state_.rgbaq >> 16) & 0xFFU) / 255.0f;
    v.a = static_cast<float>((state_.rgbaq >> 24) & 0xFFU) / 128.0f;
    v.fog = 0.0f;

    prim_queue_.push_back(v);
    if (!kick_drawing) {
        return;
    }

    const auto ptype = static_cast<GsPrimType>(state_.prim & 7ULL);
    auto emit_tri = [&](const GsVertex& a, const GsVertex& b, const GsVertex& c) {
        const uint32_t base = static_cast<uint32_t>(vertices_.size());
        vertices_.push_back(a);
        vertices_.push_back(b);
        vertices_.push_back(c);

        GsDrawBatch batch{};
        batch.prim_type = GsPrimType::Triangle;
        batch.first_vertex = base;
        batch.vertex_count = 3;
        batch.textured = ((state_.prim >> 4) & 1ULL) != 0ULL || ((state_.prim >> 3) & 1ULL) != 0ULL;
        batch.alpha_blend = ((state_.prim >> 6) & 1ULL) != 0ULL;
        batch.alpha_test = (state_.test_1 & 1ULL) != 0ULL;
        batch.alpha_ref = static_cast<uint8_t>((state_.test_1 >> 4) & 0xFFU);
        batch.tfx = static_cast<uint8_t>((state_.tex0_1 >> 35) & 0x3U);
        batch.tex_tbp0 = static_cast<uint32_t>(state_.tex0_1 & 0x3FFFU);
        batch.tex_tbw = static_cast<uint32_t>((state_.tex0_1 >> 14) & 0x3FU);
        batch.tex_psm = static_cast<uint8_t>((state_.tex0_1 >> 20) & 0x3FU);
        batch.tex_w = 1U << static_cast<uint32_t>(std::min<uint64_t>((state_.tex0_1 >> 26) & 0xFU, 10ULL));
        batch.tex_h = 1U << static_cast<uint32_t>(std::min<uint64_t>((state_.tex0_1 >> 30) & 0xFU, 10ULL));
        batch.clut_cbp = static_cast<uint32_t>((state_.tex0_1 >> 37) & 0x3FFFU);
        batch.clut_psm = static_cast<uint8_t>((state_.tex0_1 >> 51) & 0xFU);

        if (!batches_.empty()) {
            auto& prev = batches_.back();
            if (prev.first_vertex + prev.vertex_count == batch.first_vertex &&
                prev.textured == batch.textured &&
                prev.alpha_blend == batch.alpha_blend &&
                prev.tex_tbp0 == batch.tex_tbp0 &&
                prev.tex_psm == batch.tex_psm) {
                prev.vertex_count += 3;
                return;
            }
        }
        batches_.push_back(batch);
    };

    switch (ptype) {
        case GsPrimType::Triangle:
            if (prim_queue_.size() >= 3) {
                emit_tri(prim_queue_[0], prim_queue_[1], prim_queue_[2]);
                prim_queue_.clear();
            }
            break;
        case GsPrimType::TriangleStrip:
            if (prim_queue_.size() >= 3) {
                const size_t n = prim_queue_.size();
                if ((n & 1U) == 1U) {
                    emit_tri(prim_queue_[n - 3], prim_queue_[n - 2], prim_queue_[n - 1]);
                } else {
                    emit_tri(prim_queue_[n - 2], prim_queue_[n - 3], prim_queue_[n - 1]);
                }
            }
            break;
        case GsPrimType::TriangleFan:
            if (prim_queue_.size() >= 3) {
                const size_t n = prim_queue_.size();
                emit_tri(prim_queue_[0], prim_queue_[n - 2], prim_queue_[n - 1]);
            }
            break;
        case GsPrimType::Sprite:
            if (prim_queue_.size() >= 2) {
                const GsVertex& p0 = prim_queue_[0];
                const GsVertex& p1 = prim_queue_[1];
                GsVertex tr = p1;
                tr.y = p0.y;
                tr.v = p0.v;
                GsVertex bl = p0;
                bl.y = p1.y;
                bl.v = p1.v;
                emit_tri(p0, tr, p1);
                emit_tri(p0, p1, bl);
                prim_queue_.clear();
            }
            break;
        default:
            if (prim_queue_.size() >= 2) {
                // Degenerate thin quad for Point/Line so Vulkan triangle pipeline draws deterministically
                const GsVertex& p0 = prim_queue_[0];
                const GsVertex& p1 = prim_queue_.back();
                GsVertex p2 = p1;
                p2.y += 1.0f;
                emit_tri(p0, p1, p2);
                if (ptype == GsPrimType::Line || ptype == GsPrimType::Point) {
                    prim_queue_.clear();
                }
            }
            break;
    }
}

void GsGifDecoder::flush_prim_vertices() {
    prim_queue_.clear();
}

void GsGifDecoder::submit_gif_packet(const uint8_t* data, uint32_t byte_len) {
    if (!data || byte_len < 16U) {
        return;
    }
    uint32_t pos = 0;
    while (pos + 16U <= byte_len) {
        const uint64_t tag_lo = rd64(data + pos);
        const uint64_t tag_hi = rd64(data + pos + 8);
        pos += 16U;

        const uint32_t nloop = static_cast<uint32_t>(tag_lo & 0x7FFFU);
        const bool eop = ((tag_lo >> 15) & 1ULL) != 0ULL;
        const uint32_t flg = static_cast<uint32_t>((tag_lo >> 58) & 0x3U);
        uint32_t nreg = static_cast<uint32_t>((tag_lo >> 60) & 0xFU);
        if (nreg == 0U) {
            nreg = 16U;
        }

        if (flg == 0U) {  // PACKED
            for (uint32_t loop = 0; loop < nloop; ++loop) {
                for (uint32_t r = 0; r < nreg; ++r) {
                    if (pos + 16U > byte_len) {
                        return;
                    }
                    const uint8_t reg_id = static_cast<uint8_t>((tag_hi >> (r * 4U)) & 0xFU);
                    const uint64_t lo = rd64(data + pos);
                    const uint64_t hi = rd64(data + pos + 8);
                    pos += 16U;
                    if (reg_id == 0x0E) {  // A+D
                        write_gs_reg(static_cast<uint8_t>(hi & 0xFFU), lo, true);
                    } else if (reg_id == 0x01) {  // RGBAQ packed
                        const uint64_t rgbaq =
                            (lo & 0xFFULL) |
                            (((lo >> 32) & 0xFFULL) << 8) |
                            (((hi) & 0xFFULL) << 16) |
                            (((hi >> 32) & 0xFFULL) << 24) |
                            (state_.rgbaq & 0xFFFFFFFF00000000ULL);
                        write_gs_reg(0x01, rgbaq, true);
                    } else if (reg_id == 0x02) {  // ST packed (also sets Q in upper 32 bits)
                        state_.rgbaq = (state_.rgbaq & 0xFFFFFFFFULL) | ((hi & 0xFFFFFFFFULL) << 32);
                        write_gs_reg(0x02, lo, true);
                    } else if (reg_id == 0x04 || reg_id == 0x05) {  // XYZF2 / XYZ2 packed
                        const uint64_t x = lo & 0xFFFFULL;
                        const uint64_t y = (lo >> 32) & 0xFFFFULL;
                        const uint64_t z = (hi >> 4) & 0xFFFFFFULL;
                        const bool adc = ((hi >> 47) & 1ULL) != 0ULL;
                        write_gs_reg(adc ? 0x0D : 0x05, x | (y << 16) | (z << 32), true);
                    } else {
                        write_gs_reg(reg_id, lo, true);
                    }
                }
            }
        } else if (flg == 1U) {  // REGLIST
            const uint32_t total_regs = nloop * nreg;
            for (uint32_t idx = 0; idx < total_regs; ++idx) {
                if (pos + 8U > byte_len) {
                    return;
                }
                const uint32_t r = idx % nreg;
                const uint8_t reg_id = static_cast<uint8_t>((tag_hi >> (r * 4U)) & 0xFU);
                const uint64_t val = rd64(data + pos);
                pos += 8U;
                write_gs_reg(reg_id, val, false);
            }
            if ((total_regs & 1U) != 0U && pos + 8U <= byte_len) {
                pos += 8U;  // Pad to 16-byte QW boundary
            }
        } else {  // IMAGE (2 or 3)
            const uint32_t qwords = nloop;
            const uint32_t bytes = qwords * 16U;
            const uint32_t dbp = static_cast<uint32_t>((state_.bitbltbuf >> 32) & 0x3FFFU) * 64U;
            const uint32_t dbw = std::max<uint32_t>(1U, static_cast<uint32_t>((state_.bitbltbuf >> 48) & 0x3FU) * 64U);
            const uint32_t rrw = std::max<uint32_t>(1U, static_cast<uint32_t>(state_.trxreg & 0xFFFU));
            const uint32_t sx = static_cast<uint32_t>((state_.trxpos >> 32) & 0x7FFU);

            const uint32_t copy_bytes = std::min<uint32_t>(bytes, byte_len - pos);
            for (uint32_t off = 0; off + 4U <= copy_bytes; off += 4U) {
                const uint32_t word = rd32(data + pos + off);
                write_vram32(dbp + img_y_ * dbw + img_x_, word);
                ++img_x_;
                if (img_x_ >= sx + rrw) {
                    img_x_ = sx;
                    ++img_y_;
                }
            }
            pos += copy_bytes;
        }

        if (eop) {
            break;
        }
    }
}

void GsGifDecoder::submit_vif1_packet(const uint8_t* data, uint32_t byte_len) {
    if (!data || byte_len < 4U) {
        return;
    }
    uint32_t pos = 0;
    while (pos + 4U <= byte_len) {
        const uint32_t vifcode = rd32(data + pos);
        pos += 4U;
        const uint8_t cmd = static_cast<uint8_t>((vifcode >> 24) & 0x7FU);
        const uint32_t imm = vifcode & 0xFFFFU;
        if (cmd == 0x50U || cmd == 0x51U) {  // DIRECT / DIRECTHL
            const uint32_t qwords = (imm == 0U) ? 65536U : imm;
            const uint32_t payload_bytes = qwords * 16U;
            // Align pos to 16 bytes as VIF DIRECT expects QW alignment
            pos = (pos + 15U) & ~15U;
            const uint32_t avail = (pos < byte_len) ? std::min(payload_bytes, byte_len - pos) : 0U;
            if (avail >= 16U) {
                submit_gif_packet(data + pos, avail);
            }
            pos += avail;
        } else if (cmd >= 0x60U) {
            // UNPACK: skip payload cleanly
            const uint32_t num = (vifcode >> 16) & 0xFFU;
            const uint32_t vn = ((cmd >> 2) & 0x3U) + 1U;
            const uint32_t vl = cmd & 0x3U;
            const uint32_t bits = 32U >> vl;
            const uint32_t bytes = ((num * vn * bits) + 31U) / 32U * 4U;
            pos += std::min(bytes, byte_len - pos);
        } else if (cmd == 0x20U || cmd == 0x30U || cmd == 0x31U || cmd == 0x4AU) {
            pos += std::min<uint32_t>(4U, byte_len - pos);
        }
    }
}

std::vector<uint8_t> GsGifDecoder::decode_texture_rgba8(uint32_t tbp0, uint32_t tbw, uint8_t psm,
                                                         uint32_t width, uint32_t height,
                                                         uint32_t cbp, uint8_t cpsm) const {
    width = std::clamp(width, 1U, 1024U);
    height = std::clamp(height, 1U, 1024U);
    const uint32_t stride_px = std::max<uint32_t>(width, std::max<uint32_t>(1U, tbw) * 64U);
    std::vector<uint8_t> out(static_cast<size_t>(width) * height * 4U, 0);

    const uint32_t base_byte = (tbp0 * 256U) & (kGsVramBytes - 1U);
    const uint32_t clut_byte = (cbp * 256U) & (kGsVramBytes - 1U);

    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint32_t rgba = 0xFFFFFFFFU;
            const uint32_t px_idx = y * stride_px + x;
            if (psm == 0x00U || psm == 0x01U) {  // PSMCT32 / PSMCT24
                const uint32_t addr = (base_byte + px_idx * 4U) & (kGsVramBytes - 1U);
                std::memcpy(&rgba, vram_.data() + addr, 4);
                if (psm == 0x01U) {
                    rgba |= 0xFF000000U;
                }
            } else if (psm == 0x02U || psm == 0x0AU) {  // PSMCT16 / PSMCT16S
                const uint32_t addr = (base_byte + px_idx * 2U) & (kGsVramBytes - 1U);
                uint16_t c = 0;
                std::memcpy(&c, vram_.data() + addr, 2);
                rgba = rgba16_to_rgba8(c);
            } else if (psm == 0x13U) {  // PSMT8
                const uint32_t idx_addr = (base_byte + px_idx) & (kGsVramBytes - 1U);
                const uint8_t ci = vram_[idx_addr];
                if (cpsm == 0x02U) {
                    uint16_t c = 0;
                    std::memcpy(&c, vram_.data() + ((clut_byte + ci * 2U) & (kGsVramBytes - 1U)), 2);
                    rgba = rgba16_to_rgba8(c);
                } else {
                    std::memcpy(&rgba, vram_.data() + ((clut_byte + ci * 4U) & (kGsVramBytes - 1U)), 4);
                }
            } else if (psm == 0x14U) {  // PSMT4
                const uint32_t idx_addr = (base_byte + (px_idx >> 1)) & (kGsVramBytes - 1U);
                const uint8_t ci = (px_idx & 1U) ? (vram_[idx_addr] >> 4) : (vram_[idx_addr] & 0xFU);
                if (cpsm == 0x02U) {
                    uint16_t c = 0;
                    std::memcpy(&c, vram_.data() + ((clut_byte + ci * 2U) & (kGsVramBytes - 1U)), 2);
                    rgba = rgba16_to_rgba8(c);
                } else {
                    std::memcpy(&rgba, vram_.data() + ((clut_byte + ci * 4U) & (kGsVramBytes - 1U)), 4);
                }
            }
            const size_t dst = (static_cast<size_t>(y) * width + x) * 4U;
            std::memcpy(out.data() + dst, &rgba, 4);
        }
    }
    return out;
}

}  // namespace atv2::gpu
