#include "spu2_dsp.hpp"

#include <algorithm>
#include <cstring>

namespace atv2::audio {

namespace {

constexpr int32_t kFilterPos[5] = {0, 60, 115, 98, 122};
constexpr int32_t kFilterNeg[5] = {0, 0, -52, -55, -60};

inline int16_t clamp_s16(int32_t x) {
    if (x > 32767) return 32767;
    if (x < -32768) return -32768;
    return static_cast<int16_t>(x);
}

}  // namespace

void Spu2Dsp::reset() {
    ram_.assign(kSpu2RamBytes, 0);
    voices_.fill(Spu2Voice{});
    reverb_ring_.fill(0);
    reverb_pos_ = 0;
    mixed_samples_ = 0;
}

void Spu2Dsp::write_ram(uint32_t byte_addr, const uint8_t* src, uint32_t len) {
    if (!src || len == 0U) {
        return;
    }
    for (uint32_t i = 0; i < len; ++i) {
        ram_[(byte_addr + i) & (kSpu2RamBytes - 1U)] = src[i];
    }
}

void Spu2Dsp::decode_adpcm_block(const uint8_t block[16], int32_t& prev1, int32_t& prev2,
                                   int16_t out_samples[28], uint8_t& out_flags) {
    const uint8_t shift_filter = block[0];
    uint32_t shift = shift_filter & 0x0FU;
    if (shift > 12U) {
        shift = 9U;
    }
    uint32_t filter = (shift_filter >> 4) & 0x07U;
    if (filter > 4U) {
        filter = 4U;
    }
    out_flags = block[1];

    const int32_t f0 = kFilterPos[filter];
    const int32_t f1 = kFilterNeg[filter];

    for (int i = 0; i < 28; ++i) {
        const uint8_t byte = block[2 + (i >> 1)];
        const uint8_t nib = (i & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0x0FU);
        int32_t sample = static_cast<int32_t>(static_cast<int16_t>(nib << 12)) >> shift;
        sample += (prev1 * f0 + prev2 * f1 + 32) >> 6;
        const int16_t clamped = clamp_s16(sample);
        prev2 = prev1;
        prev1 = clamped;
        out_samples[i] = clamped;
    }
}

void Spu2Dsp::load_voice_block(Spu2Voice& v) {
    uint8_t blk[16];
    const uint32_t addr = v.nax & (kSpu2RamBytes - 1U);
    for (uint32_t i = 0; i < 16U; ++i) {
        blk[i] = ram_[(addr + i) & (kSpu2RamBytes - 1U)];
    }
    decode_adpcm_block(blk, v.prev1, v.prev2, v.decoded_block.data(), v.block_flags);
    if ((v.block_flags & 0x04U) != 0U) {  // Loop start flag
        v.lsa = addr;
    }
    v.block_loaded = true;
}

void Spu2Dsp::step_envelope(Spu2Voice& v) {
    switch (v.env_phase) {
        case AdsrPhase::Attack: {
            v.env_level = std::min<int32_t>(0x7FFF, v.env_level + 1024);
            if (v.env_level >= 0x7FFF) {
                v.env_phase = AdsrPhase::Decay;
            }
            break;
        }
        case AdsrPhase::Decay: {
            const int32_t sustain_lvl = static_cast<int32_t>((v.adsr1 & 0x0FU) + 1U) * 0x0800;
            v.env_level = std::max<int32_t>(sustain_lvl, v.env_level - 128);
            if (v.env_level <= sustain_lvl) {
                v.env_phase = AdsrPhase::Sustain;
            }
            break;
        }
        case AdsrPhase::Sustain:
            break;
        case AdsrPhase::Release:
            v.env_level = std::max<int32_t>(0, v.env_level - 256);
            if (v.env_level == 0) {
                v.env_phase = AdsrPhase::Off;
                v.active = false;
            }
            break;
        case AdsrPhase::Off:
        default:
            v.active = false;
            break;
    }
}

void Spu2Dsp::key_on(int voice_idx, uint32_t ssa, uint16_t pitch, int16_t vol_l, int16_t vol_r) {
    if (voice_idx < 0 || voice_idx >= kNumVoices) {
        return;
    }
    auto& v = voices_[static_cast<size_t>(voice_idx)];
    v.active = true;
    v.ssa = ssa & (kSpu2RamBytes - 1U);
    v.lsa = v.ssa;
    v.nax = v.ssa;
    v.pitch = pitch;
    v.vol_l = vol_l;
    v.vol_r = vol_r;
    v.env_phase = AdsrPhase::Attack;
    v.env_level = 0;
    v.phase_fp = 0;
    v.prev1 = 0;
    v.prev2 = 0;
    v.block_loaded = false;
}

void Spu2Dsp::key_off(int voice_idx) {
    if (voice_idx < 0 || voice_idx >= kNumVoices) {
        return;
    }
    auto& v = voices_[static_cast<size_t>(voice_idx)];
    if (v.active) {
        v.env_phase = AdsrPhase::Release;
    }
}

void Spu2Dsp::set_voice_pitch(int voice_idx, uint16_t pitch) {
    if (voice_idx < 0 || voice_idx >= kNumVoices) {
        return;
    }
    voices_[static_cast<size_t>(voice_idx)].pitch = pitch;
}

void Spu2Dsp::mix_frames(int16_t* out_lr, uint32_t frame_count) {
    for (uint32_t f = 0; f < frame_count; ++f) {
        int32_t acc_l = 0;
        int32_t acc_r = 0;

        for (auto& v : voices_) {
            if (!v.active) {
                continue;
            }
            if (!v.block_loaded) {
                load_voice_block(v);
            }
            step_envelope(v);
            if (!v.active) {
                continue;
            }

            const uint32_t s_idx = std::min<uint32_t>(27U, v.phase_fp >> 12);
            const int32_t sample = v.decoded_block[s_idx];
            const int32_t env_sample = (sample * v.env_level) >> 15;
            acc_l += (env_sample * v.vol_l) >> 14;
            acc_r += (env_sample * v.vol_r) >> 14;

            v.phase_fp += v.pitch;
            while (v.phase_fp >= (28U << 12)) {
                v.phase_fp -= (28U << 12);
                const bool loop_end = (v.block_flags & 0x01U) != 0U;
                const bool loop_repeat = (v.block_flags & 0x02U) != 0U;
                if (loop_end) {
                    if (loop_repeat) {
                        v.nax = v.lsa;
                    } else {
                        v.active = false;
                        v.env_phase = AdsrPhase::Off;
                        break;
                    }
                } else {
                    v.nax = (v.nax + 16U) & (kSpu2RamBytes - 1U);
                }
                load_voice_block(v);
            }
        }

        // Deterministic fixed-point feedback reverb tap
        const uint32_t tap_idx = (reverb_pos_ + 1024U) & (reverb_ring_.size() - 1U);
        const int32_t wet = reverb_ring_[tap_idx] >> 3;
        reverb_ring_[reverb_pos_] = (acc_l + acc_r) >> 1;
        reverb_pos_ = (reverb_pos_ + 1U) & (reverb_ring_.size() - 1U);

        if (out_lr) {
            out_lr[f * 2U + 0U] = clamp_s16(acc_l + wet);
            out_lr[f * 2U + 1U] = clamp_s16(acc_r + wet);
        }
        ++mixed_samples_;
    }
}

}  // namespace atv2::audio
