#ifndef ATV2_AUDIO_SPU2_DSP_HPP
#define ATV2_AUDIO_SPU2_DSP_HPP

#include <array>
#include <cstdint>
#include <vector>

namespace atv2::audio {

enum class AdsrPhase : uint8_t {
    Off = 0,
    Attack = 1,
    Decay = 2,
    Sustain = 3,
    Release = 4,
};

struct Spu2Voice {
    bool active = false;
    uint32_t ssa = 0;   // Start byte address in 2 MiB SPU2 RAM
    uint32_t lsa = 0;   // Loop byte address
    uint32_t nax = 0;   // Current ADPCM block address
    uint16_t pitch = 0x1000;  // 0x1000 = 48 kHz 1.0x
    int16_t vol_l = 0x3FFF;
    int16_t vol_r = 0x3FFF;
    uint16_t adsr1 = 0x00FF;
    uint16_t adsr2 = 0x1FC0;
    AdsrPhase env_phase = AdsrPhase::Off;
    int32_t env_level = 0;  // 0..0x7FFF

    uint32_t phase_fp = 0;  // 20.12 fixed-point sample cursor within 28-sample block
    int32_t prev1 = 0;
    int32_t prev2 = 0;
    std::array<int16_t, 28> decoded_block{};
    uint8_t block_flags = 0;
    bool block_loaded = false;
};

// Deterministic 48-voice (2 cores x 24 voices) PS2 SPU2 hardware DSP.
class Spu2Dsp {
public:
    static constexpr uint32_t kSpu2RamBytes = 2U * 1024U * 1024U;
    static constexpr int kNumVoices = 48;

    Spu2Dsp() { reset(); }

    void reset();
    void write_ram(uint32_t byte_addr, const uint8_t* src, uint32_t len);
    const std::vector<uint8_t>& ram() const { return ram_; }

    void key_on(int voice_idx, uint32_t ssa, uint16_t pitch, int16_t vol_l, int16_t vol_r);
    void key_off(int voice_idx);
    void set_voice_pitch(int voice_idx, uint16_t pitch);

    // Step N 48 kHz stereo frames deterministically into interleaved L/R int16 PCM.
    void mix_frames(int16_t* out_lr, uint32_t frame_count);

    const Spu2Voice& voice(int idx) const { return voices_.at(static_cast<size_t>(idx)); }
    uint64_t mixed_sample_count() const { return mixed_samples_; }

    // Exposed for unit testing: decode one 16-byte PS-ADPCM block into 28 samples.
    static void decode_adpcm_block(const uint8_t block[16], int32_t& prev1, int32_t& prev2,
                                   int16_t out_samples[28], uint8_t& out_flags);

private:
    void load_voice_block(Spu2Voice& v);
    void step_envelope(Spu2Voice& v);

    std::vector<uint8_t> ram_;
    std::array<Spu2Voice, kNumVoices> voices_{};
    std::array<int32_t, 4096> reverb_ring_{};
    uint32_t reverb_pos_ = 0;
    uint64_t mixed_samples_ = 0;
};

}  // namespace atv2::audio

#endif
