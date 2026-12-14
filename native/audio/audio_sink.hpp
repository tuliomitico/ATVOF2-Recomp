#ifndef ATV2_AUDIO_SINK_HPP
#define ATV2_AUDIO_SINK_HPP

#include <cstdint>
#include <vector>

namespace atv2::audio {

// Audio output sink; remains silent/capture-only in headless --verify mode.
class AudioSink {
public:
    bool initialize(bool headless);
    void shutdown();
    void submit_pcm(const int16_t* samples_lr, uint32_t frame_count);

    bool is_headless() const { return headless_; }
    uint64_t submitted_frames() const { return submitted_frames_; }

private:
    bool headless_ = true;
    bool initialized_ = false;
    uint64_t submitted_frames_ = 0;
};

}  // namespace atv2::audio

#endif
