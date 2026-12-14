#include "audio_sink.hpp"

namespace atv2::audio {

bool AudioSink::initialize(bool headless) {
    headless_ = headless;
    initialized_ = true;
    submitted_frames_ = 0;
    return true;
}

void AudioSink::shutdown() {
    initialized_ = false;
}

void AudioSink::submit_pcm(const int16_t* samples_lr, uint32_t frame_count) {
    (void)samples_lr;
    if (!initialized_) {
        return;
    }
    submitted_frames_ += frame_count;
}

}  // namespace atv2::audio
