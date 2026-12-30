#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// Single-producer/single-consumer ring of stereo 16-bit frames: the IOP mixes into it on the EE
// thread and the host audio callback drains it, so neither side ever blocks the other.
class Spu2FrameRing
{
public:
    // `targetLatencyFrames` (0 disables it) makes the consumer resample toward that fill level: the IOP
    // mixes at 48 kHz of *emulated* time, which runs a few percent fast or slow against the device,
    // so a fixed rate would alternate between skipping audio and running dry.
    Spu2FrameRing(size_t capacityFrames, size_t prebufferFrames, size_t maxLatencyFrames, size_t targetLatencyFrames = 0u);

    // Producer side. Frames that do not fit are dropped: the host is behind and old audio is stale anyway.
    size_t push(const int16_t *samples, size_t frames);

    // Consumer side. Always fills `frames`, padding with silence. After running dry it waits for
    // `prebufferFrames` before resuming, so a slow producer gives gaps instead of a buzz of tiny chunks;
    // beyond `maxLatencyFrames` queued, the oldest frames are skipped to keep audio in sync. With a
    // target latency, playback speeds up or slows down by up to 5% to hold the queue near it.
    // Returns the frames produced.
    size_t pop(int16_t *out, size_t frames);

    [[nodiscard]] size_t available() const noexcept;
    [[nodiscard]] uint64_t underruns() const noexcept { return m_underruns.load(std::memory_order_relaxed); }
    [[nodiscard]] uint64_t latencyDroppedFrames() const noexcept { return m_latencyDroppedFrames.load(std::memory_order_relaxed); }

private:
    std::vector<int16_t> m_samples;
    size_t m_capacity;
    size_t m_prebuffer;
    size_t m_maxLatency;
    size_t m_targetLatency;
    double m_phase = 0.0; // fractional read position for simple resampling
    // Adaptive pitch-preserving WSOLA state (used when m_targetLatency > 0).
    static constexpr size_t kOlaHalfWin = 512u;
    static constexpr size_t kOlaWin = kOlaHalfWin * 2u;
    static constexpr size_t kOlaSearch = 256u;
    std::vector<float> m_olaWindow;
    std::vector<int16_t> m_olaPrevTail; // kOlaHalfWin stereo frames
    std::vector<int16_t> m_olaOut;      // kOlaHalfWin stereo frames ready to drain
    size_t m_olaOutPos = 0u;
    size_t m_olaOutAvail = 0u;
    bool m_olaTailValid = false;
    bool m_useWsola = false;
    double m_smoothedProducerRate = 1.0;
    size_t m_lastWriteSnapshot = 0u;
    size_t m_poppedSinceRateUpdate = 0u;
    int16_t m_lastOutL = 0;
    int16_t m_lastOutR = 0;
    std::atomic<size_t> m_readIndex{0};
    std::atomic<size_t> m_writeIndex{0};
    bool m_starving = true;
    bool m_fadeInPending = false;
    std::atomic<uint64_t> m_underruns{0};
    std::atomic<uint64_t> m_latencyDroppedFrames{0};

    void synthesizeOlaHop(size_t read, size_t write, size_t queued);
    size_t findBestOlaOffset(size_t read, size_t nominalOffset, size_t maxOffset) const;
    void copyFrameAt(size_t read, size_t offset, int16_t &l, int16_t &r) const;
};

// Counters of the active host audio ring for the perf log: callbacks that found it empty, and frames
// skipped because the game ran more than the latency budget ahead of the device. Both are audible.
uint64_t spu2AudioPushedFrames();
uint64_t spu2AudioUnderruns();
uint64_t spu2AudioLatencyDroppedFrames();

// Plays SPU2 output through the host audio device.
class Spu2AudioOutput
{
public:
    Spu2AudioOutput();
    ~Spu2AudioOutput();

    Spu2AudioOutput(const Spu2AudioOutput &) = delete;
    Spu2AudioOutput &operator=(const Spu2AudioOutput &) = delete;

    void submit(const int16_t *samples, size_t frames);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
