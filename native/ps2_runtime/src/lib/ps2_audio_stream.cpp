#include "ps2_audio_stream.h"

#include "ps2_host_backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

Spu2FrameRing::Spu2FrameRing(size_t capacityFrames, size_t prebufferFrames, size_t maxLatencyFrames, size_t targetLatencyFrames)
    : m_samples((capacityFrames + 1u) * 2u),
      m_capacity(capacityFrames + 1u),
      m_prebuffer(std::min(prebufferFrames, capacityFrames)),
      m_maxLatency(std::min(maxLatencyFrames, capacityFrames)),
      m_targetLatency(std::min(targetLatencyFrames, capacityFrames)),
      m_olaWindow(kOlaWin, 0.0f),
      m_olaPrevTail(kOlaHalfWin * 2u, 0),
      m_olaOut(kOlaHalfWin * 2u, 0),
      m_useWsola(targetLatencyFrames != 0u && capacityFrames >= (kOlaWin + kOlaSearch))
{
    constexpr double kTwoPi = 6.28318530717958647692;
    for (size_t i = 0; i < kOlaWin; ++i)
    {
        m_olaWindow[i] = static_cast<float>(0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(kOlaWin))));
    }
}

void Spu2FrameRing::copyFrameAt(size_t read, size_t offset, int16_t &l, int16_t &r) const
{
    const size_t idx = (read + offset) % m_capacity;
    l = m_samples[idx * 2u];
    r = m_samples[idx * 2u + 1u];
}

size_t Spu2FrameRing::findBestOlaOffset(size_t read, size_t nominalOffset, size_t maxOffset) const
{
    if (maxOffset == 0u || !m_olaTailValid)
        return std::min(nominalOffset, maxOffset);

    const size_t lo = (nominalOffset > kOlaSearch / 2u) ? (nominalOffset - kOlaSearch / 2u) : 0u;
    const size_t hi = std::min(maxOffset, nominalOffset + kOlaSearch / 2u);
    if (lo >= hi)
        return std::min(nominalOffset, maxOffset);

    auto scoreAt = [&](size_t candOffset) -> double
    {
        double corr = 0.0;
        double energy = 1.0;
        for (size_t i = 0; i < kOlaHalfWin; i += 4u)
        {
            const float ref = static_cast<float>(m_olaPrevTail[i * 2u]) + static_cast<float>(m_olaPrevTail[i * 2u + 1u]);
            int16_t cl = 0, cr = 0;
            copyFrameAt(read, candOffset + i, cl, cr);
            const float cand = static_cast<float>(cl) + static_cast<float>(cr);
            corr += static_cast<double>(ref) * static_cast<double>(cand);
            energy += static_cast<double>(cand) * static_cast<double>(cand);
        }
        return corr / std::sqrt(energy);
    };

    size_t bestOffset = std::clamp(nominalOffset, lo, hi);
    double bestScore = -1e30;
    for (size_t off = lo; off <= hi; off += 4u)
    {
        const double s = scoreAt(off);
        if (s > bestScore)
        {
            bestScore = s;
            bestOffset = off;
        }
    }
    const size_t fineLo = (bestOffset > 3u) ? std::max(lo, bestOffset - 3u) : lo;
    const size_t fineHi = std::min(hi, bestOffset + 3u);
    for (size_t off = fineLo; off <= fineHi; ++off)
    {
        const double s = scoreAt(off);
        if (s > bestScore)
        {
            bestScore = s;
            bestOffset = off;
        }
    }
    return bestOffset;
}

void Spu2FrameRing::synthesizeOlaHop(size_t read, size_t write, size_t queued)
{
    const size_t pushed = (write + m_capacity - m_lastWriteSnapshot) % m_capacity;
    m_lastWriteSnapshot = write;
    if (m_poppedSinceRateUpdate > 0u)
    {
        const double instRate = std::clamp(static_cast<double>(pushed) / static_cast<double>(m_poppedSinceRateUpdate), 0.15, 1.5);
        constexpr double kRateAlpha = 0.08;
        m_smoothedProducerRate += (instRate - m_smoothedProducerRate) * kRateAlpha;
        m_poppedSinceRateUpdate = 0u;
    }

    const double fill = (m_targetLatency != 0u)
                            ? (static_cast<double>(queued) / static_cast<double>(m_targetLatency))
                            : 1.0;
    double speed = m_smoothedProducerRate + 0.35 * (fill - 1.0);
    // Snap cleanly to 1.0x near full speed so 60 FPS playback is bit-exact.
    if (std::fabs(m_smoothedProducerRate - 1.0) < 0.03 && std::fabs(fill - 1.0) < 0.15)
        speed = 1.0;
    speed = std::clamp(speed, 0.25, 1.15);

    const size_t minNeeded = kOlaWin + kOlaSearch;
    if (speed == 1.0 && queued >= kOlaHalfWin && !m_olaTailValid)
    {
        for (size_t i = 0; i < kOlaHalfWin; ++i)
        {
            int16_t l = 0, r = 0;
            copyFrameAt(read, i, l, r);
            m_olaOut[i * 2u] = l;
            m_olaOut[i * 2u + 1u] = r;
        }
        m_olaOutPos = 0u;
        m_olaOutAvail = kOlaHalfWin;
        m_readIndex.store((read + kOlaHalfWin) % m_capacity, std::memory_order_release);
        return;
    }

    const size_t nominalHop = static_cast<size_t>(std::llround(speed * static_cast<double>(kOlaHalfWin)));
    const size_t maxSearchOffset = (queued > kOlaWin) ? (queued - kOlaWin) : 0u;
    size_t bestOffset = 0u;
    if (speed == 1.0 && m_olaTailValid)
    {
        bestOffset = 0u;
    }
    else if (maxSearchOffset > 0u)
    {
        bestOffset = findBestOlaOffset(read, std::min(nominalHop, maxSearchOffset), maxSearchOffset);
    }

    // Overlap-add the previous grain's tail with the new grain's head.
    for (size_t i = 0; i < kOlaHalfWin; ++i)
    {
        int16_t nl = 0, nr = 0;
        if (bestOffset + i < queued)
            copyFrameAt(read, bestOffset + i, nl, nr);
        if (m_olaTailValid)
        {
            const float wIn = m_olaWindow[i];
            const float wOut = m_olaWindow[i + kOlaHalfWin];
            const float ol = static_cast<float>(m_olaPrevTail[i * 2u]) * wOut + static_cast<float>(nl) * wIn;
            const float or_ = static_cast<float>(m_olaPrevTail[i * 2u + 1u]) * wOut + static_cast<float>(nr) * wIn;
            m_olaOut[i * 2u] = static_cast<int16_t>(std::clamp(std::lrint(ol), -32768L, 32767L));
            m_olaOut[i * 2u + 1u] = static_cast<int16_t>(std::clamp(std::lrint(or_), -32768L, 32767L));
        }
        else
        {
            m_olaOut[i * 2u] = nl;
            m_olaOut[i * 2u + 1u] = nr;
        }
    }

    // Save the second half of the selected grain as the next overlap tail.
    for (size_t i = 0; i < kOlaHalfWin; ++i)
    {
        int16_t tl = 0, tr = 0;
        if (bestOffset + kOlaHalfWin + i < queued)
            copyFrameAt(read, bestOffset + kOlaHalfWin + i, tl, tr);
        m_olaPrevTail[i * 2u] = tl;
        m_olaPrevTail[i * 2u + 1u] = tr;
    }
    m_olaTailValid = (queued >= minNeeded || bestOffset + kOlaWin <= queued);
    m_olaOutPos = 0u;
    m_olaOutAvail = kOlaHalfWin;

    // Advance by the nominal hop (not the correlation offset) relative to the tail start
    // when slowing down so we hold the queue smoothly at target latency.
    size_t advance = (speed == 1.0 && !m_olaTailValid) ? kOlaHalfWin : nominalHop;
    if (queued <= kOlaWin)
        advance = 0u;
    else if (advance > queued - kOlaWin)
        advance = queued - kOlaWin;
    m_readIndex.store((read + advance) % m_capacity, std::memory_order_release);
}

size_t Spu2FrameRing::available() const noexcept
{
    const size_t write = m_writeIndex.load(std::memory_order_acquire);
    const size_t read = m_readIndex.load(std::memory_order_acquire);
    return (write + m_capacity - read) % m_capacity;
}

size_t Spu2FrameRing::push(const int16_t *samples, size_t frames)
{
    const size_t write = m_writeIndex.load(std::memory_order_relaxed);
    const size_t read = m_readIndex.load(std::memory_order_acquire);
    const size_t free = m_capacity - 1u - (write + m_capacity - read) % m_capacity;
    const size_t count = std::min(frames, free);
    for (size_t i = 0; i < count;)
    {
        const size_t index = (write + i) % m_capacity;
        const size_t run = std::min(count - i, m_capacity - index);
        std::memcpy(&m_samples[index * 2u], samples + i * 2u, run * 2u * sizeof(int16_t));
        i += run;
    }
    m_writeIndex.store((write + count) % m_capacity, std::memory_order_release);
    return count;
}

size_t Spu2FrameRing::pop(int16_t *out, size_t frames)
{
    size_t read = m_readIndex.load(std::memory_order_relaxed);
    const size_t write = m_writeIndex.load(std::memory_order_acquire);
    size_t queued = (write + m_capacity - read) % m_capacity;

    if (m_starving && queued < m_prebuffer)
    {
        std::memset(out, 0, frames * 2u * sizeof(int16_t));
        m_lastOutL = 0;
        m_lastOutR = 0;
        m_lastWriteSnapshot = write;
        return 0u;
    }
    if (m_starving)
    {
        m_starving = false;
        m_fadeInPending = true;
        m_lastWriteSnapshot = write;
        m_poppedSinceRateUpdate = 0u;
        m_olaTailValid = false;
        m_olaOutPos = 0u;
        m_olaOutAvail = 0u;
    }

    if (queued > m_maxLatency)
    {
        m_latencyDroppedFrames.fetch_add(queued - m_maxLatency, std::memory_order_relaxed);
        read = (read + queued - m_maxLatency) % m_capacity;
        m_readIndex.store(read, std::memory_order_release);
        queued = m_maxLatency;
        m_olaTailValid = false;
    }

    if (m_useWsola)
    {
        m_poppedSinceRateUpdate += frames;
        size_t produced = 0u;
        while (produced < frames)
        {
            if (m_olaOutPos >= m_olaOutAvail)
            {
                read = m_readIndex.load(std::memory_order_relaxed);
                queued = (write + m_capacity - read) % m_capacity;
                if (queued < kOlaWin)
                {
                    // Fade the last sample smoothly to zero instead of hard-cutting.
                    const size_t rem = frames - produced;
                    const size_t fadeLen = std::min<size_t>(rem, 64u);
                    for (size_t i = 0; i < fadeLen; ++i)
                    {
                        const float g = 1.0f - static_cast<float>(i + 1u) / static_cast<float>(fadeLen);
                        out[(produced + i) * 2u] = static_cast<int16_t>(std::lrint(static_cast<float>(m_lastOutL) * g));
                        out[(produced + i) * 2u + 1u] = static_cast<int16_t>(std::lrint(static_cast<float>(m_lastOutR) * g));
                    }
                    if (rem > fadeLen)
                        std::memset(out + (produced + fadeLen) * 2u, 0, (rem - fadeLen) * 2u * sizeof(int16_t));
                    m_lastOutL = 0;
                    m_lastOutR = 0;
                    m_starving = true;
                    m_olaTailValid = false;
                    m_olaOutPos = 0u;
                    m_olaOutAvail = 0u;
                    m_underruns.fetch_add(1u, std::memory_order_relaxed);
                    return produced;
                }
                synthesizeOlaHop(read, write, queued);
            }
            const size_t take = std::min(frames - produced, m_olaOutAvail - m_olaOutPos);
            std::memcpy(out + produced * 2u, &m_olaOut[m_olaOutPos * 2u], take * 2u * sizeof(int16_t));
            m_olaOutPos += take;
            produced += take;
        }
        if (produced > 0u)
        {
            if (m_fadeInPending)
            {
                const size_t fadeLen = std::min<size_t>(produced, 64u);
                for (size_t i = 0; i < fadeLen; ++i)
                {
                    const float g = static_cast<float>(i + 1u) / static_cast<float>(fadeLen);
                    out[i * 2u] = static_cast<int16_t>(std::lrint(static_cast<float>(out[i * 2u]) * g));
                    out[i * 2u + 1u] = static_cast<int16_t>(std::lrint(static_cast<float>(out[i * 2u + 1u]) * g));
                }
                m_fadeInPending = false;
            }
            m_lastOutL = out[(produced - 1u) * 2u];
            m_lastOutR = out[(produced - 1u) * 2u + 1u];
        }
        return produced;
    }

    // Simple fallback path when WSOLA is disabled (targetLatencyFrames == 0).
    double ratio = 1.0;
    size_t produced = 0u;
    double phase = m_phase;
    while (produced < frames)
    {
        const size_t base = static_cast<size_t>(phase);
        if (base >= queued)
            break;
        const size_t index0 = (read + base) % m_capacity;
        out[produced * 2u] = m_samples[index0 * 2u];
        out[produced * 2u + 1u] = m_samples[index0 * 2u + 1u];
        ++produced;
        phase += ratio;
    }
    size_t consumed = static_cast<size_t>(phase);
    if (consumed > queued)
        consumed = queued;
    m_phase = phase - static_cast<double>(consumed);
    m_readIndex.store((read + consumed) % m_capacity, std::memory_order_release);

    if (produced < frames)
    {
        std::memset(out + produced * 2u, 0, (frames - produced) * 2u * sizeof(int16_t));
        m_starving = true;
        m_phase = 0.0;
        m_underruns.fetch_add(1u, std::memory_order_relaxed);
    }
    return produced;
}

namespace
{
    constexpr unsigned int kSpu2SampleRate = 48000u;
    // 250 ms of headroom, 40 ms to (re)start, playback rate held around 100 ms of queue, and never more
    // than 200 ms behind the game. A 5% rate swing covers the few percent the IOP's emulated 48 kHz
    // drifts from the device (fast at the title, slow when the EE misses vblanks) without cutting audio.
    constexpr size_t kRingFrames = kSpu2SampleRate / 4u;
    constexpr size_t kPrebufferFrames = kSpu2SampleRate / 25u;
    constexpr size_t kTargetLatencyFrames = kSpu2SampleRate / 10u;
    constexpr size_t kMaxLatencyFrames = kSpu2SampleRate / 5u;

    // raylib audio callbacks carry no user pointer.
    std::atomic<Spu2FrameRing *> g_activeRing{nullptr};

#if !defined(PLATFORM_VITA)
    void fillHostAudio(void *buffer, unsigned int frames)
    {
        Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
        if (!ring)
        {
            std::memset(buffer, 0, static_cast<size_t>(frames) * 2u * sizeof(int16_t));
            return;
        }
        ring->pop(static_cast<int16_t *>(buffer), frames);
    }
#endif
}

namespace
{
    std::atomic<uint64_t> g_pushedFrames{0};
}

uint64_t spu2AudioPushedFrames()
{
    return g_pushedFrames.load(std::memory_order_relaxed);
}

uint64_t spu2AudioUnderruns()
{
    const Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
    return ring ? ring->underruns() : 0u;
}

uint64_t spu2AudioLatencyDroppedFrames()
{
    const Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
    return ring ? ring->latencyDroppedFrames() : 0u;
}

struct Spu2AudioOutput::Impl
{
    Spu2FrameRing ring{kRingFrames, kPrebufferFrames, kMaxLatencyFrames, kTargetLatencyFrames};
    bool started = false;
    bool unavailable = false;
#if !defined(PLATFORM_VITA)
    AudioStream stream{};
#endif

    void start()
    {
#if defined(PLATFORM_VITA)
        unavailable = true;
#else
        // The device is opened with the window; until then audio is dropped, like on a muted TV.
        if (!IsAudioDeviceReady())
            return;
        stream = LoadAudioStream(kSpu2SampleRate, 16u, 2u);
        if (!IsAudioStreamValid(stream))
        {
            unavailable = true;
            return;
        }
        g_activeRing.store(&ring, std::memory_order_release);
        SetAudioStreamCallback(stream, &fillHostAudio);
        PlayAudioStream(stream);
        started = true;
#endif
    }

    ~Impl()
    {
#if !defined(PLATFORM_VITA)
        if (started)
        {
            StopAudioStream(stream);
            g_activeRing.store(nullptr, std::memory_order_release);
            UnloadAudioStream(stream);
        }
#endif
    }
};

Spu2AudioOutput::Spu2AudioOutput() : m_impl(std::make_unique<Impl>())
{
}

Spu2AudioOutput::~Spu2AudioOutput() = default;

namespace
{
    // PS2X_AUDIO_CAPTURE=<file.wav> records the SPU2 mix as the runtime produces it, independent
    // of the host device, so audio regressions can be compared offline.
    class Spu2WavCapture
    {
    public:
        Spu2WavCapture()
        {
            const char *path = std::getenv("PS2X_AUDIO_CAPTURE");
            if (!path || !*path)
                return;
            m_file = std::fopen(path, "wb");
            if (!m_file)
            {
                std::fprintf(stderr, "[audio] PS2X_AUDIO_CAPTURE: cannot open '%s' for writing\n", path);
                return;
            }
            writeHeader();
        }

        ~Spu2WavCapture()
        {
            if (m_file)
                std::fclose(m_file);
        }

        void append(const int16_t *samples, size_t frames)
        {
            if (!m_file || frames == 0u)
                return;
            std::fwrite(samples, sizeof(int16_t) * 2u, frames, m_file);
            m_dataBytes += static_cast<uint32_t>(frames * sizeof(int16_t) * 2u);
            // Keep the header valid so a killed process still leaves a playable file.
            writeHeader();
            std::fseek(m_file, 0, SEEK_END);
        }

    private:
        static void put32(uint8_t *p, uint32_t v)
        {
            p[0] = static_cast<uint8_t>(v);
            p[1] = static_cast<uint8_t>(v >> 8u);
            p[2] = static_cast<uint8_t>(v >> 16u);
            p[3] = static_cast<uint8_t>(v >> 24u);
        }

        void writeHeader()
        {
            uint8_t h[44] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ',
                             16, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 16, 0,
                             'd', 'a', 't', 'a', 0, 0, 0, 0};
            put32(h + 4, 36u + m_dataBytes);
            put32(h + 24, kSpu2SampleRate);
            put32(h + 28, kSpu2SampleRate * 4u);
            put32(h + 40, m_dataBytes);
            std::fseek(m_file, 0, SEEK_SET);
            std::fwrite(h, 1, sizeof(h), m_file);
        }

        std::FILE *m_file = nullptr;
        uint32_t m_dataBytes = 0u;
    };
}

void Spu2AudioOutput::submit(const int16_t *samples, size_t frames)
{
    static Spu2WavCapture capture;
    capture.append(samples, frames);
    if (!m_impl->started && !m_impl->unavailable)
        m_impl->start();
    if (m_impl->started)
    {
        g_pushedFrames.fetch_add(frames, std::memory_order_relaxed);
        m_impl->ring.push(samples, frames);
    }
}
