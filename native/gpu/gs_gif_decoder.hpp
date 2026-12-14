#ifndef ATV2_GPU_GS_GIF_DECODER_HPP
#define ATV2_GPU_GS_GIF_DECODER_HPP

#include <array>
#include <cstdint>
#include <vector>

namespace atv2::gpu {

enum class GsPrimType : uint8_t {
    Point = 0,
    Line = 1,
    LineStrip = 2,
    Triangle = 3,
    TriangleStrip = 4,
    TriangleFan = 5,
    Sprite = 6,
};

struct GsVertex {
    float x, y, z;
    float u, v, q;
    float r, g, b, a;
    float fog;
};

struct GsDrawBatch {
    GsPrimType prim_type = GsPrimType::Triangle;
    uint32_t first_vertex = 0;
    uint32_t vertex_count = 0;
    bool textured = false;
    bool alpha_blend = false;
    bool alpha_test = false;
    uint8_t alpha_ref = 0;
    uint8_t tfx = 0;  // 0=modulate, 1=decal, 2=highlight, 3=highlight2
    uint32_t tex_tbp0 = 0;
    uint32_t tex_tbw = 1;
    uint8_t tex_psm = 0;
    uint32_t tex_w = 1;
    uint32_t tex_h = 1;
    uint32_t clut_cbp = 0;
    uint8_t clut_psm = 0;
};

struct GsState {
    uint64_t prim = 0;
    uint64_t rgbaq = 0x3F80000000000000ULL;  // Q=1.0
    uint64_t st = 0;
    uint64_t uv = 0;
    uint64_t xyz2 = 0;
    uint64_t tex0_1 = 0;
    uint64_t clamp_1 = 0;
    uint64_t alpha_1 = 0;
    uint64_t test_1 = 0;
    uint64_t frame_1 = 0;
    uint64_t zbuf_1 = 0;
    uint64_t xyoffset_1 = 0;
    uint64_t scissor_1 = 0;
    uint64_t bitbltbuf = 0;
    uint64_t trxpos = 0;
    uint64_t trxreg = 0;
    uint64_t trxdir = 0;
    uint64_t fogcol = 0;
    uint32_t texflush_count = 0;
};

// Decodes PS2 GIF/VIF1 packets and translates GS primitives + 4 MiB GS VRAM into Vulkan-ready batches.
class GsGifDecoder {
public:
    static constexpr uint32_t kGsVramBytes = 4U * 1024U * 1024U;

    GsGifDecoder() { reset(); }

    void reset();
    void begin_frame();

    // Feed a GIF packet stream (aligned to 16-byte quadwords).
    void submit_gif_packet(const uint8_t* data, uint32_t byte_len);

    // Feed a VIF1 packet stream; extracts DIRECT/DIRECTHL/MSKPATH3 embedded GIF payloads.
    void submit_vif1_packet(const uint8_t* data, uint32_t byte_len);

    // Decode current TEX0 texture in GS VRAM into RGBA8 pixels.
    std::vector<uint8_t> decode_texture_rgba8(uint32_t tbp0, uint32_t tbw, uint8_t psm,
                                              uint32_t width, uint32_t height,
                                              uint32_t cbp = 0, uint8_t cpsm = 0) const;

    const std::vector<GsVertex>& vertices() const { return vertices_; }
    const std::vector<GsDrawBatch>& batches() const { return batches_; }
    const GsState& state() const { return state_; }
    const std::vector<uint8_t>& vram() const { return vram_; }
    std::vector<uint8_t>& vram_mut() { return vram_; }

private:
    void write_gs_reg(uint8_t reg, uint64_t val, bool packed_mode);
    void push_vertex(bool kick_drawing);
    void flush_prim_vertices();
    uint32_t read_vram32(uint32_t word_addr) const;
    void write_vram32(uint32_t word_addr, uint32_t val);

    GsState state_{};
    std::vector<uint8_t> vram_;
    std::vector<GsVertex> vertices_;
    std::vector<GsVertex> prim_queue_;
    std::vector<GsDrawBatch> batches_;

    // Active IMAGE transfer cursor
    uint32_t img_x_ = 0;
    uint32_t img_y_ = 0;
};

}  // namespace atv2::gpu

#endif
