#version 450

layout(push_constant) uniform RasterPC {
    float invRenderW;
    float invRenderH;
} pc;

layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec3 in_stq;
layout(location = 2) in float in_zDelta;
layout(location = 3) in uint in_zBase;
layout(location = 4) in uint in_rgba;
layout(location = 5) in uint in_drawIdFog;

layout(location = 0) noperspective out vec3 v_stq;
layout(location = 1) noperspective out vec4 v_rgba;
layout(location = 2) noperspective out float v_zDelta;
layout(location = 3) noperspective out float v_fog;
layout(location = 4) flat out uint v_zBase;
layout(location = 5) flat out uint v_drawId;

void main() {
    float ndcX = in_pos.x * pc.invRenderW * 2.0 - 1.0;
    float ndcY = in_pos.y * pc.invRenderH * 2.0 - 1.0;
    gl_Position = vec4(ndcX, ndcY, 0.5, 1.0);
    gl_PointSize = 1.0;

    v_stq = in_stq;
    v_rgba = vec4(
        float(in_rgba & 0xFFu),
        float((in_rgba >> 8u) & 0xFFu),
        float((in_rgba >> 16u) & 0xFFu),
        float((in_rgba >> 24u) & 0xFFu)
    );
    v_zDelta = in_zDelta;
    v_fog = float((in_drawIdFog >> 24u) & 0xFFu);
    v_zBase = in_zBase;
    v_drawId = in_drawIdFog & 0x00FFFFFFu;
}
