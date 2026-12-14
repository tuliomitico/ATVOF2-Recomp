#version 450

layout(push_constant) uniform GsPush {
    vec2 viewport_size;
    float hor_plus_scale; // 1.0 when 4:3 OFF, 4.0/3.0 when 16:9 Hor+ ON
    uint tfx;
    uint textured;
    uint alpha_test;
    float alpha_ref;
    float interp_alpha;
} pc;

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_uvq;
layout(location = 2) in vec4 in_col;
layout(location = 3) in float in_fog;

layout(location = 0) out vec3 out_uvq;
layout(location = 1) out vec4 out_col;
layout(location = 2) out float out_fog;

void main() {
    float ndc_x = ((in_pos.x / max(pc.viewport_size.x, 1.0)) * 2.0 - 1.0) / max(pc.hor_plus_scale, 0.001);
    float ndc_y = (in_pos.y / max(pc.viewport_size.y, 1.0)) * 2.0 - 1.0;
    gl_Position = vec4(ndc_x, ndc_y, clamp(in_pos.z, 0.0, 1.0), 1.0);
    out_uvq = in_uvq;
    out_col = in_col;
    out_fog = in_fog;
}
