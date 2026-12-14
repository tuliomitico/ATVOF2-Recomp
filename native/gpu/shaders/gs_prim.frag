#version 450

layout(push_constant) uniform GsPush {
    vec2 viewport_size;
    float hor_plus_scale;
    uint tfx;
    uint textured;
    uint alpha_test;
    float alpha_ref;
    float interp_alpha;
} pc;

layout(set = 0, binding = 0) uniform sampler2D u_tex;

layout(location = 0) in vec3 in_uvq;
layout(location = 1) in vec4 in_col;
layout(location = 2) in float in_fog;

layout(location = 0) out vec4 out_color;

void main() {
    vec4 col = in_col;
    if (pc.textured != 0u) {
        vec2 uv = in_uvq.xy / max(in_uvq.z, 1e-6);
        vec4 texel = texture(u_tex, uv);
        if (pc.tfx == 0u) {
            col = clamp(texel * in_col * 2.0, 0.0, 1.0);
        } else if (pc.tfx == 1u) {
            col = texel;
        } else {
            col.rgb = clamp(texel.rgb * in_col.rgb * 2.0 + in_col.aaa, 0.0, 1.0);
            col.a = texel.a;
        }
    }
    if (pc.alpha_test != 0u && col.a < pc.alpha_ref) {
        discard;
    }
    out_color = col;
}
