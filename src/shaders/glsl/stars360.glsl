#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

// World-space Gaussian sigma in cutout widths; box bounds include 3 sigma.
const float sigma = 0.000275;
void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(Y_plane);
    if (gl_LocalInvocationIndex < num_chunks)
        chunk_ptrs_shared[gl_LocalInvocationIndex] = chunk_ptrs[gl_LocalInvocationIndex];
    barrier();
    vec3 ray = get_ray_dir_vr360(pixel, size);
    vec3 inv_ray = 1.0 / ray;
    uint cursor = 0;
    uint end = get_node(3).x;
    float light = 0.0;
    while (cursor < end) {
        vec2 a = uintBitsToFloat(get_node(cursor));
        vec2 b = uintBitsToFloat(get_node(cursor+1));
        vec2 c = uintBitsToFloat(get_node(cursor+2));
        uvec2 link = get_node(cursor+3);
        float near_t, far_t;
        if (!intersect_box(camera_pos, inv_ray, vec3(a,b.x), vec3(b.y,c), near_t, far_t)) {
            cursor = link.x;
            continue;
        }
        cursor += 4;
        for (uint i = 0; i < link.y; ++i) {
            vec2 xy = uintBitsToFloat(get_node(cursor));
            vec2 zm = uintBitsToFloat(get_node(cursor+1));
            cursor += 2;
            vec3 delta = vec3(xy,zm.x) - camera_pos;
            vec3 perp = cross(delta,ray) / sigma;
            float r2 = dot(perp,perp);
            if (dot(ray,delta) > 0.0 && r2 <= 9.0)
                light += 0.42 * zm.y * exp(-0.5*r2);
        }
    }
    vec3 rgb = 1.0 - exp(-light * vec3(1.0,0.80,0.63));
    write_pixel(pixel,rgb_to_yuv(rgb));
}
