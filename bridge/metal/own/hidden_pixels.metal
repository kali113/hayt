// SPDX-License-Identifier: GPL-3.0-or-later
// 488b12f581b37bfc: which pixels were hidden a frame ago. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//
// For each pixel the motion of the nearest surface among it and its eight neighbours leads to where it was; of the four
// pixels around that place those count that show another kind of surface, or whose old depth fits. Written: the kinds
// of surface among the nine, and the share that counts.
//
// The group reads the nine depths and kinds once, as a tile of 10x10. A place outside the picture holds a depth nothing
// is behind of, so the search asks for no bounds.

constant float NOTHING = -3.402823466e+38f;
constant uint SIDE = 10, PLACES = 100;

kernel void own_main(device const uchar *heap [[buffer(0)]], constant Top &top [[buffer(2)]],
                     uint2 group [[threadgroup_position_in_grid]], uint2 local [[thread_position_in_threadgroup]])
{
    const uint table = top.ud[5];
    const BufferSlot camera = buffer_at(heap, table, 0);
    device const Tex2 &depth_now = TEXTURE(Tex2, table, 32);
    device const Tex2 &stencil_now = TEXTURE(Tex2, table, 64);
    device const Tex2 &kinds_before = TEXTURE(Tex2, table, 96);
    device const Tex2 &motion = TEXTURE(Tex2, table, 128);
    device const Tex2 &depth_before = TEXTURE(Tex2, table, 160);
    device const Out2 &kinds_out = TEXTURE(Out2, table, 192);
    device const Out2 &share_out = TEXTURE(Out2, table, 224);
    const BufferSlot picture = buffer_at(heap, table, 256);
    const float4 size = load4(picture, 0);              // width, height, and one over each

    threadgroup uint2 tile[PLACES];
    const int2 corner = int2(group << 3) - 1;
    for (uint i = local.y * 8 + local.x; i < PLACES; i += 64) {
        const uint y = (i * 205) >> 11;                 // i / 10, for i below 1024
        const int2 at = corner + int2(i - y * SIDE, y);
        const bool inside = all(at >= 0) && all(float2(at) < size.xy);
        const uint s = as_type<uint>(stencil_now.t.read(uint2(at)).y);
        const float depth = inside ? depth_now.t.read(uint2(at)).x : NOTHING;
        tile[i] = uint2(as_type<uint>(depth), (s & 7) == 2 ? 4u : (s & 3) == 1 ? 1u : 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint first = local.y * SIDE + local.x;
    float nearest = NOTHING;
    uint where = 0, kinds = 0;
    for (uint dx = 0; dx < 3; dx++) {
        for (uint dy = 0; dy < 3; dy++) {
            const uint2 both = tile[first + dy * SIDE + dx];
            const float d = as_type<float>(both.x);
            kinds |= both.y;
            if (nearest < d) { nearest = d; where = dy * 4 + dx; }
        }
    }
    const int2 pixel = corner + 1 + int2(local);
    const int2 from = nearest > NOTHING ? pixel - 1 + int2(where & 3, where >> 2) : int2(0);

    float2 moved = motion.t.read(uint2(from)).xy;
    if (!any(fabs(moved) > 0.01f)) moved = 0;
    const float2 before = fma(fma(size.zw, moved, size.zw * (float2(pixel) + 0.5f)), size.xy, float2(-0.5f));
    const int2 b = int2(floor(before));
    const float2 f = before - floor(before);

    const int2 around[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };
    uint4 kind = 0;
    float4 old = 0;
    for (uint k = 0; k < 4; k++) {
        kind[k] = as_type<uint>(kinds_before.t.read(uint2(b + around[k])).x);
        old[k] = depth_before.t.read(uint2(b + around[k])).x;
    }
    const float2 planes = load2(camera, 8);
    const float far = planes.y + 1.0f;
    const float4 gap = saturate(fma(float4(-planes.x), 1.0f / (far - old), float4(planes.x / (far - nearest))));
    const bool4 counted = ((kind & kinds) == 0u) || (load1(picture, 20) < gap);
    const float4 counts = select(float4(0), float4(1), counted);
    const float4 share = float4((1 - f.y) * (1 - f.x), (1 - f.y) * f.x, f.y * (1 - f.x), f.y * f.x);

    kinds_out.t.write(float4(as_type<float>(kinds)), uint2(pixel));
    share_out.t.write(float4(dot(counts, share) / (share.x + share.y + share.z + share.w)), uint2(pixel));
}
