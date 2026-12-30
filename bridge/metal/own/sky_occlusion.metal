// SPDX-License-Identifier: GPL-3.0-or-later
// 117143a278e9a631: how much of the sky each pixel sees, and from which side, on a checkerboard. Adapted from earlier
// GPL-3.0-or-later projects (see NOTICE).
//
// Two slices through the pixel, a quarter turn apart; in each, two places on either side say how high the surface
// around it rises. The open part of the slice gives a direction and a share. The pixel's empty neighbour on the board
// is then filled from the four around it, and for each 4x8 of them it is said how far the last frame's shade can be
// kept. The two slices share one sine and one cosine, and in a slice every angle is the normal's plus a sum of the
// horizon's, so sine and cosine of those follow from three angles' by addition.

constant float HALF_PI = 1.570796371f, TURN = 6.283185482f;

struct SkyTop { uint ud[8];
#ifndef TYPED_ONE
    Strides strides;
#endif
    constant SamplerSlot *samplers;
};

// The console's quick inverse square root, without the step that would make it exact.
static float quick_rsqrt(float x) { return as_type<float>(0x5f3759df - (as_type<int>(x) >> 1)); }
static float middle(float x, float a, float b) { return fmax(fmin(x, a), fmin(fmax(x, a), b)); }
static float quick_acos(float x) { return (-0.698131025f * x * x - 0.872663975f) * x + HALF_PI; }

struct Pixel {
    float3 place, view;       // in view space, and the direction to the eye
    float2 at;                // the middle of the pixel
    float4 from_depth;        // xy: scale, zw: shift, from a place in the picture to a direction
    float2 texel;
    float depth_scale, depth_shift, fade;
};

// How high the surface at `offset` from the pixel stands over the slice, as a cosine. Far ones sink to `low`.
static float height(device const Tex2 &depth, sampler near_clamp, thread const Pixel &p, float2 offset, float low)
{
    const float2 uv = p.texel * (offset + p.at);
    const float z = p.depth_scale / (p.depth_shift - depth.t.sample(near_clamp, uv, level(fmax(0.0f, depth.min_lod))).x);
    const float3 to = float3(fma(p.from_depth.xy, uv, p.from_depth.zw) * z, z) - p.place;
    const float over = dot(to, p.view) * quick_rsqrt(dot(to, to));
    const float gone = fabs(to.z) * p.fade;
    return fma(low - over, saturate(gone * gone), over);
}

struct Open { float across, along, share; };

static Open slice(device const Tex2 &depth, sampler near_clamp, thread const Pixel &p, float3 normal, float2 way, float2 reach)
{
    // The normal seen in the slice, and its angle to the view.
    const float3 axis = float3(way * p.view.z, way.x * p.view.y - way.y * p.view.x);
    const float off = dot(normal, axis);
    const float3 flattened = normal - axis * (off * quick_rsqrt(dot(axis, axis)));
    const float size2 = dot(flattened, flattened);
    const float along_view = dot(way, p.view.xy);
    const float c = saturate(dot(flattened, float3(-p.view.y, p.view.x, p.view.z)) * rsqrt(size2));
    const float side = dot(flattened, float3(p.view.y * along_view - way.y, p.view.x * -along_view + way.x, along_view * -p.view.z));
    const float acos_c = sqrt(1 - c) * (((-0.018729299f * c + 0.074261002f) * c - 0.212114394f) * c + 1.570728779f);
    const float n = side != 0 ? as_type<float>((as_type<uint>(side) & 0x80000000u) | as_type<uint>(acos_c)) : 0;
    float cn;
    const float s = sincos(n, cn);  // of the angle as it was estimated: where a slice is shut, that error is all there is

    const float2 near = rint(reach.x * way), wide = rint(reach.y * way);
    const float ahead = fmax(fmax(height(depth, near_clamp, p, near, -s), -1.0f), height(depth, near_clamp, p, wide, -s));
    const float behind = fmax(fmax(height(depth, near_clamp, p, -near, s), -1.0f), height(depth, near_clamp, p, -wide, s));

    // The two horizons from the normal, and sines and cosines of the sums the integral asks for.
    const float2 a = float2(fmax(-HALF_PI, -quick_acos(behind) - n), fmin(HALF_PI, quick_acos(ahead) - n));
    float2 ca;
    const float2 sa = sincos(a, ca);
    const float2 sh = s * ca + cn * sa, ch = cn * ca - s * sa;           // horizon
    const float2 s1 = sh * cn + ch * s, c1 = ch * cn - sh * s;           // horizon + normal
    const float2 s2 = sh * ca + ch * sa, c2 = ch * ca - sh * sa;         // 2 horizon - normal
    const float2 s3 = sh * c2 + ch * s2, c3 = ch * c2 - sh * s2;         // 3 horizon - normal
    const float weight = mix(sqrt(size2), 1.0f, 0.15f);

    Open o;
    o.across = weight * (6 * (sa.x + sa.y) - 3 * (s1.x + s1.y) + 16 * s - s3.x - s3.y) * 0.083333336f;
    o.along = weight * (-3 * (c1.x + c1.y) + 8 * c - c3.x - c3.y) * -0.083333336f;
    o.share = weight * ((2 * n + a.x + a.y) * 2 * s + 2 * c - c2.x - c2.y);
    return o;
}

static float linear_depth(device const Tex2 &depth, BufferSlot camera, float2 texel, float2 at)
{
    const float2 scale = load2(camera, 68);
    const float2 planes = load2(camera, 8);
    return planes.x / (planes.y + 1 - fabs(depth.t.read(uint2(scale * (texel * at))).x));
}

kernel void own_main(device const uchar *heap [[buffer(0)]], constant SkyTop &top [[buffer(2)]],
                     uint2 group [[threadgroup_position_in_grid]], uint2 local [[thread_position_in_threadgroup]])
{
    const uint common = top.ud[4], table = top.ud[5];
#ifdef TYPED_ONE
    const Strides strides = {};
#else
    const Strides strides = top.strides;
#endif
    device const Tex2 &depth = TEXTURE(Tex2, common, 3008);
    device const Tex2 &sky_only = TEXTURE(Tex2, common, 1792);
    device const Tex2 &motion = TEXTURE(Tex2, common, 2080);
    const BufferSlot frame = buffer_at(heap, common, 3936);
    const BufferSlot camera = buffer_at(heap, table, 32);
    device const Tex2 &depth_before = TEXTURE(Tex2, table, 64);
    device const Tex2 &normals = TEXTURE(Tex2, table, 96);
    device const Tex2 &shade_before = TEXTURE(Tex2, table, 128);
    device const Tex2 &depth_small = TEXTURE(Tex2, table, 160);
    device const Out2 &keep_out = TEXTURE(Out2, table, 192);
    device const Out2 &open_out = TEXTURE(Out2, table, 224);
    const BufferSlot view = buffer_at(heap, table, 256);
    const BufferSlot set = buffer_at(heap, table, 288);
    const sampler near_clamp = top.samplers[0].s, far_clamp = top.samplers[1].s;

    threadgroup float4 tile[64];        // direction times share, and depth, by x then y
    threadgroup atomic_uint kept[2];    // for the left and the right half of the group: 255 a pixel from bit 16, and the sum

    const uint2 board = (group << 3) + local;
    const uint2 pixel = uint2((board.y & 1) | (board.x << 1), board.y);
    const uint own = local.x * 8 + local.y;
    const uint half_at = local.x >> 2;
    const bool leads = ((board.x << 1 | board.y) & 7) == 0;
    if (leads) atomic_store_explicit(&kept[half_at], 0, memory_order_relaxed);

    const float2 texel = load2(set, 24);
    const float2 planes = load2(camera, 8);
    const uint2 at_depth = uint2(load2(camera, 68) * (texel * float2(pixel)));
    const float raw = fabs(depth.t.read(at_depth).x);
    const float z = planes.x / (planes.y + 1 - raw);
    bool skip = raw == 0;
    if (!skip && word(frame, 2520) != 0 && word(frame, 2524) != 0) skip = as_type<uint>(sky_only.t.read(at_depth >> 4).x) != 0;

    float3 open = 0;
    if (!skip) {
        const uint noise_at = (pixel.x & 127) | ((pixel.y << 7) & 16256) | ((word(set, 40) << 14) & 114688);
        const uint noise = typed_load<access::read>(heap, strides, common, 1536, noise_at).x;
        const float angle = TURN / 1024 * (float(noise & 255) + 0.5f);
        const float far_by = (float(noise >> 8 & 255) + 0.5f) / 256;

        const float4 packed = normals.t.read(pixel);
        const uint3 b = uint3(packed.xyz * 255);
        const uint low = b.y << 8 | b.x;
        const float2 oct = 0.000488400517f * float2(low & 4095, (b.z << 16 | low) >> 12 & 4095) - 1;
        float3 normal = float3(oct, 1 - fabs(oct.x) - fabs(oct.y));
        const float under = saturate(-normal.z);
        normal.xy += select(float2(under), float2(-under), oct >= 0);
        normal *= rsqrt(dot(normal, normal));

        const float4 sizes = load4(set, 196);           // reach, its factor for two kinds of surface, the least
        const float wide = sizes.x * ((uint(packed.w * 255) >> 7 & 1) ? sizes.z : sizes.y);
        const float least = isnan(sizes.w) ? fmin(fmin(wide, 1.0f), sizes.w) : middle(wide, 1, sizes.w);
        const float2 grow = float2(exp2(1.442695022f * fmin(10.0f, z * 0.02f)), exp2(-1.442695022f * fmin(10.0f, z * 0.02f)));
        const float t = saturate((grow.x - grow.y) / (grow.x + grow.y));
        const float reach = t * t * (wide - least) + least;

        Pixel p;
        p.at = float2(pixel) + 0.5f;
        p.texel = texel;
        const float2 lens = 1 / float2(load1(view, 64), load1(view, 84));
        p.from_depth = float4(2 * lens, -lens);
        p.depth_scale = planes.x;
        p.depth_shift = planes.y + 1;
        p.fade = load1(set, 252) / z;
        p.place = float3(fma(p.from_depth.xy, texel * p.at, p.from_depth.zw) * z, z);
        p.view = -p.place * rsqrt(dot(p.place, p.place));

        const float3 seen = float3(dot(load3(view, 144), normal), dot(load3(view, 128), normal), -dot(load3(view, 160), normal));
        float cosine;
        const float sine = sincos(angle, cosine);
        const float2 way = float2(cosine, sine);
        const float2 r = float2(far_by, far_by + 1) * 0.5f;
        const float2 steps = r * r * reach + 1.3f;
        const float2 cross_way = float2(-way.y, way.x);
        const Open first = slice(depth_small, near_clamp, p, seen, cross_way, steps);
        const Open second = slice(depth_small, near_clamp, p, seen, way, steps);

        // From the slices to the view: a turn that takes the eye's axis to the direction of view.
        const float2 flattened = cross_way * first.across + way * second.across;
        const float deep = first.along + second.along;
        const float3 v = p.view;
        const float bend = 1 / (1 - v.z);
        const float3 turned = float3(
            deep * -v.x + flattened.y * (-v.x * v.y * bend) + flattened.x * (v.y * v.y * bend - v.z),
            deep * -v.y + flattened.y * (v.x * v.x * bend - v.z) + flattened.x * (-v.x * v.y * bend),
            deep * fmin(-v.z, 1.0f) + flattened.y * v.y + flattened.x * v.x);
        const float3 world = float3(dot(load3(view, 0), turned * float3(1, -1, -1)),
                                    dot(load3(view, 16), turned * float3(1, -1, -1)),
                                    dot(load3(view, 32), turned * float3(1, -1, -1)));
        open = world * (fmax(0.01f, (first.share + second.share) * 0.125f) * rsqrt(dot(world, world)));
    }
    tile[own] = float4(open, z);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float3 filled = open;
    float2 bounds = 0;
    const float limit = load1(camera, 56);
    if (!skip) {
        const float there = linear_depth(depth, camera, texel, float2(pixel.x ^ 1, pixel.y));
        const uint over = uint(clamp(int(local.x) + ((board.y & 1) ? -1 : 1), 0, 7)) * 8 + local.y;
        const uint4 around = uint4(own, over, local.x * 8 + min(local.y, 6u) + 1, local.x * 8 + max(local.y, 1u) - 1);
        bounds = sqrt(dot(open, open));
        float4 sum = 0;
        float shares = 0;
        for (uint k = 0; k < 4; k++) {
            const float4 one = tile[around[k]];
            if (limit > one.w) {
                const float like = saturate(6.666666508f * (-fabs(one.w - there) / fmax(1e-5f, one.w)) + 1);
                const float size2 = dot(one.xyz, one.xyz), size = sqrt(size2);
                bounds = float2(fmin(bounds.x, size), fmax(bounds.y, size));
                sum += float4(like * one.xyz * rsqrt(size2), like);
                shares += size * like;
            }
        }
        if (sum.w > 0) {
            const float3 mean = sum.xyz / sum.w;
            filled = shares / sum.w * mean * rsqrt(dot(mean, mean));
        }
    }
    open_out.t.write(float4(open * 0.5f + 0.5f, 0), pixel);
    open_out.t.write(float4(filled * 0.5f + 0.5f, 0), uint2(pixel.x ^ 1, pixel.y));

    float keep = 1;
    if (!skip && word(set, 32) != 0) {
        const float2 before = float2(pixel) + 0.5f + motion.t.read(pixel).xy;
        const int2 b = int2(before);
        if ((b.x | b.y) >= 0 && all(float2(b) < load2(set, 16))) {
            const float4 old = fabs(depth_before.t.gather(far_clamp, load2(camera, 76) * before, int2(0), component::x));
            const float4 gap = old - z, moved = fabs(load1(set, 268) + gap);
            const float most = fmin(fmax(fmax(fabs(gap.x), fabs(gap.y)), fmax(fabs(gap.z), fabs(gap.w))),
                                    fmax(fmax(moved.x, moved.y), fmax(moved.z, moved.w)));
            if (most / fmax(1e-5f, z) < 0.125f && all(float4(limit) > old)) {
                const float2 ends = load2(set, 184);
                float slope = 1 / (ends.x - ends.y);
                if (isinf(slope)) slope = fabs(slope);
                const float shade = float(as_type<uint>(shade_before.t.read(uint2(b)).x) >> 4 & 3) * 0.333333343f;
                keep = saturate((fabs(shade - middle(shade, bounds.x, bounds.y)) - ends.y) * slope);
            }
        }
    }
    if (!skip && keep >= 0) atomic_fetch_add_explicit(&kept[half_at], 0xff0000 | uint(255 * keep), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (leads) {
        if (!skip) {
            const uint all_kept = atomic_load_explicit(&kept[half_at], memory_order_relaxed);
            const float count = float(all_kept >> 16);
            keep = count > 0 ? float(all_kept & 65535) / count : 1;
        }
        keep_out.t.write(float4(saturate(keep), z, 0, 0), uint2(board.x >> 2, board.y >> 3));
    }
}
