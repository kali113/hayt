// SPDX-License-Identifier: GPL-3.0-or-later
// 577248728544d74b: lays the light and the haze worked out at half the size over the picture. Adapted from earlier
// GPL-3.0-or-later projects (see NOTICE).
//
// A pixel takes the four half-size texels around a place shaken by noise, as far as they lie at its own depth; if none
// does, the first four of nine around it that do; if none again, the coarse volumes over the picture. All of it is read
// as single texels of the one size there is, so no slopes between neighbouring pixels are needed.

constant float2 AROUND[9] = {
    float2(-1, 1), float2(1, 1), float2(1, -1), float2(-1, -1), float2(-1, 0), float2(0, 1), float2(1, 0), float2(0, -1), float2(0, 0)
};

// How far along the view ray the sky's shell of haze lies.
static float shell(float2 uv, float height, float eye, BufferSlot camera)
{
    const float2 at = float2(uv.x * 2 - 1, uv.y * -2 + 1);
    const float4 a = load4(camera, 16), b = load4(camera, 32);
    const float c = load1(camera, 48);
    const float3 way = float3(a.x * at.x + (at.y * a.y + a.z), a.w * at.x + (at.y * b.x + b.y), b.z * at.x + (at.y * b.w + c));
    const float up = height + 1 + fmax(eye, 0.0f) - eye, reach = height + height;
    const float half_b = up * way.z + up * way.z, square = way.z * way.z + (way.x * way.x + way.y * way.y);
    const float under = half_b * half_b + square * -4 * (up * up + height * -height);
    if (square == 0 || !(under >= 0)) return reach;
    const float each = 1 / (square + square), root = sqrt(under);
    const float far = (root - half_b) * each, near = each * -(half_b + root);
    return far < 0 && near < 0 ? reach : fmin(fmin(reach, near), far);
}

kernel void own_main(device const uchar *heap [[buffer(0)]], constant Top &top [[buffer(2)]],
                     uint2 pixel [[thread_position_in_grid]])
{
    const uint common = top.ud[4], table = top.ud[5];
    const BufferSlot frame = buffer_at(heap, common, 288);
    const BufferSlot set = buffer_at(heap, common, 3232);
    const BufferSlot camera = buffer_at(heap, table, 0);
    device const Tex2 &depths = TEXTURE(Tex2, table, 32);
    device const Tex2 &held_back = TEXTURE(Tex2, common, 2272);
    const sampler smooth = top.samplers[0].s, single = top.samplers[1].s;

    const float depth = depths.t.read(pixel).x;
    const float2 planes = load2(set, 424);
    const float away = planes.x / (planes.y + 1 - depth);
    const uint2 mask_at = min(uint2(word(frame, 900), word(frame, 904)) - 1, uint2(pixel.x, pixel.y >> 4));
    const uint mask_bit = 1u << (pixel.y & 15);
    const bool in_front = (as_type<uint>(held_back.t.read(mask_at).x) & mask_bit) != 0;
    if (in_front) {
        device const Tex2 &front = TEXTURE(Tex2, table, 160);
        const float2 p = load2(camera, 8);
        if (!(p.x / (p.y + 1 - front.t.read(pixel).x) <= away)) return;
    }

    device const Tex2 &light = TEXTURE(Tex2, table, 64);
    device const Tex2 &haze = TEXTURE(Tex2, table, 96);
    device const Tex2 &depths_half = TEXTURE(Tex2, table, 128);
    device const Tex2Array &noise = TEXTURE(Tex2Array, common, 2400);

    // --- where to look: further about in thin haze
    const float2 uv = load2(camera, 76) * (float2(pixel) + 0.5f), texel = load2(set, 432);
    const float4 thick = 3 * haze.t.gather(smooth, uv, int2(0), component::w) + 1;
    const float2 wide = load2(set, 1264);
    const float3 by_depth = load3(set, 1280);
    const float most = fmax(fmax(fmax(thick.x, thick.y), thick.z), thick.w) - 1;
    const float spread = ((by_depth.x - wide.y) * saturate(away * by_depth.y + by_depth.z) + (wide.y - wide.x))
                         * (-0.333333343f * fmin(3.0f, most) + 1) + wide.x;
    const uint2 tile = pixel & 63;
    const float turn = 0.618034005f * float(word(frame, 1520) & 15);
    const float2 noisy = float2(noise.t.read(tile, 0).x, noise.t.read(tile.yx, 0).x);
    const float2 shaken = turn + noisy;
    const float2 shake = texel * ((shaken - floor(shaken)) * spread);

    float ref = away;
    if (depth <= 0) {
        const BufferSlot eye = buffer_at(heap, table, 224);
        ref = shell(uv, load1(set, 2332), load1(eye, 200), camera);
    }

    // --- the four shaken ones
    const float4 x = uv.x + shake.x * float4(-0.5f, 0.5f, 0.5f, -0.5f), y = uv.y + shake.y * float4(0.5f, 0.5f, -0.5f, -0.5f);
    const level half_level = level(fmax(0.0f, depths_half.min_lod));
    const level light_level = level(fmax(0.0f, light.min_lod)), haze_level = level(fmax(0.0f, haze.min_lod));
    float4 d;
    for (uint i = 0; i < 4; i++) d[i] = depths_half.t.sample(single, float2(x[i], y[i]), half_level).x;
    const float limit = load1(camera, 56);
    const float4 apart = select(float4(0), fabs(d - ref), (float4(limit) >= ref) || (float4(limit) >= d));
    const bool4 fits = apart / fmax(float4(1e-05f), d) < 0.25f;
    float3 glow = 0, through = 0;
    float n = 0;
    for (uint j = 0; j < 4; j++) {
        if (!fits[j]) continue;
        const float2 at = float2(x[j], y[j]);
        glow += light.t.sample(single, at, light_level).xyz;
        through += haze.t.sample(single, at, haze_level).xyz;
        n += 1;
    }
    if (n == 0) {
        for (uint k = 0; k < 9 && n < 4; k++) {
            const float2 at = texel * AROUND[k] + uv;
            const float dk = depths_half.t.sample(single, at, half_level).x;
            if (fabs(dk - ref) / fmax(1e-05f, dk) < 0.25f) {
                glow += light.t.sample(single, at, light_level).xyz;
                through += haze.t.sample(single, at, haze_level).xyz;
                n += 1;
            }
        }
    }
    const float2 levels = load2(buffer_at(heap, common, 192), 0);
    if (n > 0) {
        glow *= 1 / n;
        through *= 1 / n;
    } else {
        const BufferSlot volume = buffer_at(heap, common, 256);
        device const Tex3 &light_volume = TEXTURE(Tex3, common, 2496);
        device const Tex3 &haze_volume = TEXTURE(Tex3, common, 1216);
        const float2 slices = load2(volume, 592);
        const float3 at = float3(uv, slices.x * log2(saturate(ref / load1(volume, 576)) * slices.y + 1));
        glow = levels.y * light_volume.t.sample(single, at, level(fmax(0.0f, light_volume.min_lod))).xyz;
        through = haze_volume.t.sample(single, at, level(fmax(0.0f, haze_volume.min_lod))).xyz;
    }
    glow = levels.y * (levels.x * glow);

    // --- some surfaces let less of it over them
    const float4 less = load4(set, 2944);
    if (depth > 0 && less.x > 0) {
        device const Tex2 &surface = TEXTURE(Tex2, common, 2208);
        const float2 name = surface.t.read(pixel).zw;
        const uint id = uint(name.y * 255) << 8 | uint(name.x * 255);
        if (id != 65535) {
            const BufferSlot things = buffer_at(heap, common, 512);
            const BufferSlot kinds = buffer_at(heap, common, 32);
            if ((word(kinds, (word(things, id * 48 + 12) >> 16) * 32 + 4) & 32772) == 4) {
                device const Tex2 &second = TEXTURE(Tex2, common, 736);
                if (((as_type<uint>(second.t.read(mask_at).x) & mask_bit) != 0) == in_front) {
                    const float k = less.x * ((less.y - 1) * saturate((away - less.z) / fmax(0.0001f, less.w - less.z)) + 1);
                    through = k * (1 - through) + through;
                    glow *= 1 - k;
                }
            }
        }
    }

    device const InOut2 &picture = TEXTURE(InOut2, table, 192);
    const float4 was = picture.t.read(pixel);
    picture.t.write(float4(was.xyz * through + glow, was.w * fmax(fmax(through.x, through.y), through.z)
                           + (0.0720999986f * glow.z + (0.212500006f * glow.x + glow.y * 0.715399981f))), pixel);
}
