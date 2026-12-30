// SPDX-License-Identifier: GPL-3.0-or-later
// fd46520032208bed: how bright the picture is, by place and by brightness. Adapted from earlier GPL-3.0-or-later
// projects (see NOTICE).
//
// A group stands for 64x64 pixels and writes one column of 32 steps of brightness: for each step the pixels that belong
// to it and the sum of their logarithms. A pixel counts in the two steps nearest to it, by its distance.
//
// 32 threads do it, one host wave wide. Each takes 128 pixels into 32 counters of its own, two pixels at a time so
// their reads overlap; when all are through, each adds up one step over the 32 threads. The tint of the picture is a
// product of one colour by the row and one by the column, both made from three stops that are the same all over.
// Built with NO_DARK_EDGES when the composite has its screen gradient left out (`HAYT_DARK_EDGES=0`).

constant uint STEPS = 32, THREADS = 32, AT_ONCE = 2;
constant float TINY = 1e-8f;

struct Stops { float3 low, middle, high; float rise, start, slope, cut; };

// A tint along one axis: from the low stop over the middle one to the high one.
static float3 tint(thread const Stops &s, float at, float spread)
{
#ifdef NO_DARK_EDGES
    return 1;
#endif
    const float up = saturate(s.rise + saturate(spread * at));
    const float down = saturate(saturate(s.slope * saturate(at - s.start)) - s.cut);
    return mix(mix(s.low, s.middle, up), mix(s.middle, s.high, down), at);
}

kernel void own_main(device const uchar *heap [[buffer(0)]], constant Top &top [[buffer(2)]],
                     uint2 group [[threadgroup_position_in_grid]], uint2 local [[thread_position_in_threadgroup]])
{
    const uint table = top.ud[5];
    device const Tex2 &state = TEXTURE(Tex2, table, 0);
    device const Tex2 &picture = TEXTURE(Tex2, table, 32);
    device const Tex2 &veil = TEXTURE(Tex2, table, 64);
    device const Out3 &grid = TEXTURE(Out3, table, 96);
    const BufferSlot set = buffer_at(heap, table, 128);
    const BufferSlot exposure = buffer_at(heap, top.ud[4], 128);
    const sampler linear_clamp = top.samplers[0].s;

    // By thread, then step: 512ths of a pixel in the low half, 512ths of its brightness in the high one.
    threadgroup uint counted[THREADS * STEPS];
    const uint own = (local.y + local.x * 4) * STEPS;
    for (uint c = 0; c < STEPS; c++) counted[own + c] = 0;

    const float2 range = state.t.read(uint2(4, 0)).yz;
    const float dark = log2(range.x + TINY);
    const float span = fmax(TINY, log2(range.y + TINY) - dark);

    const float3 by_row = state.t.read(uint2(2, 0)).xyz, by_column = state.t.read(uint2(3, 0)).xyz;
    const float least = load1(set, 224);
    const float3 row_gain = load3(set, 136), column_gain = load3(set, 204);
    const float2 even = load2(set, 216);
    Stops rows, columns;
    rows.low = fmax(float3(least), row_gain.x * by_row.x + load3(set, 80));
    rows.high = fmax(float3(least), row_gain.z * by_row.z + load3(set, 112));
    rows.middle = fmax(float3(least), row_gain.y * by_row.y + load3(set, 96));
    rows.middle = mix(rows.middle, (rows.low + rows.high) * 0.5f, even.x);
    rows.rise = load1(set, 92);
    rows.start = load1(set, 108);
    rows.cut = load1(set, 124);
    rows.slope = load1(set, 128);
    columns.low = fmax(float3(least), column_gain.x * by_column.x + load3(set, 148));
    columns.high = fmax(float3(least), column_gain.z * by_column.z + load3(set, 180));
    columns.middle = fmax(float3(least), column_gain.y * by_column.y + load3(set, 164));
    columns.middle = mix(columns.middle, (columns.low + columns.high) * 0.5f, even.y);
    columns.rise = load1(set, 160);
    columns.start = load1(set, 176);
    columns.cut = load1(set, 192);
    columns.slope = load1(set, 196);
    const float row_spread = load1(set, 132), column_spread = load1(set, 200);

    const float2 veiled = load2(set, 0);                // its share at the least, and what the edge of the picture adds
    const float edge = load1(set, 44);
    const float2 centre = load2(set, 16), stretch = load2(set, 24);
    const float4 turn = load4(set, 48);
    const float inner = load1(set, 64), falloff = load1(set, 76);
    const float2 texel = load2(set, 240);
    const uint2 size = uint2(word(set, 248), word(set, 252));
    const float3 weights = load1(exposure, 0) * float3(0.2125f, 0.7154f, 0.0721f);
    const level picture_level = level(fmax(0.0f, picture.min_lod)), veil_level = level(fmax(0.0f, veil.min_lod));

    const uint2 first = group * 64 + local;
    for (uint x = 0; x < 64; x += 8) {
        const uint px = first.x + x;
        if (px >= size.x) break;
        const float u = texel.x * (float(px) + 0.5f);
        const float3 column = tint(columns, u, column_spread) * weights;
        for (uint y = 0; y < 64; y += 4 * AT_ONCE) {
            float3 seen[AT_ONCE], hidden[AT_ONCE];
            for (uint k = 0; k < AT_ONCE; k++) {
                const float2 uv = float2(u, texel.y * (float(first.y + y + k * 4) + 0.5f));
                seen[k] = picture.t.sample(linear_clamp, uv, picture_level).xyz;
                hidden[k] = veiled.x != 0 ? veil.t.sample(linear_clamp, uv, veil_level).xyz : float3(0);
            }
            for (uint m = 0; m < AT_ONCE; m++) {
                const uint py = first.y + y + m * 4;
                const float v = texel.y * (float(py) + 0.5f);
                float bright = dot(seen[m], tint(rows, v, row_spread) * column);
                if (veiled.x != 0) {
                    float far = 0;
                    if (edge != 0) {
                        const float2 from = float2(u, v) - centre;
                        const float2 turned = stretch * float2(dot(turn.xy, from), dot(turn.zw, from));
                        const float out_by = fmax(0.0f, falloff * (dot(turned, turned) - inner));
                        const float beyond = out_by > 1 ? exp2((out_by - 2) * 10) : 0;
                        far = edge * (out_by < 1 ? 1 - exp2(out_by * -10) : 0.998049974f + beyond);
                    }
                    const float share = saturate(saturate(far) * veiled.y + veiled.x);
                    bright = mix(bright, dot(hidden[m], weights), share);
                }
                const float at = (log2(held(bright, range.x, range.y) + TINY) - dark) / span;
                const float step_at = saturate(at) * (STEPS - 1);
                const uint step = min(uint(step_at), STEPS - 1);
                const float above = step_at - floor(step_at), below = 1 - above;
                // 128 whole pixels in one step are one more than a half of a counter holds: the first counts 511.
                const uint most = m == 0 && (x | y) == 0 ? 511 : 512;
                const uint2 here = min(uint2(fmax(float2(0), float2(512 * below, 512 * at * below))), uint2(most));
                const uint2 next = min(uint2(fmax(float2(0), float2(512 * above, 512 * at * above))), uint2(most));
                if (py < size.y) {
                    counted[own + step] += here.y << 16 | here.x;
                    counted[own + min(step + 1, STEPS - 1)] += next.y << 16 | next.x;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint step = local.y * 8 + local.x;
    uint2 sum = 0;
    for (uint t = step; t < THREADS * STEPS; t += STEPS) {
        const uint n = counted[t];
        sum += uint2(n & 0xffff, n >> 16);
    }
    const float2 all_in = float2(sum) / 512;
    const float value = all_in.x * dark + all_in.y * span;
    grid.t.write(float4(value, all_in.x, value, value), uint3(group, step));
}
