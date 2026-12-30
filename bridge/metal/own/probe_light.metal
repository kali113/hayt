// SPDX-License-Identifier: GPL-3.0-or-later
// 8cb27ccf2d50c606: the light each probe of the picture sees, smoothed over time and over its neighbours. Adapted from
// earlier GPL-3.0-or-later projects (see NOTICE).
//
// A group is one probe, a thread one of its 8x8 directions. Four probes of the last frame and up to 25 of this one
// lend it their light, each by its distance, its depth, and how far its own hit lies in the same direction. Where a
// neighbour stands, which way it faces and what it weighs is the same for all 64 directions, so each thread works out
// one neighbour, once, and all read the list. The light of the probe itself is kept in the group's memory for its 3x3
// mean. The console's hard limit for old light is a comparison here.

constant uint MOST_LAYERS = 8, BEFORE = 4 * MOST_LAYERS, AROUND = 24 + MOST_LAYERS;
constant uint LIVE = 1u << 31;
constant float TINY = 1e-5f;

struct ProbeTop { uint ud[8];
#ifndef TYPED_ONE
    Strides strides;
#endif
    constant SamplerSlot *samplers;
};

struct Near {
    float3 normal; float like;  // the way it faces, and its likeness in depth
    float3 to; float far2;      // from this probe to it, and the square of the distance on the grid
    uint index;                 // which probe, and LIVE
};

static uint3 load_words3(BufferSlot b, uint off) { return uint3(word(b, off), word(b, off + 4), word(b, off + 8)); }

static float luma(float3 c) { return 0.0720999986f * c.z + (0.212500006f * c.x + c.y * 0.715399981f); }
static float3 middle(float3 x, float3 a, float3 b) { return fmax(fmin(x, a), fmin(fmax(x, a), b)); }
static float3 root_above_one(float3 x) { return select(x, sqrt(x), x > 1); }

static float3 facing(uint w)
{
    const float3 n = 0.00784313772f * float3(w & 255, w >> 8 & 255, w >> 16 & 255) - 1;
    return n * rsqrt(dot(n, n));
}

// Three numbers of 9 bits and an exponent they share, and back.
static float3 unpack_light(uint p) { return exp2(float(int(p >> 27) - 24)) * float3(p & 511, p >> 9 & 511, p >> 18 & 511); }
static uint pack_light(float3 c)
{
    c = fmin(fmax(c, float3(0)), float3(65408));
    const uint e = (as_type<uint>(fmax(fmax(fmax(1.52587891e-05f, c.x), c.y), c.z)) + 125845504) & 2139095040;
    const uint3 m = as_type<uint3>(c + as_type<float>(e));
    return m.z << 18 | ((e << 4) + 268435456) | m.y << 9 | (m.x & 511);
}

// A direction in the frame that stands on `n`.
static float3 turn(float3 dir, float3 n)
{
    const float side = n.z >= 0 ? 1 : -1;
    const float flattened = dot(n.xy, dir.xy);
    const float q = flattened / (n.z + side) + dir.z;
    return float3(side * n.x * q - dir.x, n.y * q - side * dir.y, flattened + n.z * dir.z);
}
static float3 turn_back(float3 l, float3 n)
{
    const float side = n.z >= 0 ? 1 : -1, a = 1 / (n.z + side);
    const float3 t = float3(side * a * n.x * n.x - 1, side * a * n.x * n.y, side * n.x);
    const float3 b = float3(a * n.x * n.y, a * n.y * n.y - side, n.y);
    return t * l.x + b * l.y + n * l.z;
}

// Where on a probe's 8x8 square a direction in its frame lies.
static float2 on_square(float3 l)
{
    const float2 s = fabs(l.xy);
    const float m = fmin(s.x, s.y) / (fmax(s.x, s.y) + 5.42101086e-20f);
    const float p = ((((-0.0251390971f * m + 0.0419038832f) * m + 0.08817707f) * m - 0.247333735f) * m + 0.00615720171f) * m + 0.636226535f;
    const float turned = s.x < s.y ? 0.999995947f - p * m : p * m + 4.06758545e-06f;
    const float out_by = sqrt(1 - fabs(l.z));
    float2 at = float2(out_by - turned * out_by, turned * out_by);
    if (l.z < 0) at = 1 - at.yx;
    at = as_type<float2>(as_type<uint2>(at) ^ (as_type<uint2>(l.xy) & 0x80000000u));
    return float2(at.y + at.x, at.x - at.y) * 4 + 4;
}
static uint2 square_of(uint index) { return uint2(index << 3 & 2040, index >> 5 & 134217720); }

kernel void own_main(device const uchar *heap [[buffer(0)]], constant ProbeTop &top [[buffer(2)]],
                     uint2 group [[threadgroup_position_in_grid]], uint2 local [[thread_position_in_threadgroup]])
{
    const uint common = top.ud[4], table = top.ud[5], own = group.x;
#ifdef TYPED_ONE
    const Strides strides = {};
#else
    const Strides strides = top.strides;
#endif
    const sampler linear_clamp = top.samplers[0].s;
    const BufferSlot probes = buffer_at(heap, common, 1120);
    const uint3 words = load_words3(probes, own * 12);
    const float depth = as_type<float>(words.y);
    if (depth < 0) return;

    const BufferSlot camera = buffer_at(heap, table, 96);
    const BufferSlot grid = buffer_at(heap, common, 896);
    const BufferSlot set = buffer_at(heap, table, 512);
    const BufferSlot exposure = buffer_at(heap, common, 736);
    const BufferSlot exposure_before = buffer_at(heap, common, 1216);
    device const Tex2 &light = TEXTURE(Tex2, table, 256);
    device const Tex2 &reach = TEXTURE(Tex2, table, 192);
    device const Tex2 &brightness = TEXTURE(Tex2, common, 2560);

    threadgroup Near before[BEFORE];    // of the last frame: `like` is the whole weight
    threadgroup float4 before_sum[BEFORE][2];
    threadgroup Near around[AROUND];
    threadgroup float4 around_light[AROUND];
    threadgroup float3 glow[64];
    threadgroup atomic_uint fresh;

    const uint thread_at = local.y * 8 + local.x;
    const uint2 cells = uint2(word(grid, 1796), word(grid, 1800));
    const float2 cells_f = float2(cells);
    const uint spacing = word(grid, 1804);
    const int layers_set = int(word(set, 500));
    const uint layers = uint(clamp(layers_set, 0, int(MOST_LAYERS)));
    const float2 texel = load2(camera, 76);
    const float4 right = load4(camera, 16), up = load4(camera, 32);     // 16..44, by dwords
    const float last = load1(camera, 48);
    const float3 way_x = right.xyz, way_y = float3(right.w, up.xy), way_z = float3(up.zw, last);

    const uint2 pixel = uint2(words.x, words.x >> 13) & 8191;
    const float2 centre = float2(pixel) + 0.5f, uv = texel * centre;
    const float2 seen_at = uv * float2(2, -2) + float2(-1, 1);
    const float3 stand = depth * float3(dot(way_x.xy, seen_at) + way_x.z, dot(way_y.xy, seen_at) + way_y.z, dot(way_z.xy, seen_at) + way_z.z);
    const float3 normal = facing(words.z);
    const uint2 home = square_of(own), at = home + local;

    // --- each thread: its own light, one probe of the last frame, one of this frame
    const float2 levels = load2(exposure, 0);
    const float3 mine = levels.x * light.t.read(at).xyz;
    glow[thread_at] = mine;
    if (thread_at == 0) atomic_store_explicit(&fresh, 0, memory_order_relaxed);
    const float bright = load1(set, 84) * brightness.t.read(uint2(0)).x;

    const uint before_n = 4 * layers;
    if (thread_at < before_n) {
        const uint cell = thread_at / layers, layer = thread_at - cell * layers;
        device const Tex2 &motion = TEXTURE(Tex2, common, 2080);
        const BufferSlot probes_before = buffer_at(heap, table, 128);
        const int2 from = int2(cells_f * (texel * (motion.t.read(pixel).xy + centre)) - 0.5f) + int2(cell >> 1, cell & 1);
        before[thread_at].index = 0;
        if (all(from >= 0) && all(uint2(from) < cells)) {
            const uint first = cells.x * from.y + from.x, step = cells.x * cells.y;
            bool live = true;
            for (uint l = 0; l < layer && live; l++) {
                const uint at_word = (first + l * step) * 12;
                live = load1(probes_before, at_word + 4) >= 0 && (word(probes_before, at_word) >> 31) != 0;
            }
            const uint index = first + layer * step;
            const uint3 w = load_words3(probes_before, index * 12);
            const float d = as_type<float>(w.y);
            if (live && d >= 0) {
                const float moved = load1(set, 268) + d;
                const float2 p = texel * (float2(w.x & 8191, w.x >> 13 & 8191) + 0.5f);
                const float2 off = (uv - p) * cells_f;
                const float like = saturate(1 - 4 * fmin(fabs(d - depth), fabs(moved - depth)) / fmax(TINY, depth));
                const float weight = like / (0.25f * dot(off, off) + 1);
                const float3 n = facing(w.z);
                const float align = fmax(0.0f, dot(normal, n));
                const float2 s = p * float2(2, -2) + float2(-1, 1);
                const float3 x = load3(set, 336), y = load3(set, 352), z = load3(set, 368);
                before[thread_at].normal = n;
                before[thread_at].like = weight;
                before[thread_at].to = float3(dot(x.xy, s) + x.z, dot(y.xy, s) + y.z, dot(z.xy, s) + z.z) * moved - stand;
                before[thread_at].far2 = 0;
                before[thread_at].index = index | LIVE;
                float4 lent = 0;
                if (layer == 0 && (w.x & 67108864))
                    lent = float4(unpack_light(typed_load<access::read>(heap, strides, table, 0, index).x), 1) * (weight * align);
                before_sum[thread_at][0] = lent;
                const float age_of = float(typed_load<access::read>(heap, strides, table, 64, index).x);
                const float flat_of = float(typed_load<access::read>(heap, strides, table, 32, index).x);
                before_sum[thread_at][1] = float4(like, like * age_of, align * like, align * like * flat_of);
            }
        }
    }

    const bool is_first_layer = own < cells.x * cells.y;
    const uint side = is_first_layer ? 5 : 3, around_n = layers_set == 0 ? 0 : side * side + max(layers, 1u) - 1;
    if (thread_at < around_n) {
        const bool deeper = thread_at >= side * side;
        const uint layer = deeper ? thread_at - side * side + 1 : 0;
        const int2 off = deeper ? int2(0, 0) : int2(thread_at / side, thread_at % side) - int(side >> 1);
        const int2 cell = int2(pixel / spacing) + off;
        around[thread_at].index = 0;
        around_light[thread_at] = float4(0);
        if (all(cell >= 0) && all(uint2(cell) < cells) && (!deeper || (words.x >> 31) != 0)) {
            const uint first = cells.x * cell.y + cell.x, step = cells.x * cells.y;
            bool live = true;
            for (uint l = 0; l < layer && live; l++) live = load1(probes, (first + l * step) * 12 + 4) >= 0;
            const uint index = first + layer * step;
            const uint3 w = load_words3(probes, index * 12);
            const float d = as_type<float>(w.y);
            if (live && d >= 0) {
                const float2 p = texel * (float2(w.x & 8191, w.x >> 13 & 8191) + 0.5f);
                const float2 grid_off = (p - uv) * cells_f;
                const float3 n = facing(w.z);
                const float2 s = p * float2(2, -2) + float2(-1, 1);
                around[thread_at].normal = n;
                around[thread_at].like = saturate(1 - 4 * fabs(d - depth) / fmax(TINY, depth));
                around[thread_at].to = d * float3(dot(way_x.xy, s) + way_x.z, dot(way_y.xy, s) + way_y.z, dot(way_z.xy, s) + way_z.z) - stand;
                around[thread_at].far2 = dot(grid_off, grid_off);
                around[thread_at].index = index | LIVE;
                if (layer == 0 && (words.x & w.x & 67108864)) {
                    const float3 c = levels.x * unpack_light(typed_load<access::read>(heap, strides, table, 160, index).x);
                    around_light[thread_at] = float4(c / (luma(c) * bright + 1), saturate(dot(normal, n)));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- the direction this thread looks in
    const float2 on = 0.25f * (float2(local) + 0.5f) - 1;
    const float2 square = float2(on.x + on.y, on.x - on.y) * 0.5f, square_abs = fabs(square);
    const float r = square_abs.x + square_abs.y;
    const float spin = r != 0 ? ((square_abs.y - square_abs.x) / r + 1) * 0.785398185f : 0;
    const float out_by = sqrt(2 - r * r) * r;
    const float3 local_dir = float3(out_by * (square.x < 0 ? -cos(spin) : cos(spin)),
                                    out_by * (square.y < 0 ? -sin(spin) : sin(spin)), 1 - r * r);
    const float3 dir = turn_back(local_dir, normal);
    const float hit = reach.t.read(at).x;

    // --- the last frame's light
    float4 old = 0, old_flat = 0, ages = 0;
    {
        device const Tex2 &light_before = TEXTURE(Tex2, table, 224);
        device const Tex2 &reach_before = TEXTURE(Tex2, table, 288);
        const float cone = load1(set, 112);
        float slope = 1 / (1 - cone);
        if (isinf(slope)) slope = fabs(slope);
        for (uint k = 0; k < before_n; k++) {
            const uint tag = before[k].index;
            if (!(tag & LIVE)) continue;
            old_flat += before_sum[k][0];
            ages += before_sum[k][1];
            const float3 l = turn(dir, before[k].normal);
            const uint2 there = square_of(tag & ~LIVE) + min(uint2(on_square(l)), uint2(7));
            const float3 sees = dir * fmin(hit, reach_before.t.read(there).x) + before[k].to;
            const float cosine = dot(sees, dir) * rsqrt(dot(sees, sees));
            const float w = l.z > 0 ? before[k].like * saturate((cosine - cone) * slope) : 0;
            old += float4(w * light_before.t.read(there).xyz, w);
        }
    }
    const float level_before = load1(exposure_before, 0);
    const float3 lasting = old.w > 0 ? level_before * (old.xyz / old.w) : float3(0);
    const uint age = ages.z > 0 ? uint(ages.w / ages.z + 0.5f) : 0;

    // --- this frame's: the neighbours' light, by its brightness, and the spread around the probe
    float4 sum = float4(mine, 1) / (luma(mine) * bright + 1);
    float count = 1;
    float3 mean = mine, squares = mine * mine;
    const float shrink = age == 0 ? 0.0625f : 0.5f;
    {
        const float2 square_size = load2(grid, 1812);
        const level light_level = level(fmax(0.0f, light.min_lod));
        for (uint k = 0; k < around_n; k++) {
            const uint tag = around[k].index, index = tag & ~LIVE;
            if (!(tag & LIVE) || index == own) continue;
            const float3 l = turn(dir, around[k].normal);
            const float like = around[k].like;
            if (!(l.z > 0) || like <= 0) continue;
            const float2 there = on_square(l);
            const float2 base = float2(square_of(index));
            const float3 c = levels.x * light.t.sample(linear_clamp, square_size * (fmin(fmax(there, float2(0.5f)), float2(7.5f)) + base), light_level).xyz;
            const float3 sees = dir * fmin(hit, reach.t.read(square_of(index) + uint2(fmin(float2(7), there))).x) + around[k].to;
            const float cosine = dot(sees, dir) * rsqrt(dot(sees, sees));
            const float w = saturate((cosine - 0.949999988f) * 19.9999962f) * (like / (shrink * shrink * around[k].far2 + 1));
            sum += float4(c, 1) * (w / (luma(c) * bright + 1));
            count += like;
            mean += like * c;
            squares += like * c * c;
        }
    }
    float3 shown = sum.xyz / sum.w;

    for (int dx = -1; dx <= 1; dx++) {
        for (int dy = -1; dy <= 1; dy++) {
            const int2 n = int2(local) + int2(dx, dy);
            if (all(n >= 0) && all(n < 8) && any(n != 0)) {
                const float3 c = glow[n.y * 8 + n.x];
                count += 1;
                mean += c;
                squares += c * c;
            }
        }
    }

    // --- over time
    uint steps = 1;
    float keep = 0;
    bool strange = false;
    if (word(set, 32) != 0) {
        steps = min(word(set, 456), age + 1);
        keep = fmin(load1(set, 56), 1 - 1 / float(int(steps)));
        if (old.w > 0) {
            const float3 m = mean / count, spread = sqrt(fabs(squares / count - m * m));
            const float3 k = load3(set, 528);
            const float scale = k.x * brightness.t.read(uint2(0)).x + k.y;
            const float3 l = root_above_one(float3(luma(scale * lasting), luma(scale * m), fmax(0.00999999978f, luma(scale * spread))));
            strange = fabs(l.x - l.y) - k.z * l.z > 0;
            const float3 bounded = strange ? middle(lasting, m - spread, m + spread) : lasting;
            const float3 now = root_above_one(shown);
            const float3 mixed = mix(now, root_above_one(bounded), keep);
            shown = select(mixed, mixed * mixed, mixed > 1);
        }
    }
    if (strange) atomic_fetch_add_explicit(&fresh, 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    shown *= levels.y;
    const bool packed = word(set, 44) != 0;
    device const Out2 &light_out = TEXTURE(Out2, table, packed ? 448 : 416);
    light_out.t.write(packed ? float4(as_type<float>(pack_light(shown))) : float4(shown, 0), at);
    if (thread_at != 0) return;

    // --- one thread: the light of the probe as a whole, and how long it has lasted
    float4 whole_sum = 0;
    float3 whole_squares = 0;
    for (uint k = 0; k < around_n; k++) {
        const uint tag = around[k].index;
        const float4 c = around_light[k];
        if (!(tag & LIVE) || c.w <= 0) continue;
        const float w = around[k].like / (shrink * shrink * around[k].far2 + 1) * c.w;
        whole_sum += float4(w * c.xyz, w);
        whole_squares += w * c.xyz * c.xyz;
    }
    float3 whole = whole_sum.w > 0 ? whole_sum.xyz / whole_sum.w : whole_sum.xyz;

    const uint strangers = atomic_load_explicit(&fresh, memory_order_relaxed);
    const float share = saturate((saturate(load1(set, 468) * float(strangers) / 64) - 0.100000001f) * 1.11111116f);
    const float changed = strangers != 0 ? exp2(log2(share) * 0.150000006f) : 0;
    const uint4 note = typed_load<access::read_write>(heap, strides, table, 320, own);
    float drift = 0;
    if (ages.x > 0 && (words.z & 0x3000000) != 0x1000000 && (words.z & 0x7000000) != 0x2000000)
        drift = saturate(load1(set, 484) * (fabs(float(note.x) - ages.y / ages.x) * 0.00392156886f));
    if (old_flat.w > 0) {
        float3 last_flat = level_before * (old_flat.xyz / old_flat.w);
        last_flat /= luma(last_flat) * bright + 1;
        const float3 m = whole_sum.xyz / count, spread = sqrt(fabs(whole_squares / whole_sum.w - m * m));
        if (whole_sum.w > 0) last_flat = middle(last_flat, m - spread, m + spread);
        whole = mix(whole, last_flat, exp2(load1(set, 128) * log2(1 - changed)) * keep);
        whole /= 1 - luma(whole) * bright;
    }
    typed_store(heap, strides, table, 320, own, uint4(note.x, uint(drift * 15) << 4 | uint(changed * 15), note.zw));
    typed_store(heap, strides, table, 352, own, uint4(pack_light(levels.y * whole)));
    typed_store(heap, strides, table, 384, own, uint4(uint(max(int((1 - fmax(changed, drift)) * float(int(steps))), 1))));
}
