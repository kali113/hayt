#!/bin/sh
# RGB9E5 packing by bits (bridge/metal/rgb9e5-source.h) against the format's exact answer, worked out in whole numbers on
# the processor. The Metal text is first compiled as C++, on any computer; on a Mac the graphics chip then runs it, built
# as the bridge builds it. The log2/exp2 form it replaced runs beside it there and is only counted: it rounds the float
# just under one half upwards, and one virtual GPU got other words from it (unpacking too).
# EVERY=1 goes through every float from 2^-40 to 131072 instead of one in 61 (processor) or one in 229 (graphics chip).
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-rgb9e5.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/print.c" <<'C'
#include <stdio.h>
#include "bridge/metal/rgb9e5-source.h"
int main(void) { fputs(PACK_RGB9E5_SOURCE UNPACK_RGB9E5_SOURCE, stdout); return 0; }
C
cat > "$tmp/exact.h" <<'C'
#include <math.h>
#include <stdint.h>
#include <string.h>
static uint32_t bits_of(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float float_of(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
// A finite x from 0 to 65408 over 2^(e - 24), to the nearest whole number, halves up: no float arithmetic.
static uint32_t nearest(float x, int e)
{
    uint32_t u = bits_of(x), E = (u >> 23) & 255, m = u & 0x7fffff;
    if (u >> 31) return 0;  // -0
    if (E) m |= 0x800000; else E = 1;
    int s = (int)E - 125 - e;
    uint64_t twice = s >= 0 ? (uint64_t)m << s : s > -32 ? m >> -s : 0;
    return (uint32_t)((twice + 1) >> 1);
}
// What is not a finite number, and what is below 0, counts as 0.
static float kept(float v) { return !isfinite(v) || !(v > 0.0f) ? 0.0f : v > 65408.0f ? 65408.0f : v; }
static uint32_t exact(float r, float g, float b)
{
    r = kept(r); g = kept(g); b = kept(b);
    float top = r > g ? r : g;
    if (b > top) top = b;
    int f = (int)(bits_of(top) >> 23) - 127, e = (f < -16 ? -16 : f) + 16;
    if (nearest(top, e) == 512) e++;
    return nearest(r, e) | nearest(g, e) << 9 | nearest(b, e) << 18 | (uint32_t)e << 27;
}
// Values to try: odd ones, the neighbours of every power of two and of every halfway point, and the float just under one
// half at every scale. `one` gets each triple.
static void edges(void (*one)(float, float, float))
{
    const float odd[] = { 0.0f, -0.0f, -1.0f, 1e-45f, -1e-45f, 1e-39f, 0.5f, 1.0f, 65407.996f, 65408.0f, 65408.004f, 65535.0f, 1e30f, INFINITY, -INFINITY, NAN, float_of(0xffc00000u), float_of(0x7f800001u) };
    const int count = (int)(sizeof odd / sizeof *odd);
    for (int a = 0; a < count; a++) for (int b = 0; b < count; b++) for (int c = 0; c < count; c++) one(odd[a], odd[b], odd[c]);
    for (int e = -30; e < 17; e++) for (int m = 0; m <= 513; m++) for (int k = -3; k <= 3; k++) {
        float v = float_of(bits_of(ldexpf(m + 0.5f, e - 9)) + k), top = ldexpf(1.5f, e - 1);
        one(v, 0.4f * v, -v); one(0.1f * v, v, 0.0f); one(top, v, ldexpf(m, e - 9)); one(v, 0.0f, top);
        float w = float_of(bits_of(ldexpf(1.0f, e)) + k);
        one(0.7f * w, w, 0.1f * w);
    }
    for (int e = 0; e < 32; e++) {
        float h = ldexpf(float_of(0x3effffffu), e - 24);
        one(h, 0.0f, 0.0f); one(ldexpf(400.0f, e - 24), h, h);
    }
}
// Float u as the largest part, in each place in turn, the others below it and sometimes negative.
static void swept(uint32_t u, float *t)
{
    float v = float_of(u), a = (float)(((uint64_t)u * 2654435761u >> 7) & 1023) / 1023.0f, b = (float)(((uint64_t)u * 40503u >> 3) & 1023) / 1023.0f;
    unsigned side = u % 3;
    t[side] = v; t[(side + 1) % 3] = v * a; t[(side + 2) % 3] = u & 64 ? -v * b : v * b;
}
C
cat > "$tmp/exact.cpp" <<'C'
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
typedef uint32_t uint;
using std::floor; using std::max; using std::min;
template <class T, class U> static T as_type(U u) { T t; static_assert(sizeof t == sizeof u, ""); memcpy(&t, &u, sizeof t); return t; }
struct float3 { float x, y, z; float3(float a) : x(a), y(a), z(a) {} float3(float a, float b, float c) : x(a), y(b), z(c) {} };
struct bool3 { bool x, y, z; };
struct uint3 { uint x, y, z; uint3(uint a) : x(a), y(a), z(a) {} uint3(uint a, uint b, uint c) : x(a), y(b), z(c) {} explicit uint3(float3 f) : x((uint)f.x), y((uint)f.y), z((uint)f.z) {} };
static uint3 operator+(uint3 a, uint s) { return { a.x + s, a.y + s, a.z + s }; }
static uint3 operator>>(uint3 a, uint s) { return { a.x >> s, a.y >> s, a.z >> s }; }
static float3 operator*(float3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
static uint3 min(uint3 a, uint3 b) { a.x = min(a.x, b.x); a.y = min(a.y, b.y); a.z = min(a.z, b.z); return a; }
static bool3 isfinite(float3 a) { return { std::isfinite(a.x), std::isfinite(a.y), std::isfinite(a.z) }; }
static float3 select(float3 a, float3 b, bool3 c) { return { c.x ? b.x : a.x, c.y ? b.y : a.y, c.z ? b.z : a.z }; }
static float3 clamp(float3 v, float3 l, float3 h) { return { min(max(v.x, l.x), h.x), min(max(v.y, l.y), h.y), min(max(v.z, l.z), h.z) }; }
#include "source.h"
#include "exact.h"
static unsigned long long tried, wrong;
static void check(float r, float g, float b)
{
    uint a = exact(r, g, b), n = pack_rgb9e5(float3(r, g, b));
    tried++;
    if (a != n && wrong++ < 8) printf("rgb9e5-pack: %a %a %a: %08x, exact %08x\n", r, g, b, n, a);
}
int main(void)
{
    edges(check);
    uint32_t step = getenv("EVERY") ? 1 : 61;
    for (uint32_t u = 0x2b800000u; u < 0x48000000u; u += step) { float t[3]; swept(u, t); check(t[0], t[1], t[2]); }
    if (wrong) { printf("rgb9e5-pack: %llu of %llu values are not the exact word\n", wrong, tried); return 1; }
    for (uint e = 0; e < 32; e++) for (uint m = 0; m < 512; m++) {
        float3 v = unpack_rgb9e5(e << 27 | m << 18 | (511 - m) << 9 | m);
        if (v.x != ldexpf(m, (int)e - 24) || v.y != ldexpf(511 - m, (int)e - 24) || v.z != v.x) { puts("rgb9e5-pack: unpack is off"); return 1; }
    }
    printf("rgb9e5-pack: %llu values packed exactly\n", tried);
    return 0;
}
C
clang -I. -o "$tmp/print" "$tmp/print.c"
"$tmp/print" > "$tmp/source.h"
clang++ -std=c++14 -O2 -ffp-contract=off -Wall -Werror -I"$tmp" -o "$tmp/exact" "$tmp/exact.cpp"
"$tmp/exact"
[ "$(uname -s)" = Darwin ] || { echo 'rgb9e5-pack: SKIP the graphics chip (no Metal here)'; exit 0; }
cat > "$tmp/gpu.m" <<'M'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include "bridge/metal/rgb9e5-source.h"
#include "exact.h"
static const char *KERNEL =
    "static inline uint before(float3 v) {\n"
    "    float3 c = clamp(select(float3(0.0f), v, isfinite(v)), float3(0.0f), float3(65408.0f));\n"
    "    float max_c = max(c.r, max(c.g, c.b));\n"
    "    int exp_shared = max(-16, (max_c > 0.0f) ? int(floor(log2(max_c))) : -16) + 16;\n"
    "    float denom = exp2(float(exp_shared - 24));\n"
    "    int max_m = int(floor(max_c / denom + 0.5f));\n"
    "    if (max_m == 512) { denom *= 2.0f; exp_shared += 1; }\n"
    "    uint r = min(511u, uint(floor(c.r / denom + 0.5f)));\n"
    "    uint g = min(511u, uint(floor(c.g / denom + 0.5f)));\n"
    "    uint b = min(511u, uint(floor(c.b / denom + 0.5f)));\n"
    "    return r | (g << 9u) | (b << 18u) | (uint(clamp(exp_shared, 0, 31)) << 27u);\n"
    "}\n"
    "static inline float3 unpack_before(uint v) {\n"
    "    float s = exp2(float(int(v >> 27u)) - 24.0f);\n"
    "    return float3(float(v & 511u), float((v >> 9u) & 511u), float((v >> 18u) & 511u)) * s;\n"
    "}\n"
    "kernel void pack(const device packed_float3 *in [[buffer(0)]], device uint2 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
    "    float3 c = float3(in[i]);\n"
    "    out[i] = uint2(pack_rgb9e5(c), before(c));\n"
    "}\n"
    "kernel void unpack(const device uint *in [[buffer(0)]], device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
    "    uint3 now = as_type<uint3>(unpack_rgb9e5(in[i])), old = as_type<uint3>(unpack_before(in[i]));\n"
    "    out[4u * i] = now.x; out[4u * i + 1u] = now.y; out[4u * i + 2u] = now.z; out[4u * i + 3u] = any(now != old) ? 1u : 0u;\n"
    "}\n";
enum { BATCH = 1 << 20 };
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pack, unpack;
static id<MTLBuffer> in, out;
static uint32_t filled;
static unsigned long long tried, wrong, old_wrong, words, words_wrong, words_old;
static void run(id<MTLComputePipelineState> p, uint32_t count)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
    [c setComputePipelineState:p];
    [c setBuffer:in offset:0 atIndex:0];
    [c setBuffer:out offset:0 atIndex:1];
    [c dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [c endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { printf("rgb9e5-pack: %s\n", cb.error.localizedDescription.UTF8String ?: "the chip did not finish"); exit(1); }
}
static void flush(void)
{
    if (!filled) return;
    @autoreleasepool { run(pack, filled); }
    const float *v = in.contents;
    const uint32_t *r = out.contents;
    for (uint32_t i = 0; i < filled; i++, v += 3) {
        uint32_t a = exact(v[0], v[1], v[2]);
        if (r[2 * i] != a && wrong++ < 8) printf("rgb9e5-pack: %a %a %a: %08x, exact %08x\n", v[0], v[1], v[2], r[2 * i], a);
        old_wrong += r[2 * i + 1] != a;
    }
    tried += filled;
    filled = 0;
}
static void add(float r, float g, float b)
{
    float *v = (float *)in.contents + 3 * (size_t)filled;
    v[0] = r; v[1] = g; v[2] = b;
    if (++filled == BATCH) flush();
}
int main(void)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { puts("rgb9e5-pack: SKIP the graphics chip (no Metal device)"); return 0; }
        NSString *text = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n%s%s%s", PACK_RGB9E5_SOURCE, UNPACK_RGB9E5_SOURCE, KERNEL];
        NSError *e = nil;
        // No options, as the bridge builds these programs (fast math).
        id<MTLLibrary> lib = [device newLibraryWithSource:text options:nil error:&e];
        id<MTLFunction> f = [lib newFunctionWithName:@"pack"], g = [lib newFunctionWithName:@"unpack"];
        pack = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        unpack = g ? [device newComputePipelineStateWithFunction:g error:&e] : nil;
        if (!pack || !unpack) { printf("rgb9e5-pack: %s\n", e.localizedDescription.UTF8String ?: "no program"); return 1; }
        queue = [device newCommandQueue];
        in = [device newBufferWithLength:BATCH * 12 options:MTLResourceStorageModeShared];
        out = [device newBufferWithLength:BATCH * 16 options:MTLResourceStorageModeShared];
        edges(add);
        uint32_t step = getenv("EVERY") ? 1 : 229;
        for (uint32_t u = 0x2b800000u; u < 0x48000000u; u += step) { float t[3]; swept(u, t); add(t[0], t[1], t[2]); }
        flush();
        // Every exponent with every 9-bit part, then words from all over.
        uint32_t *w = in.contents;
        for (uint32_t i = 0; i < BATCH; i++) w[i] = i < 32 * 512 ? (i >> 9) << 27 | (i & 511) << 18 | (511 - (i & 511)) << 9 | (i & 511) : i * 2654435761u;
        run(unpack, BATCH);
        const uint32_t *r = out.contents;
        for (uint32_t i = 0; i < BATCH; i++, words++) {
            int x = (int)(w[i] >> 27) - 24;
            float v[3] = { ldexpf(w[i] & 511, x), ldexpf((w[i] >> 9) & 511, x), ldexpf((w[i] >> 18) & 511, x) };
            words_wrong += memcmp(v, r + 4 * (size_t)i, 12) != 0;
            words_old += r[4 * (size_t)i + 3];
        }
        printf("rgb9e5-pack: %s: %llu values, %llu not packed exactly (the form before: %llu); %llu words, %llu not unpacked exactly (%llu unlike the form before)\n",
               device.name.UTF8String, tried, wrong, old_wrong, words, words_wrong, words_old);
        return wrong || words_wrong;
    }
}
M
clang -I. -I"$tmp" -fobjc-arc -O2 -ffp-contract=off -Wall -Werror -framework Foundation -framework Metal -o "$tmp/gpu" "$tmp/gpu.m"
"$tmp/gpu"
