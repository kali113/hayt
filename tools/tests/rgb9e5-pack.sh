#!/bin/sh
# RGB9E5 packing by bits (bridge/metal/rgb9e5-source.h) against the log2/exp2 form it replaces, bit for bit. The Metal text
# is first compiled as C++, on any computer; on a Mac the graphics chip then runs both forms (one small compute dispatch).
# EVERY=1 goes through every float below 131072 instead of one in 61.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-rgb9e5.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/print.c" <<'C'
#include <stdio.h>
#include "bridge/metal/rgb9e5-source.h"
int main(void) { fputs(PACK_RGB9E5_SOURCE UNPACK_RGB9E5_SOURCE, stdout); return 0; }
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
struct uint3 { uint x, y, z; uint3(uint a) : x(a), y(a), z(a) {} explicit uint3(float3 f) : x((uint)f.x), y((uint)f.y), z((uint)f.z) {} };
static float3 operator*(float3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
static float3 operator+(float3 a, float s) { return { a.x + s, a.y + s, a.z + s }; }
static float3 floor(float3 a) { return { floor(a.x), floor(a.y), floor(a.z) }; }
static uint3 min(uint3 a, uint3 b) { a.x = min(a.x, b.x); a.y = min(a.y, b.y); a.z = min(a.z, b.z); return a; }
static bool3 isfinite(float3 a) { return { std::isfinite(a.x), std::isfinite(a.y), std::isfinite(a.z) }; }
static float3 select(float3 a, float3 b, bool3 c) { return { c.x ? b.x : a.x, c.y ? b.y : a.y, c.z ? b.z : a.z }; }
static float3 clamp(float3 v, float3 l, float3 h) { return { min(max(v.x, l.x), h.x), min(max(v.y, l.y), h.y), min(max(v.z, l.z), h.z) }; }
#include "source.h"
// The form before, with exact powers of two.
static float one(float v) { return std::isfinite(v) ? min(max(v, 0.0f), 65408.0f) : 0.0f; }
static uint before(float r, float g, float b)
{
    r = one(r); g = one(g); b = one(b);
    float top = max(r, max(g, b));
    int e = max(-16, top > 0.0f ? (int)floor(log2((double)top)) : -16) + 16;
    float d = ldexpf(1.0f, e - 24);
    if ((int)floor(top / d + 0.5f) == 512) { d *= 2.0f; e++; }
    uint x = min(511u, (uint)floor(r / d + 0.5f)), y = min(511u, (uint)floor(g / d + 0.5f)), z = min(511u, (uint)floor(b / d + 0.5f));
    return x | y << 9 | z << 18 | (uint)max(0, min(e, 31)) << 27;
}
static int check(float r, float g, float b)
{
    uint a = before(r, g, b), n = pack_rgb9e5(float3(r, g, b));
    if (a == n) return 1;
    printf("rgb9e5-pack: %a %a %a: %08x before, %08x now\n", r, g, b, a, n);
    return 0;
}
int main(void)
{
    const float odd[] = { 0.0f, -0.0f, -1.0f, 1e-45f, 65408.0f, 65407.996f, 65535.0f, 1e30f, INFINITY, -INFINITY, NAN };
    for (float a : odd) for (float b : odd) for (float c : odd) if (!check(a, b, c)) return 1;
    // Around every power of two and every place where the largest part rounds up to 512.
    for (int e = -30; e < 17; e++) for (int m = 510; m < 515; m++) for (int k = -3; k <= 3; k++) {
        float v = as_type<float>(as_type<uint>(ldexpf(m + 0.5f, e - 9)) + k), w = as_type<float>(as_type<uint>(ldexpf(1.0f, e)) + k);
        if (!check(v, 0.4f * v, 0.0f) || !check(0.7f * w, w, 0.1f * w)) return 1;
    }
    uint64_t step = getenv("EVERY") ? 1 : 61, n = 0;
    for (uint64_t u = 0; u < 0x48000000u; u += step, n++) {
        float v = as_type<float>((uint)u), a = (float)((u * 2654435761u >> 7) & 1023) / 1023.0f, b = (float)((u * 40503u >> 3) & 1023) / 1023.0f;
        if (!check(v, v * a, v * b)) return 1;
    }
    for (uint e = 0; e < 32; e++) for (uint m = 0; m < 512; m++) {
        float3 v = unpack_rgb9e5(e << 27 | m << 18 | (511 - m) << 9 | m);
        if (v.x != ldexpf(m, (int)e - 24) || v.y != ldexpf(511 - m, (int)e - 24) || v.z != v.x) { puts("rgb9e5-pack: unpack is off"); return 1; }
    }
    printf("rgb9e5-pack: %llu values the same as before\n", (unsigned long long)n);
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
#include "bridge/metal/rgb9e5-source.h"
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
    // 0: values, 1: packed otherwise, 2: unpacked otherwise. Normal floats from 2^-40 up to 131072.
    "kernel void compare(device atomic_uint *n [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
    "    uint span = 0x48000000u - 0x2b800000u, u = 0x2b800000u + uint((ulong(i) * span) >> 21u);\n"
    "    float v = as_type<float>(u), a = float((i * 2654435761u) >> 22u) / 1023.0f, b = float((i * 40503u) >> 3u & 1023u) / 1023.0f;\n"
    "    uint side = i % 3u;\n"
    "    float3 c = side == 0u ? float3(v, v * a, v * b) : side == 1u ? float3(v * b, v, v * a) : float3(v * a, v * b, v);\n"
    "    uint word = i * 2654435761u;\n"
    "    atomic_fetch_add_explicit(&n[0], 1u, memory_order_relaxed);\n"
    "    if (before(c) != pack_rgb9e5(c)) atomic_fetch_add_explicit(&n[1], 1u, memory_order_relaxed);\n"
    "    if (any(as_type<uint3>(unpack_before(word)) != as_type<uint3>(unpack_rgb9e5(word)))) atomic_fetch_add_explicit(&n[2], 1u, memory_order_relaxed);\n"
    "}\n";
int main(void)
{
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { puts("rgb9e5-pack: SKIP the graphics chip (no Metal device)"); return 0; }
        NSString *text = [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\n%s%s%s", PACK_RGB9E5_SOURCE, UNPACK_RGB9E5_SOURCE, KERNEL];
        NSError *e = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:text options:nil error:&e];
        id<MTLFunction> f = [lib newFunctionWithName:@"compare"];
        id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) { printf("rgb9e5-pack: %s\n", e.localizedDescription.UTF8String ?: "no program"); return 1; }
        id<MTLBuffer> n = [device newBufferWithLength:12 options:MTLResourceStorageModeShared];
        memset(n.contents, 0, 12);
        id<MTLCommandBuffer> cb = [[device newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
        [c setComputePipelineState:p];
        [c setBuffer:n offset:0 atIndex:0];
        [c dispatchThreadgroups:MTLSizeMake((1u << 21) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [c endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { printf("rgb9e5-pack: %s\n", cb.error.localizedDescription.UTF8String ?: "the chip did not finish"); return 1; }
        const uint32_t *r = n.contents;
        printf("rgb9e5-pack: %s: %u values, %u packed and %u unpacked otherwise than before\n", device.name.UTF8String, r[0], r[1], r[2]);
        return r[0] != 1u << 21 || r[1] || r[2];
    }
}
M
clang -I. -fobjc-arc -Wall -Werror -framework Foundation -framework Metal -o "$tmp/gpu" "$tmp/gpu.m"
"$tmp/gpu"
