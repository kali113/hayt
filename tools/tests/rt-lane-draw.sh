#!/bin/sh
# A draw whose shader traces, in the submission that builds the structure it traces, with structure work running
# beside the stream (HAYT_MTL4_RT_LANE): the render pass has to wait for the builds (K_RT_JOIN inside the pass).
# Each round moves a million-triangle wall, rebuilds it and the top level in the lane, and reads what a ray from
# every pixel hits: the new distance, never an older one. Skips without ray tracing or Metal 4.
# RT_LANE_DRAW_ARGS: rounds triangles join(1|0) lane(1|0).
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-rt-lane-draw.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

if [ "$(uname)" != Darwin ]; then
    echo "rt-lane-draw: no macOS; skipping"
    exit 0
fi
DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    HAYT_BRIDGE_ARCH=arm64 sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none >/dev/null
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi

{
    cat <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t u64;
OBJC
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p; /^struct structure_args /p; /^struct rt_desc /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT"/bridge/metal/heap-pools.h
    sed -nE 's/^    (K_BARRIER|K_PASS|K_END_PASS|K_RENDER_PIPELINE|K_VIEWPORTS|K_SCISSORS|K_DRAW|K_ARGS|K_DOWNLOAD|K_BUILD_BOTTOM|K_BUILD_TOP|K_RT_LANE|K_RT_JOIN) = ([0-9]+),.*/enum { \1 = \2 };/p' \
        "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'OBJC'
enum { SIDE = 64 };
static u64 stream[1 << 10], words;
static uint32_t (**calls)(void *);

static u64 pair(float a, float b)
{
    uint32_t x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    return x | (u64)y << 32;
}
static void put(u64 kind, const u64 *o, u64 n)
{
    stream[words++] = kind | (n + 1) << 16;
    for (u64 i = 0; i < n; i++) stream[words++] = o[i];
}
static u64 buffer(u64 len, void **cpu)
{
    struct new_buffer_args a = { .len = len };
    if (calls[16](&a) || !a.ok) exit(8);
    *cpu = (void *)(uintptr_t)a.cpu;
    return a.handle;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc != 6) return 2;
        const int rounds = atoi(argv[2]), tris = atoi(argv[3]), join = atoi(argv[4]), lane = atoi(argv[5]);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || !dev.supportsRaytracing) { puts("rt-lane-draw: no ray tracing; skipping"); return 0; }
        if (@available(macOS 26.0, *)) {
            if (![dev supportsFamily:(MTLGPUFamily)5002]) { puts("rt-lane-draw: no Metal 4; skipping"); return 0; }
        } else { puts("rt-lane-draw: macOS 26 needed; skipping"); return 0; }
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        if (!calls) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        static _Atomic u64 done, errors, gpu_ns;
        struct init_args init = { .abi = ABI, .completion = (u64)(uintptr_t)&done, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        if (calls[0](&init) || !init.ok) { fprintf(stderr, "bridge init failed: %s\n", init.err); return 2; }

        NSError *err = nil;
        id<MTLLibrary> sl = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nusing namespace metal::raytracing;\n"
            "vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }\n"
            "struct A { instance_acceleration_structure s; };\n"
            "fragment float f(float4 p [[position]], constant A &a [[buffer(2)]]) {\n"
            "    ray r(float3(p.x / 64, p.y / 64, 0), float3(0, 0, 1), 0, 1000);\n"
            "    intersector<instancing, triangle_data> i;\n"
            "    auto h = i.intersect(r, a.s, 0xff);\n"
            "    return h.type == intersection_type::none ? -1.0f : h.distance;\n"
            "}\n" options:nil error:&err];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [sl newFunctionWithName:@"v"];
        pd.fragmentFunction = [sl newFunctionWithName:@"f"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Float;
        id<MTLRenderPipelineState> trace = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!trace) { NSLog(@"%@", err); return 2; }
        const u64 p_trace = (u64)(uintptr_t)(__bridge_retained void *)trace;

        struct texture_args color = { .type = 2, .format = 55, .width = SIDE, .height = SIDE, .depth = 1, .layers = 1, .levels = 1, .samples = 1, .usage = 5, .storage = 2 };
        if (calls[9](&color) || !color.ok) return 2;
        void *out_cpu, *vb_cpu, *inst_cpu, *count_cpu;
        const u64 out = buffer(256 * SIDE, &out_cpu), vb = buffer(36ull * tris, &vb_cpu), inst = buffer(72, &inst_cpu), count = buffer(16, &count_cpu);

        // A wall over the unit square of `tris` triangles, two a cell.
        const int cells = (int)ceil(sqrt(tris / 2.0));
        float *v = vb_cpu;
        for (int t = 0; t < tris; t++) {
            const int c = t / 2;
            const float x0 = (float)(c % cells) / cells, y0 = (float)(c / cells) / cells, d = 1.0f / cells;
            const float a[9] = { x0, y0, 1, x0 + d, y0, 1, x0, y0 + d, 1 }, b[9] = { x0 + d, y0, 1, x0 + d, y0 + d, 1, x0, y0 + d, 1 };
            memcpy(v + 9 * t, t & 1 ? b : a, 36);
        }
        u64 g[13] = { vb, 0, 12, 30, 0, 0, 0, (u64)tris, 1, 0, 0, 36ull * tris, 0 };
        struct rt_desc rds[2] = { { .top = 0, .count = 1, .geometries = (u64)(uintptr_t)g }, { .top = 1, .count = 1 } };
        struct structure_args sz = { .op = 0, .count = 2, .descs = (u64)(uintptr_t)rds };
        if (calls[22](&sz) || !sz.ok) return 9;
        struct structure_args bottom = { .op = 1, .size = rds[0].size }, top = { .op = 1, .size = rds[1].size };
        if (calls[22](&bottom) || !bottom.ok || calls[22](&top) || !top.ok) return 10;
        uint32_t *r = inst_cpu;
        memset(r, 0, 72);
        r[0] = r[5] = r[10] = 0x3f800000u;
        r[13] = 0xff;
        memcpy(r + 16, &bottom.resource_id, 8);
        *(uint32_t *)count_cpu = 1;

        int wrong_rounds = 0;
        for (int n = 0; n < rounds; n++) {
            const float z = 1.0f + (float)(n % 7);
            for (int i = 0; i < 3 * tris; i++) v[3 * i + 2] = z;
            words = 0;
            u64 part[32], np = 0;
            u64 bb[5 + 13] = { bottom.handle, 0, rds[0].scratch, 1, 0 };
            memcpy(bb + 5, g, sizeof(g));
            part[np++] = K_BUILD_BOTTOM | (u64)(1 + 5 + 13) << 16;
            memcpy(part + np, bb, sizeof(bb)); np += 5 + 13;
            u64 bt[8] = { top.handle, 0, rds[1].scratch, inst, 0, count, 0, 1 };
            part[np++] = K_BUILD_TOP | (u64)(1 + 8) << 16;
            memcpy(part + np, bt, sizeof(bt)); np += 8;
            if (lane) put(K_RT_LANE, (u64[]){ np }, 1);
            memcpy(stream + words, part, np * 8); words += np;
            put(K_BARRIER, NULL, 0);
            u64 o[52] = { 0 };
            o[0] = color.handle; o[2] = 1; o[4] = pair(0, 1); o[48] = SIDE; o[49] = SIDE; o[50] = 1; o[51] = 1;
            put(K_PASS, o, 52);
            put(K_VIEWPORTS, (u64[]){ 1, pair(0, 0), pair(SIDE, SIDE), pair(0, 1) }, 4);
            put(K_SCISSORS, (u64[]){ 1, 0, SIDE | (u64)SIDE << 32 }, 3);
            put(K_RENDER_PIPELINE, (u64[]){ p_trace, 0 }, 2);
            if (join) put(K_RT_JOIN, NULL, 0);
            u64 args[1] = { top.resource_id };
            put(K_ARGS, (u64[]){ 1, (u64)(uintptr_t)args, 8, 0, 0 }, 5);
            put(K_DRAW, (u64[]){ 3, 0, 3, 1, 0 }, 5);
            put(K_END_PASS, NULL, 0);
            put(K_DOWNLOAD, (u64[]){ color.handle, 0, 0, 0, 0, 0, SIDE, SIDE, 1, out, 0, 256, 256 * SIDE }, 13);
            struct submit_args s = { .stream = (u64)(uintptr_t)stream, .words = words };
            if (calls[7](&s) || !s.ok) { fprintf(stderr, "submit refused at word %llu\n", (unsigned long long)s.bad); return 3; }
            struct wait_args w = { .serial = s.serial, .timeout_ms = 20000 };
            if (calls[8](&w) || w.done < s.serial || errors) { fprintf(stderr, "the GPU did not finish\n"); return 3; }
            const float *px = out_cpu;
            int wrong = 0;
            for (int k = 0; k < SIDE * SIDE; k++) wrong += fabsf(px[(k / SIDE) * 64 + k % SIDE] - z) > 0.01f;
            if (wrong) { if (++wrong_rounds <= 3) printf("round %d: %d pixels wrong, first reads %g, wanted %g\n", n, wrong, px[0], z); }
        }
        printf("rt-lane-draw: %d of %d rounds wrong (join %d, lane %d, %d triangles, %.1f ms of GPU a round)\n", wrong_rounds, rounds, join, lane, tris, (double)gpu_ns / 1e6 / rounds);
        return wrong_rounds ? 4 : 0;
    }
}
OBJC
} > "$TMP/test.m"

clang -fobjc-arc -O2 -Wall -Wextra -Wno-unused-parameter -mmacosx-version-min=15.0 -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"
run() { HAYT_METAL4_CMD=1 HAYT_MTL4_RT_LANE=$4 HAYT_METAL_NO_CACHE=1 "$TMP/test" "$DYLIB" "$@"; }
if [ -n "${RT_LANE_DRAW_ARGS:-}" ]; then
    # shellcheck disable=SC2086
    run $RT_LANE_DRAW_ARGS
else
    run 100 300000 1 1
fi
