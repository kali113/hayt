#!/bin/sh
# Indirect draws from indirect command buffers (bridge/metal/icb-draws.h) against the loop that draws one record at a
# time, through the bridge's own command stream, on the Metal 4 command path and on the Metal 3 one. Sparse, dense and
# empty record lists with a GPU count, plain, indexed (16 and 32 bit, a negative base vertex, an odd first index)
# and mesh draws blend over each other, so a missing, doubled or reordered draw changes the picture. The pictures and
# the counts of shaded pixels must be the same with HAYT_METAL_ICB_DRAWS=0 and =all, and the counts must be right.
# Needs Apple family 9 or newer (M3 on); skips on anything else.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-icb-draws.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

if [ "$(uname)" != Darwin ]; then
    echo "icb-draws: no macOS; skipping"
    exit 0
fi
DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi

{
    cat <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef uint64_t u64;
OBJC
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT"/bridge/metal/heap-pools.h
    sed -nE 's/^    (K_BARRIER|K_COPY|K_PASS|K_END_PASS|K_RENDER_PIPELINE|K_VIEWPORTS|K_SCISSORS|K_ARGS|K_DRAW|K_DOWNLOAD|K_INDIRECT) = ([0-9]+),.*/enum { \1 = \2 };/p' \
        "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'OBJC'
enum { SIDE = 64, LISTS = 12, MOST = 1000, RECORD = 32, BYTES = MOST * RECORD, INDICES = 12000 };
static NSString *const SOURCE = @"#include <metal_stdlib>\nusing namespace metal;\n"
"struct Args { device atomic_uint *shaded; uint list, pad; };\n"
"struct Out { float4 at [[position]]; float4 color [[flat]]; };\n"
"static float4 place(uint cell, uint corner) {\n"
"    const float2 q[6] = { {0, 0}, {1, 0}, {0, 1}, {0, 1}, {1, 0}, {1, 1} };\n"
"    float2 p = (float2(cell % 16, cell / 16 % 16) + q[corner]) / 8 - 1;\n"
"    return float4(p, 0, 1);\n"
"}\n"
"static float4 tint(uint n) { n *= 2654435761u; return float4(n >> 24, n >> 16 & 255, n >> 8 & 255, 128) / 255; }\n"
"vertex Out v(constant Args &a [[buffer(2)]], uint i [[vertex_id]], uint n [[instance_id]]) {\n"
"    return { place(n, i % 6), tint(i / 6 + 4096 * n + 1048576 * a.list) };\n"
"}\n"
"fragment float4 f(constant Args &a [[buffer(2)]], Out in [[stage_in]]) {\n"
"    atomic_fetch_add_explicit(a.shaded + a.list, 1, memory_order_relaxed);\n"
"    return in.color;\n"
"}\n"
"using Cell = mesh<Out, void, 6, 2, topology::triangle>;\n"
"[[mesh, max_total_threads_per_mesh_threadgroup(1)]] void m(Cell c, constant Args &a [[buffer(2)]], uint3 g [[threadgroup_position_in_grid]]) {\n"
"    c.set_primitive_count(2);\n"
"    for (uint i = 0; i < 6; i++) { c.set_vertex(i, { place(g.x, i), tint(g.x + 1048576 * a.list) }); c.set_index(i, i); }\n"
"}\n";
struct args { u64 shaded; uint32_t list, pad; };
static uint32_t (**calls)(void *);
static u64 stream[1 << 13], words;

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
static struct new_buffer_args buffer(u64 len)
{
    struct new_buffer_args b = { .len = len };
    if (calls[16](&b) || !b.ok) { fprintf(stderr, "no buffer\n"); exit(3); }
    memset((void *)(uintptr_t)b.cpu, 0, len);
    return b;
}
static uint32_t roll(uint32_t n)
{
    static u64 s = 88172645463325252ull;
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return (uint32_t)((s >> 11) % n);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple9]) {
            puts("icb-draws: needs Apple family 9 or newer; skipping");
            return 77;
        }
        void *lib = argc == 3 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        if (!calls) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        _Atomic u64 done = 0, errors = 0, gpu_ns = 0;
        struct init_args init = { .abi = ABI, .completion = (u64)(uintptr_t)&done, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        if (calls[0](&init) || !init.ok) { fprintf(stderr, "bridge init failed: %s\n", init.err); return 2; }

        // Pipelines already in the form indirect command buffers need, so that the first submission uses them.
        NSError *err = nil;
        id<MTLLibrary> sl = [dev newLibraryWithSource:SOURCE options:nil error:&err];
        if (!sl) { NSLog(@"%@", err); return 2; }
        void (^blend)(MTLRenderPipelineColorAttachmentDescriptor *) = ^(MTLRenderPipelineColorAttachmentDescriptor *c) {
            c.pixelFormat = MTLPixelFormatRGBA8Unorm;
            c.blendingEnabled = YES;
            c.sourceRGBBlendFactor = c.sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
            c.destinationRGBBlendFactor = c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        };
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [sl newFunctionWithName:@"v"];
        pd.fragmentFunction = [sl newFunctionWithName:@"f"];
        pd.supportIndirectCommandBuffers = YES;
        blend(pd.colorAttachments[0]);
        MTLMeshRenderPipelineDescriptor *md = [MTLMeshRenderPipelineDescriptor new];
        md.meshFunction = [sl newFunctionWithName:@"m"];
        md.fragmentFunction = pd.fragmentFunction;
        md.maxTotalThreadsPerMeshThreadgroup = 1;
        md.supportIndirectCommandBuffers = YES;
        blend(md.colorAttachments[0]);
        id<MTLRenderPipelineState> plain = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        id<MTLRenderPipelineState> mesh = plain ? [dev newRenderPipelineStateWithMeshDescriptor:md options:MTLPipelineOptionNone reflection:nil error:&err] : nil;
        if (!plain || !mesh) { NSLog(@"%@", err); return 2; }

        // The records and counts reach the buffers the draws read by a copy on the GPU, just before the first pass.
        const struct new_buffer_args made = buffer(LISTS * BYTES + LISTS * 4), read = buffer(LISTS * BYTES + LISTS * 4);
        const struct new_buffer_args narrow = buffer(INDICES * 2), wide = buffer(INDICES * 4), shaded = buffer(LISTS * 4 + 4), out = buffer(SIDE * SIDE * 4);
        for (uint32_t i = 1; i < INDICES; i++) {
            const uint32_t v = 600 + (i - 1);
            ((uint16_t *)(uintptr_t)narrow.cpu)[i] = (uint16_t)v;
            ((uint32_t *)(uintptr_t)wide.cpu)[i] = v;
        }
        struct texture_args color = { .type = 2, .format = 70, .width = SIDE, .height = SIDE, .depth = 1, .layers = 1, .levels = 1, .samples = 1, .usage = 5, .storage = 2 };
        if (calls[9](&color) || !color.ok) return 2;

        static const struct { uint32_t kind, wide, records, count, one_in; } lists[LISTS] = {
            { 0, 0, 300, 200, 8 }, { 1, 0, 1000, 700, 16 }, { 3, 0, 200, 150, 8 }, { 1, 1, 130, 130, 4 },
            { 0, 0, 64, 64, 1 }, { 3, 0, 65, 65, 1 }, { 1, 1, 256, 256, 0 }, { 1, 0, 20, 0, 1 },
            { 3, 0, 1000, 999, 32 }, { 0, 0, 1, 1, 1 }, { 1, 0, 63, 2000, 2 }, { 3, 0, 100, 100, 0 },
        };
        uint32_t *counts = (uint32_t *)(uintptr_t)(made.cpu + LISTS * BYTES), want[LISTS] = { 0 };
        for (int l = 0; l < LISTS; l++) {
            counts[l] = lists[l].count;
            for (uint32_t r = 0; r < lists[l].records; r++) {
                uint32_t *d = (uint32_t *)(uintptr_t)(made.cpu + (u64)l * BYTES + r * RECORD);
                const int live = lists[l].one_in && roll(lists[l].one_in) == 0;
                if (lists[l].kind == 3) {
                    d[0] = 1 + roll(5); d[1] = d[2] = 1;
                    if (!live) d[roll(3)] = 0;
                    else if (r < lists[l].count) want[l] += d[0] * 16;
                    continue;
                }
                d[0] = 6 * (1 + roll(2)); d[1] = 1 + roll(2);
                if (!live) d[roll(2)] = 0;
                else if (r < lists[l].count) want[l] += d[0] / 6 * d[1] * 16;
                d[2] = 6 * roll(1000) + lists[l].kind; // indexed: an odd first index
                if (lists[l].kind == 0) d[3] = roll(200);
                else { d[3] = (uint32_t)-600; d[4] = roll(200); }
            }
        }
        put(K_COPY, (u64[]){ made.handle, 0, read.handle, 0, LISTS * BYTES + LISTS * 4 }, 5);
        put(K_BARRIER, NULL, 0);
        static struct args a[LISTS + 1];
        for (int half = 0; half < 2; half++) {
            u64 o[52] = { 0 };
            o[0] = color.handle; o[2] = half ? 0 : 1; o[4] = pair(0, 1);
            o[48] = SIDE; o[49] = SIDE; o[50] = 1; o[51] = 1;
            put(K_PASS, o, 52);
            put(K_VIEWPORTS, (u64[]){ 1, pair(0, 0), pair(SIDE, SIDE), pair(0, 1) }, 4);
            put(K_SCISSORS, (u64[]){ 1, 0, SIDE | (u64)SIDE << 32 }, 3);
            for (int l = half * LISTS / 2; l < (half + 1) * LISTS / 2; l++) {
                const int m = lists[l].kind == 3;
                const struct new_buffer_args *ib = lists[l].wide ? &wide : &narrow;
                a[l] = (struct args){ shaded.gpu, (uint32_t)l, 0 };
                put(K_RENDER_PIPELINE, (u64[]){ (u64)(uintptr_t)(m ? (__bridge void *)mesh : (__bridge void *)plain), 0 }, 2);
                put(K_ARGS, (u64[]){ m ? 2 : 0, (u64)(uintptr_t)&a[l], sizeof a[l], 0, 0 }, 5);
                put(K_ARGS, (u64[]){ 1, (u64)(uintptr_t)&a[l], sizeof a[l], 0, 0 }, 5);
                u64 d[16] = { lists[l].kind, read.handle, (u64)l * BYTES, RECORD, lists[l].records, read.handle, LISTS * BYTES + (u64)l * 4, 65535, 3 };
                if (m) d[8] = d[9] = d[10] = 1;
                else if (lists[l].kind == 1) { d[9] = lists[l].wide; d[10] = ib->handle; d[11] = 0; }
                put(K_INDIRECT, d, 16);
            }
            // An ordinary draw behind them: it runs with the state they left.
            a[LISTS] = (struct args){ shaded.gpu, LISTS, 0 };
            put(K_RENDER_PIPELINE, (u64[]){ (u64)(uintptr_t)(__bridge void *)plain, 0 }, 2);
            put(K_ARGS, (u64[]){ 0, (u64)(uintptr_t)&a[LISTS], sizeof a[0], 0, 0 }, 5);
            put(K_ARGS, (u64[]){ 1, (u64)(uintptr_t)&a[LISTS], sizeof a[0], 0, 0 }, 5);
            put(K_DRAW, (u64[]){ 3, 0, 6, 3, 30 }, 5);
            put(K_END_PASS, NULL, 0);
        }
        put(K_DOWNLOAD, (u64[]){ color.handle, 0, 0, 0, 0, 0, SIDE, SIDE, 1, out.handle, 0, SIDE * 4, SIDE * SIDE * 4 }, 13);
        // The second submission takes the command buffers of the first again, and prints the counters of
        // HAYT_METAL_CPU_TIMES, which come every 5 s.
        for (int run = 0; run < 2; run++) {
            memset((void *)(uintptr_t)shaded.cpu, 0, LISTS * 4 + 4);
            struct submit_args s = { .stream = (u64)(uintptr_t)stream, .words = words };
            if (calls[7](&s) || !s.ok) { fprintf(stderr, "submit refused at word %llu\n", (unsigned long long)s.bad); return 3; }
            struct wait_args w = { .serial = s.serial, .timeout_ms = 20000 };
            if (calls[8](&w) || w.done < s.serial || errors) { fprintf(stderr, "the GPU did not finish\n"); return 3; }
            const uint32_t *got = (const uint32_t *)(uintptr_t)shaded.cpu;
            int wrong = got[LISTS] != 2 * 3 * 16;
            for (int l = 0; l < LISTS; l++) {
                if (got[l] == want[l]) continue;
                fprintf(stderr, "list %d (kind %u, %u records): %u pixels, wanted %u\n", l, lists[l].kind, lists[l].records, got[l], want[l]);
                wrong = 1;
            }
            if (wrong) return 4;
            if (!run) usleep(5200000);
        }
        FILE *f = fopen(argv[2], "wb");
        if (!f || fwrite((const void *)(uintptr_t)out.cpu, 1, SIDE * SIDE * 4, f) != SIDE * SIDE * 4 || fclose(f)) return 2;
        return 0;
    }
}
OBJC
} > "$TMP/test.m"

clang -fobjc-arc -O2 -Wall -Wextra -mmacosx-version-min=15.0 -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"
for path in 1 0; do
    for icb in 0 all; do
        rc=0
        # Metal's own validation layer is on: it refuses a command buffer or a pipeline of the wrong kind.
        MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-1}" HAYT_METAL4_CMD=$path HAYT_METAL_ICB_DRAWS=$icb HAYT_METAL_CPU_TIMES=1 \
            HAYT_METAL_NO_CACHE=1 "$TMP/test" "$DYLIB" "$TMP/$icb.rgba" > "$TMP/log" 2>&1 || rc=$?
        if [ "$rc" = 77 ]; then cat "$TMP/log"; exit 0; fi
        if [ "$rc" != 0 ]; then
            cat "$TMP/log" >&2
            echo "icb-draws: failed with HAYT_METAL4_CMD=$path HAYT_METAL_ICB_DRAWS=$icb" >&2
            exit 1
        fi
        if [ "$icb" = all ] && [ "${MTL_SHADER_VALIDATION:-0}" != 0 ]; then
            # The bridge draws with the loop there (icb-pipelines.h says why).
            if grep -q 'indirect command buffers (5 s' "$TMP/log"; then
                echo "icb-draws: indirect command buffers ran under shader validation" >&2
                exit 1
            fi
            echo "icb-draws: not checked under shader validation: draws from indirect command buffers (the bridge keeps the loop there)"
        elif [ "$icb" = all ]; then
            grep 'indirect command buffers (5 s' "$TMP/log" || { cat "$TMP/log" >&2; echo "icb-draws: nothing ran from an indirect command buffer" >&2; exit 1; }
        elif grep -q 'indirect command buffers (5 s' "$TMP/log"; then
            echo "icb-draws: HAYT_METAL_ICB_DRAWS=0 did not switch them off" >&2
            exit 1
        fi
    done
    cmp "$TMP/0.rgba" "$TMP/all.rgba" || { echo "icb-draws: the pictures differ (HAYT_METAL4_CMD=$path)" >&2; exit 1; }
    echo "icb-draws: HAYT_METAL4_CMD=$path: the same picture and counts with HAYT_METAL_ICB_DRAWS=0 and =all"
done
echo "icb-draws: PASS"
