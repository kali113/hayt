#!/bin/sh
# Occlusion queries around render passes the bridge may make one of, around a barrier that splits
# a pass, an index queried twice, and a resolve into a buffer a fill before it writes.
# Each result is the count of the last begin and end for its index, as D3D12 has it. Through the
# bridge's command stream, on both queues.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-query-passes.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi

{
    cat <<'HDR'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT/bridge/metal/heap-pools.h"
    sed -nE 's/^    (K_BARRIER|K_FILL|K_QUERY_RESOLVE|K_PASS|K_END_PASS|K_RENDER_PIPELINE|K_VIEWPORTS|K_SCISSORS|K_DRAW|K_QUERY_BEGIN|K_QUERY_END) = ([0-9]+),.*/enum { \1 = \2 };/p' \
        "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'OBJC'
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "query-passes: line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

enum { W = 64, ROUNDS = 100, BIG = 32 << 20 };
static uint32_t (**calls)(void *);
static u64 stream[1024], words, target, pso, heap;

static void put(u64 kind, const u64 *ops, u64 n) {
    stream[words++] = kind | ((n + 1) << 16);
    for (u64 i = 0; i < n; i++) stream[words++] = ops[i];
}
static u64 f2(float a, float b) { uint32_t x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); return (u64)x | (u64)y << 32; }

static void pass(int load) {
    u64 o[52] = { 0 };
    o[0] = target; o[2] = (u64)load; o[48] = W; o[49] = W; o[50] = 1; o[51] = 1;
    put(K_PASS, o, 52);
    put(K_RENDER_PIPELINE, (u64[]){ pso, 0 }, 2);
    put(K_VIEWPORTS, (u64[]){ 1, f2(0, 0), f2(W, W), f2(0, 1) }, 4);
}
// One triangle over a square of `side` pixels, in query `index` (-1: in none).
static void draw(int index, unsigned side) {
    put(K_SCISSORS, (u64[]){ 1, 0, (u64)side | (u64)side << 32 }, 3);
    if (index >= 0) put(K_QUERY_BEGIN, (u64[]){ heap, (u64)index }, 2);
    put(K_DRAW, (u64[]){ 3, 0, 3, 1, 0 }, 5);
    if (index >= 0) put(K_QUERY_END, (u64[]){ heap, (u64)index }, 2);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d || ![d supportsFamily:MTLGPUFamilyApple7]) { puts("query-passes: no Apple GPU; skipping"); return 0; }
        CHECK(argc == 2);
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        CHECK(calls);
        _Atomic u64 completion = 0, errors = 0, gpu_ns = 0;
        struct init_args ia = { .abi = ABI, .completion = (u64)(uintptr_t)&completion, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        CHECK(!calls[0](&ia) && ia.ok);
        NSError *e = nil;
        id<MTLLibrary> l = [d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }\n"
            "fragment float4 f() { return 1; }\n" options:nil error:&e];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [l newFunctionWithName:@"v"];
        pd.fragmentFunction = [l newFunctionWithName:@"f"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> rps = [d newRenderPipelineStateWithDescriptor:pd error:&e];
        CHECK(rps);
        pso = (u64)(uintptr_t)(__bridge void *)rps;
        struct texture_args t = { .type = 2, .format = 70, .width = W, .height = W, .depth = 1, .layers = 1, .levels = 1, .samples = 1, .usage = 5, .storage = 2 };
        CHECK(!calls[9](&t) && t.ok);
        target = t.handle;
        struct new_buffer_args h = { .len = 256 };
        CHECK(!calls[16](&h) && h.ok);
        heap = h.handle;
        u64 *count = (u64 *)(uintptr_t)h.cpu;
        struct new_buffer_args big = { .len = BIG };
        CHECK(!calls[16](&big) && big.ok);
        const u64 *resolved = (const u64 *)(uintptr_t)(big.cpu + BIG - 8);

        static const char *const what[7] = { "the second of two passes", "an index in two passes", "an index twice in one pass", "the first of two passes",
                                            "a query across a barrier", "a query after a barrier", "a resolve after a fill" };
        const u64 want[7] = { W * W, 16 * 16, 16 * 16, W * W, 2 * W * W, W * W, W * W };
        unsigned wrong[7] = { 0 };
        u64 got[7] = { 0 };
        for (int r = 0; r < ROUNDS; r++) {
            memset(count, 0xee, 256);
            words = 0;
            // A pass alone, then one that loads the same target: one encoder on the Metal 4 queue.
            pass(1); draw(-1, W); put(K_END_PASS, NULL, 0);
            pass(0); draw(0, W); put(K_END_PASS, NULL, 0);
            pass(1); draw(1, W); put(K_END_PASS, NULL, 0);
            pass(0); draw(1, 16); put(K_END_PASS, NULL, 0);
            pass(1); draw(2, W); draw(2, 16); put(K_END_PASS, NULL, 0);
            pass(1); draw(3, W); put(K_END_PASS, NULL, 0);
            pass(0); draw(-1, W); put(K_END_PASS, NULL, 0);
            // A barrier between draws of a pass: it is split in two there.
            pass(1); put(K_SCISSORS, (u64[]){ 1, 0, (u64)W | (u64)W << 32 }, 3);
            put(K_QUERY_BEGIN, (u64[]){ heap, 4 }, 2);
            put(K_DRAW, (u64[]){ 3, 0, 3, 1, 0 }, 5);
            put(K_BARRIER, (u64[]){ 8 | 128 | 256 }, 1);
            put(K_DRAW, (u64[]){ 3, 0, 3, 1, 0 }, 5);
            put(K_QUERY_END, (u64[]){ heap, 4 }, 2);
            put(K_END_PASS, NULL, 0);
            pass(1); draw(-1, W); put(K_BARRIER, (u64[]){ 8 | 128 | 256 }, 1); draw(5, W); put(K_END_PASS, NULL, 0);
            // The whole buffer is filled, then the first query resolved to its end: D3D12 writes both to
            // a copy destination, in the order recorded.
            put(K_FILL, (u64[]){ big.handle, 0, BIG, 0x55 }, 4);
            put(K_QUERY_RESOLVE, (u64[]){ heap, 0, 0, 1, big.handle, BIG - 8 }, 6);
            struct submit_args a = { .stream = (u64)(uintptr_t)stream, .words = words };
            CHECK(!calls[7](&a) && a.ok);
            struct wait_args w = { .serial = a.serial, .timeout_ms = 20000 };
            CHECK(!calls[8](&w) && w.done >= a.serial);
            for (int i = 0; i < 7; i++) {
                const u64 value = i < 6 ? count[i] : *resolved;
                if (value != want[i]) { wrong[i]++; got[i] = value; }
            }
        }
        CHECK(!atomic_load(&errors));
        int failed = 0;
        for (int i = 0; i < 7; i++)
            if (wrong[i]) { failed = 1; printf("query-passes: %s: wrong in %u of %d rounds (%llx, not %llu)\n", what[i], wrong[i], ROUNDS, got[i], want[i]); }
        puts(failed ? "query-passes: FAIL" : "query-passes: PASS");
        // The Metal 3 queue's command buffers hold no references: the objects stay until the process ends.
        exit(failed);
    }
}
OBJC
} > "$TMP/test.m"

/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -fobjc-arc -O2 -Wall -Wno-unused-function \
    -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"

status=0
for queue in 1 0; do
    echo "query-passes: HAYT_METAL4_CMD=$queue"
    HAYT_METAL4_CMD=$queue HAYT_MTL4_PASS_MERGE=1 HAYT_METAL_NO_CACHE=1 MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-0}" "$TMP/test" "$DYLIB" || status=1
done
exit $status
