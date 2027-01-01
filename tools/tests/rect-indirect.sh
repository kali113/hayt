#!/bin/sh
# An indirect rectangle list of several records (bridge/metal: K_EXPAND_RECTS_INDIRECT), through the bridge's own
# command stream, on the Metal 4 command path and on the Metal 3 one: each record's rectangles are expanded, each
# into its own run, and drawn. Record 0 draws the top left quarter, record 1 the bottom right one, plain and through
# 16-bit indices. Skips without an Apple Silicon Metal device.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-rect-indirect.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

if [ "$(uname)" != Darwin ]; then
    echo "rect-indirect: no macOS; skipping"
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
typedef uint64_t u64;
OBJC
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT"/bridge/metal/heap-pools.h
    sed -nE 's/^    (K_PASS|K_END_PASS|K_RENDER_PIPELINE|K_VIEWPORTS|K_INDIRECT|K_EXPAND_RECTS_INDIRECT|K_DOWNLOAD) = ([0-9]+),.*/enum { \1 = \2 };/p' \
        "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'OBJC'
enum { SIDE = 16, RECORDS = 2 };
static u64 stream[256], words;
static uint32_t (**calls)(void *);
static void put(u64 kind, const u64 *o, u64 n)
{
    stream[words++] = kind | (n + 1) << 16;
    for (u64 i = 0; i < n; i++) stream[words++] = o[i];
}
static u64 pair(float a, float b)
{
    uint32_t x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    return x | (u64)y << 32;
}
static struct new_buffer_args buffer(void)
{
    struct new_buffer_args b = { .len = 65536 };
    if (calls[16](&b) || !b.ok) exit(2);
    memset((void *)(uintptr_t)b.cpu, 0, 65536);
    return b;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7]) {
            puts("rect-indirect: no Apple Silicon Metal device; skipping");
            return 0;
        }
        void *lib = argc == 2 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        if (!calls) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        _Atomic u64 done = 0, errors = 0, gpu_ns = 0;
        struct init_args init = { .abi = ABI, .completion = (u64)(uintptr_t)&done, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        if (calls[0](&init) || !init.ok) { fprintf(stderr, "bridge init failed: %s\n", init.err); return 2; }
        NSError *err = nil;
        id<MTLLibrary> sl = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "vertex float4 v(const device float2 *at [[buffer(6)]], uint i [[vertex_id]]) { return float4(at[i], 0, 1); }\n"
            "fragment float4 f() { return float4(1); }\n" options:nil error:&err];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [sl newFunctionWithName:@"v"];
        pd.fragmentFunction = [sl newFunctionWithName:@"f"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> white = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!white) { NSLog(@"%@", err); return 2; }
        const u64 pipe = (u64)(uintptr_t)(__bridge_retained void *)white;
        struct new_buffer_args data = buffer(), out = buffer();
        uint8_t *bytes = (uint8_t *)(uintptr_t)data.cpu;
        // At 1024: two rectangles, three corners each. At 2048: their indices.
        const float corners[12] = { -1, 1, 0, 1, -1, 0, /* */ 0, 0, 1, 0, 0, -1 };
        memcpy(bytes + 1024, corners, sizeof corners);
        memcpy(bytes + 2048, (const uint16_t[]){ 0, 1, 2, 3, 4, 5 }, 12);
        int wrong = 0;
        for (int indexed = 0; indexed < 2; indexed++) {
            uint32_t *record = (uint32_t *)bytes;
            for (int r = 0; r < RECORDS; r++, record += 5)
                memcpy(record, (const uint32_t[]){ 3, 1, 3 * r, 0, 0 }, 20);
            struct texture_args t = { .type = 2, .format = 70, .width = SIDE, .height = SIDE, .depth = 1, .layers = 1,
                                      .levels = 1, .samples = 1, .usage = 5, .storage = 2 };
            if (calls[9](&t) || !t.ok) return 2;
            words = 0;
            u64 o[52] = { 0 };
            o[0] = t.handle; o[2] = 1; o[48] = SIDE; o[49] = SIDE; o[50] = 1; o[51] = 1;
            put(K_PASS, o, 52);
            put(K_RENDER_PIPELINE, (u64[]){ pipe, 0 }, 2);
            put(K_VIEWPORTS, (u64[]){ 1, pair(0, 0), pair(SIDE, SIDE), pair(0, 1) }, 4);
            // Vertex slot 0, stride 8, 6 vertices; one rectangle a record at most; one element, two floats at 0.
            put(K_EXPAND_RECTS_INDIRECT, (u64[]){ indexed ? 1ull << 33 : 0, data.handle, 1024, 8 | 6ull << 32,
                                                  1 | (u64)RECORDS << 32, 1, indexed ? data.handle : 0,
                                                  indexed ? 2048 : 0, 2ull << 40 }, 9);
            put(K_INDIRECT, (u64[]){ indexed, data.handle, 0, 20, RECORDS, 0, 0, 1 << 20, 3, 0,
                                     indexed ? data.handle : 0, indexed ? 2048 : 0, 0, 0, 0, 0 }, 16);
            put(K_END_PASS, NULL, 0);
            put(K_DOWNLOAD, (u64[]){ t.handle, 0, 0, 0, 0, 0, SIDE, SIDE, 1, out.handle, 0, 64, 64 * SIDE }, 13);
            struct submit_args s = { .stream = (u64)(uintptr_t)stream, .words = words };
            if (calls[7](&s) || !s.ok) { fprintf(stderr, "submit refused at word %llu\n", (unsigned long long)s.bad); return 3; }
            struct wait_args w = { .serial = s.serial, .timeout_ms = 20000 };
            if (calls[8](&w) || w.done < s.serial || errors) { fprintf(stderr, "the GPU did not finish\n"); return 3; }
            int missing = 0, extra = 0;
            for (int y = 0; y < SIDE; y++)
                for (int x = 0; x < SIDE; x++) {
                    const int want = (x < SIDE / 2) == (y < SIDE / 2);
                    const int drawn = ((const uint32_t *)(uintptr_t)out.cpu)[y * 16 + x] != 0;
                    missing += want && !drawn;
                    extra += drawn && !want;
                }
            if (missing || extra) {
                fprintf(stderr, "%s: %d pixels missing, %d drawn outside\n", indexed ? "indexed" : "plain", missing, extra);
                wrong = 1;
            }
        }
        if (wrong) return 4;
        puts("rect-indirect: PASS");
        return 0;
    }
}
OBJC
} > "$TMP/test.m"

clang -fobjc-arc -O2 -Wall -mmacosx-version-min=15.0 -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"
for path in 1 0; do
    echo "rect-indirect: HAYT_METAL4_CMD=$path"
    HAYT_METAL4_CMD=$path HAYT_METAL_NO_CACHE=1 "$TMP/test" "$DYLIB"
done
