#!/bin/sh
# The depth bounds test (bridge/metal/depth-bounds.h) through the bridge's own command stream, on the Metal 4 command
# path and on the Metal 3 one. A target whose depth is 0.25 on the left and 0.5 on the right is drawn over in strips,
# each with bounds of its own: bounds changed between draws, bounds nothing passes, off again, a second pass that
# begins with them off, and a pass split by a barrier, which has to keep them.
# On Apple family 7-9 or macOS 15 it checks instead that the same stream draws every strip whole, as before. Skips
# without an Apple Silicon Metal device (a virtual Mac's has none).
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-depth-bounds.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

if [ "$(uname)" != Darwin ]; then
    echo "depth-bounds: no macOS; skipping"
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
    sed -nE 's/^    (K_BARRIER|K_PASS|K_END_PASS|K_RENDER_PIPELINE|K_VIEWPORTS|K_SCISSORS|K_DRAW|K_DOWNLOAD|K_DEPTH_BOUNDS) = ([0-9]+),.*/enum { \1 = \2 };/p' \
        "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'OBJC'
enum { WIDE = 16, STRIP = 4, STRIPS = 11, HIGH = STRIP * STRIPS };
enum { NONE = 0, LEFT = 1, RIGHT = 2, BOTH = 3 };
static u64 stream[1 << 12], words;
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
static void pass(u64 color, u64 depth, u64 load)
{
    u64 o[52] = { 0 };
    o[0] = color; o[2] = load; o[4] = pair(0, 1);
    o[40] = depth; o[42] = load; o[43] = pair(0.5f, 0);
    o[48] = WIDE; o[49] = HIGH; o[50] = 1; o[51] = 1;
    put(K_PASS, o, 52);
}
static void end_pass(void) { put(K_END_PASS, NULL, 0); }
static void pipeline(u64 pipe, u64 depth) { put(K_RENDER_PIPELINE, (u64[]){ pipe, depth }, 2); }
static void bounds(float lo, float hi) { put(K_DEPTH_BOUNDS, (u64[]){ pair(lo, hi) }, 1); }
static void draw(uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
    put(K_SCISSORS, (u64[]){ 1, x | (u64)y << 32, w | (u64)h << 32 }, 3);
    put(K_DRAW, (u64[]){ 3, 0, 3, 1, 0 }, 5);
}
static void strip(uint32_t n) { draw(0, n * STRIP, WIDE, STRIP); }
static void viewport(void) { put(K_VIEWPORTS, (u64[]){ 1, pair(0, 0), pair(WIDE, HIGH), pair(0.25f, 1) }, 4); }

int main(int argc, char **argv)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7]) {
            puts("depth-bounds: no Apple Silicon Metal device; skipping");
            return 0;
        }
        int has = 0;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) has = [dev supportsFamily:(MTLGPUFamily)1010];
#endif
        void *lib = argc == 2 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        if (!calls) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        _Atomic u64 done = 0, errors = 0, gpu_ns = 0;
        struct init_args init = { .abi = ABI, .completion = (u64)(uintptr_t)&done, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        if (calls[0](&init) || !init.ok) { fprintf(stderr, "bridge init failed: %s\n", init.err); return 2; }

        NSError *err = nil;
        id<MTLLibrary> sl = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }\n"
            "fragment float4 f() { return float4(1, 0, 0, 1); }\n" options:nil error:&err];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [sl newFunctionWithName:@"v"];
        pd.fragmentFunction = [sl newFunctionWithName:@"f"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> red = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        pd.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
        id<MTLRenderPipelineState> dark = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!red || !dark) { NSLog(@"%@", err); return 2; }
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionAlways;
        id<MTLDepthStencilState> keep = [dev newDepthStencilStateWithDescriptor:dd];
        dd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> write = [dev newDepthStencilStateWithDescriptor:dd];
        // Handles hold their object (here to the end of the process), as the bridge's own do. The Metal 3 path's command
        // buffers retain nothing, and a wait returns once the GPU is done, which can be before the buffer has completed:
        // an object ARC releases at the end of main would then fail API validation.
        const u64 p_red = (u64)(uintptr_t)(__bridge_retained void *)red, p_dark = (u64)(uintptr_t)(__bridge_retained void *)dark;
        const u64 d_keep = (u64)(uintptr_t)(__bridge_retained void *)keep, d_write = (u64)(uintptr_t)(__bridge_retained void *)write;

        struct new_buffer_args out = { .len = 65536 };
        struct texture_args color = { .type = 2, .format = 70, .width = WIDE, .height = HIGH, .depth = 1, .layers = 1, .levels = 1, .samples = 1, .usage = 5, .storage = 2 };
        struct texture_args depth = color;
        depth.format = 252;
        if (calls[16](&out) || !out.ok || calls[9](&color) || !color.ok || calls[9](&depth) || !depth.ok) return 2;

        // Depth 0.5 by the clear, 0.25 on the left by a draw.
        int want[STRIPS];
        pass(color.handle, depth.handle, 1);
        viewport();
        pipeline(p_dark, d_write);
        draw(0, 0, WIDE / 2, HIGH);
        pipeline(p_red, d_keep);
        bounds(0.2f, 0.3f); strip(0); want[0] = LEFT;
        bounds(0.4f, 0.6f); strip(1); want[1] = RIGHT;
        bounds(0.5f, 0.5f); strip(2); want[2] = RIGHT; // both ends are inside
        bounds(1, 0); strip(3); want[3] = NONE;
        pipeline(p_red, 0); strip(4); want[4] = NONE;  // another depth state, the bounds unchanged
        bounds(0.2f, 0.3f); strip(5); want[5] = LEFT;
        bounds(0, 1); strip(6); want[6] = BOTH;
        bounds(0.9f, 1); strip(7); want[7] = NONE;
        end_pass();
        // A pass begins with the bounds off, also when it goes on in the last one's encoder.
        pass(color.handle, depth.handle, 0);
        viewport();
        pipeline(p_red, d_keep);
        strip(8); want[8] = BOTH;
        bounds(0.2f, 0.3f); strip(9); want[9] = LEFT;
        put(K_BARRIER, (u64[]){ 8 | 128 | 1 << 8 }, 1); // fragment after fragment: Metal 4 splits the pass here
        strip(10); want[10] = LEFT;
        end_pass();
        put(K_DOWNLOAD, (u64[]){ color.handle, 0, 0, 0, 0, 0, WIDE, HIGH, 1, out.handle, 0, 256, 256 * HIGH }, 13);

        struct submit_args s = { .stream = (u64)(uintptr_t)stream, .words = words };
        if (calls[7](&s) || !s.ok) { fprintf(stderr, "submit refused at word %llu\n", (unsigned long long)s.bad); return 3; }
        struct wait_args w = { .serial = s.serial, .timeout_ms = 20000 };
        if (calls[8](&w) || w.done < s.serial || errors) { fprintf(stderr, "the GPU did not finish\n"); return 3; }

        const uint8_t *px = (const uint8_t *)(uintptr_t)out.cpu;
        int wrong = 0;
        for (int y = 0; y < HIGH; y++) {
            for (int x = 0; x < WIDE; x++) {
                const int side = x < WIDE / 2 ? LEFT : RIGHT, drawn = px[y * 256 + x * 4] == 255;
                const int expect = !has || (want[y / STRIP] & side) != 0;
                if (drawn != expect && wrong++ < 8) fprintf(stderr, "strip %d x %d: drawn %d, wanted %d\n", y / STRIP, x, drawn, expect);
            }
        }
        if (wrong) return 4;
        puts(has ? "depth-bounds: PASS" : "depth-bounds: no test on this GPU or macOS; every strip drawn whole, as before");
        return 0;
    }
}
OBJC
} > "$TMP/test.m"

clang -fobjc-arc -O2 -Wall -Wextra -mmacosx-version-min=15.0 -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"
for path in 1 0; do
    echo "depth-bounds: HAYT_METAL4_CMD=$path"
    MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-1}" HAYT_METAL4_CMD=$path HAYT_MTL4_PASS_MERGE=1 HAYT_METAL_NO_CACHE=1 "$TMP/test" "$DYLIB"
done
