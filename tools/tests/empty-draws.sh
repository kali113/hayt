#!/bin/sh
# Draws of fewer vertices than one primitive (they make nothing, and are said to hang an Apple GPU with millions of
# instances, so the bridge does not submit them). Two checks, with small counts: the clamp kernel
# (bridge/metal/clamp-source.h) runs such indirect records empty and leaves whole ones alone, and through the
# bridge's command stream, direct and indirect, plain and indexed, whole draws of every primitive still draw. Skips
# without an Apple Silicon Metal device.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-empty-draws.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

if [ "$(uname)" != Darwin ]; then
    echo "empty-draws: no macOS; skipping"
    exit 0
fi
DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi
# The direct draws of both command paths ask before they draw.
for f in bridge-submit.h mtl4-cmd-submit.h; do
    [ "$(grep -c '< draw_least(o\[0\])) break;' "$ROOT/bridge/metal/$f")" = 2 ] \
        || { echo "empty-draws: $f does not skip both kinds of direct draw" >&2; exit 1; }
done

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
    printf '#include "%s"\n' "$ROOT/bridge/metal/clamp-source.h"
    sed -n '/^static uint32_t draw_least(/,/^}/p; /^static uint32_t clamp_vertices(/,/^}/p; /^struct clamp_job {/,/^};/p' \
        "$ROOT/bridge/metal/bridge-pipelines.h"
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT"/bridge/metal/heap-pools.h
    sed -nE 's/^    (K_PASS|K_END_PASS|K_RENDER_PIPELINE|K_VIEWPORTS|K_DRAW|K_DRAW_INDEXED|K_INDIRECT|K_DOWNLOAD) = ([0-9]+),.*/enum { \1 = \2 };/p' \
        "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'OBJC'
enum { SIDE = 16 };
static const struct { u64 primitive; uint32_t count; int draws; const char *name; } CASES[] = {
    { 0, 1, 1, "a point" },
    { 1, 1, 0, "a line of 1" }, { 1, 2, 1, "a line" },
    { 2, 1, 0, "a line strip of 1" }, { 2, 2, 1, "a line strip" },
    { 3, 1, 0, "a triangle of 1" }, { 3, 2, 0, "a triangle of 2" }, { 3, 3, 1, "a triangle" },
    { 4, 2, 0, "a strip of 2" }, { 4, 3, 1, "a strip" },
};
#define N ((int)(sizeof CASES / sizeof *CASES))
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

// The clamp kernel on each case's record, as the bridge makes its jobs.
static int clamp_records(id<MTLDevice> dev)
{
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:CLAMP_SOURCE] options:nil error:&err];
    id<MTLComputePipelineState> p = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"clamp_batch"] error:&err] : nil;
    if (!p) { NSLog(@"%@", err); return 1; }
    id<MTLBuffer> in = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> jobs = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    id<MTLBuffer> budget = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    uint32_t *r = in.contents;
    struct clamp_job *j = jobs.contents;
    for (int i = 0; i < 2 * N; i++) {
        const int c = i % N, indexed = i >= N;
        uint32_t *record = r + 8 * i;
        record[0] = CASES[c].count;
        record[1] = 5;
        const u64 operands[16] = { indexed, 0, 0, 32, 1, 0, 0, 0, CASES[c].primitive };
        j[i] = (struct clamp_job){ .in_gpu = in.gpuAddress + 32 * i, .out_off = 32 * i, .kind = indexed, .stride = 32,
                                   .records = 1, .vertices = clamp_vertices(operands) };
    }
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:jobs offset:0 atIndex:0];
    [e setBuffer:budget offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e useResource:in usage:MTLResourceUsageRead];
    [e dispatchThreadgroups:MTLSizeMake(2 * N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { NSLog(@"%@", cb.error); return 1; }
    int wrong = 0;
    for (int i = 0; i < 2 * N; i++) {
        const uint32_t *d = (const uint32_t *)out.contents + 8 * i;
        const uint32_t want = CASES[i % N].draws ? CASES[i % N].count : 0;
        if (d[0] != want || d[1] != 5) {
            fprintf(stderr, "%s%s record: %u vertices, %u instances (wanted %u, 5)\n", CASES[i % N].name,
                    i >= N ? " (indexed)" : "", d[0], d[1], want);
            wrong = 1;
        }
    }
    return wrong;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7]) {
            puts("empty-draws: no Apple Silicon Metal device; skipping");
            return 0;
        }
        if (clamp_records(dev)) return 4;
        void *lib = argc == 2 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        if (!calls) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        _Atomic u64 done = 0, errors = 0, gpu_ns = 0;
        struct init_args init = { .abi = ABI, .completion = (u64)(uintptr_t)&done, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        if (calls[0](&init) || !init.ok) { fprintf(stderr, "bridge init failed: %s\n", init.err); return 2; }
        NSError *err = nil;
        id<MTLLibrary> sl = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "struct V { float4 p [[position]]; float size [[point_size]]; };\n"
            "vertex V v(uint i [[vertex_id]]) {\n"
            "    float2 at = i == 0 ? float2(-0.9, -0.5) : i == 1 ? float2(0.9, -0.5) : float2(0, 0.9);\n"
            "    return { float4(at, 0, 1), 1 };\n"
            "}\n"
            "fragment float4 f() { return float4(1); }\n" options:nil error:&err];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [sl newFunctionWithName:@"v"];
        pd.fragmentFunction = [sl newFunctionWithName:@"f"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> white = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!white) { NSLog(@"%@", err); return 2; }
        const u64 pipe = (u64)(uintptr_t)(__bridge_retained void *)white;
        struct new_buffer_args data = buffer(), out = buffer();
        uint32_t *words32 = (uint32_t *)(uintptr_t)data.cpu;
        // At 256: the indices 0, 1, 2 (16-bit).
        memcpy(words32 + 64, (const uint16_t[]){ 0, 1, 2 }, 6);
        static const char *const WAYS[] = { "direct", "direct indexed", "indirect", "indirect indexed" };
        int wrong = 0;
        for (int c = 0; c < N; c++) {
            for (int way = 0; way < 4; way++) {
                struct texture_args t = { .type = 2, .format = 70, .width = SIDE, .height = SIDE, .depth = 1, .layers = 1,
                                          .levels = 1, .samples = 1, .usage = 5, .storage = 2 };
                if (calls[9](&t) || !t.ok) return 2;
                memset((void *)(uintptr_t)out.cpu, 0, 64 * SIDE);
                const u64 primitive = CASES[c].primitive;
                const uint32_t n = CASES[c].count;
                // The record: {count, instances, start, [base vertex,] base instance}.
                memcpy(words32, (const uint32_t[]){ n, 1, 0, 0, 0 }, 20);
                words = 0;
                u64 o[52] = { 0 };
                o[0] = t.handle; o[2] = 1; o[48] = SIDE; o[49] = SIDE; o[50] = 1; o[51] = 1;
                put(K_PASS, o, 52);
                put(K_RENDER_PIPELINE, (u64[]){ pipe, 0 }, 2);
                put(K_VIEWPORTS, (u64[]){ 1, pair(0, 0), pair(SIDE, SIDE), pair(0, 1) }, 4);
                if (way == 0)
                    put(K_DRAW, (u64[]){ primitive, 0, n, 1, 0 }, 5);
                else if (way == 1)
                    put(K_DRAW_INDEXED, (u64[]){ primitive, n, 0, data.handle, 256, 1, 0, 0 }, 8);
                else
                    put(K_INDIRECT, (u64[]){ way == 3, data.handle, 0, 20, 1, 0, 0, 1 << 20,
                                             primitive, 0, way == 3 ? data.handle : 0, way == 3 ? 256 : 0, 0, 0, 0, 0 }, 16);
                put(K_END_PASS, NULL, 0);
                put(K_DOWNLOAD, (u64[]){ t.handle, 0, 0, 0, 0, 0, SIDE, SIDE, 1, out.handle, 0, 64, 64 * SIDE }, 13);
                struct submit_args s = { .stream = (u64)(uintptr_t)stream, .words = words };
                if (calls[7](&s) || !s.ok) { fprintf(stderr, "submit refused at word %llu\n", (unsigned long long)s.bad); return 3; }
                struct wait_args w = { .serial = s.serial, .timeout_ms = 20000 };
                if (calls[8](&w) || w.done < s.serial || errors) { fprintf(stderr, "the GPU did not finish\n"); return 3; }
                int drawn = 0;
                for (int i = 0; i < SIDE * SIDE; i++) drawn += ((const uint32_t *)(uintptr_t)out.cpu)[i] != 0;
                if ((drawn != 0) != CASES[c].draws) {
                    fprintf(stderr, "%s, %s: %d pixels drawn\n", CASES[c].name, WAYS[way], drawn);
                    wrong = 1;
                }
            }
        }
        if (wrong) return 4;
        puts("empty-draws: PASS");
        return 0;
    }
}
OBJC
} > "$TMP/test.m"

clang -fobjc-arc -O2 -Wall -Wno-unused-function -mmacosx-version-min=15.0 -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"
for path in 1 0; do
    echo "empty-draws: HAYT_METAL4_CMD=$path"
    HAYT_METAL4_CMD=$path HAYT_METAL_NO_CACHE=1 "$TMP/test" "$DYLIB"
done
