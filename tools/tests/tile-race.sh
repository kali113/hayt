#!/bin/sh
# Small render-pass tiles on compressed targets, through the bridge's own Metal 4 path.
#
# Each picture is 14 passes that load and store the same six colour targets and
# depth texture, made with the usage Hayt gives a typed target (shader read and
# render target, so the GPU compresses them), one after the other. Its passes
# are of a class tile-kinds.h draws with 16x16 or 32x16 tiles; the reference is
# the same vertices in a pass of no class (32x32). Every byte of every target
# must be the same.
#
# The GPU does not lose a tile every time: TILE_RACE_PICTURES (1500 for each
# class) sets how many pictures are drawn. The geometry and the pattern of the
# tiles a pass draws into are adapted from xnative (see NOTICE).
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-tile-race.XXXXXX")"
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
#include <os/lock.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long u64;
static int gpu_family = 1009; // tile_kinds_side asks; these passes are of the table above it
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT"/bridge/metal/heap-pools.h
    sed -nE 's/^    (K_BARRIER|K_PASS|K_END_PASS|K_RENDER_PIPELINE|K_VIEWPORTS|K_SCISSORS|K_DRAW|K_DRAW_INDEXED|K_DRAW_MESH|K_DRAW_GEOMETRY|K_DOWNLOAD|K_INDIRECT) = ([0-9]+),.*/enum { \1 = \2 };/p' \
        "$ROOT/bridge/metal/bridge-pipelines.h"
    printf '#include "%s"\n' "$ROOT/bridge/metal/tile-kinds.h"
    cat <<'OBJC'
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "tile-race: line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

enum { W = 1536, H = 960, PASSES = 14, COLOURS = 6, IMAGES = 7, TRIANGLES = 20000, SEEDS = 32, FLIGHT = 3 };
static const size_t IMAGE = (size_t)W * H * 4;

static NSString *const SRC = @"#include <metal_stdlib>\n"
 "using namespace metal;\n"
 "uint scramble(uint x) { x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16); }\n"
 "struct V { float4 pos [[position]]; uint2 label [[flat]]; float4 a0,a1,a2,a3,a4,a5,a6; };\n"
 // The picture, the pass and the triangle are all in the vertex number.
 "vertex V corners(uint v [[vertex_id]]) {\n"
 "  uint in = v % 60000u, n = v / 60000u, p = n % 14u, seed = n / 14u, t = in / 3u, k = in % 3u;\n"
 "  uint h = scramble(scramble(seed + p * 0x9e3779b9u) ^ t), g = scramble(h + 13u);\n"
 // Which 16x16 tiles of each block of 4x4 this pass draws into: whole 32x32s, whole 32x16s or single ones.
 "  uint r = scramble(seed * 7919u + p * 104729u + 5u), m = 0;\n"
 "  if (r % 3u == 0) { for (uint i = 0; i < 4; i++) if (r >> (8 + i) & 1) m |= 0x33u << (i % 2 * 2 + i / 2 * 8); }\n"
 "  else if (r % 3u == 1) { for (uint i = 0; i < 8; i++) if (r >> (8 + i) & 1) m |= 3u << (i % 2 * 2 + i / 2 * 4); }\n"
 "  else { m = r >> 8 & 65535u; if (r >> 24 & 1) m &= scramble(r) & 65535u; if (r >> 25 & 1) m &= scramble(r + 1) & 65535u; }\n"
 "  if (!m) m = 1;\n"
 "  uint left = (h >> 12) % popcount(m), bit = 0;\n"
 "  for (uint i = 0; i < 16; i++) if (m >> i & 1u) { if (!left) { bit = i; break; } left--; }\n"
 "  uint2 xy = (uint2(h % 24u, g % 15u) * 4u + uint2(bit % 4u, bit / 4u)) * 16u + uint2((h >> 20) % 10u, (g >> 20) % 10u);\n"
 "  float2 c = float2(xy) + float2(k == 1u ? 6 : k == 2u ? 3 : 0, k == 2u ? 6 : 0);\n"
 // A range of depths of its own for each pass, no two the same: what is kept does not depend on order.
 "  float z = as_type<float>(0x3f800000u - 65536u * (14u - p) + ((t * 2654435769u) & 65535u));\n"
 "  V o; o.pos = float4(c / float2(768, -480) + float2(-1, 1), z, 1); o.label = uint2(h, p + 1u);\n"
 "  float4 a = float4((uint4(v) * 139u + uint4(1,7,31,97)) * uint4(43,59,73,89) & 65535u);\n"
 "  o.a0=a; o.a1=a.yzwx; o.a2=a.zwxy; o.a3=a.wxyz; o.a4=a*3; o.a5=a*5; o.a6=a*7; return o;\n"
 "}\n"
 "struct Out { float4 a [[color(0)]], b [[color(1)]], c [[color(2)]], d [[color(3)]], e [[color(4)]], f [[color(5)]]; };\n"
 "float4 tint(uint h, uint j) { return float4(1u+(h&31u)+35u*j, 1u+((h>>8)&127u), 1u+((h>>16)&127u), 1u+(h>>25)) / 255.0f; }\n"
 "fragment Out paint(V v [[stage_in]]) {\n"
 "  if (any(isnan(v.a0+v.a1+v.a2+v.a3+v.a4+v.a5+v.a6))) discard_fragment();\n"
 "  uint h = v.label.x; Out o = {tint(h,0), tint(h,1), tint(h,2), tint(h,3), tint(h,4), tint(h,5)};\n"
 "  o.b.w = float(v.label.y) / 255.0f; return o;\n"
 "}\n";

static u64 stream[1 << 16], words;
static void put(u64 kind, const u64 *ops, u64 n) {
    stream[words++] = kind | ((n + 1) << 16);
    for (u64 i = 0; i < n; i++) stream[words++] = ops[i];
}
static u64 pair_f32(float a, float b) { uint32_t x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); return (u64)x | (u64)y << 32; }

static uint32_t (**calls)(void *);
static u64 targets[IMAGES], pso, depth_state;

// The stream of one picture; returns the tile code the bridge's table gives its first pass.
static uint32_t picture(uint32_t seed, unsigned draws, u64 out) {
    uint32_t side = 0;
    words = 0;
    CHECK(TRIANGLES % draws == 0);
    for (unsigned p = 0; p < PASSES; p++) {
        u64 o[52];
        memset(o, 0, sizeof(o));
        for (int i = 0; i < COLOURS; i++) { o[5 * i] = targets[i]; o[5 * i + 2] = p ? 0 : 1; }
        o[40] = targets[COLOURS];
        o[42] = p ? 0 : 1;
        o[48] = W; o[49] = H; o[50] = 1; o[51] = 1;
        put(K_PASS, o, 52);
        const u64 body = words;
        put(K_RENDER_PIPELINE, (u64[]){ pso, depth_state }, 2);
        put(K_VIEWPORTS, (u64[]){ 1, pair_f32(0, 0), pair_f32(W, H), pair_f32(0, 1) }, 4);
        put(K_SCISSORS, (u64[]){ 1, 0, (u64)W | (u64)H << 32 }, 3);
        const u64 count = 3ull * TRIANGLES / draws, first = (u64)(seed * PASSES + p) * 3 * TRIANGLES;
        for (unsigned d = 0; d < draws; d++) put(K_DRAW, (u64[]){ 3, first + d * count, count, 1, 0 }, 5);
        put(K_END_PASS, NULL, 0);
        if (!p) side = tile_kinds_side(o, stream, body, words);
        // Render to render: without it the bridge makes one pass of them all.
        put(K_BARRIER, (u64[]){ 8ull | 128ull | 1ull << 8 }, 1);
    }
    put(K_BARRIER, (u64[]){ 8ull | 32ull | 1ull << 8 }, 1);
    for (int i = 0; i < IMAGES; i++)
        put(K_DOWNLOAD, (u64[]){ targets[i], 0, 0, 0, 0, 0, W, H, 1, out, i * IMAGE, W * 4, IMAGE }, 13);
    return side;
}

static u64 submit(void) {
    struct submit_args a = { .stream = (u64)(uintptr_t)stream, .words = words };
    CHECK(!calls[7](&a) && a.ok);
    return a.serial;
}
static void finish(u64 serial) {
    struct wait_args a = { .serial = serial, .timeout_ms = 20000 };
    CHECK(!calls[8](&a) && a.done >= serial);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d || ![d supportsFamily:MTLGPUFamilyApple7] || !d.newMTL4CommandQueue) {
            puts("tile-race: no Metal 4 device; skipping");
            return 0;
        }
        CHECK(argc == 2);
        const char *n = getenv("TILE_RACE_PICTURES");
        const unsigned pictures = n && atoi(n) > 0 ? (unsigned)atoi(n) : 1500;
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        CHECK(calls);
        _Atomic u64 completion = 0, errors = 0, gpu_ns = 0;
        struct init_args ia = { .abi = ABI, .completion = (u64)(uintptr_t)&completion, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        CHECK(!calls[0](&ia) && ia.ok);

        NSError *e = nil;
        id<MTLLibrary> l = [d newLibraryWithSource:SRC options:nil error:&e];
        CHECK(l);
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [l newFunctionWithName:@"corners"];
        pd.fragmentFunction = [l newFunctionWithName:@"paint"];
        for (int i = 0; i < COLOURS; i++) pd.colorAttachments[i].pixelFormat = i ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatRGBA8Unorm_sRGB;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        id<MTLRenderPipelineState> rps = [d newRenderPipelineStateWithDescriptor:pd error:&e];
        CHECK(rps);
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionGreater; dd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> dss = [d newDepthStencilStateWithDescriptor:dd];
        pso = (u64)(uintptr_t)(__bridge void *)rps;
        depth_state = (u64)(uintptr_t)(__bridge void *)dss;

        for (int i = 0; i < IMAGES; i++) {
            // Private storage; usage 5: what usage_for gives a typed render target or a depth texture.
            struct texture_args t = { .type = 2, .format = i == COLOURS ? 252 : i ? 70 : 71, .width = W, .height = H,
                                      .depth = 1, .layers = 1, .levels = 1, .samples = 1, .usage = 5, .storage = 2 };
            CHECK(!calls[9](&t) && t.ok);
            targets[i] = t.handle;
        }
        struct new_buffer_args out[FLIGHT], ref[SEEDS];
        for (int i = 0; i < FLIGHT; i++) { out[i] = (struct new_buffer_args){ .len = IMAGE * IMAGES }; CHECK(!calls[16](&out[i]) && out[i].ok); }
        for (int i = 0; i < SEEDS; i++) {
            ref[i] = (struct new_buffer_args){ .len = IMAGE * IMAGES };
            CHECK(!calls[16](&ref[i]) && ref[i].ok);
            const uint32_t side = picture(i, 2, ref[i].handle);
            CHECK(!side);   // the reference's class is not in the table
            finish(submit());
        }
        const uint32_t *r0 = (const uint32_t *)(uintptr_t)ref[0].cpu;
        size_t drawn = 0;
        for (size_t i = 0; i < (size_t)W * H; i++) drawn += r0[i] != 0;
        CHECK(drawn > 100000);

        const struct { const char *name; unsigned draws; uint32_t side; } classes[2] = { { "16x16", 40, 2 }, { "32x16", 160, 3 } };
        int failed = 0;
        for (int c = 0; c < 2; c++) {
            unsigned damaged = 0, colour = 0, depth = 0;
            u64 serial[FLIGHT];
            for (unsigned at = 0; at < pictures; at += FLIGHT) {
                const unsigned batch = pictures - at < FLIGHT ? pictures - at : FLIGHT;
                for (unsigned i = 0; i < batch; i++) {
                    CHECK(picture((at + i) % SEEDS, classes[c].draws, out[i].handle) == classes[c].side);
                    serial[i] = submit();
                }
                for (unsigned i = 0; i < batch; i++) {
                    finish(serial[i]);
                    const uint8_t *got = (const uint8_t *)(uintptr_t)out[i].cpu, *want = (const uint8_t *)(uintptr_t)ref[(at + i) % SEEDS].cpu;
                    const int in_colour = memcmp(got, want, IMAGE * COLOURS) != 0;
                    const int in_depth = memcmp(got + IMAGE * COLOURS, want + IMAGE * COLOURS, IMAGE) != 0;
                    damaged += in_colour || in_depth; colour += in_colour; depth += in_depth;
                }
            }
            CHECK(!atomic_load(&errors));
            printf("tile-race: %s class: %u of %u pictures damaged (colour %u, depth %u)\n", classes[c].name, damaged, pictures, colour, depth);
            failed |= damaged != 0;
        }
        puts(failed ? "tile-race: FAIL: tiles were lost" : "tile-race: PASS");
        return failed;
    }
}
OBJC
} > "$TMP/test.m"

/usr/bin/clang -arch arm64 -mmacosx-version-min=26.0 -fobjc-arc -O2 -Wall -Wno-unused-function \
    -framework Foundation -framework Metal "$TMP/test.m" -o "$TMP/test"

HAYT_METAL4_CMD=1 \
HAYT_METAL_TILE_KINDS=1 \
HAYT_METAL_NO_CACHE=1 \
HAYT_METAL_TBDR_DONTCARE=1 \
HAYT_MTL4_PASS_MERGE=1 \
HAYT_MTL4_COMPUTE_LOOKAHEAD=1 \
    "$TMP/test" "$DYLIB"
