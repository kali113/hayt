#!/bin/sh
# Pulled mesh passes beside the drawing before them (bridge/metal/pull-overlap.h), Metal 4 command path.
# 1. The header's rules against a model of the fences, on random streams: a block of kernels is behind all compute and
#    copies before it, behind the pass that last read its half of the ring, and behind all drawing that wrote what it may
#    read; everything else waits as it did; and blocks do run beside the pass before them. Runs anywhere.
# 2. Pictures, through the bridge's own command stream: passes whose triangles come from kernels ahead of them, with
#    slow drawing, title compute and a pass that writes what the next kernels read in between. The marks on must give the
#    pictures of the marks off, byte for byte. Skips without a Metal 4 device (CI's paravirtual runners too).
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-mesh-pull-overlap.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# The recorder's part (crates/hayt-gpu/src/pull_ring.rs, `Order::passed`), for both tests.
cat > "$TMP/recorder.h" <<'C'
struct recorder { int side, waited, wrote; };
// A pass ended that `wrote` a buffer; `pulled`, with kernels, of which one reads a `textured` view. The first mark.
static u64 recorded(struct recorder *r, int wrote, int pulled, int textured)
{
    u64 marks = 0;
    if (pulled) {
        const int ahead = r->waited && !r->wrote && !textured;
        marks = PULL_BEGIN | (ahead ? PULL_AHEAD : 0) | (r->side ? PULL_SIDE : 0);
        r->side ^= 1;
        if (!ahead) r->waited = 1, r->wrote = 0;
    }
    r->wrote |= wrote;
    return marks;
}
C

cat > "$TMP/model.c" <<'C'
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long u64;
#include "pull-overlap.h"
#include "recorder.h"

// Encoders in the order they are encoded, each with the set of those it runs behind. A fence is the encoder that last
// updated it. As the macros of mtl4-cmd-submit.h: M4_OPEN_CE4, M4_END_CE4, M4_END_R4 and K_PASS.
enum { MOST = 400, WORDS = (MOST + 63) / 64 };
struct enc { int draws, wrote, half; u64 behind[WORDS]; };
static struct enc e[MOST];
static int n, compute, all, drawn, drawn_armed, half_of[2], was_render, barred, tbdr;
static struct pull_order pull;

#define CHECK(x) do { if (!(x)) { printf("mesh-pull-overlap: FAILED at line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
static int behind(int a, int b) { return a == b || (e[a].behind[b / 64] >> b % 64 & 1); }
static void wait_for(int a, int b)
{
    if (b < 0) return;
    for (int i = 0; i < WORDS; i++) e[a].behind[i] |= e[b].behind[i];
    e[a].behind[b / 64] |= 1ull << b % 64;
}
static int make(int draws) { CHECK(n < MOST); memset(&e[n], 0, sizeof e[n]); e[n].draws = draws; e[n].half = -1; return n++; }
static void end_compute(void)
{
    if (compute < 0) return;
    all = compute;
    if (!pull.ahead) drawn_armed = 0;
    was_render = pull.ahead ? pull.was_render : 0;
    barred = pull.ahead ? pull.was_barred : 0;
    pull.ahead = 0;
    compute = -1;
}
static int open_compute(void)
{
    if (compute >= 0 && pull.ahead && !pull.open) end_compute();
    if (compute < 0) {
        compute = make(0);
        wait_for(compute, all);
        const int w = pull_opens(&pull, drawn_armed);
        if (w & 1) wait_for(compute, drawn);
        if (w & 2) wait_for(compute, half_of[pull.side]);
        barred = 0;
    }
    return compute;
}
// Returns the pass; `*early`, its vertices may run before the pass ahead of it is done.
static int pass(int *early)
{
    end_compute();
    pull.open = 0;
    const int r = make(1);
    wait_for(r, all);
    *early = tbdr && was_render && drawn_armed && !barred;
    if (drawn_armed) wait_for(r, drawn);
    barred = 0;
    const int half = pull_drawn(&pull);
    if (half >= 0) half_of[half] = r;
    if (tbdr) drawn = r, drawn_armed = 1;
    else all = r, drawn_armed = 0;
    was_render = 1;
    return r;
}

static u64 seed = 88172645463325252ull;
static int roll(int k) { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return (int)((seed >> 11) % (u64)k); }

int main(void)
{
    int beside = 0, blocks = 0;
    for (int round = 0; round < 20000; round++) {
        n = 0; compute = all = drawn = half_of[0] = half_of[1] = -1;
        drawn_armed = was_render = barred = 0;
        pull = (struct pull_order){ .drawing = -1 };
        tbdr = roll(8) != 0;
        struct recorder rec = { 0, 0, 0 };
        for (int step = 0; step < 40; step++) {
            const int kind = roll(10);
            if (kind == 0) { // the title's compute
                const int c = open_compute();
                for (int i = 0; i < c; i++) CHECK(behind(c, i));
                continue;
            }
            if (kind == 1) { barred = 1; continue; } // a barrier among draws
            if (kind == 2 && roll(4) == 0) { rec = (struct recorder){ roll(2), 0, 0 }; continue; } // the next stream
            if (kind == 2 && roll(4) == 0) { end_compute(); pull = (struct pull_order){ .drawing = -1 }; rec.waited = 0; continue; } // the next submission
            const int pulled = roll(3) != 0, wrote = roll(6) == 0, textured = roll(8) == 0, owed = barred;
            const u64 marks = recorded(&rec, wrote, pulled, textured);
            const int before = n, side = (marks & PULL_SIDE) != 0;
            int k = -1, second = -1;
            if (pulled) {
                if (pull.ahead) end_compute();
                const int joined = compute >= 0;
                const int ahead = pull_begin(&pull, marks, joined, 1, was_render, barred);
                k = open_compute();
                if (roll(3) == 0) { end_compute(); second = open_compute(); } // split between claims and kernels
                pull.open = 0;
                const int from = joined ? k : before;
                for (int i = 0; i < from; i++) {
                    if (!e[i].draws || e[i].wrote || e[i].half == side || textured || !tbdr) CHECK(behind(k, i));
                }
                blocks++;
                if (ahead && before && e[before - 1].draws && !behind(k, before - 1)) beside++;
                if (ahead && roll(5) == 0) { // a picture kept at the pass's start
                    const int c = open_compute();
                    for (int i = 0; i < c; i++) CHECK(behind(c, i));
                }
                pull.open = compute >= 0 && pull.ahead; // the pass's records
                open_compute();
            }
            int early;
            const int r = pass(&early);
            e[r].wrote = wrote;
            e[r].half = pulled ? side : -1;
            for (int i = 0; i < r; i++) CHECK(behind(r, i));
            if (owed) CHECK(!early);
            if (second >= 0) CHECK(behind(second, k) && behind(r, second));
        }
    }
    CHECK(beside > blocks / 10);
    printf("mesh-pull-overlap: %d blocks of kernels in order, %d of them beside the pass before\n", blocks, beside);
    return 0;
}
C
cc -std=gnu11 -O1 -Wall -Wextra -Werror -I"$ROOT/bridge/metal" -I"$TMP" "$TMP/model.c" -o "$TMP/model"
"$TMP/model"

if [ "$(uname)" != Darwin ]; then
    echo "mesh-pull-overlap: no macOS; the pictures are skipped"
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
#include "pull-overlap.h"
#include "recorder.h"
OBJC
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT"/bridge/metal/heap-pools.h
    sed -nE 's/^    (K_DISPATCH|K_BARRIER|K_FILL|K_PASS|K_END_PASS|K_RENDER_PIPELINE|K_VIEWPORTS|K_SCISSORS|K_ARGS|K_DOWNLOAD|K_INDIRECT) = ([0-9]+),.*/enum { \1 = \2 };/p' \
        "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'OBJC'
enum { SIDE = 64, PASSES = 40, DRAWS = 3, GROUPS = 300, STRIDE = 32, PIXEL = 8, RECORDS = 256, DATA = 4096,
       DRAW_BYTES = (GROUPS * 3 * (STRIDE + 4) + 63) / 64 * 64, HALF = (DRAWS * DRAW_BYTES + 4095) / 4096 * 4096, RING = DATA + 2 * HALF };
static NSString *const SOURCE = @"#include <metal_stdlib>\nusing namespace metal;\n"
"static uint stir(uint v, uint n) { for (uint i = 0; i < n; i++) { v ^= v << 13; v ^= v >> 17; v ^= v << 5; } return v; }\n"
// The title's data: a number for each triangle.
"struct Seed { device uint *data; uint count, with, slow, pad; };\n"
"kernel void seed(constant Seed &a [[buffer(2)]], uint t [[thread_position_in_grid]]) {\n"
"    if (t < a.count) a.data[t] = stir(t * 2654435761u + a.with + 1, 3 + a.slow);\n"
"}\n"
// A draw's record: the groups of its kernel at 16, its indexed draw at 32.
"struct Claim { device uint *record; uint groups, first_index, pad, pad2; };\n"
"kernel void claim(constant Claim &a [[buffer(2)]]) {\n"
"    a.record[4] = a.groups; a.record[5] = 1; a.record[6] = 1;\n"
"    a.record[8] = a.groups * 3; a.record[9] = 1; a.record[10] = a.first_index; a.record[11] = 0; a.record[12] = 0;\n"
"}\n"
"struct Grow { device uchar *ring; device const uint *data; uint first, index, slow, pad; };\n"
"kernel void grow(constant Grow &a [[buffer(2)]], uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {\n"
"    uint n = a.data[g], v = a.first + 3 * g + t;\n"
"    uint slow = a.slow ? stir(n, a.slow) | 1 : 1;\n"
"    float2 at = float2(n % 61, n / 61 % 61) / 32 - 1, corner = float2(t == 1, t == 2) * (0.05 + float(n % 7) * 0.02);\n"
"    device float4 *o = (device float4 *)(a.ring + v * 32);\n"
"    o[0] = float4(at + corner, slow ? 0.5 : 0, 1);\n"
"    o[1] = float4(n % 251, n % 13, a.first, g);\n"
"    ((device uint *)a.ring)[a.index + 3 * g + t] = v;\n"
"}\n"
"struct Draw { device const uchar *ring; };\n"
"struct Out { float4 at [[position]]; float4 color [[flat]]; };\n"
"vertex Out v(constant Draw &a [[buffer(2)]], uint i [[vertex_id]]) {\n"
"    device const float4 *o = (device const float4 *)(a.ring + i * 32);\n"
"    return { o[0], o[1] };\n"
"}\n"
// Slow enough that a pass still draws while the next one's kernels run; `data`: also changes what those read.
"struct Paint { device uint *data; uint slow, writes; };\n"
"fragment float4 f(constant Paint &a [[buffer(2)]], Out in [[stage_in]]) {\n"
"    uint n = stir(uint(in.color.x) + 1, a.slow);\n"
"    return in.color + float4(0, n ? 0 : 1, 0, 0);\n"
"}\n"
"fragment float4 fw(constant Paint &a [[buffer(2)]], Out in [[stage_in]]) {\n"
"    uint n = stir(uint(in.color.x) + 1, a.slow), g = uint(in.color.w);\n"
"    atomic_store_explicit((device atomic_uint *)(a.data + g), g * 40503u + a.writes + (n ? 0u : 1u), memory_order_relaxed);\n"
"    return in.color;\n"
"}\n";
struct seed { u64 data; uint32_t count, with, slow, pad; };
struct claim { u64 record; uint32_t groups, first_index, pad, pad2; };
struct grow { u64 ring, data; uint32_t first, index, slow, pad; };
struct draw { u64 ring; };
struct paint { u64 data; uint32_t slow, writes; };

static uint32_t (**calls)(void *);
static u64 stream[1 << 16], words;
static uint8_t kept[1 << 20];
static size_t used;

static u64 pair(float a, float b)
{
    uint32_t x, y;
    memcpy(&x, &a, 4);
    memcpy(&y, &b, 4);
    return x | (u64)y << 32;
}
static u64 keep(const void *bytes, size_t n)
{
    if (used + n + 16 > sizeof kept) abort();
    memcpy(kept + used, bytes, n);
    const u64 at = (u64)(uintptr_t)(kept + used);
    used += (n + 15) & ~(size_t)15;
    return at;
}
static void put(u64 kind, const u64 *o, u64 n)
{
    if (words + n + 1 > sizeof stream / 8) abort();
    stream[words++] = kind | (n + 1) << 16;
    for (u64 i = 0; i < n; i++) stream[words++] = o[i];
}
static void barrier(void) { put(K_BARRIER, NULL, 0); }
static void marked(u64 marks) { put(K_BARRIER, (u64[]){ 0x1ff | marks }, 1); }
static struct new_buffer_args buffer(u64 len)
{
    struct new_buffer_args b = { .len = len };
    if (calls[16](&b) || !b.ok) { fprintf(stderr, "no buffer\n"); exit(3); }
    memset((void *)(uintptr_t)b.cpu, 0, len);
    return b;
}
static uint32_t rolled;
static uint32_t roll(uint32_t n)
{
    rolled = rolled * 1664525u + 1013904223u;
    return (rolled >> 8) % n;
}
static u64 handle(id object) { return (u64)(uintptr_t)(__bridge void *)object; }

int main(int argc, char **argv)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7] || [dev.name containsString:@"Paravirtual"]) {
            puts("mesh-pull-overlap: no Apple Silicon Metal device; the pictures are skipped");
            return 77;
        }
        int metal4 = 0;
        if (@available(macOS 26.0, *)) metal4 = [dev newMTL4CommandQueue] != nil;
        if (!metal4) {
            puts("mesh-pull-overlap: no Metal 4; the pictures are skipped");
            return 77;
        }
        void *lib = argc == 2 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : NULL;
        calls = lib ? dlsym(lib, "__wine_unix_call_funcs") : NULL;
        if (!calls) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
        _Atomic u64 done = 0, errors = 0, gpu_ns = 0;
        struct init_args init = { .abi = ABI, .completion = (u64)(uintptr_t)&done, .errors = (u64)(uintptr_t)&errors, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        if (calls[0](&init) || !init.ok) { fprintf(stderr, "bridge init failed: %s\n", init.err); return 2; }

        NSError *err = nil;
        id<MTLLibrary> sl = [dev newLibraryWithSource:SOURCE options:nil error:&err];
        if (!sl) { NSLog(@"%@", err); return 2; }
        id<MTLComputePipelineState> programs[3];
        NSString *names[3] = { @"seed", @"claim", @"grow" };
        for (int i = 0; i < 3; i++) {
            programs[i] = [dev newComputePipelineStateWithFunction:[sl newFunctionWithName:names[i]] error:&err];
            if (!programs[i]) { NSLog(@"%@", err); return 2; }
        }
        id<MTLRenderPipelineState> paints[2];
        for (int i = 0; i < 2; i++) {
            MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [sl newFunctionWithName:@"v"];
            pd.fragmentFunction = [sl newFunctionWithName:i ? @"fw" : @"f"];
            pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            // (Added up, so that no triangle hides another and every one of `fw` writes.)
            pd.colorAttachments[0].blendingEnabled = YES;
            pd.colorAttachments[0].destinationRGBBlendFactor = pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
            paints[i] = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
            if (!paints[i]) { NSLog(@"%@", err); return 2; }
        }

        const u64 picture = SIDE * SIDE * PIXEL;
        const struct new_buffer_args ring = buffer(RING), data = buffer(GROUPS * 4), out = buffer(PASSES * picture);
        struct texture_args target[PASSES];
        for (int i = 0; i < PASSES; i++) {
            target[i] = (struct texture_args){ .type = 2, .format = MTLPixelFormatRGBA16Float, .width = SIDE, .height = SIDE, .depth = 1, .layers = 1, .levels = 1, .samples = 1, .usage = 5, .storage = 2 };
            if (calls[9](&target[i]) || !target[i].ok) return 2;
        }
        uint8_t *want = malloc(PASSES * picture);

        u64 ahead = 0, wrong = 0;
        for (int round = 0; round < 24 && !wrong; round++) {
            // The same passes with the marks off and on, twice each.
            for (int turn = 0; turn < 4; turn++) {
                const int on = turn & 1;
                rolled = 7919u * (uint32_t)(round + 1);
                words = 0;
                used = 0;
                struct recorder rec = { 0, 0, 0 };
                // (The pulled passes' kernels are made when the pass's are: a stream has them ahead of it.)
                for (int p = 0; p < PASSES; p++) {
                    if (p == 0 || roll(7) == 0) {
                        if (p) barrier();
                        const struct seed s = { data.gpu, GROUPS, roll(1 << 20), roll(3) ? 0 : 2000, 0 };
                        put(K_DISPATCH, (u64[]){ handle(programs[0]), 0, 0, keep(&s, sizeof s), sizeof s, (GROUPS + 63) / 64, 1, 1, 64, 1, 1 }, 11);
                        barrier();
                    }
                    const int writes = roll(6) == 0, pulled = p == 0 || roll(8) != 0;
                    const u64 marks = recorded(&rec, writes, pulled, 0);
                    const u64 side = (marks & PULL_SIDE) ? 1 : 0;
                    const u64 records = RECORDS + side * DRAWS * 64, from = DATA + side * HALF;
                    const uint32_t slow = roll(3) * 400, paint_slow = 200 + roll(3) * 1500;
                    if (pulled) {
                        ahead += on && (marks & PULL_AHEAD);
                        if (on) marked(marks); else barrier();
                        put(K_FILL, (u64[]){ ring.handle, side * 16, 4, 0 }, 4);
                        barrier();
                        for (u64 d = 0; d < DRAWS; d++) {
                            const u64 index = (from + d * DRAW_BYTES + GROUPS * 3 * STRIDE) / 4;
                            const struct claim c = { ring.gpu + records + d * 64, GROUPS / (uint32_t)(d + 1), (uint32_t)index, 0, 0 };
                            put(K_DISPATCH, (u64[]){ handle(programs[1]), 0, 0, keep(&c, sizeof c), sizeof c, 1, 1, 1, 1, 1, 1 }, 11);
                        }
                        barrier();
                        for (u64 d = 0; d < DRAWS; d++) {
                            const u64 at = from + d * DRAW_BYTES;
                            const struct grow g = { ring.gpu, data.gpu, (uint32_t)(at / STRIDE), (uint32_t)((at + GROUPS * 3 * STRIDE) / 4), slow, 0 };
                            put(K_INDIRECT, (u64[]){ 2, ring.handle, records + d * 64 + 16, 12, 1, 0, 0, 65535, handle(programs[2]), 0, 0, keep(&g, sizeof g), sizeof g, 3, 1, 1 }, 16);
                        }
                        if (on) marked(PULL_END); else barrier();
                    }
                    u64 o[52] = { 0 };
                    o[0] = target[p].handle; o[2] = 1;
                    o[48] = SIDE; o[49] = SIDE; o[50] = 1; o[51] = 1;
                    put(K_PASS, o, 52);
                    if (pulled) {
                        const struct draw v = { ring.gpu };
                        const struct paint f = { data.gpu, paint_slow, roll(1 << 20) };
                        put(K_VIEWPORTS, (u64[]){ 1, pair(0, 0), pair(SIDE, SIDE), pair(0, 1) }, 4);
                        put(K_SCISSORS, (u64[]){ 1, 0, SIDE | (u64)SIDE << 32 }, 3);
                        put(K_RENDER_PIPELINE, (u64[]){ handle(paints[writes]), 0 }, 2);
                        put(K_ARGS, (u64[]){ 0, keep(&v, sizeof v), sizeof v, 0, 0 }, 5);
                        put(K_ARGS, (u64[]){ 1, keep(&f, sizeof f), sizeof f, 0, 0 }, 5);
                        for (u64 d = 0; d < DRAWS; d++) {
                            put(K_INDIRECT, (u64[]){ 1, ring.handle, records + d * 64 + 32, 20, 1, 0, 0, 65535, 3, 1, ring.handle, 0, 0, 0, 0, 0 }, 16);
                        }
                    }
                    put(K_END_PASS, NULL, 0);
                    // (As the title orders what a pass wrote before what reads it.)
                    if (writes) barrier();
                }
                for (u64 p = 0; p < PASSES; p++) {
                    put(K_DOWNLOAD, (u64[]){ target[p].handle, 0, 0, 0, 0, 0, SIDE, SIDE, 1, out.handle, p * picture, SIDE * PIXEL, picture }, 13);
                }
                struct submit_args s = { .stream = (u64)(uintptr_t)stream, .words = words };
                if (calls[7](&s) || !s.ok) { fprintf(stderr, "submit refused at word %llu\n", (unsigned long long)s.bad); return 3; }
                struct wait_args w = { .serial = s.serial, .timeout_ms = 20000 };
                if (calls[8](&w) || w.done < s.serial || atomic_load(&errors)) { fprintf(stderr, "the GPU did not finish\n"); return 3; }
                const uint8_t *got = (const uint8_t *)(uintptr_t)out.cpu;
                if (turn == 0) {
                    memcpy(want, got, PASSES * picture);
                    u64 covered = 0;
                    for (u64 i = 0; i < SIDE * SIDE; i++) covered += memcmp(want + i * PIXEL, "\0\0\0\0\0\0\0", PIXEL) != 0;
                    if (covered < SIDE * SIDE / 8) { fprintf(stderr, "the first pass drew %llu pixels\n", (unsigned long long)covered); return 4; }
                }
                for (u64 p = 0; p < PASSES; p++) {
                    if (!memcmp(got + p * picture, want + p * picture, picture)) continue;
                    fprintf(stderr, "round %d, pass %llu: another picture with the marks %s\n", round, (unsigned long long)p, on ? "on" : "off");
                    wrong++;
                }
            }
        }
        free(want);
        if (wrong || !ahead) return 4;
        printf("mesh-pull-overlap: the same pictures, with %llu blocks marked to run ahead (%s)\n", (unsigned long long)ahead, init.name);
        return 0;
    }
}
OBJC
} > "$TMP/pictures.m"
clang -fobjc-arc -O2 -Wall -Wextra -mmacosx-version-min=15.0 -I"$ROOT/bridge/metal" -I"$TMP" -framework Foundation -framework Metal \
    "$TMP/pictures.m" -o "$TMP/pictures"
# Encoders split between the claims and the kernels, and one encoder for both; fences among draws off: nothing overlaps.
for mode in "0 1" "1 1" "1 0"; do
    set -- $mode
    rc=0
    MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-1}" HAYT_METAL4_CMD=1 HAYT_MTL4_CLAMP_BARRIER=$1 HAYT_MTL4_TBDR_PIPE=$2 HAYT_METAL_SERIAL_COMPUTE=0 \
        HAYT_METAL_NO_CACHE=1 "$TMP/pictures" "$DYLIB" > "$TMP/log" 2>&1 || rc=$?
    if [ "$rc" = 77 ]; then grep skipped "$TMP/log"; exit 0; fi
    if [ "$rc" != 0 ] || ! grep -q 'Metal 4 command path active' "$TMP/log" || grep -qE 'mtl4 .* failed|MTL4CommandQueueError' "$TMP/log"; then
        cat "$TMP/log" >&2
        echo "mesh-pull-overlap: failed with HAYT_MTL4_CLAMP_BARRIER=$1 HAYT_MTL4_TBDR_PIPE=$2" >&2
        exit 1
    fi
    grep 'the same pictures' "$TMP/log"
done
echo "mesh-pull-overlap: PASS"
