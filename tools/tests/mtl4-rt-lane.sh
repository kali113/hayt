#!/bin/sh
# Live test of ray structures built beside the drawing (bridge/metal/rt-lane.h, Apple family 10): animated geometry
# refitted in place over several frames in flight, traced by a dispatch that waits, with the commands marked beside
# and with none marked (the one order). Every ray of every frame must hit at that frame's height: a build that ran
# too late, or a refit under rays still in flight, shows as another height. Run with Metal's validation layer.
# LANE_SECONDS (4): how long the marked order is run. Elsewhere than Apple family 10 the marks change nothing.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-mtl4-rt-lane.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

DYLIB="${BRIDGE_DYLIB:-}"
if [ -z "$DYLIB" ] || [ ! -f "$DYLIB" ]; then
    HAYT_BRIDGE_ARCH=arm64 sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none >/dev/null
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
#include <string.h>
#include <time.h>
typedef uint64_t u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define HAYT_BRIDGE_CONFIG_VERSION /p; /^#define ABI /p; /^struct hayt_bridge_config /,/^};/p' \
        "$ROOT/bridge/metal/bridge-config.h"
    sed -n '/^#define ABI /p; /^struct init_args /p; /^struct release_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct new_buffer_args /p; /^struct memory_args /p; /^struct structure_args /p; /^struct rt_desc /p' \
        "$ROOT/bridge/metal/bridge-preamble.h" "$ROOT/bridge/metal/bridge-pipelines.h" "$ROOT/bridge/metal/bridge-present.h" \
        "$ROOT/bridge/metal/bridge-resources.h" "$ROOT/bridge/metal/heap-pools.h"
    cat <<'OBJC'
enum { K_DISPATCH = 1, K_BARRIER = 2, K_COPY = 3, K_PASS = 5, K_END_PASS = 6, K_BUILD_BOTTOM = 29, K_BUILD_TOP = 30, K_RT_VIEW = 31, K_RT_COPY = 34, K_RT_SIZE = 35, K_DRAIN = 42 };
#define BESIDE (1ull << 32)
#define NO_RAYS (1ull << 33)
#define READS (1ull << 34)
enum { QUADS = 256, TRIANGLES = 2 * QUADS * QUADS, VERTICES = 3 * TRIANGLES, RAYS = 256, RING = 8, FLIGHT = 4 };
static const char *const SOURCE =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "using namespace raytracing;\n"
    "struct Move { device packed_float3 *out; float height; uint quads; };\n"
    "kernel void move(constant Move &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
    "    uint t = i / 3, q = t / 2, c = i % 3;\n"
    "    if (i >= a.quads * a.quads * 6) return;\n"
    "    uint2 p = uint2(q % a.quads, q / a.quads);\n"
    "    uint2 d = (t & 1) ? (c == 0 ? uint2(1, 0) : c == 1 ? uint2(1, 1) : uint2(0, 1))\n"
    "                      : (c == 0 ? uint2(0, 0) : c == 1 ? uint2(1, 0) : uint2(0, 1));\n"
    "    float2 xy = float2(p + d) / float(a.quads) * 2.2f - 1.1f;\n"
    "    a.out[i] = packed_float3(xy.x, xy.y, a.height);\n"
    "}\n"
    "struct Busy { device uint *out; uint rounds; };\n"
    "kernel void busy(constant Busy &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
    "    uint x = i + 1;\n"
    "    for (uint k = 0; k < a.rounds; k++) x = x * 2654435761u + (x >> 7);\n"
    "    a.out[i % 64] = x;\n"
    "}\n"
    "struct Trace { instance_acceleration_structure scene; device atomic_uint *out; uint rays; };\n"
    "kernel void trace(constant Trace &a [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {\n"
    "    if (at.x >= a.rays || at.y >= a.rays) return;\n"
    "    float2 uv = (float2(at) + float2(0.37f, 0.61f)) / float(a.rays) * 2.0f - 1.0f;\n"
    "    ray r; r.origin = float3(uv, 2.0f); r.direction = float3(0, 0, -1); r.min_distance = 0; r.max_distance = 10;\n"
    "    intersection_query<instancing, triangle_data> q;\n"
    "    intersection_params params; params.force_opacity(forced_opacity::opaque);\n"
    "    q.reset(r, a.scene, 0xFFu, params);\n"
    "    q.next();\n"
    "    if (q.get_committed_intersection_type() != intersection_type::triangle) return;\n"
    "    uint d = uint(q.get_committed_distance() * 4096.0f + 0.5f);\n"
    "    atomic_fetch_add_explicit(&a.out[0], 1u, memory_order_relaxed);\n"
    "    atomic_fetch_min_explicit(&a.out[1], d, memory_order_relaxed);\n"
    "    atomic_fetch_max_explicit(&a.out[2], d, memory_order_relaxed);\n"
    "}\n";

static u64 s[1024], n;
static void put(u64 head, const u64 *o, u64 len)
{
    s[n++] = head | ((len + 1) << 16);
    for (u64 i = 0; i < len; i++) s[n++] = o[i];
}
static uint32_t (**calls)(void *);
static _Atomic u64 comp, errs, gpu_ns;
static u64 last_serial;
static void submit(void)
{
    if (!n) return;
    struct submit_args sa = { .stream = (u64)(uintptr_t)s, .words = n };
    if (calls[7](&sa) || !sa.ok) { fprintf(stderr, "submit failed at word %llu\n", sa.bad); exit(11); }
    last_serial = sa.serial;
    n = 0;
}
static void wait_for(u64 serial)
{
    struct wait_args wa = { .serial = serial, .timeout_ms = 10000 };
    if (calls[8](&wa) || wa.done < serial) { fprintf(stderr, "wait failed (a hang?): done=%llu serial=%llu\n", wa.done, serial); exit(12); }
    if (atomic_load(&errs)) { fprintf(stderr, "GPU errors %llu\n", atomic_load(&errs)); exit(13); }
}
static struct new_buffer_args buffer(u64 len)
{
    struct new_buffer_args a = { .len = len };
    if (calls[16](&a) || !a.ok) { fprintf(stderr, "make_buffer failed\n"); exit(8); }
    memset((void *)(uintptr_t)a.cpu, 0, len);
    return a;
}
static struct structure_args structure(u64 size)
{
    struct structure_args a = { .op = 1, .size = size };
    if (calls[22](&a) || !a.ok || !a.handle) { fprintf(stderr, "structure allocation failed\n"); exit(10); }
    return a;
}
static id<MTLComputePipelineState> pso(id<MTLDevice> d, id<MTLLibrary> l, NSString *name)
{
    NSError *e = nil;
    id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[l newFunctionWithName:name] error:&e];
    if (!p) { fprintf(stderr, "pipeline %s: %s\n", name.UTF8String, e.localizedDescription.UTF8String); exit(9); }
    return p;
}
static void dispatch(u64 flags, id<MTLComputePipelineState> p, const void *args, u64 len, u64 gx, u64 gy, u64 tx, u64 ty)
{
    u64 o[11] = { (u64)(uintptr_t)(__bridge void *)p, 0, 0, (u64)(uintptr_t)args, len, gx, gy, 1, tx, ty, 1 };
    put(K_DISPATCH | flags, o, 11);
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3) return 2;
        double seconds = atof(argv[2]);
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d || !d.supportsRaytracing) { puts("mtl4-rt-lane: no ray tracing device; skipping"); return 0; }
        if (@available(macOS 26.0, *)) {
            if (![d respondsToSelector:@selector(newMTL4CommandQueue)] || ![d supportsFamily:(MTLGPUFamily)5002]) {
                puts("mtl4-rt-lane: Metal 4 unavailable on this host; skipping");
                return 0;
            }
        } else { puts("mtl4-rt-lane: macOS 26+ required; skipping"); return 0; }
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 3; }
        calls = dlsym(lib, "__wine_unix_call_funcs");
        if (!calls) return 4;
        struct hayt_bridge_config cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.version = HAYT_BRIDGE_CONFIG_VERSION;
        cfg.size_bytes = sizeof(cfg);
        cfg.metal4_cmd = 1;
        calls[31](&cfg);
        struct init_args ia;
        memset(&ia, 0, sizeof(ia));
        ia.abi = ABI;
        ia.completion = (u64)(uintptr_t)&comp;
        ia.errors = (u64)(uintptr_t)&errs;
        ia.gpu_ns = (u64)(uintptr_t)&gpu_ns;
        ia.flags = 1;
        if (calls[0](&ia) || !ia.ok) { fprintf(stderr, "init failed: %s\n", ia.err); return 7; }

        NSError *e = nil;
        id<MTLLibrary> l = [d newLibraryWithSource:[NSString stringWithUTF8String:SOURCE] options:nil error:&e];
        if (!l) { fprintf(stderr, "library: %s\n", e.localizedDescription.UTF8String); return 9; }
        id<MTLComputePipelineState> move = pso(d, l, @"move"), busy = pso(d, l, @"busy"), trace = pso(d, l, @"trace");

        u64 g[13] = { 0, 0, 12, 30, 0, 0, 0, TRIANGLES, 1, 0, 0, 12ull * VERTICES, 0 };
        struct rt_desc rds[2] = {
            { .top = 0, .count = 1, .geometries = (u64)(uintptr_t)g, .usage = 1 },
            { .top = 1, .count = 1, .usage = 1 },
        };
        struct structure_args sz = { .op = 0, .count = 2, .descs = (u64)(uintptr_t)rds };
        if (calls[22](&sz) || !sz.ok) { fprintf(stderr, "sizing failed\n"); return 9; }
        struct structure_args blas = structure(rds[0].size), tlas = structure(rds[1].size), copy = structure(rds[0].size);
        struct new_buffer_args verts[RING];
        for (int i = 0; i < RING; i++) verts[i] = buffer(12ull * VERTICES);
        struct new_buffer_args inst = buffer(72), count = buffer(16), out = buffer(16 * RING), view = buffer(16 * RING),
            sizes = buffer(16), read = buffer(16 * RING), scratch = buffer(256);
        uint32_t *r = (uint32_t *)(uintptr_t)inst.cpu;
        r[0] = r[5] = r[10] = 0x3f800000u; // row-major, as the bridge says it is
        r[13] = 0xff;
        r[15] = 7;
        *(uint64_t *)(r + 16) = blas.resource_id;
        *(uint32_t *)(uintptr_t)count.cpu = 1;

        double spent[2] = { 0, 0 };
        u64 frames[2] = { 0, 0 };
        for (int way = 0; way < 3; way++) { // 0: the one order, 1: marked beside, 2: marked, after a draw that may trace
            const u64 beside = way ? BESIDE : 0;
            u64 serial[RING] = { 0 };
            u64 frame_of[RING];
            int busy_of[RING] = { 0 };
            double began = now(), until = began + (way == 1 ? seconds : way ? 0 : seconds / 4);
            u64 f = 0;
            for (;; f++) {
                int more = now() < until || f < 64;
                int slot = (int)(f % RING);
                // Check the frame that is FLIGHT behind (and all of them at the end).
                for (u64 back = more ? FLIGHT : FLIGHT; back >= 1; back--) {
                    if (more && back != FLIGHT) break;
                    if (f < back) continue;
                    int c = (int)((f - back) % RING);
                    if (!serial[c]) continue;
                    wait_for(serial[c]);
                    serial[c] = 0;
                    u64 k = frame_of[c];
                    float h = 0.25f + (float)(k % 97) * 0.0078125f;
                    uint32_t want = (uint32_t)((2.0f - h) * 4096.0f + 0.5f);
                    const uint32_t *o = (const uint32_t *)(uintptr_t)out.cpu + 4 * c;
                    if (o[0] != RAYS * RAYS || o[1] != want || o[2] != want) {
                        fprintf(stderr, "%s frame %llu: %u hits of %u, distance %u..%u, expected %u\n",
                                way == 2 ? "after a tracing draw," : way ? "beside" : "one order", k, o[0], RAYS * RAYS, o[1], o[2], want);
                        return 14;
                    }
                    if (busy_of[c]) {
                        const uint32_t *v = (const uint32_t *)(uintptr_t)view.cpu + 4 * c;
                        if (!v[0]) { fprintf(stderr, "frame %llu: the view's rays hit nothing\n", k); return 15; }
                    }
                    if (k % 8 == 3) {
                        uint32_t size = *(const uint32_t *)((uintptr_t)read.cpu + 16 * c);
                        if (!size || size > rds[0].size) { fprintf(stderr, "frame %llu: compacted size %u of %llu\n", k, size, rds[0].size); return 16; }
                    }
                }
                if (!more) break;
                if (way == 2 && f == 0) { // an empty pass marked as one whose draw may trace, in the builds' submission
                    u64 ps[52] = { 0 };
                    ps[48] = ps[49] = 16; ps[50] = ps[51] = 1;
                    put(K_PASS | READS, ps, 52);
                    put(K_END_PASS, NULL, 0);
                }
                float height = 0.25f + (float)(f % 97) * 0.0078125f;
                uint32_t *o = (uint32_t *)(uintptr_t)out.cpu + 4 * slot;
                o[0] = 0; o[1] = ~0u; o[2] = 0;
                memset((uint32_t *)(uintptr_t)view.cpu + 4 * slot, 0, 16);
                memset((void *)((uintptr_t)read.cpu + 16 * slot), 0, 16);
                struct { u64 out; float height; uint32_t quads; } ma = { verts[slot].gpu, height, QUADS };
                struct { u64 out; uint32_t rounds, pad; } ba = { scratch.gpu, 3000, 0 };
                struct { u64 scene, out; uint32_t rays, pad; } ta = { tlas.resource_id, out.gpu + 16 * slot, RAYS, 0 };
                dispatch(NO_RAYS, move, &ma, sizeof ma, VERTICES / 64, 1, 64, 1);
                put(K_BARRIER, NULL, 0);
                u64 bb[5 + 13] = { blas.handle, f ? 0x101u : 1u, f ? rds[0].refit_scratch : rds[0].scratch, 1, 0 };
                memcpy(bb + 5, g, sizeof(g));
                bb[5] = verts[slot].handle;
                // Now and then a build that stays in the one order, as one that reads title memory does.
                put(K_BUILD_BOTTOM | (f % 11 == 10 ? 0 : beside), bb, 5 + 13);
                u64 bt[8] = { tlas.handle, f && f % 5 ? 0x101u : 1u, rds[1].scratch, inst.handle, 0, count.handle, 0, 1 };
                put(K_BUILD_TOP | beside, bt, 8);
                if (f % 8 == 3) {
                    u64 rs[3] = { blas.handle, sizes.handle, 0 };
                    put(K_RT_SIZE | beside, rs, 3);
                    u64 rc[3] = { copy.handle, blas.handle, 0 };
                    put(K_RT_COPY | beside, rc, 3);
                    u64 cp[5] = { sizes.handle, 0, read.handle, 16ull * slot, 4 };
                    put(K_COPY | (way ? READS : 0), cp, 5);
                }
                put(K_BARRIER, NULL, 0);
                // A second submission now and then: what traces comes after the builds' command buffer.
                if (f % 3 == 1) submit();
                if (f % 13 == 7) { u64 drain[1] = { 0 }; put(K_DRAIN, drain, 1); }
                // Work that needs no structure: what runs beside the builds.
                dispatch(NO_RAYS, busy, &ba, sizeof ba, 1024, 1, 64, 1);
                put(K_BARRIER, NULL, 0);
                dispatch(0, trace, &ta, sizeof ta, RAYS / 8, RAYS / 8, 8, 8);
                busy_of[slot] = f % 5 == 2;
                if (busy_of[slot]) {
                    union { float f[6]; u64 u[3]; } v = { { 0, 0, 1, 2, 0, 2 } };
                    u64 rv[7] = { tlas.handle, view.handle, 16ull * slot, 64 | (64ull << 32), v.u[0], v.u[1], v.u[2] };
                    put(K_RT_VIEW, rv, 7);
                }
                put(K_BARRIER, NULL, 0);
                submit();
                serial[slot] = last_serial;
                frame_of[slot] = f;
            }
            if (way < 2) { frames[way] = f; spent[way] = now() - began; }
        }
        for (int i = 0; i < 200 && atomic_load(&comp) < last_serial; i++) usleep(1000);
        printf("mtl4-rt-lane: one order %llu frames, %.3f ms a frame; beside %llu frames, %.3f ms a frame\n",
               frames[0], 1e3 * spent[0] / frames[0], frames[1], 1e3 * spent[1] / frames[1]);
        if ([d supportsFamily:(MTLGPUFamily)1010]) puts("mtl4-rt-lane: family 10");
        return atomic_load(&errs) ? 13 : 0;
    }
}
OBJC
} > "$TMP/lane.m"

/usr/bin/clang -arch arm64 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -x objective-c "$TMP/lane.m" -o "$TMP/lane"

MTL_DEBUG_LAYER=1 HAYT_METAL_NO_CACHE=1 "$TMP/lane" "$DYLIB" "${LANE_SECONDS:-4}" > "$TMP/log" 2>&1 || { tail -40 "$TMP/log"; exit 1; }
grep -v 'Metal API Validation' "$TMP/log" | tail -40
if grep -q 'skipping' "$TMP/log"; then
    exit 0
fi
grep -q 'Metal 4 command path active' "$TMP/log"
if grep -qE 'MTL4CommandQueueError|failed assertion|Execution of the command buffer was aborted' "$TMP/log"; then
    exit 1
fi
if grep -q 'mtl4-rt-lane: family 10' "$TMP/log"; then
    grep -q 'ray structures beside the drawing: 1 encoders' "$TMP/log"
    grep -q 'ray structures beside the drawing: 1 waits' "$TMP/log"
    grep -q 'a draw may trace rays' "$TMP/log"
fi
echo "mtl4-rt-lane.sh: PASS"
