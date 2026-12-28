#!/bin/sh
# Live test of the Metal 3 ray-structure queue (HAYT_MTL4_RT_M3=2, HAYT_MTL4_RT_M3_LEAN=1) behind the
# Apple 7-8 HardwarePolicy rule: the bridge is configured through Call::Configure (entry 31, reserved[2..4]),
# the Metal 4 stream builds a bottom and a top level, asks for the compacted size, copies, decodes an index
# list and copies a geometry's positions, and every one of those runs in the Metal 3 queue ("a run").
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-mtl4-rt-m3.XXXXXX")"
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
typedef uint64_t u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define HAYT_BRIDGE_CONFIG_VERSION /p; /^#define ABI /p; /^struct hayt_bridge_config /,/^};/p' \
        "$ROOT/bridge/metal/bridge-config.h"
    sed -n '/^#define ABI /p; /^struct init_args /p; /^struct release_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct new_buffer_args /p; /^struct memory_args /p; /^struct structure_args /p; /^struct rt_desc /p' \
        "$ROOT/bridge/metal/bridge-preamble.h" "$ROOT/bridge/metal/bridge-pipelines.h" "$ROOT/bridge/metal/bridge-present.h" \
        "$ROOT/bridge/metal/bridge-resources.h" "$ROOT/bridge/metal/heap-pools.h"
    cat <<'OBJC'
enum { K_BARRIER = 2, K_COPY = 3, K_BUILD_BOTTOM = 29, K_BUILD_TOP = 30, K_RT_DECODE = 32, K_RT_POSITIONS = 33, K_RT_COPY = 34, K_RT_SIZE = 35 };
static void put(u64 *s, u64 *n, u64 kind, const u64 *o, u64 len)
{
    s[(*n)++] = kind | ((len + 1) << 16);
    for (u64 i = 0; i < len; i++) s[(*n)++] = o[i];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        id<MTLDevice> probe = MTLCreateSystemDefaultDevice();
        if (!probe || !probe.supportsRaytracing) { puts("mtl4-rt-m3: no ray tracing device; skipping"); return 0; }
        if (@available(macOS 26.0, *)) {
            if (![probe respondsToSelector:@selector(newMTL4CommandQueue)] || ![probe supportsFamily:(MTLGPUFamily)5002]) {
                puts("mtl4-rt-m3: Metal 4 unavailable on this host; skipping");
                return 0;
            }
        } else { puts("mtl4-rt-m3: macOS 26+ required; skipping"); return 0; }

        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 3; }
        uint32_t (**calls)(void *) = dlsym(lib, "__wine_unix_call_funcs");
        if (!calls) { fprintf(stderr, "missing __wine_unix_call_funcs\n"); return 4; }

        // Configure before init: reserved[2] = mode 2, reserved[3] = LEAN.
        struct hayt_bridge_config bad, cfg;
        memset(&bad, 0, sizeof(bad));
        bad.version = 99; bad.size_bytes = sizeof(bad);
        calls[31](&bad);
        if (bad.ok != 0) { fprintf(stderr, "bad config accepted\n"); return 5; }
        memset(&cfg, 0, sizeof(cfg));
        cfg.version = HAYT_BRIDGE_CONFIG_VERSION;
        cfg.size_bytes = sizeof(cfg);
        cfg.metal4_cmd = 1;
        cfg.reserved[2] = 2;
        cfg.reserved[3] = 1;
        calls[31](&cfg);
        if (cfg.ok != 1) { fprintf(stderr, "config refused\n"); return 6; }

        _Atomic u64 comp = 0, errs = 0, gpu_ns = 0;
        struct init_args ia;
        memset(&ia, 0, sizeof(ia));
        ia.abi = ABI;
        ia.completion = (u64)(uintptr_t)&comp;
        ia.errors = (u64)(uintptr_t)&errs;
        ia.gpu_ns = (u64)(uintptr_t)&gpu_ns;
        ia.flags = 1;
        if (calls[0](&ia) || !ia.ok) { fprintf(stderr, "init failed: %s\n", ia.err); return 7; }

        struct new_buffer_args vb = { .len = 36 }, ib = { .len = 16 }, inst = { .len = 72 }, cnt = { .len = 16 },
            siz = { .len = 16 }, rd = { .len = 16 }, dsrc = { .len = 16 }, dout = { .len = 64 }, pool = { .len = 256 };
        struct new_buffer_args *all[] = { &vb, &ib, &inst, &cnt, &siz, &rd, &dsrc, &dout, &pool };
        for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++)
            if (calls[16](all[i]) || !all[i]->ok) { fprintf(stderr, "make_buffer %zu failed\n", i); return 8; }
        float *v = (float *)(uintptr_t)vb.cpu;
        v[0] = 0; v[1] = 0; v[2] = 0; v[3] = 1; v[4] = 0; v[5] = 0; v[6] = 0; v[7] = 1; v[8] = 0;
        uint16_t *ix = (uint16_t *)(uintptr_t)ib.cpu;
        ix[0] = 0; ix[1] = 1; ix[2] = 2;
        *(uint32_t *)(uintptr_t)cnt.cpu = 1;
        uint32_t *di = (uint32_t *)(uintptr_t)dsrc.cpu;
        di[0] = 0; di[1] = 1; di[2] = 2;

        // Sizes: one bottom level of one triangle, one top level of one instance.
        u64 g[13] = { vb.handle, 0, 12, 30, ib.handle, 0, 1, 1, 1, 0, 0, 36, 6 };
        struct rt_desc rds[2] = {
            { .top = 0, .count = 1, .geometries = (u64)(uintptr_t)g, .usage = 0 },
            { .top = 1, .count = 1, .geometries = 0, .usage = 0 },
        };
        struct structure_args sz = { .op = 0, .count = 2, .descs = (u64)(uintptr_t)rds };
        if (calls[22](&sz) || !sz.ok || !rds[0].size || !rds[0].scratch || !rds[1].size || !rds[1].scratch) {
            fprintf(stderr, "structure sizing failed: ok=%llu sizes %llu/%llu, %llu/%llu\n", sz.ok, rds[0].size, rds[0].scratch, rds[1].size, rds[1].scratch);
            return 9;
        }
        struct structure_args ab = { .op = 1, .size = rds[0].size }, at = { .op = 1, .size = rds[1].size }, ac = { .op = 1, .size = rds[0].size };
        if (calls[22](&ab) || !ab.ok || !ab.handle || !ab.resource_id || calls[22](&at) || !at.ok || !at.handle || calls[22](&ac) || !ac.ok || !ac.handle) {
            fprintf(stderr, "structure allocation failed\n");
            return 10;
        }
        // One indirect instance: identity 3x4 transform, opaque, mask 0xff, user ID 7, the bottom level's resource ID.
        uint32_t *r = (uint32_t *)(uintptr_t)inst.cpu;
        memset(r, 0, 72);
        r[0] = 0x3f800000u; r[5] = 0x3f800000u; r[10] = 0x3f800000u;
        r[12] = 0; r[13] = 0xff; r[14] = 0; r[15] = 7;
        *(uint64_t *)(r + 16) = ab.resource_id;

        u64 s[256], n = 0;
        u64 bb[5 + 13] = { ab.handle, 0, rds[0].scratch, 1, 0 };
        memcpy(bb + 5, g, sizeof(g));
        put(s, &n, K_BUILD_BOTTOM, bb, 5 + 13);
        u64 rs[3] = { ab.handle, siz.handle, 0 };
        put(s, &n, K_RT_SIZE, rs, 3);
        u64 rc[3] = { ac.handle, ab.handle, 0 };
        put(s, &n, K_RT_COPY, rc, 3);
        u64 bt[8] = { at.handle, 0, rds[1].scratch, inst.handle, 0, cnt.handle, 0, 1 };
        put(s, &n, K_BUILD_TOP, bt, 8);
        u64 cp[5] = { siz.handle, 0, rd.handle, 0, 4 };
        put(s, &n, K_COPY, cp, 5);
        put(s, &n, K_BARRIER, NULL, 0);
        // Pass 3: plain 32-bit indices (one triangle, 3 indices -> 12 bytes in dout).
        u64 dd[9] = { 3, dsrc.handle, 0, dout.handle, 0, 1, 0, 0, 0 };
        put(s, &n, K_RT_DECODE, dd, 9);
        // Positions of the geometry's one triangle into pool[0..36).
        u64 pp[6 + 13] = { pool.handle, 0, 0, 0, 3, 0 };
        memcpy(pp + 6, g, sizeof(g));
        put(s, &n, K_RT_POSITIONS, pp, 6 + 13);

        struct submit_args sa = { .stream = (u64)(uintptr_t)s, .words = n };
        if (calls[7](&sa) || !sa.ok) { fprintf(stderr, "submit failed at word %llu\n", sa.bad); return 11; }
        struct wait_args wa = { .serial = sa.serial, .timeout_ms = 10000 };
        if (calls[8](&wa) || wa.done < sa.serial) { fprintf(stderr, "wait failed: done=%llu serial=%llu\n", wa.done, sa.serial); return 12; }
        for (int i = 0; i < 200 && atomic_load(&comp) < sa.serial; i++) usleep(1000);
        if (atomic_load(&errs) != 0 || atomic_load(&comp) < sa.serial) {
            fprintf(stderr, "GPU errors %llu, completion %llu < serial %llu\n", atomic_load(&errs), atomic_load(&comp), sa.serial);
            return 13;
        }
        uint32_t compacted = *(uint32_t *)(uintptr_t)siz.cpu;
        uint32_t copied = *(uint32_t *)(uintptr_t)rd.cpu;
        printf("bottom=%llu scratch=%llu top=%llu compacted=%u copied=%u\n", rds[0].size, rds[0].scratch, rds[1].size, compacted, copied);
        if (!compacted || compacted > rds[0].size || copied != compacted) {
            fprintf(stderr, "compacted size wrong: %u (size %llu, copied %u)\n", compacted, rds[0].size, copied);
            return 14;
        }
        uint32_t *o = (uint32_t *)(uintptr_t)dout.cpu;
        if (o[0] != 0 || o[1] != 1 || o[2] != 2) {
            fprintf(stderr, "decoded indices wrong: %u %u %u\n", o[0], o[1], o[2]);
            return 15;
        }
        float *p = (float *)(uintptr_t)pool.cpu;
        if (p[0] != 0 || p[1] != 0 || p[2] != 0 || p[3] != 1 || p[4] != 0 || p[5] != 0 || p[6] != 0 || p[7] != 1 || p[8] != 0) {
            fprintf(stderr, "positions wrong: (%g %g %g) (%g %g %g) (%g %g %g)\n", p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]);
            return 16;
        }
        u64 hs[] = { vb.handle, ib.handle, inst.handle, cnt.handle, siz.handle, rd.handle, dsrc.handle, dout.handle, pool.handle, ab.handle, at.handle, ac.handle };
        for (size_t i = 0; i < sizeof(hs) / sizeof(hs[0]); i++) { struct release_args ra = { .handle = hs[i] }; calls[5](&ra); }
        return 0;
    }
}
OBJC
} > "$TMP/rtm3.m"

/usr/bin/clang -arch arm64 -O2 -fobjc-arc -framework Foundation -framework Metal \
    -x objective-c "$TMP/rtm3.m" -o "$TMP/rtm3"

HAYT_METAL_NO_CACHE=1 "$TMP/rtm3" "$DYLIB" > "$TMP/log" 2>&1 || { cat "$TMP/log"; exit 1; }
cat "$TMP/log"
if grep -q 'skipping' "$TMP/log"; then
    exit 0
fi
grep -q 'Metal 4 command path active' "$TMP/log"
grep -q 'HAYT_MTL4_RT_M3=2: ray-structure commands run on the Metal 3 queue, with the passes, copies and barriers between them' "$TMP/log"
grep -q 'HAYT_MTL4_RT_M3_LEAN=1: the Metal 3 queue' "$TMP/log"
grep -q 'HAYT_MTL4_RT_M3: 1 runs of structure commands on the Metal 3 queue' "$TMP/log"
grep -q 'compacted=' "$TMP/log"
if grep -qE 'a run.s command buffer failed|MTL4CommandQueueError' "$TMP/log"; then
    cat "$TMP/log"
    exit 1
fi
echo "mtl4-rt-m3.sh: PASS"
