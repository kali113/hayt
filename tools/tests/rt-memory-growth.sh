#!/bin/sh
# Live host test: thousands of ray structure builds, refits, rebuilds,
# compactions and releases through the Metal bridge leave no memory behind,
# on the Metal 3 path and on the Metal 4 path with its build lane. Counts the
# device's allocations, the live heaps, the residency sets' allocations and the
# process footprint. Takes under a minute once the bridge is built.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-rt-growth.XXXXXX")"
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
#import <objc/runtime.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint64_t u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct release_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct structure_args /p; /^struct rt_desc /p; /^struct new_buffer_args /p' \
        "$ROOT/bridge/metal/bridge-config.h" "$ROOT/bridge/metal/bridge-preamble.h" "$ROOT/bridge/metal/bridge-pipelines.h" \
        "$ROOT/bridge/metal/bridge-present.h" "$ROOT/bridge/metal/bridge-resources.h"
    cat <<'OBJC'
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "rt-memory-growth: failed at line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { MESHES = 8, CYCLES = 400, WARM = 80, MOST_TRIANGLES = 6000 };

// The device's heaps and residency sets, seen as they are made.
static NSHashTable *heaps;
static NSMutableArray *sets;
static void watch(id<MTLDevice> d)
{
    heaps = [NSHashTable weakObjectsHashTable];
    sets = [NSMutableArray new];
    Method m = class_getInstanceMethod(object_getClass(d), @selector(newHeapWithDescriptor:));
    CHECK(m);
    id (*heap_was)(id, SEL, id) = (void *)method_getImplementation(m);
    method_setImplementation(m, imp_implementationWithBlock(^id(id self, id desc) {
        id h = heap_was(self, @selector(newHeapWithDescriptor:), desc);
        if (h) @synchronized (heaps) { [heaps addObject:h]; }
        return h;  // (ARC hands the caller its own reference)
    }));
    Method r = class_getInstanceMethod(object_getClass(d), @selector(newResidencySetWithDescriptor:error:));
    if (!r) return;
    id (*set_was)(id, SEL, id, NSError **) = (void *)method_getImplementation(r);
    method_setImplementation(r, imp_implementationWithBlock(^id(id self, id desc, NSError **err) {
        id s = set_was(self, @selector(newResidencySetWithDescriptor:error:), desc, err);
        if (s) @synchronized (heaps) { [sets addObject:s]; }
        return s;
    }));
}

struct sample { u64 allocated, heaps, resident, footprint; };

static uint32_t (**calls)(void *);
static _Atomic u64 comp, errs, gpu_ns;
static id<MTLDevice> dev;
static u64 w[4096], n;

static void submit(void)
{
    struct submit_args s = { .stream = (u64)(uintptr_t)w, .words = n };
    CHECK(!calls[7](&s) && s.ok);
    struct wait_args wa = { .serial = s.serial, .timeout_ms = 20000 };
    CHECK(!calls[8](&wa) && wa.done);
    CHECK(!atomic_load(&errs));
    n = 0;
}
static struct new_buffer_args buffer(u64 len)
{
    struct new_buffer_args b = { .len = len };
    CHECK(!calls[16](&b) && b.ok);
    return b;
}
static u64 structure(u64 size, u64 *rid)
{
    struct structure_args a = { .op = 1, .size = size };
    CHECK(!calls[22](&a) && a.ok && a.handle);
    if (rid) *rid = a.resource_id;
    return a.handle;
}
static void release(u64 h)
{
    struct release_args r = { .handle = h };
    calls[5](&r);
}
// 13 words, as the bridge reads a geometry: positions of float3, no index buffer, opaque.
static void geometry(u64 *g, u64 vertices, u64 triangles)
{
    u64 words[13] = { vertices, 0, 12, MTLAttributeFormatFloat3, 0, 0, 0, triangles, 1, 0, 0, triangles * 36, 0 };
    memcpy(g, words, sizeof words);
}
static void bottom(u64 h, u64 usage, u64 scratch, u64 vertices, u64 triangles)
{
    w[n] = 29ull | (19ull << 16);
    w[n + 1] = h; w[n + 2] = usage; w[n + 3] = scratch; w[n + 4] = 1; w[n + 5] = 0;
    geometry(w + n + 6, vertices, triangles);
    n += 19;
}
static void top(u64 h, u64 usage, u64 scratch, u64 records, u64 counts)
{
    u64 words[9] = { 30ull | (9ull << 16), h, usage, scratch, records, 0, counts, 0, MESHES };
    memcpy(w + n, words, sizeof words);
    n += 9;
}
static struct sample sample(void)
{
    // An empty submission, so that what was let go has left the sets.
    w[n++] = 2ull | (1ull << 16);
    submit();
    usleep(50000);
    struct sample s = { .allocated = dev.currentAllocatedSize };
    @synchronized (heaps) {
        s.heaps = heaps.allObjects.count;
        for (id set in sets) s.resident += [(id<MTLResidencySet>)set allocationCount];
    }
    task_vm_info_data_t vm;
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    CHECK(task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &c) == KERN_SUCCESS);
    s.footprint = vm.phys_footprint;
    return s;
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        CHECK(argc == 2);
        dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsFamily:MTLGPUFamilyApple7] || !dev.supportsRaytracing) {
            printf("rt-memory-growth: SKIPPED, NOT CHECKED: no Apple silicon GPU with ray tracing here\n");
            return 0;
        }
        watch(dev);
        const char *lane = getenv("HAYT_MTL4_RT_LANE");
        const int leak = getenv("RTG_LEAK") != NULL;
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        CHECK(lib);
        calls = dlsym(lib, "__wine_unix_call_funcs");
        CHECK(calls);
        struct init_args ia = { .abi = ABI, .completion = (u64)(uintptr_t)&comp, .errors = (u64)(uintptr_t)&errs,
            .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        CHECK(!calls[0](&ia) && ia.ok);

        struct new_buffer_args verts = buffer((u64)MOST_TRIANGLES * 36 + 65535 & ~65535ull);
        struct new_buffer_args records = buffer(65536), counts = buffer(65536), sizes = buffer(65536);
        float *v = (float *)(uintptr_t)verts.cpu;
        srandom(1);
        for (u64 i = 0; i < MOST_TRIANGLES * 3; i++) {
            u64 t = i / 3;
            v[3 * i] = (float)(t % 40) + (float)(random() % 1000) / 1000;
            v[3 * i + 1] = (float)(t / 40 % 40) + (float)(random() % 1000) / 1000;
            v[3 * i + 2] = (float)(t / 1600) + (float)(random() % 1000) / 1000;
        }
        *(uint32_t *)(uintptr_t)counts.cpu = MESHES;

        struct sample first = {0}, last = {0};
        u64 built = 0, refitted = 0, compacted = 0, tops = 0;
        for (int cycle = 1; cycle <= CYCLES; cycle++) {
            @autoreleasepool {
                u64 triangles[MESHES], h[MESHES], small[MESHES], id[MESHES], build_scratch[MESHES], refit_scratch[MESHES];
                for (int i = 0; i < MESHES; i++) {
                    triangles[i] = 200 + (u64)(cycle * 977 + i * 2311) % (MOST_TRIANGLES - 200);
                    u64 g[13];
                    geometry(g, verts.handle, triangles[i]);
                    struct rt_desc d = { .count = 1, .geometries = (u64)(uintptr_t)g, .usage = 1 };
                    struct structure_args a = { .op = 0, .count = 1, .descs = (u64)(uintptr_t)&d };
                    CHECK(!calls[22](&a) && a.ok);
                    build_scratch[i] = d.scratch;
                    refit_scratch[i] = d.refit_scratch ? d.refit_scratch : 16;
                    h[i] = structure(d.size, &id[i]);
                }
                struct rt_desc t = { .top = 1, .count = MESHES };
                struct structure_args ta = { .op = 0, .count = 1, .descs = (u64)(uintptr_t)&t };
                CHECK(!calls[22](&ta) && ta.ok);
                u64 tlas = structure(t.size, NULL);
                uint8_t *rec = (uint8_t *)(uintptr_t)records.cpu;
                memset(rec, 0, MESHES * 72);
                for (int i = 0; i < MESHES; i++, rec += 72) {
                    float *m = (float *)rec;
                    m[0] = m[4] = m[8] = 1;
                    m[9] = (float)i * 50;
                    ((uint32_t *)rec)[13] = 0xff;
                    memcpy(rec + 64, &id[i], 8);
                }

                // Builds (in the lane where the Metal 4 path has one), a rebuild over the first, sizes, a top level.
                for (int again = 0; again < 2; again++) {
                    u64 mark = n;
                    if (lane) n += 2;
                    for (int i = 0; i < MESHES; i++) bottom(h[i], 1, build_scratch[i], verts.handle, triangles[i]);
                    if (lane) {
                        w[mark] = 52ull | (2ull << 16);
                        w[mark + 1] = (n - mark - 2) | (strcmp(lane, "2") ? 0ull : 1ull << 32);
                        w[n++] = 53ull | (1ull << 16);
                    }
                    built += MESHES;
                }
                for (int i = 0; i < MESHES; i++) {
                    u64 s[4] = { 35ull | (4ull << 16), h[i], sizes.handle, (u64)i * 4 };
                    memcpy(w + n, s, sizeof s);
                    n += 4;
                }
                top(tlas, 0, t.scratch, records.handle, counts.handle);
                tops++;
                submit();

                // Refit, compact, rebuild the top level over the compacted ones.
                for (int i = 0; i < MESHES; i++) {
                    bottom(h[i], 1 | 0x100, refit_scratch[i], verts.handle, triangles[i]);
                    refitted++;
                }
                for (int i = 0; i < MESHES; i++) {
                    u64 size = ((uint32_t *)(uintptr_t)sizes.cpu)[i], cid;
                    CHECK(size);
                    small[i] = structure(size, &cid);
                    memcpy((uint8_t *)(uintptr_t)records.cpu + i * 72 + 64, &cid, 8);
                    u64 c[4] = { 34ull | (4ull << 16), small[i], h[i], 1 };
                    memcpy(w + n, c, sizeof c);
                    n += 4;
                    compacted++;
                }
                top(tlas, 0, t.scratch, records.handle, counts.handle);
                tops++;
                submit();

                for (int i = 0; i < MESHES; i++) {
                    release(h[i]);
                    if (!(leak && i == 0)) release(small[i]);
                }
                release(tlas);
                if (cycle == WARM) first = sample();
                if (cycle == CYCLES) last = sample();
                if (cycle % WARM == 0) {
                    struct sample s = sample();
                    printf("  cycle %3d: allocated %7.2f MiB, heaps %llu, residency %llu, footprint %7.2f MiB\n", cycle,
                           s.allocated / 1048576.0, s.heaps, s.resident, s.footprint / 1048576.0);
                }
            }
        }
        long long da = (long long)last.allocated - (long long)first.allocated, dh = (long long)(last.heaps - first.heaps),
                  dr = (long long)(last.resident - first.resident), df = (long long)last.footprint - (long long)first.footprint;
        printf("rt-memory-growth: %llu builds, %llu refits, %llu compactions, %llu top builds; growth after cycle %d: "
               "allocated %.2f MiB, heaps %lld, residency %lld, footprint %.2f MiB\n",
               built, refitted, compacted, tops, WARM, da / 1048576.0, dh, dr, df / 1048576.0);
        if (da > (16ll << 20) || dh > 1 || dr > 8 || df > (32ll << 20)) {
            printf("rt-memory-growth: FAIL (memory grows)\n");
            return 1;
        }
        return 0;
    }
}
OBJC
} > "$TMP/test.m"

/usr/bin/clang -arch arm64 -O2 -fobjc-arc -Wno-unguarded-availability-new -framework Foundation -framework Metal \
    -x objective-c "$TMP/test.m" -o "$TMP/test"

run() {
    name=$1
    shift
    echo "== $name =="
    env HAYT_METAL_NO_CACHE=1 "$@" "$TMP/test" "$DYLIB" 2>"$TMP/err" || { tail -n 20 "$TMP/err"; return 1; }
    case "$*" in *HAYT_METAL4_CMD=1*) grep -q "Metal 4 command path active" "$TMP/err" || echo "  (Metal 4 is not available here)" ;; esac
    grep -iE "validation|assert|failed" "$TMP/err" | head -5 || true
}
bad=0
run "Metal 3" HAYT_METAL4_CMD=0 || bad=1
run "Metal 3, structures in heaps" HAYT_METAL4_CMD=0 HAYT_METAL_AS_HEAP=1 || bad=1
run "Metal 4" HAYT_METAL4_CMD=1 || bad=1
run "Metal 4, narrow build lane" HAYT_METAL4_CMD=1 HAYT_MTL4_RT_LANE=1 || bad=1
run "Metal 4, wide build lane" HAYT_METAL4_CMD=1 HAYT_MTL4_RT_LANE=2 || bad=1
run "Metal 4, wide build lane, structures in heaps" HAYT_METAL4_CMD=1 HAYT_MTL4_RT_LANE=2 HAYT_METAL_AS_HEAP=1 || bad=1
[ "$bad" = 0 ] && echo "rt-memory-growth: PASS"
exit "$bad"
