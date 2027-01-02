#!/bin/sh
# bridge/metal/switch-in-play.h: what the bridge encodes for the same commands with each bit set is, call for call, what it
# encodes with the settings of upstream's main, and with the bits taken back what it encodes with ours; flipping between
# submissions leaves what the GPU writes the same and makes no error. Then the file: written whole, read back. Apple
# Silicon with ray tracing, macOS 26; no window. BRIDGE_DYLIB: a built bridge.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hayt-switch-in-play.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

# Both sides name the same bits.
for bit in SERIAL:1 REFIT:2 LANE:4 HAND:8 GRID:16; do
    grep -q "SIP_${bit%:*} = ${bit#*:}," "$ROOT/bridge/metal/switch-in-play.h"
    grep -q "pub(crate) const ${bit%:*}: u32 = ${bit#*:};" "$ROOT/crates/hayt-gpu/src/switch_in_play.rs"
done

{
    cat <<'HDR'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <math.h>
#include <objc/runtime.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef uint64_t u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct new_buffer_args /p; /^struct structure_args /p; /^struct rt_desc /p' \
        "$ROOT"/bridge/metal/bridge-*.h "$ROOT/bridge/metal/heap-pools.h"
    sed -n '/^struct qo_[a-z]* {.*};/p' "$ROOT/bridge/metal/queue-overlap.h"
    sed -n '/^enum {$/,/^};$/p' "$ROOT/bridge/metal/switch-in-play.h"
    echo 'enum {'
    awk '/^    K_DISPATCH = 1,/{on=1} on && /^};/{exit} on{sub(/\/\/.*/, ""); print}' "$ROOT/bridge/metal/bridge-pipelines.h"
    echo '};'
    cat <<'OBJC'
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "switch-in-play: %s: ", #c); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } } while (0)
static uint32_t (**calls)(void *);
static u64 s[4096], n;
static void put(u64 kind, const u64 *o, u64 count) { s[n++] = kind | (count + 1) << 16; for (u64 i = 0; i < count; i++) s[n++] = o[i]; }

// What the bridge calls on Metal's encoders, a letter each.
static char said[1 << 16];
static size_t said_n;
static int listen;
static void say(char c) { if (listen && said_n + 1 < sizeof(said)) { said[said_n++] = c; said[said_n] = 0; } }
typedef void (*barrier_fn)(id, SEL, MTLStages, MTLStages, MTL4VisibilityOptions);
typedef void (*fence_fn)(id, SEL, id, MTLStages);
typedef void (*plain_fn)(id, SEL);
typedef void (*groups_fn)(id, SEL, MTLSize, MTLSize);
typedef void (*amplify_fn)(id, SEL, NSUInteger, const void *);
static void hook(Class c, int render)
{
    SEL b = @selector(barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:), w = @selector(waitForFence:beforeEncoderStages:),
        e = @selector(endEncoding), d = @selector(dispatchThreadgroups:threadsPerThreadgroup:), a = @selector(setVertexAmplificationCount:viewMappings:);
    Method m = class_getInstanceMethod(c, b);
    CHECK(m, "no barrier method");
    barrier_fn bf = (barrier_fn)method_getImplementation(m);
    method_setImplementation(m, imp_implementationWithBlock(^(id o, MTLStages x, MTLStages y, MTL4VisibilityOptions v) { say('b'); bf(o, b, x, y, v); }));
    m = class_getInstanceMethod(c, w);
    fence_fn wf = (fence_fn)method_getImplementation(m);
    method_setImplementation(m, imp_implementationWithBlock(^(id o, id f, MTLStages x) { say('w'); wf(o, w, f, x); }));
    m = class_getInstanceMethod(c, e);
    plain_fn ef = (plain_fn)method_getImplementation(m);
    method_setImplementation(m, imp_implementationWithBlock(^(id o) { say('|'); ef(o, e); }));
    if (render) {
        m = class_getInstanceMethod(c, a);
        amplify_fn af = (amplify_fn)method_getImplementation(m);
        method_setImplementation(m, imp_implementationWithBlock(^(id o, NSUInteger k, const void *v) { say('L'); af(o, a, k, v); }));
    } else {
        m = class_getInstanceMethod(c, d);
        groups_fn df = (groups_fn)method_getImplementation(m);
        method_setImplementation(m, imp_implementationWithBlock(^(id o, MTLSize g, MTLSize t) { say('d'); df(o, d, g, t); }));
    }
}

static u64 pipes[4], trace, lamp, out, structure_ids[2], bottom_h, top_h, inst, count_h, geometry[13], scratch[2];
static uint32_t *cpu;
static void dispatch(u64 pipe, u64 *args, u64 bytes, int traces)
{
    u64 o[11] = { pipe, 0, 0, (u64)(uintptr_t)args, bytes, 64, 1, 1, 64, 1, 1 };
    put(K_DISPATCH, o, 11);
    if (traces) s[n - 12] |= 1ull << 32;
}
static u64 submit(void)
{
    struct submit_args a = { .stream = (u64)(uintptr_t)s, .words = n };
    CHECK(!calls[7](&a) && a.ok, "refused at word %llu", a.bad);
    struct wait_args w = { .serial = a.serial, .timeout_ms = 10000 };
    CHECK(!calls[8](&w) && w.done >= a.serial, "the GPU did not finish");
    n = 0;
    return a.serial;
}
// The three streams: programs one after the other with one barrier of the title's; a structure built with a mark that it
// may go beside, a program that has nothing to do with it and one that traces it; lamps drawn into a grid without targets.
static u64 args[8][1];
static void record(int which, int marks)
{
    if (which == 0) {
        for (int i = 0; i < 8; i++) {
            args[i][0] = out + 4096 * (u64)i;
            if (i == 5) put(K_BARRIER, NULL, 0);
            dispatch(pipes[i % 3 == 2 ? 1 : i % 3], args[i], 8, 0);
        }
    } else if (which == 1) {
        static u64 hits[2];
        u64 part[32], np = 0;
        part[np++] = K_BUILD_BOTTOM | (u64)(1 + 5 + 13) << 16;
        const u64 bb[5] = { bottom_h, 0, scratch[0], 1, 0 };
        memcpy(part + np, bb, sizeof(bb)); np += 5;
        memcpy(part + np, geometry, sizeof(geometry)); np += 13;
        part[np++] = K_BUILD_TOP | 9ull << 16;
        const u64 bt[8] = { top_h, 0, scratch[1], inst, 0, count_h, 0, 1 };
        memcpy(part + np, bt, sizeof(bt)); np += 8;
        args[0][0] = out;
        dispatch(pipes[0], args[0], 8, 0);
        if (marks) put(K_RT_LANE, (u64[]){ np }, 1);
        memcpy(s + n, part, np * 8); n += np;
        put(K_BARRIER, NULL, 0);
        args[1][0] = out + 4096;
        dispatch(pipes[1], args[1], 8, 0);
        put(K_BARRIER, NULL, 0);
        hits[0] = out + 8192; hits[1] = structure_ids[1];
        dispatch(trace, hits, 16, marks);
    } else {
        u64 o[52] = { 0 };
        o[48] = 40; o[49] = 23; o[50] = 1; o[51] = 1;
        put(K_PASS, o, 52);
        put(K_VIEWPORTS, (u64[]){ 1, 0, 0x41b8000042200000ull, 0x3f80000000000000ull }, 4);
        put(K_SCISSORS, (u64[]){ 1, 0, 40 | 23ull << 32 }, 3);
        put(K_RENDER_PIPELINE, (u64[]){ lamp, 0 }, 2);
        args[2][0] = out + 12288;
        put(K_ARGS, (u64[]){ 1, (u64)(uintptr_t)args[2], 8, 0, 0 }, 5);
        for (int i = 0; i < 4; i++) put(K_DRAW, (u64[]){ 3, 0, 3, 1, (u64)i }, 5);
        put(K_END_PASS, NULL, 0);
    }
}
static void bits(uint32_t v, u64 percent) { struct qo_args a = { .op = 5, .id = v, .count = percent }; CHECK(!calls[38](&a) && a.ok && a.now, "op 5"); }
static u64 buffer(u64 len, void **at) { struct new_buffer_args a = { .len = len }; CHECK(!calls[16](&a) && a.ok, "no buffer"); *at = (void *)(uintptr_t)a.cpu; return a.handle; }

int main(int argc, char **argv)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev.supportsRaytracing || ![dev supportsFamily:(MTLGPUFamily)5002]) { puts("skip"); return 0; }
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        CHECK(lib && (calls = dlsym(lib, "__wine_unix_call_funcs")), "%s", dlerror());
        static _Atomic u64 comp, errs, gpu_ns;
        struct init_args ia = { .abi = ABI, .completion = (u64)(uintptr_t)&comp, .errors = (u64)(uintptr_t)&errs, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        CHECK(!calls[0](&ia) && ia.ok, "%s", ia.err);
        NSError *err = nil;
        id<MTLLibrary> l = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nusing namespace metal::raytracing;\n"
            "struct A { device uint *to; instance_acceleration_structure s; };\n"
            "constant uint add [[function_constant(0)]];\n"
            "kernel void work(constant A &a [[buffer(2)]], uint i [[thread_position_in_grid]]) { a.to[i % 1024] = (i % 1024) * 3 + add; }\n"
            "kernel void hit(constant A &a [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
            "    intersector<instancing, triangle_data> x; auto h = x.intersect(ray(float3(0.1, 0.1, 0), float3(0, 0, 1), 0, 100), a.s, 0xff);\n"
            "    a.to[i % 1024] = h.type == intersection_type::none ? 1 : as_type<uint>(h.distance); }\n"
            "vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }\n"
            "struct L { device atomic_uint *to; };\n"
            "fragment void f(float4 p [[position]], constant L &a [[buffer(2)]]) { atomic_fetch_add_explicit(a.to + uint(p.y) * 40 + uint(p.x), 1, memory_order_relaxed); }\n"
            options:nil error:&err];
        CHECK(l, "%s", err.localizedDescription.UTF8String);
        for (uint32_t k = 0; k < 2; k++) {
            MTLFunctionConstantValues *c = [MTLFunctionConstantValues new];
            [c setConstantValue:&k type:MTLDataTypeUInt atIndex:0];
            pipes[k] = (u64)(uintptr_t)(__bridge_retained void *)[dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"work" constantValues:c error:&err] error:&err];
        }
        trace = (u64)(uintptr_t)(__bridge_retained void *)[dev newComputePipelineStateWithFunction:[l newFunctionWithName:@"hit"] error:&err];
        MTLRenderPipelineDescriptor *rd = [MTLRenderPipelineDescriptor new];
        rd.vertexFunction = [l newFunctionWithName:@"v"];
        rd.fragmentFunction = [l newFunctionWithName:@"f"];
        rd.maxVertexAmplificationCount = 2;
        rd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        lamp = (u64)(uintptr_t)(__bridge_retained void *)[dev newRenderPipelineStateWithDescriptor:rd error:&err];
        CHECK(pipes[0] && pipes[1] && trace && lamp, "%s", err.localizedDescription.UTF8String);

        void *vb_cpu, *inst_cpu, *count_cpu, *out_cpu;
        struct new_buffer_args oa = { .len = 65536 };
        CHECK(!calls[16](&oa) && oa.ok, "no buffer");
        out_cpu = (void *)(uintptr_t)oa.cpu; cpu = out_cpu;
        out = ((__bridge id<MTLBuffer>)(void *)(uintptr_t)oa.handle).gpuAddress;
        const u64 vb = buffer(4096, &vb_cpu);
        inst = buffer(4096, &inst_cpu); count_h = buffer(4096, &count_cpu);
        const float tri[9] = { -1, -1, 5, 3, -1, 5, -1, 3, 5 };
        memcpy(vb_cpu, tri, sizeof(tri));
        const u64 g[13] = { vb, 0, 12, 30, 0, 0, 0, 1, 1, 0, 0, 36, 0 };
        memcpy(geometry, g, sizeof(g));
        struct rt_desc rds[2] = { { .top = 0, .count = 1, .geometries = (u64)(uintptr_t)geometry }, { .top = 1, .count = 1 } };
        struct structure_args sz = { .op = 0, .count = 2, .descs = (u64)(uintptr_t)rds };
        CHECK(!calls[22](&sz) && sz.ok, "no sizes");
        struct structure_args bottom = { .op = 1, .size = rds[0].size }, top = { .op = 1, .size = rds[1].size };
        CHECK(!calls[22](&bottom) && bottom.ok && !calls[22](&top) && top.ok, "no structures");
        bottom_h = bottom.handle; top_h = top.handle; structure_ids[1] = top.resource_id;
        scratch[0] = rds[0].scratch; scratch[1] = rds[1].scratch;
        uint32_t *r = inst_cpu;
        memset(r, 0, 72);
        r[0] = r[5] = r[10] = 0x3f800000u; r[13] = 0xff;
        memcpy(r + 16, &bottom.resource_id, 8);
        *(uint32_t *)count_cpu = 1;

        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        [cb beginCommandBufferWithAllocator:[dev newCommandAllocator]];
        id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
        Class compute = object_getClass(ce);
        [ce endEncoding];
        MTL4RenderPassDescriptor *pd = [MTL4RenderPassDescriptor new];
        pd.renderTargetWidth = pd.renderTargetHeight = 16; pd.defaultRasterSampleCount = 1;
        id<MTL4RenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pd];
        Class render = object_getClass(re);
        [re endEncoding];
        [cb endCommandBuffer];
        hook(compute, 0);
        if (render != compute) hook(render, 1);

        // argv[2]: "main": with main's settings in the environment and streams without our marks.
        const int as_main = !strcmp(argv[2], "main");
        static const struct { const char *name; uint32_t bit; } streams[3] = { { "serial", SIP_SERIAL }, { "lane", SIP_LANE }, { "grid", SIP_GRID } };
        uint32_t want[3][1024] = { { 0 } };
        for (int k = 0; k < 3; k++) for (int step = 0; step < (as_main ? 1 : 4); step++) {
            // Ours, this bit, all bits, ours again.
            bits(as_main || step == 0 || step == 3 ? 0 : step == 1 ? streams[k].bit : 31, (u64)(1 + step));
            memset(out_cpu, 0, 65536);
            record(k, !as_main);
            said_n = 0; said[0] = 0; listen = 1;
            submit();
            listen = 0;
            printf("%s %s %s\n", streams[k].name, as_main ? "main" : step == 0 ? "ours" : step == 1 ? "bit" : step == 2 ? "all" : "back", said);
            const uint32_t *got = cpu + (k == 0 ? 0 : k == 1 ? 2048 : 3072);
            if (!step) memcpy(want[k], got, 4096);
            CHECK(!memcmp(want[k], got, 4096), "%s: other results", streams[k].name);
            if (k == 0) for (int i = 0; i < 8; i++) CHECK(cpu[1024 * i + 63] == 63 * 3 + (i % 3 == 1 || i % 3 == 2), "program %d wrote %u", i, cpu[1024 * i + 63]);
            if (k == 1) CHECK(fabsf(((const float *)got)[0] - 5) < 0.01f, "the ray hit at %g", ((const float *)got)[0]);
            if (k == 2) for (int i = 0; i < 40 * 23; i++) CHECK(got[i] == 4, "cell %d: %u lamps", i, got[i]);
        }
        if (!as_main) {
            // Flipping at every submission.
            for (int i = 0; i < 400; i++) {
                bits((uint32_t)(i * 7) % 32, 0);
                record(i % 3, 1);
                if (i % 3 == 1) ((float *)vb_cpu)[2] = ((float *)vb_cpu)[5] = ((float *)vb_cpu)[8] = (float)(2 + i % 5);
                submit();
                const float d = (float)(2 + i % 5);
                if (i % 3 == 1) CHECK(fabsf(((const float *)cpu)[2048] - d) < 0.01f, "submission %d: the ray met an older structure", i);
            }
            bits(0, 0);
            // The rows name the pipelines, and the structures' encoder.
            static struct qo_row rows[8192];
            struct qo_args id = { .op = 0, .id = 999 }, a = { .op = 1 };
            calls[38](&id);
            record(1, 1); submit();
            for (int i = 0, done = 0; i < 1000 && !done; i++, usleep(1000)) {
                a = (struct qo_args){ .op = 1, .at = (u64)(uintptr_t)rows, .count = 8192 };
                calls[38](&a);
                done = a.count && rows[a.count - 1].submission == 999;
            }
            u64 table[8] = { 0 };
            struct qo_args t = { .op = 8, .at = (u64)(uintptr_t)table, .count = 8 };
            calls[38](&t);
            CHECK(t.count == 3, "%llu pipelines", t.count);
            int rays = 0, named = 0;
            for (u64 i = 0; i < a.count; i++) if (rows[i].submission == 999) {
                if (rows[i].kind == 3 && rows[i].pipe == 1) rays++;
                if (rows[i].kind != 15 && rows[i].pipe >= 2) { const u64 p = table[rows[i].pipe - 2]; named |= p == pipes[0] ? 1 : p == pipes[1] ? 2 : p == trace ? 4 : 8; }
            }
            CHECK(rays == 1 && named == 7, "%d rows of structures, pipelines %d", rays, named);
            // The file.
            struct qo_args f = { .op = 6, .at = (u64)(uintptr_t)"first text", .count = 10, .id = (u64)(uintptr_t)argv[3] };
            CHECK(!calls[38](&f) && f.ok, "not written");
            f = (struct qo_args){ .op = 6, .at = (u64)(uintptr_t)"second", .count = 6, .id = (u64)(uintptr_t)argv[3] };
            CHECK(!calls[38](&f) && f.ok, "not written again");
            char back[64] = "";
            f = (struct qo_args){ .op = 7, .at = (u64)(uintptr_t)back, .count = 63, .id = (u64)(uintptr_t)argv[3] };
            CHECK(!calls[38](&f) && f.count == 6 && !strcmp(back, "second"), "read back %s", back);
            CHECK([[NSFileManager.defaultManager contentsOfDirectoryAtPath:@(argv[3]) error:nil] isEqual:@[ @"switch-in-play.txt" ]], "other files beside it");
        }
        CHECK(!atomic_load(&errs), "GPU errors");
        return 0;
    }
}
OBJC
} > "$TMP/check.m"

DYLIB="${BRIDGE_DYLIB:-}"
if [ ! -f "$DYLIB" ]; then
    sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none
    DYLIB="$TMP/out/arm64-unix/hayt_metal.dylib"
fi
/usr/bin/clang -arch arm64 -mmacosx-version-min=26.0 -O2 -fobjc-arc -Wall -Werror -Wno-unused-function -Wno-unused-macros "$TMP/check.m" \
    -framework Foundation -framework Metal -o "$TMP/check"
mkdir "$TMP/file"
export HAYT_METAL4_CMD=1 HAYT_METAL_NO_CACHE=1
HAYT_METAL_SERIAL_COMPUTE=pipeline HAYT_MTL4_RT_LANE=1 HAYT_METAL_GRID_LAYERS=16 "$TMP/check" "$DYLIB" ours "$TMP/file" > "$TMP/ours" 2> "$TMP/err" || { cat "$TMP/err" "$TMP/ours" >&2; exit 1; }
if grep -q '^skip' "$TMP/ours"; then echo "switch-in-play: skipped, no ray tracing or Metal 4 here"; exit 0; fi
HAYT_METAL_SERIAL_COMPUTE=0 HAYT_MTL4_RT_LANE=0 HAYT_METAL_GRID_LAYERS=0 "$TMP/check" "$DYLIB" main "$TMP/file" > "$TMP/main" 2> "$TMP/err" || { cat "$TMP/err" "$TMP/main" >&2; exit 1; }
cat "$TMP/ours" "$TMP/main"
said() { sed -n "s/^$2 $3 //p" "$TMP/$1"; }
for k in serial lane grid; do
    [ "$(said ours $k ours)" != "$(said ours $k bit)" ] || { echo "switch-in-play: $k: the bit changes nothing" >&2; exit 1; }
    [ "$(said ours $k bit)" = "$(said main $k main)" ] || { echo "switch-in-play: $k: with its bit not what main encodes" >&2; exit 1; }
    [ "$(said ours $k back)" = "$(said ours $k ours)" ] || { echo "switch-in-play: $k: not ours again" >&2; exit 1; }
done
echo "switch-in-play: ok"
