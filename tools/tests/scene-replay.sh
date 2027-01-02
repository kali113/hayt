#!/bin/sh
# A scene captured in the bridge (bridge/metal/scene-capture.h) and run again without the program that made it
# (tools/metal/scene-replay): the same picture and the same memory at the same addresses, and a slower build found.
# The program here is made up: title memory under two addresses and through overlapping wraps, Metal's own buffers,
# pooled and single textures of every kind, ray structures refitted in the frame, memory the processor changes between
# the submissions, and releases in the middle. Apple Silicon, macOS 26; no window.
# BRIDGE_DYLIB: a built bridge (built here when unset).
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hayt-scene-replay.XXXXXX")
[ -n "${KEEP:-}" ] || trap 'rm -rf "$TMP"' EXIT
[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 26 ] || { echo "scene-replay: skipped (macOS 26 for Metal 4)"; exit 0; }

if [ -z "${BRIDGE_DYLIB:-}" ]; then
    sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/bridge" none > "$TMP/build.log" 2>&1 || { tail -20 "$TMP/build.log"; exit 1; }
    BRIDGE_DYLIB="$TMP/bridge/arm64-unix/hayt_metal.dylib"
fi

# Real programs, translated by this checkout (AIR_DUMP_DIR: where they are already).
if [ -z "${AIR_DUMP_DIR:-}" ]; then
    AIR_DUMP_DIR="$TMP/air"
    mkdir -p "$AIR_DUMP_DIR"
    (cd "$ROOT" && HAYT_AIR_DUMP_DIR="$AIR_DUMP_DIR" cargo test -p hayt-shader --locked --lib emit::air::lower::tests::air_direct_dump_fixture -- --ignored --exact > "$TMP/air.log" 2>&1) || { tail -20 "$TMP/air.log"; exit 1; }
fi

{
    cat <<'HDR'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
typedef uint64_t u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p; /^#define ABI /p; /^struct init_args /p; /^struct submit_args /p; /^struct wait_args /p; /^struct texture_args /p; /^struct new_buffer_args /p; /^struct view_args /p; /^struct buffer_view_args /p; /^struct wrap_args /p; /^struct release_args /p; /^struct present_args /p; /^struct sampler_args /p; /^struct rt_desc /p; /^struct structure_args /p; /^struct pipeline_args /p; /^struct depth_args /p; /^struct vertex_input /p; /^struct graphics_args {/,/^};/p' \
        "$ROOT"/bridge/metal/bridge-*.h
    cat <<'OBJC'
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "scene: line %d: %s\n", __LINE__, #c); exit(1); } } while (0)
static uint32_t (**calls)(void *);
static _Atomic u64 comp, errs, gpu_ns;
static u64 s[65536], n, last;
static u64 rnd(void) { static u64 x = 88172645463325252ull; x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }
static void op(u64 kind, const u64 *o, u64 k) { s[n++] = kind | (k + 1) << 16; memcpy(s + n, o, k * 8); n += k; }
#define OP(kind, ...) do { const u64 o_[] = { __VA_ARGS__ }; op(kind, o_, sizeof o_ / 8); } while (0)
static void barrier(void) { s[n++] = 2ull | 1ull << 16; }
static u64 submit(void)
{
    struct submit_args a = { .stream = (u64)(uintptr_t)s, .words = n };
    calls[7](&a);
    if (!a.ok) fprintf(stderr, "scene: stopped at word %llu (kind %llu)\n", a.bad, s[a.bad] & 0xffff);
    CHECK(a.ok);
    n = 0;
    return last = a.serial;
}
static void wait_all(void) { struct wait_args w = { last, 20000, 0 }; calls[8](&w); CHECK(w.done >= last && !errs); }
static struct wrap_args wrap(void *p, u64 len) { struct wrap_args a = { .va = (u64)(uintptr_t)p, .len = len, .ok = 1 }; calls[4](&a); CHECK(a.ok == 1); return a; }
static struct new_buffer_args buffer(u64 len) { struct new_buffer_args a = { .len = len }; calls[16](&a); CHECK(a.ok == 1); return a; }
static struct texture_args texture(MTLTextureType type, MTLPixelFormat f, u64 w, u64 h, u64 d, u64 layers, u64 levels, u64 samples, u64 usage, u64 storage)
{
    struct texture_args a = { .type = type, .format = f, .width = w, .height = h, .depth = d, .layers = layers, .levels = levels, .samples = samples, .usage = usage, .storage = storage };
    calls[9](&a);
    CHECK(a.ok == 1);
    return a;
}
// A program as the runtime hands it over: its library in an envelope with its entry's name.
static NSData *program(const char *name, const char *notes)
{
    NSData *library = [NSData dataWithContentsOfFile:[NSString stringWithFormat:@"%s/%s.metallib", getenv("AIR_DUMP_DIR"), name]];
    CHECK(library);
    uint32_t h[4] = { 0x52494148u, 4, (uint32_t)strlen(notes), (uint32_t)library.length };
    NSMutableData *d = [NSMutableData dataWithBytes:h length:16];
    [d appendBytes:"main" length:4];
    [d appendBytes:notes length:strlen(notes)];
    [d appendData:library];
    return d;
}
static u64 compute(const char *name)
{
    NSData *d = program(name, "{\"tg_size\":[1,1,1]}");
    struct pipeline_args a = { .dxil = (u64)(uintptr_t)d.bytes, .len = d.length };
    calls[6](&a);
    if (a.ok != 1) fprintf(stderr, "scene: %s: %s\n", name, a.err);
    CHECK(a.ok == 1);
    return a.handle;
}
static u64 graphics(const char *first, const char *pixel, int mesh, MTLPixelFormat color, MTLPixelFormat depth, u64 threads[3])
{
    NSData *f = program(first, mesh ? "{\"num_threads\":[1,1,1]}" : "{}"), *p = program(pixel, "{}");
    struct graphics_args a = { .kind = mesh ? 2 : 1, .first = (u64)(uintptr_t)f.bytes, .first_len = f.length, .fragment = (u64)(uintptr_t)p.bytes, .fragment_len = p.length,
                               .depth = depth, .stencil = depth, .samples = 1, .topology = 3 };
    a.colors[0] = color; a.blend[0] = 15ull << 27;
    calls[12](&a);
    if (a.ok != 1) fprintf(stderr, "scene: %s: %s\n", first, a.err);
    CHECK(a.ok == 1);
    if (threads) memcpy(threads, a.threads, 24);
    return a.handle;
}
static void release(u64 h) { struct release_args a = { h }; calls[5](&a); }
static u64 f2(float a, float b) { uint32_t x, y; memcpy(&x, &a, 4); memcpy(&y, &b, 4); return x | (u64)y << 32; }
static void pass(u64 color, u64 depth, int stencil, u64 w, u64 h, u64 samples, float v)      // a pass that only clears
{
    u64 o[52] = {0};
    if (color) { o[0] = color; o[2] = 1; o[3] = f2(v, 1 - v); o[4] = f2(v * v, 1); }
    u64 *d = o + 40; float deep = v * 0.5f; uint32_t bits; memcpy(&bits, &deep, 4);
    if (depth) { d[0] = depth; d[2] = 1; d[3] = bits; }
    if (stencil) { d[4] = depth; d[6] = 1; d[7] = 7; }
    o[48] = w; o[49] = h; o[50] = samples; o[51] = 1;
    op(5, o, 52);
    s[n++] = 6ull | 1ull << 16;
}
static void rect(u64 t, uint32_t x, uint32_t y, uint32_t w, uint32_t h, float v)              // a pass that draws
{
    OP(44, t, 0, 0, 1, 0, x | (u64)y << 32, w | (u64)h << 32, f2(v, 1 - v), f2(v * 0.25f, 1));
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        CHECK(argc == 2 && lib);
        calls = dlsym(lib, "__wine_unix_call_funcs");
        struct init_args ia = { .abi = ABI, .completion = (u64)(uintptr_t)&comp, .errors = (u64)(uintptr_t)&errs, .gpu_ns = (u64)(uintptr_t)&gpu_ns };
        snprintf(ia.cache, sizeof ia.cache, "%s", getenv("SCENE_CACHE"));
        calls[0](&ia);
        CHECK(ia.ok);

        // Title memory: 64 MiB, its first 4 MiB also at a second address; wraps that overlap.
        enum { M = 1 << 20 };
        char *title = mmap(NULL, 64 * M, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        for (u64 i = 0; i < 48 * M / 8; i++) ((u64 *)title)[i] = rnd() & 0x00ff00ff00ff00ffull;      // (the last 16 MiB stay zeros)
        mach_vm_address_t second = 0; vm_prot_t p0, p1;
        CHECK(!mach_vm_remap(mach_task_self(), &second, 4 * M, 0, VM_FLAGS_ANYWHERE, mach_task_self(), (mach_vm_address_t)title, FALSE, &p0, &p1, VM_INHERIT_COPY));

        // Holes in the addresses and ids, as hours of play leave them.
        static u64 held[1500];
        for (int i = 0; i < 9000; i++) {
            u64 k = rnd() % 1500, what = rnd() % 8;
            if (held[k]) release(held[k]);
            if (what < 3) held[k] = wrap(title + (rnd() % 2000) * 16384, (1 + rnd() % 64) * 16384).handle;
            else if (what == 3) held[k] = buffer(rnd() % 3 ? 65536 * (1 + rnd() % 8) : 1 + rnd() % 200000).handle;
            else if (what < 7) held[k] = texture(MTLTextureType2D, (rnd() & 1) ? MTLPixelFormatBC7_RGBAUnorm : MTLPixelFormatRGBA8Unorm, 64 << rnd() % 4, 64, 1, 1, 1, 1, MTLTextureUsageShaderRead, MTLStorageModePrivate).handle;
            else { struct structure_args a = { .op = 1, .size = 4096 * (1 + rnd() % 40) }; calls[22](&a); CHECK(a.ok); held[k] = a.handle; }
        }

        struct wrap_args a = wrap(title, 32 * M), b = wrap(title + 24 * M, 40 * M), c = wrap((void *)(uintptr_t)second, 4 * M);
        struct new_buffer_args pooled = buffer(4 * M), own = buffer(M + 4096), small = buffer(300);
        const u64 rt = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, rw = rt | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
        struct texture_args color = texture(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 1280, 720, 1, 1, 1, 1, rw, MTLStorageModePrivate),
            hdr = texture(MTLTextureType2D, MTLPixelFormatRGBA16Float, 2560, 1440, 1, 1, 1, 1, rw, MTLStorageModePrivate),
            deep = texture(MTLTextureType2D, MTLPixelFormatDepth32Float_Stencil8, 1280, 720, 1, 1, 1, 1, rt, MTLStorageModePrivate),
            many = texture(MTLTextureType2DMultisample, MTLPixelFormatRGBA8Unorm, 1280, 720, 1, 1, 1, 4, rt, MTLStorageModePrivate),
            big = texture(MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 8192, 4096, 1, 1, 1, 1, rt, MTLStorageModePrivate),
            mips = texture(MTLTextureType2DArray, MTLPixelFormatBC7_RGBAUnorm, 512, 512, 1, 3, 4, 1, MTLTextureUsageShaderRead, MTLStorageModePrivate),
            solid = texture(MTLTextureType3D, MTLPixelFormatR16Float, 64, 64, 64, 1, 1, 1, rw, MTLStorageModePrivate);
        struct texture_args wide = texture(MTLTextureType2D, MTLPixelFormatRGBA16Float, 1920, 1080, 1, 1, 1, 1, rw, MTLStorageModePrivate),
            shown = texture(MTLTextureType2D, MTLPixelFormatRGBA16Float, 1920, 1080, 1, 1, 1, 1, rw, MTLStorageModePrivate),
            motion = texture(MTLTextureType2D, MTLPixelFormatRG16Float, 1280, 720, 1, 1, 1, 1, rw, MTLStorageModePrivate);
        struct view_args view = { .texture = color.handle, .format = MTLPixelFormatRGBA8Unorm_sRGB, .type = MTLTextureType2D, .levels = 1, .slices = 1, .swizzle = 2 | 3 << 8 | 4 << 16 | 5 << 24 };
        calls[14](&view);
        struct buffer_view_args typed = { .buffer = a.handle, .offset = 65536, .width = 4096, .format = MTLPixelFormatRGBA32Float, .bytes_per_texel = 16 };
        calls[15](&typed);
        struct sampler_args sampler = { .min = 1, .mag = 1, .mip = 2, .anisotropy = 4, .normalized = 1, .lod_max = 0x42c80000 };
        calls[10](&sampler);
        CHECK(view.ok && typed.ok && sampler.ok);

        // Programs, and what they read through heaps: a texture and a sampler by their ids, buffers by their addresses.
        u64 reads = compute("tier2_tex_smp_dims"), group[3], draws = graphics("gfx_vs", "gfx_ps", 0, MTLPixelFormatRGBA8Unorm, MTLPixelFormatDepth32Float_Stencil8, NULL),
            meshes = graphics("gfx_ms", "gfx_ps", 1, MTLPixelFormatRGBA8Unorm, MTLPixelFormatDepth32Float_Stencil8, group);
        struct depth_args under = { .compare = MTLCompareFunctionAlways, .write = 1 };
        calls[13](&under);
        CHECK(under.ok);
        struct texture_args seen = texture(MTLTextureType2D, MTLPixelFormatRGBA32Float, 16, 8, 1, 1, 1, 1, MTLTextureUsageShaderRead, MTLStorageModePrivate);
        struct new_buffer_args heap = buffer(33554432 + 65536), samplers = buffer(65536), results = buffer(65536), records = buffer(65536);
        *(u64 *)(uintptr_t)(heap.cpu + 33554432) = seen.resource_id;
        *(u64 *)(uintptr_t)samplers.cpu = sampler.resource_id;
        for (int i = 0; i < 128; i++) memcpy(title + 14 * M + i * 16, (float[]){ 0.25f, 0.75f, 0.5f, 1 }, 16);
        OP(17, a.handle, 14 * M, 256, 2048, seen.handle, 0, 0, 0, 0, 0, 16, 8, 1);
        memcpy((void *)(uintptr_t)records.cpu, (uint32_t[]){ 1, 1, 1 }, 12);                       // a dispatch,
        memcpy((void *)(uintptr_t)(records.cpu + 64), (uint32_t[]){ 3, 1, 3, 0 }, 16);              // a draw,
        memcpy((void *)(uintptr_t)(records.cpu + 128), (uint32_t[]){ 3, 1, 0, 0, 0 }, 20);          // an indexed draw,
        memcpy((void *)(uintptr_t)(records.cpu + 192), (uint32_t[]){ 1, 1, 1 }, 12);                // a mesh dispatch,
        memcpy((void *)(uintptr_t)(records.cpu + 256), (uint16_t[]){ 0, 1, 2 }, 6);                 // and the indices

        // Before the capture: every kind of contents, and two ray structures under a third.
        for (u64 slice = 0; slice < 3; slice++) for (u64 l = 0; l < 4; l++) OP(17, a.handle, 8 * M + slice * 65536 * 16 + l * 65536 * 4, (512 >> l) * 4, (512ull >> l) * (512 >> l), mips.handle, l, slice, 0, 0, 0, 512 >> l, 512 >> l, 1);
        OP(17, a.handle, 12 * M, 128, 8192, solid.handle, 0, 0, 0, 0, 0, 64, 64, 64);
        pass(big.handle, 0, 0, 8192, 4096, 1, 0.3f);
        rect(big.handle, 100, 100, 5000, 2000, 0.7f);
        float *v = (float *)(title + 40 * M);
        for (int i = 0; i < 3000 * 9; i++) v[i] = (float)(rnd() % 1000) / 100.0f;
        u64 g[13] = { b.handle, 16 * M, 12, MTLAttributeFormatFloat3, 0, 0, 0, 3000, 1, 0, 0, 3000 * 36, 0 };
        struct rt_desc sizes[2] = { { .top = 0, .count = 1, .geometries = (u64)(uintptr_t)g, .usage = 1 }, { .top = 1, .count = 2, .usage = 1 } };
        struct structure_args q = { .op = 0, .count = 2, .descs = (u64)(uintptr_t)sizes };
        calls[22](&q);
        CHECK(q.ok);
        struct structure_args low[2] = { { .op = 1, .size = sizes[0].size }, { .op = 1, .size = sizes[0].size } }, top = { .op = 1, .size = sizes[1].size };
        calls[22](&low[0]); calls[22](&low[1]); calls[22](&top);
        CHECK(low[0].ok && low[1].ok && top.ok);
        for (int i = 0; i < 2; i++) { u64 o[18] = { low[i].handle, 1, sizes[0].scratch, 1, 0 }; memcpy(o + 5, g, sizeof g); op(29, o, 18); }
        struct { float m[12]; uint32_t options, mask, offset, table, id; u64 structure; } __attribute__((packed)) *in = (void *)(uintptr_t)pooled.cpu;
        for (int i = 0; i < 2; i++) { in[i].m[0] = in[i].m[4] = in[i].m[8] = 1; in[i].m[9] = i * 20; in[i].mask = 255; in[i].structure = low[i].resource_id; }
        ((uint32_t *)(uintptr_t)pooled.cpu)[1024] = 2;
        barrier();
        OP(30, top.handle, 1, sizes[1].scratch, pooled.handle, 0, pooled.handle, 4096, 2);
        submit();
        wait_all();

        // Frames of two submissions. The first asked for (HAYT_SCENE_CAPTURE_AT) is the third frame's first.
        u64 later = 0;
        for (int f = 0; f < 40; f++) {
            const u64 spent = gpu_ns;
            const float t = 0.1f * (float)(f + 1);
            memset(title + 30 * M, f + 1, 2 * M);                    // what the processor writes: seen through both wraps,
            memset((char *)(uintptr_t)second + M, 0x10 + f, 65536);  // through the second address,
            memset((void *)(uintptr_t)(own.cpu + 4096), f, 5000);    // in memory of Metal's,
            memset(title + 2 * M, 0, 32768);                         // and zeros over what was there
            pass(color.handle, deep.handle, 1, 1280, 720, 1, t);
            for (int i = 0; i < 24; i++) rect(color.handle, (uint32_t)(i * 50), (uint32_t)(i * 20 + f), 300, 200, t * (float)i / 24);
            pass(many.handle, 0, 0, 1280, 720, 4, t);
            barrier();
            for (int i = 0; i < 40; i++) { rect(hdr.handle, 0, 0, 2560, 1440, t + i); }
            OP(3, a.handle, 30 * M, pooled.handle, 2 * M, M);
            OP(3, c.handle, M, own.handle, 65536, 65536);
            OP(4, b.handle, 30 * M + (u64)f * 4096, 4096, 0x5a);
            barrier();
            {   // what the encoder is told by address lies on the stack and is gone by the next frame
                u64 top_level[4] = { results.gpu + (u64)f * 256, samplers.gpu, results.gpu + (u64)f * 256 + 128, samplers.gpu }, none[2] = { 0, 0 };
                OP(1, reads, heap.handle, samplers.handle, (u64)(uintptr_t)top_level, 16, 1, 1, 1, 1, 1, 1);
                barrier();
                OP(21, 2, records.handle, 0, 12, 1, 0, 0, 1, reads, heap.handle, samplers.handle, (u64)(uintptr_t)(top_level + 2), 16, 1, 1, 1);
                barrier();
                u64 o[52] = {0};
                o[0] = color.handle; o[40] = deep.handle; o[44] = deep.handle; o[48] = 1280; o[49] = 720; o[50] = o[51] = 1;
                op(5, o, 52);
                OP(7, draws, under.handle);
                OP(8, 0, 0, 0, 0, 0, 0, 0);
                OP(12, 1, 1);
                OP(11, f2(1, 1), f2(1, 1));
                OP(55, 0x3f80000000000000ull);
                for (u64 stage = 0; stage < 2; stage++) OP(13, stage, (u64)(uintptr_t)none, 16, heap.handle, samplers.handle);
                OP(22, 1, 0, a.handle, 0, 16);
                OP(47, results.handle, 1000);
                for (u64 i = 0; i < 6; i++) {
                    OP(9, 1, f2(100 + 200 * i, 50 + 10 * f), f2(180, 150), f2(0, 1));
                    OP(10, 1, (100 + 200 * i) | (u64)(50 + 10 * f) << 32, 150 | 130ull << 32);
                    if (i == 0) OP(14, 3, 3, 3, 1, 0);
                    if (i == 1) OP(15, 3, 3, 0, records.handle, 256, 1, 0, 0);
                    if (i == 2) OP(21, 0, records.handle, 64, 16, 1, 0, 0, 1, 3, 0, 0, 0, 0, 0, 0, 0);
                    if (i == 3) OP(21, 1, records.handle, 128, 20, 1, 0, 0, 1, 3, 0, records.handle, 256, 0, 0, 0, 0);
                    if (i == 4) { OP(7, meshes, under.handle); OP(13, 2, (u64)(uintptr_t)none, 16, heap.handle, samplers.handle); OP(16, 1, 1, 1, 1, 1, 1); }
                    if (i == 5) OP(21, 3, records.handle, 192, 12, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0);
                }
                OP(48, results.handle, 1000);
                s[n++] = 6ull | 1ull << 16;
                barrier();
                OP(49, results.handle, 0, 1000, 1, results.handle, 60000);
                OP(49, results.handle, 1, 1000, 1, results.handle, 60008);
                OP(46, big.handle, ~0ull, 1);
                barrier();
                OP(18, color.handle, 0, 0, 0, 0, 0, 1280, 720, 1, b.handle, 26 * M, 1280 * 4, 1280 * 720 * 4);
                submit();
                if (f == 1) { wait_all(); const float *got = (const float *)(uintptr_t)results.cpu; CHECK(got[0] == 0.25f && got[1] == 0.75f && got[32] == 0.25f);
                    for (int i = 0; i < 6; i++) { const uint8_t *px = (const uint8_t *)title + 50 * M + ((52 + 10 * f) * 1280 + 102 + 200 * i) * 4; if (px[0] != 64) { fprintf(stderr, "scene: draw %d: %d %d %d\n", i, px[0], px[1], px[2]); exit(1); } } }
            }
            if (!(f & 1)) wait_all();
            ((float *)(title + 40 * M))[f * 9] += 1;
            in[1].m[10] = t;
            struct wrap_args fresh = wrap(title + 5 * M, 65536);     // made in the frame, where one was just let go
            if (later) release(later);
            later = fresh.handle;
            u64 o[18] = { low[f & 1].handle, 0x101, sizes[0].scratch, 1, 0 };
            memcpy(o + 5, g, sizeof g);
            op(29, o, 18);
            barrier();
            OP(30, top.handle, 0x101, sizes[1].scratch, pooled.handle, 0, pooled.handle, 4096, 2);
            OP(35, low[f & 1].handle, pooled.handle, 8192);
            OP(3, fresh.handle, 0, small.handle, 0, 256);
            OP(42, 0);
            OP(27, color.handle, wide.handle, 1280, 720, 1920, 1080);
            if (getenv("SCENE_UPSCALE")) OP(28, color.handle, deep.handle, motion.handle, 0, 0, shown.handle, 1280 | 720ull << 32, 1920 | 1080ull << 32, 1280 | 720ull << 32, f2(0.25f, -0.25f), f2(1, 1), f2(1, 0), 0, f2(0.1f, 1000), 0);
            barrier();
            OP(20, color.handle, 0, 0, 0, 0, 0, 640, 360, 1, big.handle, 0, 0, 64 * (u64)f, 0, 0);
            OP(43, many.handle, 0, 0, color.handle, 0, 0);
            rect(color.handle, 200, 200, 500, 300 + (uint32_t)f, 1 - t);
            submit();
            wait_all();
            struct present_args pa = { .frame = (u64)f, .texture = getenv("SCENE_UPSCALE") ? shown.handle : (f & 1) ? wide.handle : color.handle };
            calls[3](&pa);
            usleep(100);
            printf("frame %d: %.3f ms\n", f, (gpu_ns - spent) / 1e6);
        }
        for (int i = 0; i < 1500; i++) if (held[i]) release(held[i]);
        printf("scene: done\n");
        fflush(stdout);
        _exit(0);
    }
}
OBJC
} > "$TMP/scene.m"
/usr/bin/clang -arch arm64 -O1 -fobjc-arc -Wall -Wno-unused-function "$TMP/scene.m" -framework Foundation -framework Metal -o "$TMP/scene"
export AIR_DUMP_DIR SCENE_CACHE="$TMP/cache" HAYT_SCENE_CAPTURE_DIR="$TMP/captures"
mkdir -p "$TMP/cache"
run() { HAYT_METAL4_CMD=1 HAYT_METAL_RT=1 "$@" "$TMP/scene" "$BRIDGE_DYLIB" > "$TMP/scene.log" 2>&1 || { tail -30 "$TMP/scene.log"; exit 1; }; }
tool="$ROOT/tools/macos/scene-replay.sh"
say() { echo "scene-replay: $*"; }

# Nothing asked for: nothing written.
run env
[ -z "$(ls "$TMP/captures" 2>/dev/null)" ] || { say "a capture nobody asked for"; exit 1; }

run env HAYT_SCENE_CAPTURE_AT=41:6
grep -q "scene captured: .* 2 frames, 6 submissions" "$TMP/scene.log" || { cat "$TMP/scene.log"; exit 1; }
one=$(ls -d "$TMP"/captures/2*)
cat "$one/notes.txt"
sh "$tool" "$one" --bridge "$BRIDGE_DYLIB" --loops 3 --png "$TMP/picture.png" > "$TMP/replay.log" 2>&1 || { cat "$TMP/replay.log"; exit 1; }
cat "$TMP/replay.log"
[ "$(grep -c 'the captured one$' "$TMP/replay.log")" = 2 ] && ! grep -q "NOT the captured" "$TMP/replay.log" || { say "not the same pictures"; exit 1; }
grep -q ": 0 of [1-9][0-9]* changed pages, 0 of [1-9][0-9]* pieces of textures, 0 of [1-9][0-9]* of ray structures differ" "$TMP/replay.log" || { say "not the same memory"; exit 1; }
test -s "$TMP/picture.png"
say "the same pictures and the same memory"

# As the key does it: from one present to the second after it.
export HAYT_SCENE_CAPTURE_DIR="$TMP/key"
run env HAYT_SCENE_CAPTURE_AT=p12
grep -q "scene captured: .* 2 frames, 4 submissions" "$TMP/scene.log" || { cat "$TMP/scene.log"; exit 1; }
sh "$tool" last --bridge "$BRIDGE_DYLIB" --loops 2 > "$TMP/key.log" 2>&1 || { cat "$TMP/key.log"; exit 1; }
[ "$(grep -c ', the captured one$' "$TMP/key.log")" = 2 ] || { cat "$TMP/key.log"; exit 1; }
say "two whole frames by the key"

# The upscaler keeps pictures of its own that a capture does not hold: it runs, its first picture may differ.
export HAYT_SCENE_CAPTURE_DIR="$TMP/upscaled"
SCENE_UPSCALE=1; export SCENE_UPSCALE
run env HAYT_SCENE_CAPTURE_AT=41:6
unset SCENE_UPSCALE
sh "$tool" last --bridge "$BRIDGE_DYLIB" --loops 3 > "$TMP/upscale.log" 2>&1 || { cat "$TMP/upscale.log"; exit 1; }
grep -E "picture|memory at|all:" "$TMP/upscale.log"
say "the upscaler runs"

# One build against itself, then against one that does each copy between textures many times over.
[ "${SLOWER:-1}" = 1 ] || exit 0
export HAYT_SCENE_CAPTURE_DIR="$TMP/captures"
mkdir -p "$TMP/slow/bridge" "$TMP/slow/tools"
for part in "$ROOT"/bridge/*; do cp -R "$part" "$TMP/slow/bridge/"; done
cp -R "$ROOT/tools/metal" "$ROOT/tools/macos" "$TMP/slow/tools/"
python3 - "$TMP/slow/bridge/metal/mtl4-cmd-submit.h" "${SLOWER_BY:-240}" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
at = text.index("case K_COPY_TEXTURE: {")
call = re.compile(r"\[ce4 copyFromTexture:.*?\];", re.S).search(text, at)
text = text[:call.start()] + "for (int again = 0; again < " + sys.argv[2] + "; again++) { [ce4 barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionNone]; " + call.group(0) + " }" + text[call.end():]
open(sys.argv[1], "w").write(text)
PY
sh "$TMP/slow/tools/macos/build-metal-bridge.sh" "$TMP/slower" none > "$TMP/slow.log" 2>&1 || { tail -20 "$TMP/slow.log"; exit 1; }
sh "$tool" "$one" --bridge "$BRIDGE_DYLIB" --against "$BRIDGE_DYLIB" --loops "${LOOPS:-30}" > "$TMP/same.log" 2>&1 || { cat "$TMP/same.log"; exit 1; }
sh "$tool" "$one" --bridge "$BRIDGE_DYLIB" --against "$TMP/slower" --loops "${LOOPS:-30}" > "$TMP/slower.log" 2>&1 || { cat "$TMP/slower.log"; exit 1; }
# What the slower build takes when nothing is captured or replayed.
live() { awk '/^frame/ && $2 + 0 >= 10 { print $3 }' "$TMP/scene.log" | sort -n | awk '{ v[NR] = $1 } END { print v[int((NR + 1) / 2)] }'; }
run env; fast=$(live)
was=$BRIDGE_DYLIB; BRIDGE_DYLIB="$TMP/slower/arm64-unix/hayt_metal.dylib"; run env; slow=$(live); BRIDGE_DYLIB=$was
echo "live, the middle of 30 frames: $fast ms, slower build $slow ms a frame"
grep -hE "^all|^frame|pictures of" "$TMP/same.log" "$TMP/slower.log"
grep -q "pictures of A and B: the same" "$TMP/slower.log" || { say "the slower build draws something else"; exit 1; }
found=$(awk '/^frame 1/ { sub(/.*B - A /, ""); print $1 + 0 }' "$TMP/slower.log")
awk -v live="$(echo "$slow $fast" | awk '{ print $1 - $2 }')" -v found="$found" 'BEGIN { exit !(found > 0.5 && found > live * 0.6 && found < live * 1.5) }' \
    || { say "a slower build was not found ($found ms)"; exit 1; }
say "a slower build is found"
