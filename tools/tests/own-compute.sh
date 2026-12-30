#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# The compute programs of our own (crates/hayt-shader/src/own_compute/) on this Mac's graphics chip: each envelope goes
# through the bridge's own pipeline call, runs over made-up pictures and constants bound as the list binds them, and is
# compared with the same work done plainly on the processor. Sizes that are not multiples of the thread group, a
# picture smaller than its textures are among the inputs. First, Hayt's own translations of two synthetic console
# programs run beside the kernels' helpers: one reads and writes typed buffers in every format a view can have, one
# reaches constant buffers, textures and samplers through two tables; both sides must leave the same bytes.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-own-compute.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

HAYT_BRIDGE_ARCH=arm64 sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none >/dev/null
payload() { (cd "$ROOT" && cargo run --quiet --locked -p hayt-shader --example own_compute -- "$@") }
(cd "$ROOT" && HAYT_OWN_DUMP_DIR="$TMP" cargo test --quiet --locked -p hayt-shader --lib own_compute_dump_fixtures -- --ignored) >/dev/null
cp "$ROOT/bridge/metal/own/common.metal" "$TMP/common.metal"
payload 117143a278e9a631 > "$TMP/sky.hmsl"
payload 117143a278e9a631 typed-one > "$TMP/sky-one.hmsl"
payload 8cb27ccf2d50c606 > "$TMP/probes.hmsl"
payload 8cb27ccf2d50c606 typed-one > "$TMP/probes-one.hmsl"
payload 488b12f581b37bfc > "$TMP/hidden.hmsl"
payload fd46520032208bed > "$TMP/grid.hmsl"
payload fd46520032208bed plain-edges > "$TMP/grid-plain.hmsl"
payload 577248728544d74b > "$TMP/haze.hmsl"

{
    cat <<'HDR'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <vector>
#include <algorithm>
typedef uint64_t u64;
HDR
    sed -n '/^#define HAYT_BRIDGE_ABI_VERSION /p' "$ROOT/bridge/metal/bridge-config.h"
    sed -n '/^#define ABI /p; /^struct init_args /p' "$ROOT/bridge/metal/bridge-preamble.h"
    sed -n '/^struct pipeline_args /p' "$ROOT/bridge/metal/bridge-pipelines.h"
    cat <<'OBJC'
typedef struct { float x, y, z, w; } F4;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static uint32_t (**calls)(void *);
static int bad;

static void is(bool right, const char *what) { if (!right) { bad++; printf("wrong: %s\n", what); } }
static unsigned seed = 12345;
static float rnd() { seed = seed * 1664525u + 1013904223u; return (float)(seed >> 8) / 16777216.0f; }
static float rnd(float a, float b) { return a + (b - a) * rnd(); }
static uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float fbits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static float sat(float x) { return fminf(fmaxf(x, 0), 1); }

// A texture of RGBA32Float, the CPU's copy beside it: reads outside give zeros.
struct Tex {
    int w, h, d; std::vector<F4> at; id<MTLTexture> t;
    Tex() : w(0), h(0), d(0) {}
    Tex(int w_, int h_, int d_ = 1, MTLTextureType type = MTLTextureType2D) : w(w_), h(h_), d(d_), at((size_t)w_ * h_ * d_) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor new];
        td.textureType = type;
        td.pixelFormat = MTLPixelFormatRGBA32Float;
        td.width = w; td.height = h;
        if (type == MTLTextureType3D) td.depth = d;
        if (type == MTLTextureType2DArray) td.arrayLength = d;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        td.storageMode = MTLStorageModeShared;
        t = [dev newTextureWithDescriptor:td];
    }
    F4 get(int x, int y, int z = 0) const {
        if (x < 0 || y < 0 || z < 0 || x >= w || y >= h || z >= d) return F4{0, 0, 0, 0};
        return at[((size_t)z * h + y) * w + x];
    }
    F4 &ref(int x, int y, int z = 0) { return at[((size_t)z * h + y) * w + x]; }
    void up() {
        for (int z = 0; z < d; z++) {
            const bool vol = t.textureType == MTLTextureType3D;
            [t replaceRegion:MTLRegionMake3D(0, 0, vol ? z : 0, w, h, 1) mipmapLevel:0 slice:vol ? 0 : z
                   withBytes:&at[(size_t)z * w * h] bytesPerRow:w * 16 bytesPerImage:0];
        }
    }
    std::vector<F4> down() const {
        std::vector<F4> out(at.size());
        for (int z = 0; z < d; z++) {
            const bool vol = t.textureType == MTLTextureType3D;
            [t getBytes:&out[(size_t)z * w * h] bytesPerRow:w * 16 bytesPerImage:0
                 fromRegion:MTLRegionMake3D(0, 0, vol ? z : 0, w, h, 1) mipmapLevel:0 slice:vol ? 0 : z];
        }
        return out;
    }
    // The nearest texel to a place in the picture, clamped at the edges.
    F4 point(float u, float v, float s = 0.5f) const {
        const int x = std::min(std::max((int)floorf(u * w), 0), w - 1), y = std::min(std::max((int)floorf(v * h), 0), h - 1);
        const int z = std::min(std::max((int)floorf(s * d), 0), d - 1);
        return get(x, y, z);
    }
};

// A view of memory: dwords, and the length the descriptor says.
struct Buf {
    std::vector<uint32_t> at; id<MTLBuffer> b; size_t bytes;
    Buf() : bytes(0) {}
    explicit Buf(size_t dwords) : at(dwords, 0), bytes(dwords * 4) {}
    void f(size_t byte, float v) { at[byte / 4] = bits(v); }
    void u(size_t byte, uint32_t v) { at[byte / 4] = v; }
    uint32_t word(size_t byte) const { return byte + 4 <= bytes ? at[byte / 4] : 0; }
    float load(size_t byte) const { return fbits(word(byte)); }
    void up() { b = [dev newBufferWithBytes:at.data() length:at.size() * 4 options:MTLResourceStorageModeShared]; }
};

// The view heap's twin and the top-level buffer, as the translation reads them.
struct Binds {
    id<MTLBuffer> heap, top, samplers;
    std::vector<id<MTLResource>> used;
    static const uint32_t SLOTS = 1u << 21;
    Binds() {
        heap = [dev newBufferWithLength:(NSUInteger)SLOTS * 32 options:MTLResourceStorageModeShared];
        top = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        samplers = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        memset(heap.contents, 0, heap.length);
        memset(top.contents, 0, top.length);
        const uint64_t at = samplers.gpuAddress;
        memcpy((char *)top.contents + 32, &at, 8);
        used.push_back(samplers);
    }
    void table(int user, uint32_t byte) { ((uint32_t *)top.contents)[user] = byte; }
    uint32_t slot(int user, uint32_t at) { return (((uint32_t *)top.contents)[user] + at) >> 5; }
    void texture(int user, uint32_t at, id<MTLTexture> t) {
        uint64_t e[2] = { t.gpuResourceID._impl, 0 };
        memcpy((char *)heap.contents + (size_t)(SLOTS + slot(user, at)) * 16, e, 16);
        used.push_back(t);
    }
    void buffer(int user, uint32_t at, Buf &b) {
        b.up();
        uint64_t e[2] = { b.b.gpuAddress, b.bytes };
        memcpy((char *)heap.contents + (size_t)slot(user, at) * 16, e, 16);
        used.push_back(b.b);
    }
    id<MTLSamplerState> keep[4];
    void sampler(int n, bool linear) {
        MTLSamplerDescriptor *sd = [MTLSamplerDescriptor new];
        sd.minFilter = sd.magFilter = linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        sd.sAddressMode = sd.tAddressMode = sd.rAddressMode = MTLSamplerAddressModeClampToEdge;
        sd.supportArgumentBuffers = YES;
        keep[n] = [dev newSamplerStateWithDescriptor:sd];
        uint64_t e[2] = { keep[n].gpuResourceID._impl, 0 };
        memcpy((char *)samplers.contents + n * 16, e, 16);
    }
};

struct Pipe { id<MTLComputePipelineState> state; MTLSize group; };

static Pipe pipeline(NSString *dir, const char *name)
{
    NSData *d = [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:@(name)]];
    struct pipeline_args a = {};
    a.dxil = (uintptr_t)d.bytes;
    a.len = d.length;
    if (!d || calls[6](&a) || a.ok != 1 || !a.handle) {
        printf("wrong: %s: %s\n", name, a.err);
        exit(1);
    }
    return Pipe{ (__bridge id)(void *)(uintptr_t)a.handle, MTLSizeMake(a.threads_x, a.threads_y, a.threads_z) };
}

static void run(const Pipe &p, Binds &b, int gx, int gy)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p.state];
    [e setBuffer:b.heap offset:0 atIndex:0];
    [e setBuffer:b.top offset:0 atIndex:2];
    for (id<MTLResource> r : b.used) [e useResource:r usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:p.group];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    is(cb.status == MTLCommandBufferStatusCompleted, "the command buffer ended in an error");
}

static bool close_to(float a, float b, float tol) { return fabsf(a - b) <= tol * fmaxf(1, fabsf(b)) || (a != a && b != b); }

// --- 488b12f581b37bfc: which pixels were hidden a frame ago ----------------------------------------------------

static void hidden(const Pipe &p, int w, int h, int tw, int th)     // the picture, inside textures of tw x th
{
    const float NOTHING = -3.402823466e+38f;
    Tex depth(tw, th), stencil(tw, th), kinds_before(tw, th), motion(tw, th), depth_before(tw, th), kinds_out(tw, th), share_out(tw, th);
    for (int y = 0; y < th; y++)
        for (int x = 0; x < tw; x++) {
            depth.ref(x, y).x = rnd(0.05f, 0.95f);
            stencil.ref(x, y).y = fbits((uint32_t)(rnd() * 8));
            kinds_before.ref(x, y).x = fbits(1u << (int)(rnd() * 4));
            motion.ref(x, y) = F4{ rnd() < 0.3f ? 0.001f : rnd(-6, 6), rnd() < 0.3f ? 0 : rnd(-6, 6), 0, 0 };
            depth_before.ref(x, y).x = rnd(0.05f, 0.95f);
        }
    Buf camera(8), picture(8);
    camera.f(8, 0.1f); camera.f(12, 0.002f);
    picture.f(0, w); picture.f(4, h); picture.f(8, 1.0f / w); picture.f(12, 1.0f / h); picture.f(20, 0.75f);
    Binds b;
    b.table(5, 32 * 700);
    b.buffer(5, 0, camera);
    Tex *in[] = { &depth, &stencil, &kinds_before, &motion, &depth_before, &kinds_out, &share_out };
    for (int i = 0; i < 7; i++) { in[i]->up(); b.texture(5, 32 * (i + 1), in[i]->t); }
    b.buffer(5, 256, picture);
    run(p, b, (w + 7) / 8, (h + 7) / 8);
    const std::vector<F4> got_kinds = kinds_out.down(), got_share = share_out.down();

    int wrong_kinds = 0, wrong_share = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float nearest = NOTHING;
            int nx = 0, ny = 0;
            uint32_t kinds = 0;
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++) {
                    const int ax = x + dx, ay = y + dy;
                    const uint32_t s = bits(stencil.get(ax, ay).y);
                    kinds |= (s & 7) == 2 ? 4 : (s & 3) == 1 ? 1 : 8;
                    const bool inside = ax >= 0 && ay >= 0 && ax < w && ay < h;
                    const float d = inside ? depth.get(ax, ay).x : NOTHING;
                    if (nearest < d) { nearest = d; nx = ax; ny = ay; }
                }
            float mx = motion.get(nx, ny).x, my = motion.get(nx, ny).y;
            if (!(fabsf(mx) > 0.01f) && !(fabsf(my) > 0.01f)) mx = my = 0;
            const float bx = ((x + 0.5f) / w + mx / w) * w - 0.5f, by = ((y + 0.5f) / h + my / h) * h - 0.5f;
            const int ix = (int)floorf(bx), iy = (int)floorf(by);
            const float fx = bx - floorf(bx), fy = by - floorf(by);
            const float far = 0.002f + 1;
            float sum = 0, all = 0;
            for (int k = 0; k < 4; k++) {
                const int ox = ix + (k & 1), oy = iy + (k >> 1);
                const uint32_t kind = bits(kinds_before.get(ox, oy).x);
                const float old = depth_before.get(ox, oy).x;
                const float gap = sat(0.1f / (far - nearest) - 0.1f / (far - old));
                const float share = ((k & 1) ? fx : 1 - fx) * ((k >> 1) ? fy : 1 - fy);
                const bool counts = (kind & kinds) == 0 || 0.75f < gap;
                sum += counts ? share : 0;
                all += share;
            }
            wrong_kinds += bits(got_kinds[(size_t)y * tw + x].x) != kinds;
            // A pixel on a whole texel may round to the other side on the two processors.
            const bool edge = fx < 1e-3f || fy < 1e-3f || fx > 1 - 1e-3f || fy > 1 - 1e-3f;
            wrong_share += !edge && !close_to(got_share[(size_t)y * tw + x].x, sum / all, 2e-3f);
        }
    printf("hidden pixels %dx%d in %dx%d: %d kinds and %d shares wrong\n", w, h, tw, th, wrong_kinds, wrong_share);
    is(wrong_kinds == 0 && wrong_share <= w * h / 2000, "hidden pixels");
}

// --- fd46520032208bed: the brightness grid --------------------------------------------------------------------

struct Stops { float low[3], middle[3], high[3], rise, start, slope, cut; };

static void tint(const Stops &s, float at, float spread, float out[3], bool plain)
{
    const float up = sat(s.rise + sat(spread * at));
    const float down = sat(sat(s.slope * sat(at - s.start)) - s.cut);
    for (int c = 0; c < 3; c++) {
        const float a = s.low[c] + (s.middle[c] - s.low[c]) * up, b = s.middle[c] + (s.high[c] - s.middle[c]) * down;
        out[c] = plain ? 1 : a + (b - a) * at;
    }
}

static void grid(const Pipe &p, int w, int h, int tw, int th, bool plain, bool veiled, float level)
{
    Tex state(8, 1), picture(tw, th), veil(tw, th);
    const float lo = 0.02f, hi = 8;
    state.ref(4, 0) = F4{0, lo, hi, 0};
    state.ref(2, 0) = F4{0.9f, 1.1f, 0.8f, 0};
    state.ref(3, 0) = F4{1.2f, 0.7f, 1.0f, 0};
    for (auto &t : picture.at) t = level > 0 ? F4{level, level, level, 1} : F4{rnd(0, 4), rnd(0, 4), rnd(0, 4), 1};
    for (auto &t : veil.at) t = F4{rnd(0, 2), rnd(0, 2), rnd(0, 2), 1};
    Buf set(64), exposure(1);
    for (int i = 0; i < 64; i++) set.f(i * 4, rnd(0.2f, 0.8f));
    if (level > 0)  // a flat picture and no tint: every pixel in the same step
        for (int i = 0; i < 64; i++) set.f(i * 4, 0);
    set.f(224, level > 0 ? 1 : 0.1f);
    set.f(216, 0); set.f(220, 0);
    set.f(0, veiled ? 0.2f : 0); set.f(4, 0.6f);
    set.f(44, veiled ? 0.9f : 0);
    set.f(16, 0.5f); set.f(20, 0.5f); set.f(24, 1.6f); set.f(28, 1.4f);
    set.f(48, 1); set.f(52, 0); set.f(56, 0); set.f(60, 1);
    set.f(64, 0.1f); set.f(76, 3);
    set.f(132, 1); set.f(200, 1);
    set.f(240, 1.0f / tw); set.f(244, 1.0f / th);
    set.u(248, w); set.u(252, h);
    exposure.f(0, 1);

    const int gx = (w + 63) / 64, gy = (h + 63) / 64;
    Tex out(gx, gy, 32, MTLTextureType3D);
    Binds b;
    b.table(5, 32 * 40);
    b.table(4, 32 * 4000);
    state.up(); picture.up(); veil.up(); out.up();
    b.texture(5, 0, state.t); b.texture(5, 32, picture.t); b.texture(5, 64, veil.t); b.texture(5, 96, out.t);
    b.buffer(5, 128, set);
    b.buffer(4, 128, exposure);
    b.sampler(0, true);
    run(p, b, gx, gy);
    const std::vector<F4> got = out.down();

    const float TINY = 1e-8f, dark = log2f(lo + TINY), span = fmaxf(TINY, log2f(hi + TINY) - dark);
    const float weights[3] = { 0.2125f, 0.7154f, 0.0721f };
    Stops rows, columns;
    auto v = [&](int byte, int c) { return set.load(byte + c * 4); };
    for (int c = 0; c < 3; c++) {
        const float least = set.load(224);
        const float by_row[3] = { 0.9f, 1.1f, 0.8f }, by_column[3] = { 1.2f, 0.7f, 1.0f };
        rows.low[c] = fmaxf(least, v(136, 0) * by_row[0] + v(80, c));
        rows.high[c] = fmaxf(least, v(136, 2) * by_row[2] + v(112, c));
        rows.middle[c] = fmaxf(least, v(136, 1) * by_row[1] + v(96, c));
        columns.low[c] = fmaxf(least, v(204, 0) * by_column[0] + v(148, c));
        columns.high[c] = fmaxf(least, v(204, 2) * by_column[2] + v(180, c));
        columns.middle[c] = fmaxf(least, v(204, 1) * by_column[1] + v(164, c));
    }
    rows.rise = set.load(92); rows.start = set.load(108); rows.cut = set.load(124); rows.slope = set.load(128);
    columns.rise = set.load(160); columns.start = set.load(176); columns.cut = set.load(192); columns.slope = set.load(196);

    int wrong = 0;
    double total_got = 0, total_want = 0;
    for (int j = 0; j < gy; j++)
        for (int i = 0; i < gx; i++) {
            uint64_t count[32] = {0}, sum[32] = {0};
            for (int y = j * 64; y < std::min(h, j * 64 + 64); y++)
                for (int x = i * 64; x < std::min(w, i * 64 + 64); x++) {
                    const float u = (x + 0.5f) / tw, vv = (y + 0.5f) / th;
                    float col[3], row[3];
                    tint(columns, u, set.load(200), col, plain);
                    tint(rows, vv, set.load(132), row, plain);
                    const F4 c = picture.get(x, y);
                    float bright = c.x * row[0] * col[0] * weights[0] + c.y * row[1] * col[1] * weights[1] + c.z * row[2] * col[2] * weights[2];
                    if (veiled) {
                        const float fromx = u - 0.5f, fromy = vv - 0.5f;
                        const float tx = 1.6f * fromx, ty = 1.4f * fromy;
                        const float out_by = fmaxf(0, 3 * (tx * tx + ty * ty - 0.1f));
                        const float beyond = out_by > 1 ? exp2f((out_by - 2) * 10) : 0;
                        const float far = 0.9f * (out_by < 1 ? 1 - exp2f(out_by * -10) : 0.998049974f + beyond);
                        const float share = sat(sat(far) * 0.6f + 0.2f);
                        const F4 m = veil.get(x, y);
                        const float hid = m.x * weights[0] + m.y * weights[1] + m.z * weights[2];
                        bright = bright + (hid - bright) * share;
                    }
                    const float at = (log2f(fminf(fmaxf(bright, lo), hi) + TINY) - dark) / span;
                    const float step_at = sat(at) * 31;
                    const int step = std::min((int)step_at, 31);
                    const float above = step_at - floorf(step_at), below = 1 - above;
                    const uint32_t most = (x & 63) < 8 && (y & 63) < 4 ? 511 : 512;
                    count[step] += std::min((uint32_t)(512 * below), most);
                    sum[step] += std::min((uint32_t)(512 * at * below), most);
                    count[std::min(step + 1, 31)] += std::min((uint32_t)(512 * above), most);
                    sum[std::min(step + 1, 31)] += std::min((uint32_t)(512 * at * above), most);
                }
            for (int s = 0; s < 32; s++) {
                const F4 g = got[((size_t)s * gy + j) * gx + i];
                const float n = count[s] / 512.0f, value = n * dark + (sum[s] / 512.0f) * span;
                total_got += g.y;
                total_want += n;
                // Each pixel may round a step of 1/512 the other way; a flat picture leaves no such room.
                const float room = level > 0 ? 0.01f : 1.5f;
                wrong += !(fabsf(g.y - n) <= room) || !(fabsf(g.x - value) <= room * fmaxf(1, fabsf(dark))) || g.x != g.z || g.x != g.w;
            }
        }
    printf("brightness grid %dx%d in %dx%d%s%s%s: %d of %d cells wrong, %.1f pixels counted and %.1f expected\n", w, h, tw, th,
           plain ? " no dark edges" : "", veiled ? " veiled" : "", level > 0 ? " flat" : "", wrong, gx * gy * 32, total_got, total_want);
    is(wrong == 0 && fabs(total_got - total_want) <= total_want * 0.002 && total_got > 0, "brightness grid");
}

// --- 577248728544d74b: light and haze over the picture ---------------------------------------------------------

struct Haze { int w, h; float wide; bool thin; };

static void haze(const Pipe &p, int w, int h, float shake_wide)
{
    const int hw = (w + 1) / 2, hh = (h + 1) / 2;
    Tex depths(w, h), held_back(w, (h + 15) / 16), front(w, h), light(hw, hh), hz(hw, hh), depths_half(hw, hh),
        noise(64, 64, 1, MTLTextureType2DArray), surface(w, h), second(w, (h + 15) / 16),
        light_volume(16, 8, 8, MTLTextureType3D), haze_volume(16, 8, 8, MTLTextureType3D), picture(w, h);
    // Half-size depth in blocks, so that pixels of the block's own depth and pixels with none near both happen.
    for (int y = 0; y < hh; y++)
        for (int x = 0; x < hw; x++) {
            depths_half.ref(x, y).x = 2.0f + 3.0f * ((x / 7 + y / 5) % 3);
            light.ref(x, y) = F4{rnd(0, 2), rnd(0, 2), rnd(0, 2), 1};
            hz.ref(x, y) = F4{rnd(0, 1), rnd(0, 1), rnd(0, 1), rnd(0, 1)};
        }
    Buf frame(1200), set(800), camera(64), eye(64), volume(160), level(2), things(64 * 12), kinds(64 * 8);
    const float near = 0.1f, far = 0.002f;
    set.f(424, near); set.f(428, far);
    set.f(432, 1.0f / hw); set.f(436, 1.0f / hh);
    set.f(1264, shake_wide); set.f(1268, shake_wide);
    set.f(1280, shake_wide); set.f(1284, 0.02f); set.f(1288, 0);
    set.f(2332, 100);
    set.f(2944, 0.5f); set.f(2948, 0.2f); set.f(2952, 1); set.f(2956, 40);
    frame.u(900, w); frame.u(904, (h + 15) / 16);
    frame.u(1520, 5);
    camera.f(8, near); camera.f(12, far);
    camera.f(16, 1.3f); camera.f(20, 0); camera.f(24, 0.1f); camera.f(28, 0);
    camera.f(32, 0.8f); camera.f(36, 0.05f); camera.f(40, 0.3f); camera.f(44, 0.1f);
    camera.f(48, 0.6f);
    camera.f(56, 9);
    camera.f(76, 1.0f / w); camera.f(80, 1.0f / h);
    eye.f(200, 5);
    volume.f(576, 1000); volume.f(592, 0.08f); volume.f(596, 100);
    level.f(0, 0.7f); level.f(4, 1.3f);
    // Depth of a pixel, from the linear depth it stands for: near/(far + 1 - d). The sky is 0.
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const float linear = 2.0f + 3.0f * ((x / 14 + y / 10) % 3) + (rnd() < 0.08f ? 40 : 0);
            depths.ref(x, y).x = rnd() < 0.05f ? 0 : far + 1 - near / linear;
            front.ref(x, y).x = far + 1 - near / (rnd() < 0.5f ? 1.0f : 60.0f);
            surface.ref(x, y) = F4{0, 0, (int)(rnd() * 8) / 255.0f, rnd() < 0.1f ? 1.0f : 0};
            if (surface.ref(x, y).w == 1.0f) surface.ref(x, y).z = 1;   // id 65535: no thing
            picture.ref(x, y) = F4{rnd(0, 1), rnd(0, 1), rnd(0, 1), rnd(0, 1)};
        }
    for (int y = 0; y < held_back.h; y++)
        for (int x = 0; x < held_back.w; x++) {
            held_back.ref(x, y).x = fbits((uint32_t)(rnd() * 65536) & (uint32_t)(rnd() * 65536));
            second.ref(x, y).x = fbits((uint32_t)(rnd() * 65536));
        }
    for (auto &t : noise.at) t.x = rnd();
    for (auto &t : light_volume.at) t = F4{rnd(0, 2), rnd(0, 2), rnd(0, 2), 1};
    for (auto &t : haze_volume.at) t = F4{rnd(0, 1), rnd(0, 1), rnd(0, 1), 1};
    for (int i = 0; i < 8; i++) things.u(i * 48 + 12, (uint32_t)i << 16);
    for (int i = 0; i < 8; i++) kinds.u(i * 32 + 4, i & 1 ? 4 : i & 2 ? 32772 : 0);

    Binds b;
    b.table(4, 32 * 8000);
    b.table(5, 32 * 100);
    Tex before = picture;
    Tex *all[] = { &depths, &held_back, &front, &light, &hz, &depths_half, &noise, &surface, &second, &light_volume, &haze_volume, &picture };
    for (Tex *t : all) t->up();
    b.buffer(4, 288, frame); b.buffer(4, 3232, set); b.buffer(4, 192, level); b.buffer(4, 256, volume);
    b.buffer(4, 512, things); b.buffer(4, 32, kinds);
    b.texture(4, 2272, held_back.t); b.texture(4, 2400, noise.t); b.texture(4, 2496, light_volume.t);
    b.texture(4, 1216, haze_volume.t); b.texture(4, 2208, surface.t); b.texture(4, 736, second.t);
    b.buffer(5, 0, camera); b.texture(5, 32, depths.t); b.texture(5, 64, light.t); b.texture(5, 96, hz.t);
    b.texture(5, 128, depths_half.t); b.texture(5, 160, front.t); b.texture(5, 192, picture.t); b.buffer(5, 224, eye);
    b.sampler(0, true);
    b.sampler(1, false);
    run(p, b, (w + 7) / 8, (h + 7) / 8);
    const std::vector<F4> got = picture.down();

    int wrong = 0, sky = 0, nine = 0, coarse = 0, kept = 0;
    const float AROUND[9][2] = { {-1, 1}, {1, 1}, {1, -1}, {-1, -1}, {-1, 0}, {0, 1}, {1, 0}, {0, -1}, {0, 0} };
    for (int py = 0; py < h; py++)
        for (int px = 0; px < w; px++) {
            const F4 was = before.get(px, py), g = got[(size_t)py * w + px];
            const float depth = depths.get(px, py).x;
            const float away = near / (far + 1 - depth);
            const int mx = std::min((uint32_t)(w - 1), (uint32_t)px), my = std::min((uint32_t)((h + 15) / 16 - 1), (uint32_t)(py >> 4));
            const uint32_t bit = 1u << (py & 15);
            const bool in_front = bits(held_back.get(mx, my).x) & bit;
            if (in_front && !(near / (far + 1 - front.get(px, py).x) <= away)) {
                kept++;
                wrong += g.x != was.x || g.y != was.y || g.z != was.z || g.w != was.w;
                continue;
            }
            const float u = (px + 0.5f) / w, v = (py + 0.5f) / h, tx = 1.0f / hw, ty = 1.0f / hh;
            // Gather: the four texels a linear sample would mix.
            const int i0 = (int)floorf(u * hw - 0.5f), j0 = (int)floorf(v * hh - 0.5f);
            float thick = 0;
            for (int k = 0; k < 4; k++)
                thick = fmaxf(thick, 3 * hz.get(std::min(std::max(i0 + (k & 1), 0), hw - 1), std::min(std::max(j0 + (k >> 1), 0), hh - 1)).w + 1);
            const float most = thick - 1;
            const float spread = ((shake_wide - shake_wide) * sat(away * 0.02f) + 0) * (-0.333333343f * fminf(3, most) + 1) + shake_wide;
            const float turn = 0.618034005f * 5;
            const float ex = turn + noise.get(px & 63, py & 63).x, ey = turn + noise.get(py & 63, px & 63).x;
            const float sx = tx * ((ex - floorf(ex)) * spread), sy = ty * ((ey - floorf(ey)) * spread);
            float ref = away;
            if (depth <= 0) {
                sky++;
                const float ax = u * 2 - 1, ay = v * -2 + 1;
                const float way[3] = { 1.3f * ax + (ay * 0 + 0.1f), 0 * ax + (ay * 0.8f + 0.05f), 0.3f * ax + (ay * 0.1f + 0.6f) };
                const float height = 100, up = height + 1 + 5 - 5, reach = height + height;
                const float half_b = up * way[2] + up * way[2], square = way[2] * way[2] + (way[0] * way[0] + way[1] * way[1]);
                const float under = half_b * half_b + square * -4 * (up * up + height * -height);
                ref = reach;
                if (square != 0 && under >= 0) {
                    const float each = 1 / (square + square), root = sqrtf(under);
                    const float a = (root - half_b) * each, c = each * -(half_b + root);
                    ref = a < 0 && c < 0 ? reach : fminf(fminf(reach, c), a);
                }
            }
            float glow[3] = {0, 0, 0}, through[3] = {0, 0, 0}, n = 0;
            auto take = [&](float au, float av) {
                const F4 l = light.point(au, av), z = hz.point(au, av);
                glow[0] += l.x; glow[1] += l.y; glow[2] += l.z;
                through[0] += z.x; through[1] += z.y; through[2] += z.z;
                n += 1;
            };
            bool boundary = false;
            auto near_edge = [&](float au, float av) {
                const float a = au * hw - floorf(au * hw), c = av * hh - floorf(av * hh);
                boundary |= a < 0.02f || a > 0.98f || c < 0.02f || c > 0.98f;
            };
            const float ox[4] = { -0.5f, 0.5f, 0.5f, -0.5f }, oy[4] = { 0.5f, 0.5f, -0.5f, -0.5f };
            for (int i = 0; i < 4; i++) {
                const float au = u + sx * ox[i], av = v + sy * oy[i];
                near_edge(au, av);
                const float d = depths_half.point(au, av).x;
                const float apart = (9 >= ref || 9 >= d) ? fabsf(d - ref) : 0;
                if (apart / fmaxf(1e-05f, d) < 0.25f) take(au, av);
            }
            if (n == 0) {
                nine++;
                for (int k = 0; k < 9 && n < 4; k++) {
                    const float au = tx * AROUND[k][0] + u, av = ty * AROUND[k][1] + v;
                    near_edge(au, av);
                    const float d = depths_half.point(au, av).x;
                    if (fabsf(d - ref) / fmaxf(1e-05f, d) < 0.25f) take(au, av);
                }
            }
            if (n > 0) {
                for (int c = 0; c < 3; c++) { glow[c] *= 1 / n; through[c] *= 1 / n; }
            } else {
                coarse++;
                const float at = 0.08f * log2f(sat(ref / 1000) * 100 + 1);
                const F4 l = light_volume.point(u, v, at), z = haze_volume.point(u, v, at);
                const float s = at * 8 - floorf(at * 8);
                boundary |= s < 0.02f || s > 0.98f;
                glow[0] = 1.3f * l.x; glow[1] = 1.3f * l.y; glow[2] = 1.3f * l.z;
                through[0] = z.x; through[1] = z.y; through[2] = z.z;
            }
            for (int c = 0; c < 3; c++) glow[c] = 1.3f * (0.7f * glow[c]);
            if (depth > 0) {
                const F4 s = surface.get(px, py);
                const uint32_t id = (uint32_t)(s.w * 255) << 8 | (uint32_t)(s.z * 255);
                if (id != 65535 && ((kinds.word(((things.word(id * 48 + 12) >> 16)) * 32 + 4) & 32772) == 4)
                    && (((bits(second.get(mx, my).x) & bit) != 0) == in_front)) {
                    const float k = 0.5f * ((0.2f - 1) * sat((away - 1) / fmaxf(0.0001f, 40 - 1)) + 1);
                    for (int c = 0; c < 3; c++) { through[c] = k * (1 - through[c]) + through[c]; glow[c] *= 1 - k; }
                }
            }
            const float want[4] = {
                was.x * through[0] + glow[0], was.y * through[1] + glow[1], was.z * through[2] + glow[2],
                was.w * fmaxf(fmaxf(through[0], through[1]), through[2])
                    + (0.0720999986f * glow[2] + (0.212500006f * glow[0] + glow[1] * 0.715399981f)) };
            const bool right = close_to(g.x, want[0], 1e-3f) && close_to(g.y, want[1], 1e-3f)
                               && close_to(g.z, want[2], 1e-3f) && close_to(g.w, want[3], 1e-3f);
            // A sample on the line between two texels may go to either on the two processors.
            wrong += !right && !boundary;
        }
    printf("light and haze %dx%d, shaken by %.1f: %d wrong (%d sky, %d by the nine, %d from the volumes, %d held back)\n",
           w, h, shake_wide, wrong, sky, nine, coarse, kept);
    is(wrong == 0 && sky > 0 && nine > 0 && coarse > 0 && kept > 0, "light and haze");
}

// --- Beside Hayt's own translation ------------------------------------------------------------------------------

// A helper of ours as the bridge takes it: common.metal and `source`, in the envelope.
static Pipe helper(NSString *dir, const char *source, bool one, int threads)
{
    NSString *common = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:@"common.metal"] encoding:NSUTF8StringEncoding error:nil];
    NSString *all = [NSString stringWithFormat:@"%s%@%s", one ? "#define TYPED_ONE 1\n" : "", common, source];
    NSString *json = [NSString stringWithFormat:@"{\"state\":{\"tg_size\":[%d,1,1]},\"heaps\":5}", threads];
    NSData *j = [json dataUsingEncoding:NSUTF8StringEncoding], *src = [all dataUsingEncoding:NSUTF8StringEncoding];
    uint32_t head[4] = { 0x4c534d48u, 8, (uint32_t)j.length, (uint32_t)src.length };
    NSMutableData *d = [NSMutableData dataWithBytes:head length:16];
    [d appendBytes:"own_main" length:8];
    [d appendData:j];
    [d appendData:src];
    [d writeToFile:[dir stringByAppendingPathComponent:@"helper.hmsl"] atomically:YES];
    return pipeline(dir, "helper.hmsl");
}

static const char *TYPED_HELPER = R"MSL(
struct RawOut { device uint *words; ulong bytes; };
struct RoundTop { uint ud[4];
#ifndef TYPED_ONE
    Strides strides;
#endif
};
// What the synthetic program does: four dwords of a raw view to a typed view and to a raw one, then the typed
// element back through its unordered view and through a shader resource view.
kernel void own_main(device const uchar *heap [[buffer(0)]], constant RoundTop &top [[buffer(2)]], uint lane [[thread_position_in_grid]])
{
#ifdef TYPED_ONE
    const Strides strides = {};
#else
    const Strides strides = top.strides;
#endif
    const BufferSlot from = buffer_at(heap, top.ud[1], 0);
    device const RawOut &out = entry<RawOut>(heap, 0, top.ud[2], 0);
    const uint4 v = uint4(word(from, 16 * lane), word(from, 16 * lane + 4), word(from, 16 * lane + 8), word(from, 16 * lane + 12));
    for (uint k = 0; k < 4; k++) out.words[12 * lane + k] = v[k];
    typed_store(heap, strides, top.ud[0], 0, lane, v);
    threadgroup_barrier(mem_flags::mem_texture);
    const uint4 a = typed_load<access::read_write>(heap, strides, top.ud[0], 0, lane);
    const uint4 b = typed_load<access::read>(heap, strides, top.ud[3], 0, lane);
    for (uint k = 0; k < 4; k++) { out.words[12 * lane + 4 + k] = a[k]; out.words[12 * lane + 8 + k] = b[k]; }
}
)MSL";

struct Format { const char *name; MTLPixelFormat f; uint32_t bytes, kind; };   // kind: the table's bits 30 and 31
static const uint32_t WHOLE = 1u << 31, SIGNED = 3u << 30;

// The translation of a typed round trip and the helper over the same heap, tables and view-stride table.
static void typed(const Pipe &hayt, const Pipe &ours, bool one)
{
    const Format formats[] = {
        {"RGBA32F", MTLPixelFormatRGBA32Float, 16, 0}, {"RGBA32U", MTLPixelFormatRGBA32Uint, 16, WHOLE}, {"RGBA32I", MTLPixelFormatRGBA32Sint, 16, SIGNED},
        {"RGBA16F", MTLPixelFormatRGBA16Float, 8, 0}, {"RGBA16UN", MTLPixelFormatRGBA16Unorm, 8, 0}, {"RGBA16SN", MTLPixelFormatRGBA16Snorm, 8, 0},
        {"RGBA16U", MTLPixelFormatRGBA16Uint, 8, WHOLE}, {"RGBA16I", MTLPixelFormatRGBA16Sint, 8, SIGNED},
        {"RG32F", MTLPixelFormatRG32Float, 8, 0}, {"RG32U", MTLPixelFormatRG32Uint, 8, WHOLE}, {"RG32I", MTLPixelFormatRG32Sint, 8, SIGNED},
        {"RGB10A2UN", MTLPixelFormatRGB10A2Unorm, 4, 0}, {"RGB10A2U", MTLPixelFormatRGB10A2Uint, 4, WHOLE}, {"RG11B10F", MTLPixelFormatRG11B10Float, 4, 0},
        {"RGBA8UN", MTLPixelFormatRGBA8Unorm, 4, 0}, {"RGBA8SN", MTLPixelFormatRGBA8Snorm, 4, 0}, {"RGBA8U", MTLPixelFormatRGBA8Uint, 4, WHOLE},
        {"RGBA8I", MTLPixelFormatRGBA8Sint, 4, SIGNED}, {"BGRA8UN", MTLPixelFormatBGRA8Unorm, 4, 0},
        {"RG16F", MTLPixelFormatRG16Float, 4, 0}, {"RG16UN", MTLPixelFormatRG16Unorm, 4, 0}, {"RG16SN", MTLPixelFormatRG16Snorm, 4, 0},
        {"RG16U", MTLPixelFormatRG16Uint, 4, WHOLE}, {"RG16I", MTLPixelFormatRG16Sint, 4, SIGNED},
        {"R32F", MTLPixelFormatR32Float, 4, 0}, {"R32U", MTLPixelFormatR32Uint, 4, WHOLE}, {"R32I", MTLPixelFormatR32Sint, 4, SIGNED},
        {"RG8UN", MTLPixelFormatRG8Unorm, 2, 0}, {"RG8SN", MTLPixelFormatRG8Snorm, 2, 0}, {"RG8U", MTLPixelFormatRG8Uint, 2, WHOLE}, {"RG8I", MTLPixelFormatRG8Sint, 2, SIGNED},
        {"R16F", MTLPixelFormatR16Float, 2, 0}, {"R16UN", MTLPixelFormatR16Unorm, 2, 0}, {"R16SN", MTLPixelFormatR16Snorm, 2, 0},
        {"R16U", MTLPixelFormatR16Uint, 2, WHOLE}, {"R16I", MTLPixelFormatR16Sint, 2, SIGNED},
        {"R8UN", MTLPixelFormatR8Unorm, 1, 0}, {"R8SN", MTLPixelFormatR8Snorm, 1, 0}, {"R8U", MTLPixelFormatR8Uint, 1, WHOLE}, {"R8I", MTLPixelFormatR8Sint, 1, SIGNED},
    };
    int wrong = 0, empty = 0, n = 0;
    for (const Format &f : formats) {
        Buf in(128);
        for (int i = 0; i < 128; i++) in.at[i] = (seed = seed * 1664525u + 1013904223u);
        // Floats among them, so float views store what they can hold.
        for (int i = 0; i < 64; i++) in.f(i * 4, i & 1 ? rnd(-2, 2) : rnd(0, 1));
        std::vector<uint32_t> source(128);
        for (auto &w : source) w = (seed = seed * 1664525u + 1013904223u);
        std::vector<unsigned char> raw[2], stored[2];
        for (int side = 0; side < 2; side++) {
            id<MTLBuffer> out = [dev newBufferWithLength:32 * 48 options:MTLResourceStorageModeShared];
            id<MTLBuffer> uav = [dev newBufferWithLength:32 * 16 options:MTLResourceStorageModeShared];
            id<MTLBuffer> srv = [dev newBufferWithBytes:source.data() length:512 options:MTLResourceStorageModeShared];
            memset(out.contents, 0, out.length);
            memset(uav.contents, 0, uav.length);
            auto view = [&](id<MTLBuffer> b, MTLTextureUsage use) {
                MTLTextureDescriptor *td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:f.f width:32
                    resourceOptions:MTLResourceStorageModeShared usage:use];
                return [b newTextureWithDescriptor:td offset:0 bytesPerRow:32 * f.bytes];
            };
            id<MTLTexture> u = view(uav, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite), s = view(srv, MTLTextureUsageShaderRead);
            Binds b;
            const uint32_t tables[4] = { 32 * 11, 32 * 12, 32 * 13, 32 * 14 };
            for (int i = 0; i < 4; i++) b.table(i, tables[i]);
            b.texture(0, 0, u);
            b.buffer(1, 0, in);
            uint64_t o[2] = { out.gpuAddress, out.length };
            memcpy((char *)b.heap.contents + (size_t)b.slot(2, 0) * 16, o, 16);
            b.texture(3, 0, s);
            id<MTLBuffer> strides = [dev newBufferWithLength:(NSUInteger)Binds::SLOTS * 4 options:MTLResourceStorageModeShared];
            ((uint32_t *)strides.contents)[b.slot(0, 0)] = f.bytes | f.kind;
            ((uint32_t *)strides.contents)[b.slot(3, 0)] = f.bytes | f.kind;
            // The top level: four user-data dwords, then the root view of the table (nothing with TYPED_ONE).
            const uint64_t at = strides.gpuAddress;
            memcpy((char *)b.top.contents + 16, &at, 8);
            b.used.push_back(out); b.used.push_back(uav); b.used.push_back(srv); b.used.push_back(strides);
            // Twice: the second time the element read back through the unordered view holds what is stored (the
            // translation has no fence between its write and its read, so the first may give what was there).
            for (int turn = 0; turn < 2; turn++) run(side ? ours : hayt, b, 1, 1);
            raw[side].assign((unsigned char *)out.contents, (unsigned char *)out.contents + out.length);
            stored[side].assign((unsigned char *)uav.contents, (unsigned char *)uav.contents + uav.length);
        }
        n++;
        if (raw[0] != raw[1] || stored[0] != stored[1]) {
            wrong++;
            int at = 0, st = 0;
            while (at < (int)raw[0].size() && raw[0][at] == raw[1][at]) at++;
            while (st < (int)stored[0].size() && stored[0][st] == stored[1][st]) st++;
            printf("wrong: typed %s%s: raw view first differs at byte %d, stored at %d\n", f.name, one ? " TYPED_ONE" : "", at, st);
            if (at < (int)raw[0].size()) printf("  %02x%02x%02x%02x and %02x%02x%02x%02x\n", raw[0][at+3], raw[0][at+2], raw[0][at+1], raw[0][at], raw[1][at+3], raw[1][at+2], raw[1][at+1], raw[1][at]);
        }
        // Something was read back, or the two agreed on nothing.
        bool read = false;
        for (int lane = 0; lane < 32; lane++)
            for (int k = 16; k < 48; k++) read |= raw[0][lane * 48 + k] != 0;
        empty += !read;
    }
    printf("typed buffers beside Hayt's translation%s: %d of %d formats differ, %d read nothing\n", one ? " (TYPED_ONE)" : "", wrong, n, empty);
    is(wrong == 0 && empty == 0, "typed buffers");
}

static const char *TABLES_HELPER = R"MSL(
kernel void own_main(device const uchar *heap [[buffer(0)]], constant Top &top [[buffer(2)]], uint x [[thread_position_in_grid]])
{
    const BufferSlot a = buffer_at(heap, top.ud[4], 3232), b = buffer_at(heap, top.ud[5], 256);
    device const Tex2 &from = TEXTURE(Tex2, top.ud[5], 32);
    device const Out2 &to = TEXTURE(Out2, top.ud[5], 192);
    to.t.write(from.t.read(uint2(x, 0)), uint2(x, 0));
    to.t.write(load4(a, 424), uint2(x, 1));
    to.t.write(load4(b, 8), uint2(x, 2));
    for (uint k = 0; k < 2; k++)
        to.t.write(from.t.sample(top.samplers[k].s, float2(0.31f, 0.62f), level(0)), uint2(x, 3 + k));
}
)MSL";

static void tables(const Pipe &hayt, const Pipe &ours)
{
    Tex from(32, 8);
    for (auto &t : from.at) t = F4{ rnd(), rnd(), rnd(), rnd() };
    from.up();
    Buf a(1024), c(128);
    for (int i = 0; i < 1024; i++) a.f(i * 4, rnd(-5, 5));
    for (int i = 0; i < 128; i++) c.f(i * 4, rnd(-5, 5));
    std::vector<F4> got[2];
    for (int side = 0; side < 2; side++) {
        Tex to(32, 5);
        to.up();
        Binds b;
        b.table(4, 32 * 900);
        b.table(5, 32 * 77);
        b.buffer(4, 3232, a);
        b.buffer(5, 256, c);
        b.texture(5, 32, from.t);
        b.texture(5, 192, to.t);
        b.sampler(0, true);
        b.sampler(1, false);
        run(side ? ours : hayt, b, 1, 1);
        got[side] = to.down();
    }
    const bool same = !memcmp(got[0].data(), got[1].data(), got[0].size() * sizeof(F4));
    // Each row holds what it should: the two sides did not agree on zeros, and the two samplers differ.
    const bool there = got[0][32 + 5].x == a.load(424) && got[0][64 + 9].w == c.load(20) && got[0][3].y == from.get(3, 0).y
                       && got[0][96].x != got[0][128].x;
    printf("tables beside Hayt's translation: %s, %s\n", same ? "the same" : "differ", there ? "read" : "not read");
    is(same && there, "tables");
}

// --- 117143a278e9a631: sky occlusion ----------------------------------------------------------------------------

typedef struct { float x, y, z; } V3;
static V3 v3(float x, float y, float z) { return V3{ x, y, z }; }
static V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static V3 operator*(float s, V3 a) { return v3(s * a.x, s * a.y, s * a.z); }
static V3 times(V3 a, V3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
static float dot3(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 unit(V3 a) { return (1 / sqrtf(dot3(a, a))) * a; }
static float middle1(float x, float a, float b) { return fmaxf(fminf(x, a), fminf(fmaxf(x, a), b)); }
static V3 middle3(V3 x, V3 a, V3 b) { return v3(middle1(x.x, a.x, b.x), middle1(x.y, a.y, b.y), middle1(x.z, a.z, b.z)); }
static V3 row(const Buf &b, size_t at) { return v3(b.load(at), b.load(at + 4), b.load(at + 8)); }

static void sky(const Pipe &p, int w, int h, bool one)
{
    const float near = 0.1f, far_plane = 0.002f;
    Tex depth(w, h), sky_only(w / 16 + 1, h / 16 + 1), motion(w, h), depth_before(w, h), normals(w, h), shade_before(w, h),
        keep_out(w / 8 + 1, h / 8 + 1), open_out(w, h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const float linear = 3 + 0.5f * sinf(x * 0.2f) + 0.4f * cosf(y * 0.3f) + rnd(0, 0.05f) + (rnd() < 0.03f ? 20 : 0);
            depth.ref(x, y).x = rnd() < 0.03f ? 0 : far_plane + 1 - near / linear;
            depth_before.ref(x, y).x = linear + rnd(-0.2f, 0.2f);
            // Never a whole number of pixels: there the two processors' samplers may gather different texels.
            motion.ref(x, y) = F4{ floorf(rnd(-3, 3)) + rnd(0.05f, 0.95f), floorf(rnd(-3, 3)) + rnd(0.05f, 0.95f), 0, 0 };
            normals.ref(x, y) = F4{ (floorf(rnd(0, 255)) + 0.5f) / 255, (floorf(rnd(0, 255)) + 0.5f) / 255,
                                    (floorf(rnd(0, 255)) + 0.5f) / 255, (floorf(rnd(0, 255)) + 0.5f) / 255 };
            shade_before.ref(x, y).x = fbits((uint32_t)(rnd() * 64));
        }
    for (auto &t : sky_only.at) t.x = fbits(rnd() < 0.2f);
    Buf camera(32), view(48), set(80), frame(1000), noise(131072), strides(1);
    for (auto &n : noise.at) n = (seed = seed * 1664525u + 1013904223u);
    camera.f(8, near); camera.f(12, far_plane);
    camera.f(56, 100);
    // The scale from a place in the picture to a texel of the depth: a hair over, so no product falls short.
    camera.f(68, w * 1.00001f); camera.f(72, h * 1.00001f);
    camera.f(76, 1.0f / w); camera.f(80, 1.0f / h);
    // A view: the world's rows, the lens and the rows that take a normal to the view.
    view.f(0, 0.8f); view.f(8, 0.6f); view.f(20, 1); view.f(32, -0.6f); view.f(40, 0.8f);
    view.f(64, 1.2f); view.f(84, 1.7f);
    view.f(128, 0); view.f(132, 1); view.f(136, 0); view.f(144, 1); view.f(160, 0); view.f(168, 1);
    set.f(16, w); set.f(20, h); set.f(24, 1.0f / w); set.f(28, 1.0f / h);
    set.u(32, 1); set.u(40, 5);
    set.f(184, 0.9f); set.f(188, 0.1f);
    set.f(196, 40); set.f(200, 1); set.f(204, 0.5f); set.f(208, 3);
    set.f(252, 0.5f); set.f(268, 0.02f);
    frame.u(2520, 1); frame.u(2524, 1);

    const int gx = (w + 15) / 16, gy = (h + 7) / 8;
    Binds b;
    b.table(4, 32 * 1000);
    b.table(5, 32 * 3000);
    Tex *all[] = { &depth, &sky_only, &motion, &depth_before, &normals, &shade_before, &keep_out, &open_out };
    for (Tex *t : all) t->up();
    b.texture(4, 3008, depth.t); b.texture(4, 1792, sky_only.t); b.texture(4, 2080, motion.t);
    b.buffer(4, 3936, frame);
    noise.up();
    MTLTextureDescriptor *td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:131072
        resourceOptions:MTLResourceStorageModeShared usage:MTLTextureUsageShaderRead];
    id<MTLTexture> noise_view = [noise.b newTextureWithDescriptor:td offset:0 bytesPerRow:131072 * 4];
    b.texture(4, 1536, noise_view);
    b.used.push_back(noise.b);
    b.buffer(5, 32, camera);
    b.texture(5, 64, depth_before.t); b.texture(5, 96, normals.t); b.texture(5, 128, shade_before.t);
    b.texture(5, 160, depth.t); b.texture(5, 192, keep_out.t); b.texture(5, 224, open_out.t);
    b.buffer(5, 256, view); b.buffer(5, 288, set);
    b.sampler(0, false);
    b.sampler(1, false);
    id<MTLBuffer> table = [dev newBufferWithLength:(NSUInteger)Binds::SLOTS * 4 options:MTLResourceStorageModeShared];
    ((uint32_t *)table.contents)[b.slot(4, 1536)] = 4 | WHOLE;
    b.used.push_back(table);
    // With the view-stride table the samplers' address comes after its own.
    const uint64_t s = b.samplers.gpuAddress, t = table.gpuAddress;
    if (!one) { memcpy((char *)b.top.contents + 32, &t, 8); memcpy((char *)b.top.contents + 40, &s, 8); }
    run(p, b, gx, gy);
    const std::vector<F4> got_open = open_out.down(), got_keep = keep_out.down();

    const float HALF_PI = 1.570796371f;
    int wrong_open = 0, wrong_keep = 0, total = 0, skipped = 0, kept_some = 0;
    for (int gj = 0; gj < gy; gj++)
        for (int gi = 0; gi < gx; gi++) {
            struct T { V3 open; float z, keep; bool skip; int bx, by, px, py; } th[8][8];
            for (int lx = 0; lx < 8; lx++)
                for (int ly = 0; ly < 8; ly++) {
                    T &m = th[lx][ly];
                    m.bx = gi * 8 + lx; m.by = gj * 8 + ly;
                    m.px = (m.by & 1) | (m.bx << 1); m.py = m.by;
                    const float raw = fabsf(depth.get(m.px, m.py).x);
                    m.z = near / (far_plane + 1 - raw);
                    m.skip = raw == 0 || bits(sky_only.get(m.px >> 4, m.py >> 4).x) != 0;
                    m.open = v3(0, 0, 0);
                    if (m.skip) continue;
                    const uint32_t at = (m.px & 127) | ((m.py << 7) & 16256) | ((5u << 14) & 114688);
                    const uint32_t n = noise.at[at];
                    const float angle = 6.283185482f / 1024 * ((n & 255) + 0.5f), far_by = ((n >> 8 & 255) + 0.5f) / 256;
                    const F4 pk = normals.get(m.px, m.py);
                    const uint32_t bx = (uint32_t)(pk.x * 255), by = (uint32_t)(pk.y * 255), bz = (uint32_t)(pk.z * 255);
                    const uint32_t low = by << 8 | bx;
                    const float ox = 0.000488400517f * (low & 4095) - 1, oy = 0.000488400517f * ((bz << 16 | low) >> 12 & 4095) - 1;
                    V3 normal = v3(ox, oy, 1 - fabsf(ox) - fabsf(oy));
                    const float under = sat(-normal.z);
                    normal.x += ox >= 0 ? -under : under;
                    normal.y += oy >= 0 ? -under : under;
                    normal = unit(normal);
                    const float wide = 40 * (((uint32_t)(pk.w * 255) >> 7 & 1) ? 0.5f : 1.0f);
                    const float least = middle1(wide, 1, 3);
                    const float g = fminf(10, m.z * 0.02f), up = exp2f(1.442695022f * g), down = exp2f(-1.442695022f * g);
                    const float k = sat((up - down) / (up + down));
                    const float reach = k * k * (wide - least) + least;
                    const float atx = m.px + 0.5f, aty = m.py + 0.5f;
                    const float fx = 2 / 1.2f, fy = 2 / 1.7f, sx = -1 / 1.2f, sy = -1 / 1.7f;
                    const float fade = 0.5f / m.z;
                    const V3 place = v3((fx * (atx / w) + sx) * m.z, (fy * (aty / h) + sy) * m.z, m.z);
                    const V3 eye = -1 * unit(place);
                    const V3 seen = v3(dot3(row(view, 144), normal), dot3(row(view, 128), normal), -dot3(row(view, 160), normal));
                    const float wx = cosf(angle), wy = sinf(angle);
                    const float r0 = far_by * 0.5f, r1 = (far_by + 1) * 0.5f;
                    const float step0 = r0 * r0 * reach + 1.3f, step1 = r1 * r1 * reach + 1.3f;
                    float across[2], along[2], share[2];
                    for (int q = 0; q < 2; q++) {
                        const float ax = q ? wx : -wy, ay = q ? wy : wx;
                        const V3 axis = v3(ax * eye.z, ay * eye.z, ax * eye.y - ay * eye.x);
                        const float off = dot3(seen, axis);
                        const float len = dot3(axis, axis);
                        const float inv = fbits(0x5f3759df - ((int32_t)bits(len) >> 1));
                        const V3 flat = seen - (off * inv) * axis;
                        const float size2 = dot3(flat, flat);
                        const float along_view = ax * eye.x + ay * eye.y;
                        const float c = sat(dot3(flat, v3(-eye.y, eye.x, eye.z)) / sqrtf(size2));
                        const float side = dot3(flat, v3(eye.y * along_view - ay, eye.x * -along_view + ax, along_view * -eye.z));
                        const float acos_c = sqrtf(1 - c) * (((-0.018729299f * c + 0.074261002f) * c - 0.212114394f) * c + 1.570728779f);
                        const float an = side != 0 ? fbits((bits(side) & 0x80000000u) | bits(acos_c)) : 0;
                        const float sn = sinf(an);
                        auto high = [&](float offx, float offy, float low_) {
                            const float u = (offx + atx) / w, v = (offy + aty) / h;
                            const float z = near / (far_plane + 1 - depth.point(u, v).x);
                            const V3 to = v3((fx * u + sx) * z, (fy * v + sy) * z, z) - place;
                            const float len2 = dot3(to, to);
                            const float over = dot3(to, eye) * fbits(0x5f3759df - ((int32_t)bits(len2) >> 1));
                            const float gone = fabsf(to.z) * fade;
                            return (low_ - over) * sat(gone * gone) + over;
                        };
                        const float nx = rintf(step0 * ax), ny = rintf(step0 * ay), ux = rintf(step1 * ax), uy = rintf(step1 * ay);
                        const float ahead = fmaxf(fmaxf(high(nx, ny, -sn), -1), high(ux, uy, -sn));
                        const float behind = fmaxf(fmaxf(high(-nx, -ny, sn), -1), high(-ux, -uy, sn));
                        auto acos_q = [&](float x) { return (-0.698131025f * x * x - 0.872663975f) * x + HALF_PI; };
                        const float a0 = fmaxf(-HALF_PI, -acos_q(behind) - an), a1 = fminf(HALF_PI, acos_q(ahead) - an);
                        // The integral's sums, each from its angle.
                        auto h_ = [&](float a) { return an + a; };
                        const float weight = sqrtf(size2) * 0.85f + 0.15f;
                        float s1 = 0, s3 = 0, c1 = 0, c3 = 0, c2 = 0, sa = 0;
                        for (float a : { a0, a1 }) {
                            const float hz = h_(a);
                            sa += sinf(a);
                            s1 += sinf(hz + an); c1 += cosf(hz + an);
                            s3 += sinf(3 * hz - an); c3 += cosf(3 * hz - an);
                            c2 += cosf(2 * hz - an);
                        }
                        across[q] = weight * (6 * sa - 3 * s1 + 16 * sn - s3) * 0.083333336f;
                        along[q] = weight * (-3 * c1 + 8 * c - c3) * -0.083333336f;
                        share[q] = weight * ((2 * an + a0 + a1) * 2 * sn + 2 * c - c2);
                    }
                    const float flx = -wy * across[0] + wx * across[1], fly = wx * across[0] + wy * across[1];
                    const float deep = along[0] + along[1];
                    const float bend = 1 / (1 - eye.z);
                    const V3 turned = v3(deep * -eye.x + fly * (-eye.x * eye.y * bend) + flx * (eye.y * eye.y * bend - eye.z),
                                         deep * -eye.y + fly * (eye.x * eye.x * bend - eye.z) + flx * (-eye.x * eye.y * bend),
                                         deep * fminf(-eye.z, 1) + fly * eye.y + flx * eye.x);
                    const V3 flipped = v3(turned.x, -turned.y, -turned.z);
                    const V3 world = v3(dot3(row(view, 0), flipped), dot3(row(view, 16), flipped), dot3(row(view, 32), flipped));
                    m.open = (fmaxf(0.01f, (share[0] + share[1]) * 0.125f) / sqrtf(dot3(world, world))) * world;
                }
            uint32_t sums[2] = { 0, 0 };
            float keeps[8][8];
            for (int lx = 0; lx < 8; lx++)
                for (int ly = 0; ly < 8; ly++) {
                    const T &m = th[lx][ly];
                    V3 filled = m.open;
                    float lo = 0, hi = 0;
                    if (!m.skip) {
                        const float there = near / (far_plane + 1 - fabsf(depth.get(m.px ^ 1, m.py).x));
                        const int ox = std::min(std::max(lx + ((m.by & 1) ? -1 : 1), 0), 7);
                        const T *around[4] = { &m, &th[ox][ly], &th[lx][std::min(ly, 6) + 1], &th[lx][std::max(ly, 1) - 1] };
                        lo = hi = sqrtf(dot3(m.open, m.open));
                        V3 sum = v3(0, 0, 0);
                        float likes = 0, shares = 0;
                        for (const T *o : around) {
                            if (!(100 > o->z)) continue;
                            const float like = sat(6.666666508f * (-fabsf(o->z - there) / fmaxf(1e-5f, o->z)) + 1);
                            const float size = sqrtf(dot3(o->open, o->open));
                            lo = fminf(lo, size); hi = fmaxf(hi, size);
                            sum = sum + (like / size) * o->open;
                            likes += like;
                            shares += size * like;
                        }
                        if (likes > 0) filled = (shares / likes) * unit((1 / likes) * sum);
                    }
                    for (int side = 0; side < 2; side++) {
                        const int x = side ? (m.px ^ 1) : m.px;
                        if (x >= w || m.py >= h) continue;
                        const V3 o = side ? filled : m.open;
                        const F4 g = got_open[(size_t)m.py * w + x];
                        total++;
                        wrong_open += !close_to(g.x, o.x * 0.5f + 0.5f, 3e-3f) || !close_to(g.y, o.y * 0.5f + 0.5f, 3e-3f)
                                      || !close_to(g.z, o.z * 0.5f + 0.5f, 3e-3f);
                    }
                    float keep = 1;
                    if (!m.skip) {
                        const F4 mv = motion.get(m.px, m.py);
                        const float bx = m.px + 0.5f + mv.x, by = m.py + 0.5f + mv.y;
                        const int ix = (int)bx, iy = (int)by;
                        if ((ix | iy) >= 0 && ix < w && iy < h) {
                            const int i0 = (int)floorf(bx - 0.5f), j0 = (int)floorf(by - 0.5f);
                            float most_gap = 0, most_moved = 0;
                            bool all_near = true;
                            for (int q = 0; q < 4; q++) {
                                const float old = fabsf(depth_before.get(std::min(std::max(i0 + (q & 1), 0), w - 1), std::min(std::max(j0 + (q >> 1), 0), h - 1)).x);
                                most_gap = fmaxf(most_gap, fabsf(old - m.z));
                                most_moved = fmaxf(most_moved, fabsf(0.02f + old - m.z));
                                all_near &= 100 > old;
                            }
                            if (fminf(most_gap, most_moved) / fmaxf(1e-5f, m.z) < 0.125f && all_near) {
                                const float shade = (bits(shade_before.get(ix, iy).x) >> 4 & 3) * 0.333333343f;
                                keep = sat((fabsf(shade - middle1(shade, lo, hi)) - 0.1f) * (1 / 0.8f));
                                kept_some++;
                            }
                        }
                        sums[lx >> 2] += 0xff0000 | (uint32_t)(255 * keep);
                    } else skipped++;
                    keeps[lx][ly] = keep;
                }
            for (int lx = 0; lx < 8; lx++)
                for (int ly = 0; ly < 8; ly++) {
                    const T &m = th[lx][ly];
                    if (((m.bx << 1 | m.by) & 7) != 0) continue;
                    float keep = keeps[lx][ly];
                    if (!m.skip) {
                        const float count = (float)(sums[lx >> 2] >> 16);
                        keep = count > 0 ? (float)(sums[lx >> 2] & 65535) / count : 1;
                    }
                    if ((m.bx >> 2) >= keep_out.w || (m.by >> 3) >= keep_out.h) continue;
                    const F4 g = got_keep[(size_t)(m.by >> 3) * keep_out.w + (m.bx >> 2)];
                    // 255 steps a pixel: a step's rounding in one of them.
                    wrong_keep += !(fabsf(g.x - sat(keep)) <= 5e-3f) || !close_to(g.y, m.z, 1e-4f);
                }
        }
    printf("sky occlusion %dx%d%s: %d of %d shades and %d keeps wrong (%d threads saw sky, %d looked back)\n",
           w, h, one ? " TYPED_ONE" : "", wrong_open, total, wrong_keep, skipped, kept_some);
    is(wrong_open <= total / 500 && wrong_keep <= 2 && skipped > 0 && kept_some > 0, "sky occlusion");
}

// --- 8cb27ccf2d50c606: the probes' light ------------------------------------------------------------------------

static V3 facing(uint32_t word)
{
    return unit(v3(0.00784313772f * (word & 255) - 1, 0.00784313772f * (word >> 8 & 255) - 1, 0.00784313772f * (word >> 16 & 255) - 1));
}
static V3 unpack_light(uint32_t p) { return exp2f((float)((int)(p >> 27) - 24)) * v3(p & 511, p >> 9 & 511, p >> 18 & 511); }
static uint32_t pack_light(V3 c)
{
    c = v3(fminf(fmaxf(c.x, 0), 65408), fminf(fmaxf(c.y, 0), 65408), fminf(fmaxf(c.z, 0), 65408));
    const uint32_t e = (bits(fmaxf(fmaxf(fmaxf(1.52587891e-05f, c.x), c.y), c.z)) + 125845504u) & 2139095040u;
    const float base = fbits(e);
    return bits(c.z + base) << 18 | ((e << 4) + 268435456u) | bits(c.y + base) << 9 | (bits(c.x + base) & 511);
}
static float luma(V3 c) { return 0.0720999986f * c.z + (0.212500006f * c.x + c.y * 0.715399981f); }
static V3 turn(V3 d, V3 n)
{
    const float side = n.z >= 0 ? 1 : -1, flat = n.x * d.x + n.y * d.y, q = flat / (n.z + side) + d.z;
    return v3(side * n.x * q - d.x, n.y * q - side * d.y, flat + n.z * d.z);
}
static void on_square(V3 l, float out[2])
{
    const float sx = fabsf(l.x), sy = fabsf(l.y);
    const float m = fminf(sx, sy) / (fmaxf(sx, sy) + 5.42101086e-20f);
    const float p = ((((-0.0251390971f * m + 0.0419038832f) * m + 0.08817707f) * m - 0.247333735f) * m + 0.00615720171f) * m + 0.636226535f;
    const float turned = sx < sy ? 0.999995947f - p * m : p * m + 4.06758545e-06f;
    const float out_by = sqrtf(1 - fabsf(l.z));
    float x = out_by - turned * out_by, y = turned * out_by;
    if (l.z < 0) { const float a = 1 - y, c = 1 - x; x = a; y = c; }
    x = fbits(bits(x) ^ (bits(l.x) & 0x80000000u));
    y = fbits(bits(y) ^ (bits(l.y) & 0x80000000u));
    out[0] = (y + x) * 4 + 4;
    out[1] = (x - y) * 4 + 4;
}

static void probes(const Pipe &p, int layers, bool one, bool packed)
{
    const int PW = 160, PH = 96, spacing = 16, CX = 10, CY = 6, N = CX * CY * layers, AW = 2048, AH = 8;
    Tex light(AW, AH), reach(AW, AH), light_before(AW, AH), reach_before(AW, AH), motion(PW, PH), brightness(1, 1), out(AW, AH);
    brightness.ref(0, 0).x = 0.8f;
    for (auto &t : motion.at) t = F4{ rnd(-6, 6), rnd(-6, 6), 0, 0 };
    for (int i = 0; i < AW * AH; i++) {
        const int x = i % AW, y = i / AW;
        seed = seed * 1664525u + 1013904223u;
        const float c = 0.2f + 0.1f * ((x / 8) % 7);
        light.at[i] = F4{ c + 0.001f * x / 8, c * 0.7f + 0.002f * y, c * 1.2f, 1 };
        light_before.at[i] = F4{ c * 1.1f, c * 0.8f, c, 1 };
        reach.at[i].x = rnd(0.5f, 6);
        reach_before.at[i].x = rnd(0.5f, 6);
    }
    Buf probes_now(N * 3), probes_then(N * 3), camera(32), grid(512), set(160), exposure(2), exposure_before(1);
    for (int i = 0; i < N; i++) {
        const int cx = i % CX, cy = i / CX % CY, layer = i / (CX * CY);
        for (Buf *b : { &probes_now, &probes_then }) {
            const uint32_t px = cx * spacing + (uint32_t)rnd(1, 15), py = cy * spacing + (uint32_t)rnd(1, 15);
            uint32_t w0 = px | py << 13;
            if (rnd() < 0.8f) w0 |= 1u << 31;
            if (rnd() < 0.8f) w0 |= 1u << 26;
            const float d = (i % 17 == 9) ? -1.0f : 3 + 0.3f * layer + rnd(-0.2f, 0.2f);
            const uint32_t nx = 127 + (uint32_t)rnd(-50, 50), ny = 127 + (uint32_t)rnd(-50, 50), nz = (uint32_t)rnd(200, 255);
            b->u(i * 12, w0);
            b->f(i * 12 + 4, d);
            b->u(i * 12 + 8, nx | ny << 8 | nz << 16 | (rnd() < 0.1f ? 0x1000000u : 0));
        }
    }
    grid.u(1796, CX); grid.u(1800, CY); grid.u(1804, spacing);
    grid.f(1812, 1.0f / AW); grid.f(1816, 1.0f / AH);
    camera.f(16, 1.3f); camera.f(20, 0.1f); camera.f(24, 0); camera.f(28, 0.05f);
    camera.f(32, 0.8f); camera.f(36, 0.1f); camera.f(40, 0.02f); camera.f(44, 0.01f);
    camera.f(48, 1.0f);
    camera.f(76, 1.0f / PW); camera.f(80, 1.0f / PH);
    set.u(32, 1); set.u(44, packed);
    set.f(56, 0.9f); set.f(84, 0.5f); set.f(112, 0.9f); set.f(128, 2);
    set.f(268, 0.02f);
    set.f(336, 1.3f); set.f(340, 0.1f); set.f(344, 0); set.f(352, 0.05f); set.f(356, 0.8f); set.f(360, 0.02f); set.f(368, 0.01f); set.f(372, 0.01f); set.f(376, 1);
    set.u(456, 8); set.f(468, 2); set.f(484, 1.5f); set.u(500, layers);
    set.f(528, 0.5f); set.f(532, 0.4f); set.f(536, 1.0f);
    exposure.f(0, 1.1f); exposure.f(4, 0.9f);
    exposure_before.f(0, 0.95f);
    // The typed views: whole numbers, and the note's four bytes.
    std::vector<uint32_t> flat_light(N), flat_count(N), age(N), own_light(N), note(N), whole_out(N, 0), steps_out(N, 0);
    for (int i = 0; i < N; i++) {
        flat_light[i] = pack_light(v3(rnd(0, 2), rnd(0, 2), rnd(0, 2)));
        own_light[i] = pack_light(v3(rnd(0, 2), rnd(0, 2), rnd(0, 2)));
        flat_count[i] = (uint32_t)rnd(0, 200);
        age[i] = (uint32_t)rnd(0, 12);
        note[i] = (seed = seed * 1664525u + 1013904223u);
    }
    Binds b;
    b.table(4, 32 * 20000);
    b.table(5, 32 * 500);
    Tex *all[] = { &light, &reach, &light_before, &reach_before, &motion, &brightness, &out };
    for (Tex *t : all) t->up();
    b.buffer(4, 1120, probes_now); b.buffer(4, 896, grid); b.buffer(4, 736, exposure); b.buffer(4, 1216, exposure_before);
    b.texture(4, 2560, brightness.t); b.texture(4, 2080, motion.t);
    b.buffer(5, 96, camera); b.buffer(5, 512, set); b.buffer(5, 128, probes_then);
    b.texture(5, 256, light.t); b.texture(5, 192, reach.t); b.texture(5, 224, light_before.t); b.texture(5, 288, reach_before.t);
    b.texture(5, packed ? 448 : 416, out.t);
    id<MTLBuffer> table = [dev newBufferWithLength:(NSUInteger)Binds::SLOTS * 4 options:MTLResourceStorageModeShared];
    b.used.push_back(table);
    id<MTLBuffer> views[7];
    const uint32_t at[7] = { 0, 32, 64, 160, 320, 352, 384 };
    std::vector<uint32_t> *data[7] = { &flat_light, &flat_count, &age, &own_light, &note, &whole_out, &steps_out };
    for (int i = 0; i < 7; i++) {
        views[i] = [dev newBufferWithBytes:data[i]->data() length:N * 4 options:MTLResourceStorageModeShared];
        MTLTextureDescriptor *td = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat:i == 4 ? MTLPixelFormatRGBA8Uint : MTLPixelFormatR32Uint
            width:N resourceOptions:MTLResourceStorageModeShared usage:i < 4 ? MTLTextureUsageShaderRead : MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite];
        b.texture(5, at[i], [views[i] newTextureWithDescriptor:td offset:0 bytesPerRow:N * 4]);
        b.used.push_back(views[i]);
        ((uint32_t *)table.contents)[b.slot(5, at[i])] = 4 | WHOLE;
    }
    b.sampler(0, true);
    const uint64_t s = b.samplers.gpuAddress, t = table.gpuAddress;
    if (!one) { memcpy((char *)b.top.contents + 32, &t, 8); memcpy((char *)b.top.contents + 40, &s, 8); }
    run(p, b, N, 1);
    const std::vector<F4> got = out.down();

    // The plain way: every direction works out every neighbour for itself.
    int wrong = 0, wrong_whole = 0, dirs = 0, strangers_somewhere = 0, lent_before = 0, lent_around = 0;
    const V3 way_x = v3(1.3f, 0.1f, 0), way_y = v3(0.05f, 0.8f, 0.1f), way_z = v3(0.02f, 0.01f, 1.0f);
    for (int own = 0; own < N; own++) {
        const uint32_t w0 = probes_now.word(own * 12);
        const float depth = probes_now.load(own * 12 + 4);
        if (depth < 0) {
            wrong_whole += ((uint32_t *)views[5].contents)[own] != 0 || ((uint32_t *)views[4].contents)[own] != note[own];
            continue;
        }
        const int px = w0 & 8191, py = w0 >> 13 & 8191;
        const float uvx = (px + 0.5f) / PW, uvy = (py + 0.5f) / PH;
        const float sx = uvx * 2 - 1, sy = uvy * -2 + 1;
        const V3 stand = depth * v3(way_x.x * sx + way_x.y * sy + way_x.z, way_y.x * sx + way_y.y * sy + way_y.z, way_z.x * sx + way_z.y * sy + way_z.z);
        const V3 normal = facing(probes_now.word(own * 12 + 8));
        const int ax = (own & 255) * 8, ay = (own >> 8) * 8;
        const float bright = 0.5f * 0.8f;
        const int before_n = 4 * layers;
        const int side = own < CX * CY ? 5 : 3, around_n = side * side + std::max(layers, 1) - 1;
        V3 glow[64];
        for (int i = 0; i < 64; i++) { const F4 c = light.get(ax + i % 8, ay + i / 8); glow[i] = 1.1f * v3(c.x, c.y, c.z); }
        uint32_t strangers = 0;
        float count_0 = 1, flat_age_x = 0, flat_age_y = 0, keep_0 = 0;
        V3 old_flat = v3(0, 0, 0), around_sum = v3(0, 0, 0), around_squares = v3(0, 0, 0);
        float old_flat_w = 0, around_w = 0;
        uint32_t steps_0 = 1;
        std::vector<V3> shown_all(64);
        for (int th = 0; th < 64; th++) {
            const int lx = th % 8, ly = th / 8;
            const float onx = 0.25f * (lx + 0.5f) - 1, ony = 0.25f * (ly + 0.5f) - 1;
            const float qx = (onx + ony) * 0.5f, qy = (onx - ony) * 0.5f, r = fabsf(qx) + fabsf(qy);
            const float spin = r != 0 ? ((fabsf(qy) - fabsf(qx)) / r + 1) * 0.785398185f : 0;
            const float out_by = sqrtf(2 - r * r) * r;
            const V3 l = v3(out_by * (qx < 0 ? -cosf(spin) : cosf(spin)), out_by * (qy < 0 ? -sinf(spin) : sinf(spin)), 1 - r * r);
            const float ns = normal.z >= 0 ? 1 : -1, na = 1 / (normal.z + ns);
            const V3 t_ = v3(ns * na * normal.x * normal.x - 1, ns * na * normal.x * normal.y, ns * normal.x);
            const V3 bt = v3(na * normal.x * normal.y, na * normal.y * normal.y - ns, normal.y);
            const V3 dir = l.x * t_ + l.y * bt + l.z * normal;
            const float hit = reach.get(ax + lx, ay + ly).x;

            float old_w = 0, ages_z = 0, ages_w = 0;
            V3 old = v3(0, 0, 0), flat_old = v3(0, 0, 0);
            float flat_old_w = 0, ax_ = 0, ay_ = 0;
            for (int k = 0; k < before_n; k++) {
                const int cell = k / layers, layer = k - cell * layers;
                const F4 mv = motion.get(px, py);
                const int fx = (int)(CX * ((mv.x + px + 0.5f) / PW) - 0.5f) + (cell >> 1), fy = (int)(CY * ((mv.y + py + 0.5f) / PH) - 0.5f) + (cell & 1);
                if (fx < 0 || fy < 0 || fx >= CX || fy >= CY) continue;
                const int first = CX * fy + fx, step = CX * CY;
                bool live = true;
                for (int q = 0; q < layer && live; q++)
                    live = probes_then.load((first + q * step) * 12 + 4) >= 0 && probes_then.word((first + q * step) * 12) >> 31;
                const int index = first + layer * step;
                const uint32_t m0 = probes_then.word(index * 12);
                const float d = probes_then.load(index * 12 + 4);
                if (!live || !(d >= 0)) continue;
                const float moved = 0.02f + d;
                const float mx = ((m0 & 8191) + 0.5f) / PW, my = ((m0 >> 13 & 8191) + 0.5f) / PH;
                const float offx = (uvx - mx) * CX, offy = (uvy - my) * CY;
                const float like = sat(1 - 4 * fminf(fabsf(d - depth), fabsf(moved - depth)) / fmaxf(1e-5f, depth));
                const float weight = like / (0.25f * (offx * offx + offy * offy) + 1);
                const V3 n = facing(probes_then.word(index * 12 + 8));
                const float align = fmaxf(0, dot3(normal, n));
                const float qsx = mx * 2 - 1, qsy = my * -2 + 1;
                const V3 to = moved * v3(1.3f * qsx + 0.1f * qsy + 0, 0.05f * qsx + 0.8f * qsy + 0.02f, 0.01f * qsx + 0.01f * qsy + 1) - stand;
                if (layer == 0 && (m0 & 67108864)) { flat_old = flat_old + (weight * align) * unpack_light(flat_light[index]); flat_old_w += weight * align; }
                ax_ += like; ay_ += like * age[index];
                ages_z += align * like; ages_w += align * like * flat_count[index];
                const V3 lt = turn(dir, n);
                float there[2];
                on_square(lt, there);
                const int tx = (index & 255) * 8 + std::min((int)there[0], 7), ty = (index >> 8) * 8 + std::min((int)there[1], 7);
                const V3 sees = fminf(hit, reach_before.get(tx, ty).x) * dir + to;
                const float cosine = dot3(sees, dir) / sqrtf(dot3(sees, sees));
                const float w = lt.z > 0 ? weight * sat((cosine - 0.9f) * (1 / (1 - 0.9f))) : 0;
                const F4 lb = light_before.get(tx, ty);
                old = old + w * v3(lb.x, lb.y, lb.z);
                old_w += w;
                if (w > 0) lent_before++;
            }
            const V3 lasting = old_w > 0 ? (0.95f / old_w) * old : v3(0, 0, 0);
            const uint32_t age_ = ages_z > 0 ? (uint32_t)(ages_w / ages_z + 0.5f) : 0;

            const V3 mine = glow[th];
            float sum_w = 1 / (luma(mine) * bright + 1);
            V3 sum = sum_w * mine;
            float count = 1;
            V3 mean = mine, squares = times(mine, mine);
            const float shrink = age_ == 0 ? 0.0625f : 0.5f;
            for (int k = 0; k < around_n; k++) {
                const bool deeper = k >= side * side;
                const int layer = deeper ? k - side * side + 1 : 0;
                const int offx = deeper ? 0 : k / side - (side >> 1), offy = deeper ? 0 : k % side - (side >> 1);
                const int cx = px / spacing + offx, cy = py / spacing + offy;
                if (cx < 0 || cy < 0 || cx >= CX || cy >= CY || (deeper && !(w0 >> 31))) continue;
                const int first = CX * cy + cx, step = CX * CY;
                bool live = true;
                for (int q = 0; q < layer && live; q++) live = probes_now.load((first + q * step) * 12 + 4) >= 0;
                const int index = first + layer * step;
                if (index >= N) continue;
                const uint32_t m0 = probes_now.word(index * 12);
                const float d = probes_now.load(index * 12 + 4);
                if (!live || !(d >= 0)) continue;
                const float mx = ((m0 & 8191) + 0.5f) / PW, my = ((m0 >> 13 & 8191) + 0.5f) / PH;
                const float gox = (mx - uvx) * CX, goy = (my - uvy) * CY, far2 = gox * gox + goy * goy;
                const V3 n = facing(probes_now.word(index * 12 + 8));
                const float qsx = mx * 2 - 1, qsy = my * -2 + 1;
                const V3 to = d * v3(way_x.x * qsx + way_x.y * qsy + way_x.z, way_y.x * qsx + way_y.y * qsy + way_y.z,
                                     way_z.x * qsx + way_z.y * qsy + way_z.z) - stand;
                const float like = sat(1 - 4 * fabsf(d - depth) / fmaxf(1e-5f, depth));
                // What the probe's light as a whole takes, once.
                if (th == 0 && layer == 0 && (w0 & m0 & 67108864)) {
                    const V3 c = 1.1f * unpack_light(own_light[index]);
                    const float cw = sat(dot3(normal, n));
                    if (cw > 0) {
                        const V3 cc = (1 / (luma(c) * bright + 1)) * c;
                        const float w = like / (shrink * shrink * far2 + 1) * cw;
                        around_sum = around_sum + w * cc;
                        around_squares = around_squares + w * times(cc, cc);
                        around_w += w;
                    }
                }
                if (index == own) continue;
                const V3 lt = turn(dir, n);
                if (!(lt.z > 0) || like <= 0) continue;
                float there[2];
                on_square(lt, there);
                const int bx = (index & 255) * 8, by = (index >> 8) * 8;
                const float su = fminf(fmaxf(there[0], 0.5f), 7.5f) + bx - 0.5f, sv = fminf(fmaxf(there[1], 0.5f), 7.5f) + by - 0.5f;
                const int i0 = (int)floorf(su), j0 = (int)floorf(sv);
                const float ffx = su - i0, ffy = sv - j0;
                auto tx_ = [&](int x, int y) { const F4 c = light.get(std::min(std::max(x, 0), AW - 1), std::min(std::max(y, 0), AH - 1)); return v3(c.x, c.y, c.z); };
                const V3 c = 1.1f * ((1 - ffy) * ((1 - ffx) * tx_(i0, j0) + ffx * tx_(i0 + 1, j0)) + ffy * ((1 - ffx) * tx_(i0, j0 + 1) + ffx * tx_(i0 + 1, j0 + 1)));
                const V3 sees = fminf(hit, reach.get(bx + (int)fminf(7, there[0]), by + (int)fminf(7, there[1])).x) * dir + to;
                const float cosine = dot3(sees, dir) / sqrtf(dot3(sees, sees));
                const float w = sat((cosine - 0.949999988f) * 19.9999962f) * (like / (shrink * shrink * far2 + 1));
                const float wl = w / (luma(c) * bright + 1);
                sum = sum + wl * c;
                sum_w += wl;
                count += like;
                mean = mean + like * c;
                squares = squares + like * times(c, c);
                if (w > 0) lent_around++;
            }
            V3 shown = (1 / sum_w) * sum;
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++) {
                    const int nx = lx + dx, ny = ly + dy;
                    // The block leaves out cell (0, 0), not the direction's own: as the program it stands for does.
                    if (nx < 0 || ny < 0 || nx >= 8 || ny >= 8 || (!nx && !ny)) continue;
                    const V3 c = glow[ny * 8 + nx];
                    count += 1;
                    mean = mean + c;
                    squares = squares + times(c, c);
                }
            const uint32_t steps = std::min(8u, age_ + 1);
            const float keep = fminf(0.9f, 1 - 1 / (float)steps);
            bool strange = false;
            if (old_w > 0) {
                const V3 m = (1 / count) * mean, v = (1 / count) * squares - times(m, m);
                const V3 spread = v3(sqrtf(fabsf(v.x)), sqrtf(fabsf(v.y)), sqrtf(fabsf(v.z)));
                const float scale = 0.5f * 0.8f + 0.4f;
                auto above = [](float x) { return x > 1 ? sqrtf(x) : x; };
                const float a = above(luma(scale * lasting)), c = above(luma(scale * m)), d = above(fmaxf(0.00999999978f, luma(scale * spread)));
                strange = fabsf(a - c) - 1.0f * d > 0;
                const V3 kept = strange ? middle3(lasting, m - spread, m + spread) : lasting;
                auto mixed = [&](float s_, float k) { const float now = above(s_), x = now + (above(k) - now) * keep; return x > 1 ? x * x : x; };
                shown = v3(mixed(shown.x, kept.x), mixed(shown.y, kept.y), mixed(shown.z, kept.z));
            }
            strangers += strange;
            shown_all[th] = 0.9f * shown;
            if (th == 0) {
                // The thread that sums up the probe.
                count_0 = count; steps_0 = steps; keep_0 = keep; flat_age_x = ax_; flat_age_y = ay_;
                old_flat = flat_old; old_flat_w = flat_old_w;
            }
        }
        for (int th = 0; th < 64; th++) {
            const F4 g = got[(size_t)(ay + th / 8) * AW + ax + th % 8];
            const V3 want = shown_all[th];
            dirs++;
            bool right;
            if (packed) {
                const V3 u = unpack_light(bits(g.x)), v = unpack_light(pack_light(want));
                right = close_to(u.x, v.x, 8e-3f) && close_to(u.y, v.y, 8e-3f) && close_to(u.z, v.z, 8e-3f);
            } else {
                right = close_to(g.x, want.x, 4e-3f) && close_to(g.y, want.y, 4e-3f) && close_to(g.z, want.z, 4e-3f);
            }
            wrong += !right;
        }
        strangers_somewhere += strangers > 0;
        V3 whole = around_w > 0 ? (1 / around_w) * around_sum : around_sum;
        const float share = sat((sat(2 * (float)strangers / 64) - 0.100000001f) * 1.11111116f);
        const float changed = strangers != 0 ? exp2f(log2f(share) * 0.150000006f) : 0;
        float drift = 0;
        const uint32_t w2 = probes_now.word(own * 12 + 8);
        if (flat_age_x > 0 && (w2 & 0x3000000) != 0x1000000 && (w2 & 0x7000000) != 0x2000000)
            drift = sat(1.5f * (fabsf((float)(note[own] & 255) - flat_age_y / flat_age_x) * 0.00392156886f));
        if (old_flat_w > 0) {
            V3 last = (0.95f / old_flat_w) * old_flat;
            last = (1 / (luma(last) * bright + 1)) * last;
            const V3 m = (1 / count_0) * around_sum, v = (1 / around_w) * around_squares - times(m, m);
            const V3 spread = v3(sqrtf(fabsf(v.x)), sqrtf(fabsf(v.y)), sqrtf(fabsf(v.z)));
            if (around_w > 0) last = middle3(last, m - spread, m + spread);
            const float k = exp2f(2 * log2f(1 - changed)) * keep_0;
            whole = whole + k * (last - whole);
            whole = (1 / (1 - luma(whole) * bright)) * whole;
        }
        const uint32_t n_out = ((uint32_t *)views[4].contents)[own], w_out = ((uint32_t *)views[5].contents)[own], s_out = ((uint32_t *)views[6].contents)[own];
        const uint32_t second = (uint32_t)(drift * 15) << 4 | (uint32_t)(changed * 15);
        const V3 wg = unpack_light(w_out), ww = unpack_light(pack_light(0.9f * whole));
        const uint32_t ws = (uint32_t)std::max((int)((1 - fmaxf(changed, drift)) * (float)steps_0), 1);
        wrong_whole += (n_out & 255) != (note[own] & 255) || (n_out >> 16) != (note[own] >> 16)
                       || std::abs((int)(n_out >> 8 & 255) - (int)(second & 255)) > 1 || std::abs((int)s_out - (int)ws) > 1
                       || !(close_to(wg.x, ww.x, 1e-2f) && close_to(wg.y, ww.y, 1e-2f) && close_to(wg.z, ww.z, 1e-2f));
    }
    printf("probe light, %d layers%s%s: %d of %d directions and %d of %d probes wrong (%d, %d lent light; %d probes with strangers)\n",
           layers, one ? " TYPED_ONE" : "", packed ? " packed" : "", wrong, dirs, wrong_whole, N, lent_before, lent_around, strangers_somewhere);
    is(wrong <= dirs / 200 && wrong_whole <= N / 50 && lent_before > 0 && lent_around > 0 && strangers_somewhere > 0, "probe light");
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc != 3) return 2;
        void *lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
        calls = (uint32_t (**)(void *))dlsym(lib, "__wine_unix_call_funcs");
        static u64 comp, errs, gpu_ns;
        struct init_args ia = {};
        ia.abi = ABI;
        ia.completion = (u64)(uintptr_t)&comp;
        ia.errors = (u64)(uintptr_t)&errs;
        ia.gpu_ns = (u64)(uintptr_t)&gpu_ns;
        if (!calls || calls[0](&ia) || !ia.ok) { fprintf(stderr, "init: %s\n", ia.err); return 5; }
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        NSString *dir = @(argv[2]);
        const Pipe h = pipeline(dir, "hidden.hmsl"), g = pipeline(dir, "grid.hmsl"), gp = pipeline(dir, "grid-plain.hmsl"),
                   hz = pipeline(dir, "haze.hmsl");
        is(h.group.width == 8 && h.group.height == 8 && g.group.width == 8 && g.group.height == 4, "thread groups");
        hidden(h, 320, 184, 320, 184);
        hidden(h, 157, 93, 157, 93);
        hidden(h, 157, 93, 192, 104);
        grid(g, 320, 180, 320, 180, false, false, 0);
        grid(g, 131, 77, 131, 77, false, true, 0);
        grid(g, 190, 100, 256, 128, false, true, 0);
        grid(gp, 131, 77, 131, 77, true, false, 0);
        grid(g, 256, 128, 256, 128, false, false, 1);
        grid(g, 130, 66, 130, 66, false, false, 1);
        // Every pixel wholly in the last step: without the first pixel counting 511 a half counter would overflow.
        grid(g, 192, 128, 192, 128, false, false, 100);
        haze(hz, 320, 180, 0);
        haze(hz, 157, 93, 0);
        haze(hz, 320, 180, 2);
        const Pipe round = pipeline(dir, "typed.hair"), round_one = pipeline(dir, "typed-one.hair"), walk = pipeline(dir, "tables.hair");
        is(round.group.width == 32 && walk.group.width == 32, "the translations' thread groups");
        typed(round, helper(dir, TYPED_HELPER, false, 32), false);
        typed(round_one, helper(dir, TYPED_HELPER, true, 32), true);
        tables(walk, helper(dir, TABLES_HELPER, false, 32));
        const Pipe sk = pipeline(dir, "sky.hmsl"), sk1 = pipeline(dir, "sky-one.hmsl"), pr = pipeline(dir, "probes.hmsl"), pr1 = pipeline(dir, "probes-one.hmsl");
        is(sk.group.width == 8 && sk.group.height == 8 && pr.group.width == 8 && pr.group.height == 8, "thread groups");
        sky(sk, 256, 128, false);
        sky(sk, 157, 93, false);
        sky(sk1, 256, 128, true);
        probes(pr, 1, false, false);
        probes(pr, 3, false, true);
        probes(pr1, 2, true, false);
    }
    if (bad) return 1;
    puts("Own compute checks passed");
    return 0;
}
OBJC
} > "$TMP/check.mm"
clang++ -std=c++17 -O1 -fobjc-arc -framework Foundation -framework Metal -Wall -Wno-unused-function "$TMP/check.mm" -o "$TMP/check"
"$TMP/check" "$TMP/out/arm64-unix/hayt_metal.dylib" "$TMP"
