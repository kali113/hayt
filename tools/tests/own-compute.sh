#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# The compute programs of our own (crates/hayt-shader/src/own_compute/) on this Mac's graphics chip: each envelope goes
# through the bridge's own pipeline call, runs over made-up pictures and constants bound as the list binds them, and is
# compared with the same work done plainly on the processor. Sizes that are not multiples of the thread group, a
# picture smaller than its textures, and views shorter than what is asked of them are among the inputs.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-own-compute.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

HAYT_BRIDGE_ARCH=arm64 sh "$ROOT/tools/macos/build-metal-bridge.sh" "$TMP/out" none >/dev/null
payload() { (cd "$ROOT" && cargo run --quiet --locked -p hayt-shader --example own_compute -- "$@") }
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
    }
    if (bad) return 1;
    puts("Own compute checks passed");
    return 0;
}
OBJC
} > "$TMP/check.mm"
clang++ -std=c++17 -O1 -fobjc-arc -framework Foundation -framework Metal -Wall -Wno-unused-function "$TMP/check.mm" -o "$TMP/check"
"$TMP/check" "$TMP/out/arm64-unix/hayt_metal.dylib" "$TMP"
