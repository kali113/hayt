#!/bin/sh
# The car's shadow in made frames (bridge/metal/fg-sun.h), on made-up pictures: a car keeps its place while the road runs
# out from under it, and its shadow stays with it. The made picture has the shadow torn without the pass and whole with
# it; a shadow that lies on the road, the HUD and frames without a mask are left as they were. No Wine, no title files.
set -eu
cd "$(dirname "$0")/../.."
root=$(mktemp -d)
trap 'rm -rf "$root"' EXIT
mkdir "$root/x"
sed -n '/^static BOOL fg_project_encode_mtl4(/,/^}/p' bridge/metal/mtl4-fx.h > "$root/x/encode.h"
cat > "$root/t.m" <<'TEST'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <math.h>
#include <stdatomic.h>
#include <time.h>
#define HAYT_HAVE_MTL4 1
typedef uint64_t u64;
static id<MTLDevice> device;
static id<MTLResidencySet> residency;
static id<MTLFence> mtl4_fence, mtl4_rfence;
static int mtl4_rfence_armed, mtl4_need_queue_bar, mtl4_last_was_render;
static _Atomic int mtl4_post_fault_bar;
static BOOL fg_project_enabled = YES;
static id<MTLTexture> fg_scene_cover;
static u64 now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static void make_resident(id<MTLAllocation> a) { [residency addAllocation:a]; [residency commit]; }
static void defer_unresident(id<MTLAllocation> a) { (void)a; }
static void residency_commit_dirty(void *q_) { (void)q_; [residency commit]; }
static id<MTLTexture> mfx_ensure_private_tex(__strong id<MTLTexture> *slot, u64 *sw, u64 *sh, u64 *sfmt, u64 *susage,
                                             NSUInteger w, NSUInteger h, MTLPixelFormat f, MTLTextureUsage usage, NSMutableArray *retain)
{
    (void)retain;
    if (*slot && *sw == w && *sh == h && *sfmt == f) return *slot;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    d.usage = usage;
    d.storageMode = MTLStorageModePrivate;
    *slot = [device newTextureWithDescriptor:d];
    make_resident(*slot);
    *sw = w; *sh = h; *sfmt = f; *susage = usage;
    return *slot;
}
static uint64_t mtl4_pres_push(id<MTLBuffer> b, size_t *used, const void *p, size_t n, NSMutableArray *r, NSMutableArray **u)
{
    (void)r; (void)u;
    size_t at = (*used + 255) & ~(size_t)255;
    memcpy((char *)b.contents + at, p, n);
    *used = at + n;
    return b.gpuAddress + at;
}
#include "tools/metal/fg-projection/projected.h"
#include "bridge/metal/fg-settle.h"
#include "bridge/metal/fg-sun.h"
static BOOL fg_shadow_checks(void) { return NO; }
static void mtl4_fg_project_sync_residency(void)
{
    static id last;
    if (last == fg_project_map) return;
    last = fg_project_map;
    make_resident(fg_project_map); make_resident(fg_project_camera); make_resident(fg_project_depth); make_resident(fg_project_motion);
}
#include "encode.h"

enum { W = 640, H = 360, OW = 1280, OH = 720, LEFT = 400, WIDE = 400, TOP = 240, TALL = 200, END = TOP + TALL, SHADOW = 80, FALL = 70 };
static id<MTL4CommandQueue> q;
static id<MTL4CommandAllocator> al;
static id<MTL4CommandBuffer> cb;
static id<MTL4ArgumentTable> at, table;
static id<MTLBuffer> numbers;
static float grain(int x, int y) { return 0.2f + 0.3f * (float)(((unsigned)(x >> 2) * 7349u ^ (unsigned)(y >> 2) * 9151u) % 97u) / 96.0f; }
static int car(int x, int y) { return x >= LEFT && x < LEFT + WIDE && y >= TOP && y < END; }
static int shaded(int x, int y) { return x >= LEFT && x < LEFT + WIDE && y >= END && y < END + SHADOW; }
static int hud(int x, int y) { return x < 200 && y > OH - 100; }
// The road `moved` pixels on, under the car's shadow, which keeps its place in the picture.
static float colour(int x, int y, int moved, float lit)
{
    if (car(x, y)) return 0.3f + 0.5f * grain(x - LEFT, y - TOP);
    return (0.6f + 0.4f * (grain(x, y + 4096 - moved) - 0.35f)) * (shaded(x, y) ? lit : 1.0f);
}
static uint32_t pixel(float c) { uint32_t v = (uint32_t)(fminf(fmaxf(c, 0), 1) * 255.0f + 0.5f); return v | v << 8 | v << 16 | 255u << 24; }
static float value(uint32_t p) { return (float)(p & 255u) / 255.0f; }
static id<MTLTexture> picture(MTLPixelFormat f, NSUInteger w, NSUInteger h)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    make_resident(t);
    return t;
}
static void put(id<MTLTexture> t, const void *bytes, size_t a) { [t replaceRegion:MTLRegionMake2D(0, 0, t.width, t.height) mipmapLevel:0 withBytes:bytes bytesPerRow:t.width * a]; }
static void get(id<MTLTexture> t, void *bytes) { [t getBytes:bytes bytesPerRow:t.width * 4 fromRegion:MTLRegionMake2D(0, 0, t.width, t.height) mipmapLevel:0]; }
static void begin(void) { [al reset]; [cb beginCommandBufferWithAllocator:al]; }
static void go(void)
{
    [cb endCommandBuffer];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSError *bad = nil;
    MTL4CommitOptions *o = [MTL4CommitOptions new];
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> fb) { bad = fb.error; dispatch_semaphore_signal(done); }];
    id<MTL4CommandBuffer> one = cb;
    [q commit:&one count:1 options:o];
    assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)));
    if (bad) { fprintf(stderr, "%s\n", bad.localizedDescription.UTF8String); exit(1); }
}
static void mend(FGSunPass s, id<MTLTexture> made, float back)
{
    begin();
    size_t used = 32768;
    size_t *u = &used;
    assert(fg_sun_encode(cb, table, &s, made, back, ^u64(const void *p, size_t n) { return mtl4_pres_push(numbers, u, p, n, nil, NULL); }, nil));
    go();
}
// How far `made` is from the truth about the shadow's far edge, `back` of the interval before the current picture.
static double torn(const uint32_t *made, float back)
{
    const int moved = FALL * 2 - (int)lroundf(back * FALL);
    double sum = 0;
    int n = 0;
    for (int y = END + SHADOW - FALL / 2; y < END + SHADOW + FALL / 2; y++) for (int x = LEFT + 40; x < LEFT + WIDE - 40; x++, n++)
        sum += fabs(value(made[y * OW + x]) - colour(x, y, moved, 0.3f));
    return sum / n;
}
int main(void)
{
    @autoreleasepool {
        // The masks of two frames are handed out only when both frames had one.
        device = MTLCreateSystemDefaultDevice();
        if (!device || ![device supportsFamily:MTLGPUFamilyMetal4]) { puts("fg-sun: no Metal 4, not run"); return 0; }
        residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        id<MTLTexture> mask = picture(MTLPixelFormatR8Unorm, W, H), now, before;
        const int frames[] = { 1, 1, 1, 0, 1, 1 }, both[] = { 0, 1, 1, 0, 0, 1 };
        id<MTLTexture> last = nil;
        for (int i = 0; i < 6; i++) {
            id<MTLTexture> kept = frames[i] ? fg_sun_keep(mask, nil) : nil;
            assert(!frames[i] || (kept && fg_sun_keep(mask, nil) == kept));
            fg_sun_take(&now, &before);
            assert((now != nil) == both[i] && (before != nil) == both[i]);
            if (both[i]) assert(now == kept && before == last && now != before);
            last = kept;
        }
        assert(!fg_sun_keep(picture(MTLPixelFormatR8Uint, W, H), nil));

        mtl4_fence = [device newFence]; mtl4_rfence = [device newFence];
        q = [device newMTL4CommandQueue];
        [q addResidencySet:residency];
        al = [device newCommandAllocator];
        cb = [device newCommandBuffer];
        MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 7; ad.maxTextureBindCount = 9;
        at = [device newArgumentTableWithDescriptor:ad error:nil];
        ad.maxBufferBindCount = 4; ad.maxTextureBindCount = 8; // the presenter's fragment table
        table = [device newArgumentTableWithDescriptor:ad error:nil];
        numbers = [device newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        make_resident(numbers);
        assert(fg_project_compile(device));
        assert(fg_settle_pso);

        const MTLPixelFormat f = MTLPixelFormatRGBA8Unorm;
        id<MTLTexture> pic[3] = { picture(f, OW, OH), picture(f, OW, OH), picture(f, OW, OH) }, ui = picture(f, OW, OH), made = picture(f, OW, OH);
        id<MTLTexture> depth = picture(MTLPixelFormatR32Float, W, H), motion = picture(MTLPixelFormatRG32Float, W, H);
        id<MTLTexture> sun = picture(MTLPixelFormatR8Unorm, W, H);
        uint32_t *px = malloc(OW * OH * 4), *out = malloc(OW * OH * 4), *had = malloc(OW * OH * 4);
        float *z = malloc(W * H * 4), *m = calloc(W * H, 8);
        uint8_t *s = malloc(W * H);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            z[y * W + x] = car(2 * x, 2 * y) ? 0.5f : 0.01f;
            m[2 * (y * W + x) + 1] = car(2 * x, 2 * y) ? 0.0f : -FALL / 2.0f;
            s[y * W + x] = shaded(2 * x, 2 * y) ? 0 : 255;
        }
        put(depth, z, 4); put(motion, m, 8); put(sun, s, 1);
        for (int n = 0; n < 3; n++) {
            for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) px[y * OW + x] = pixel(colour(x, y, n * FALL, 0.3f));
            put(pic[n], px, 4);
        }
        put(ui, px, 4);
        const FGSunPass pass = { .current = pic[2], .previous = pic[1], .motion = motion, .now = sun, .before = sun, .sx = 1, .sy = 1 };

        // 1. A picture made by the motion alone (both real ones read along the road's), as a generator with the vectors does.
        for (int thirds = 0; thirds < 3; thirds++) {
            const float back = thirds == 0 ? 0.5f : thirds == 1 ? 2.0f / 3 : 1.0f / 3;
            const int a = (int)lroundf(back * FALL), b = FALL - a;
            for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) {
                if (car(x, y)) { had[y * OW + x] = pixel(colour(x, y, 0, 0.3f)); continue; }
                const int q_ = y + a >= OH ? OH - 1 : y + a, r = y - b < 0 ? 0 : y - b; // the road runs down the picture
                had[y * OW + x] = pixel(0.5f * (colour(x, q_, FALL * 2, 0.3f) + colour(x, r, FALL, 0.3f)));
            }
            put(made, had, 4);
            mend(pass, made, back);
            get(made, out);
            printf("fg-sun: %.2f before the current picture: the shadow's edge off by %.4f without, %.4f with\n", back, torn(had, back), torn(out, back));
            assert(torn(had, back) > 0.08 && torn(out, back) < 0.02);
        }

        // 2. The bridge's own settle step, then the pass.
        for (int part = 0; part < 2; part++) {
            begin();
            size_t used = 0;
            assert(fg_project_encode_mtl4(cb, at, numbers, &used, pic[part + 1], pic[part], ui, made, depth, motion, 1.0f, 1.0f,
                                          60.0f, YES, !part, [NSMutableArray new], 0, YES, NO, NO, nil));
            go();
        }
        get(made, had);
        mend(pass, made, 0.5f);
        get(made, out);
        printf("fg-sun: the settle step: off by %.4f without, %.4f with\n", torn(had, 0.5f), torn(out, 0.5f));
        assert(torn(out, 0.5f) <= torn(had, 0.5f) + 0.002 && torn(out, 0.5f) < 0.02);

        // 3. A HUD that is its own picture, and one that is in the pictures: as made.
        for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) if (hud(x, y)) had[y * OW + x] = pixel(0.9f);
        for (int y = END; y < END + SHADOW + 60; y++) for (int x = 500; x < 560; x++) had[y * OW + x] = pixel(0.9f);
        id<MTLTexture> dressed[2] = { picture(f, OW, OH), picture(f, OW, OH) };
        for (int n = 0; n < 2; n++) {
            get(pic[n + 1], px);
            for (int y = END; y < END + SHADOW + 60; y++) for (int x = 500; x < 560; x++) px[y * OW + x] = pixel(0.9f);
            put(dressed[n], px, 4);
        }
        for (int own = 0; own < 2; own++) {
            FGSunPass p = pass;
            if (own) p.ui = dressed[1]; else { p.current = dressed[1]; p.previous = dressed[0]; }
            put(made, had, 4);
            mend(p, made, 0.5f);
            get(made, out);
            for (int y = END; y < END + SHADOW + 60; y++) for (int x = 504; x < 556; x++) assert(out[y * OW + x] == pixel(0.9f));
        }

        // 4. A shadow that lies on the road moves with it: nothing is written.
        uint8_t *s2 = malloc(W * H);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) s[y * W + x] = y >= 260 && y < 320 ? 0 : 255, s2[y * W + x] = y >= 260 - FALL / 2 && y < 320 - FALL / 2 ? 0 : 255;
        id<MTLTexture> lies = picture(MTLPixelFormatR8Unorm, W, H), lay = picture(MTLPixelFormatR8Unorm, W, H);
        put(lies, s, 1); put(lay, s2, 1);
        for (int y = 0; y < OH; y++) for (int x = 0; x < OW; x++) had[y * OW + x] = pixel(0.5f * grain(x, y));
        put(made, had, 4);
        FGSunPass p = pass;
        p.now = lies; p.before = lay;
        mend(p, made, 0.5f);
        get(made, out);
        assert(!memcmp(out, had, OW * OH * 4));
    }
    return 0;
}
TEST
clang -Wall -Wno-unused-function -Wno-unused-variable -fobjc-arc -mmacosx-version-min=26.0 -I "$PWD" -I "$root/x" -framework Foundation -framework Metal "$root/t.m" -o "$root/t"
HAYT_METALFX_FG_SETTLE=1 "$root/t"
