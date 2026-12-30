#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
# What moves stays sharp behind MetalFX (bridge/metal/mfx-motion.h and the finish of mfx-calm.h), on the GPU with made-up pictures:
# - what stands still, what the title knows no motion of and what goes different ways (rims, leaves) stays as it was;
# - what moves is sharpened, never past the points next to it, coloured lamps keep their color, by day as by night;
# - only behind the scaler it was measured with, unless a number says so; an outline stays unsharpened.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/mfx-motion.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <assert.h>
#include <math.h>
typedef uint64_t u64;
static id<MTLDevice> device;
static int mfx_ensure_private_tex(__strong id<MTLTexture> *t, u64 *w, u64 *h, u64 *f, u64 *u, NSUInteger tw, NSUInteger th,
                                  MTLPixelFormat pf, MTLTextureUsage us, NSMutableArray *r)
{ (void)t; (void)w; (void)h; (void)f; (void)u; (void)tw; (void)th; (void)pf; (void)us; (void)r; return 0; }
#include "mfx-motion.h"
#include "mfx-calm.h"
@interface FakeScalerV4 : NSObject @end @implementation FakeScalerV4 @end
@interface FakeScalerBBR : NSObject @end @implementation FakeScalerBBR @end
enum { IW = 64, IH = 40, W = 96, H = 60 };
static id<MTLCommandQueue> q;
static __fp16 pic[H][W][4], shown[H][W][4], mv[IH][IW][2], marks[H / 2][W / 2][4];
static void motion_all(float mx, float my) { for (int y = 0; y < IH; y++) for (int x = 0; x < IW; x++) { mv[y][x][0] = mx; mv[y][x][1] = my; } }
// Soft stripes of one color on a darker one, `light` times as bright.
static void stripes(float light, float r, float g, float b)
{
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float v = light * (0.5f + 0.3f * sinf(x * 1.3f));
        pic[y][x][0] = v * r; pic[y][x][1] = v * g; pic[y][x][2] = v * b; pic[y][x][3] = 1;
    }
}
static id<MTLTexture> tex(MTLPixelFormat f, int w, int h)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; d.storageMode = MTLStorageModeShared;
    return [device newTextureWithDescriptor:d];
}
// One frame through mfx_motion (rim < 0) or the rim finish that sharpens what moves. Returns the RGB9E5 words for `packs`.
static uint32_t words[H][W];
static void frame(const struct mfx_motion_args *m, int rim, int packs)
{
    @autoreleasepool {
        id<MTLTexture> src = tex(MTLPixelFormatRGBA16Float, W, H), mot = tex(MTLPixelFormatRG16Float, IW, IH),
                       out = tex(packs ? MTLPixelFormatR32Uint : MTLPixelFormatRGBA16Float, W, H), mark = tex(MTLPixelFormatRGBA8Unorm, W / 2, H / 2);
        [src replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:pic bytesPerRow:W * 8];
        [mot replaceRegion:MTLRegionMake2D(0, 0, IW, IH) mipmapLevel:0 withBytes:mv bytesPerRow:IW * 4];
        static uint8_t mb[H / 2][W / 2][4];
        for (int y = 0; y < H / 2; y++) for (int x = 0; x < W / 2; x++) for (int c = 0; c < 4; c++) mb[y][x][c] = (uint8_t)(255 * marks[y][x][c]);
        [mark replaceRegion:MTLRegionMake2D(0, 0, W / 2, H / 2) mipmapLevel:0 withBytes:mb bytesPerRow:W * 2];
        id<MTLComputePipelineState> p = rim ? mfx_calm_pipeline(packs ? 6 : 5) : mfx_motion_pipeline(packs);
        assert(p);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e setTexture:src atIndex:0]; [e setTexture:out atIndex:1];
        if (rim) {
            struct { uint32_t w, h; float sharpness, rim, soft, uncovered; } fa = { W, H, m->base, 1, 0, 0 };
            [e setTexture:mark atIndex:2]; [e setTexture:mot atIndex:3];
            [e setBytes:&fa length:sizeof fa atIndex:0]; [e setBytes:m length:sizeof *m atIndex:1];
        } else {
            [e setTexture:mot atIndex:2]; [e setBytes:m length:sizeof *m atIndex:0];
        }
        [e dispatchThreadgroups:MTLSizeMake((W + 7) / 8, (H + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        if (packs) [out getBytes:words bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
        else [out getBytes:shown bytesPerRow:W * 8 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    }
}
// How steep the stripes are, next to the picture that went in (1 = the same). Peaks stay where they are, so the steps squared.
static double steep(const __fp16 p[H][W][4], int x, int y) { double d = (float)p[y][x][1] - (float)p[y][x + 1][1]; return d * d; }
static float contrast(void)
{
    double a = 0, b = 0;
    for (int y = 2; y < H - 2; y++) for (int x = 2; x < W - 2; x++) { a += steep(shown, x, y); b += steep(pic, x, y); }
    return (float)(a / b);
}
static void unchanged(void) { assert(!memcmp(shown, pic, sizeof pic)); }
static void within_neighbours(void)
{
    for (int y = 1; y < H - 1; y++) for (int x = 1; x < W - 1; x++) {
        const int n[5][2] = { { 0, 0 }, { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 } };
        float lo = 1e30f, hi = 0;
        for (int i = 0; i < 5; i++) { float v = (float)pic[y + n[i][1]][x + n[i][0]][1]; lo = fminf(lo, v); hi = fmaxf(hi, v); }
        assert((float)shown[y][x][1] >= lo * 0.99f && (float)shown[y][x][1] <= hi * 1.01f);
    }
}
static struct mfx_motion_args args(float base, float exposure)
{
    struct mfx_motion_args m;
    assert(mfx_motion_fit(&m, 1, -1, base, 0x29, 0, exposure, IW, IH, W, H, IW, IH, 1, 1));
    return m;
}
int main(int argc, char **argv)
{
    assert(mfx_kind_tried("_MFXTemporalScalingEffectV4") && mfx_kind_tried("_M4FXTemporalScalingEffectV4"));
    assert(!mfx_kind_tried("_M4FXTemporalScalingEffectBBR") && !mfx_kind_tried("V") && !mfx_kind_tried(NULL));
    assert(mfx_motion_asked("auto") < 0 && mfx_motion_asked("1") == 1 && mfx_motion_asked("0.5") == 0.5f && mfx_motion_asked("7") == 1);
    assert(mfx_motion_asked(NULL) == 0 && mfx_motion_asked("") == 0 && mfx_motion_asked("0") == 0 && mfx_motion_asked("on") == 0);
    struct mfx_motion_args m;
    assert(mfx_motion_fit(&m, 1, -1, 0, 0x29, 0, 0.05f, IW, IH, W, H, IW, IH, 2, 2) && m.most == 1 && m.scale_x == 3 && m.step_x == (float)IW / W);
    assert(mfx_motion_fit(&m, 1, -1, 0, 0x2b, 0, 1, IW, IH, W, H, W, H, 1, 1) && m.step_x == 1);
    // Without a past or with jittered motion only the sharpening everywhere is left; a player's 0 is none; textures too small.
    assert(!mfx_motion_fit(&m, 1, -1, 0, 0x29, 1, 1, IW, IH, W, H, IW, IH, 1, 1) && !mfx_motion_fit(&m, 1, -1, 0, 0x2d, 0, 1, IW, IH, W, H, IW, IH, 1, 1));
    assert(mfx_motion_fit(&m, 1, -1, 0.3f, 0x29, 1, 1, IW, IH, W, H, IW, IH, 1, 1) && m.most == 0.3f);
    assert(!mfx_motion_fit(&m, 1, 0, 0, 0x29, 0, 1, IW, IH, W, H, IW, IH, 1, 1) && !mfx_motion_fit(&m, 1, -1, 0, 0x29, 0, 1, IW, IH, W, H, IW - 1, IH, 1, 1));
    device = MTLCreateSystemDefaultDevice();
    if (!device || ![device supportsFamily:MTLGPUFamilyApple7]) { puts("mfx-motion: no Apple Silicon Metal device; skipping GPU check"); return 0; }
    q = [device newCommandQueue];
    // The switch, behind the measured kind and another one.
    {
        const char *want = argc > 1 ? argv[1] : "";
        id<MTLTexture> mot = tex(MTLPixelFormatRG16Float, IW, IH);
        int v4 = mfx_motion_on(&m, [FakeScalerV4 new], mot, -1, 0, 0x29, 0, 1, 2, IW, IH, W, H, 1, 1);
        if (v4) assert(fabsf(m.exposure - 0.025f) < 1e-7f);
        int other = mfx_motion_on(&m, [FakeScalerBBR new], mot, -1, 0.5f, 0x29, 0, 0, 1, IW, IH, W, H, 1, 1);
        assert(v4 == (want[0] == '1') && other == (want[1] == '1'));
        if (!(want[0] == '1' && want[1] == '1')) { printf("mfx-motion: switch %s ok\n", getenv("HAYT_METALFX_MOTION_SHARP") ?: "unset"); return 0; }
    }
    for (int rim = 0; rim < 2; rim++) {
        memset(marks, 0, sizeof marks);
        m = args(0, 1);
        stripes(1, 0.8f, 1, 0.6f);
        motion_all(0, 0); frame(&m, rim, 0); unchanged();
        motion_all(NAN, NAN); frame(&m, rim, 0); unchanged();
        motion_all(-10000, -10000); frame(&m, rim, 0); unchanged();
        // Four points that go different ways: leaves, hair, a wire.
        for (int y = 0; y < IH; y++) for (int x = 0; x < IW; x++) { mv[y][x][0] = (x + y) & 1 ? 3 : 0; mv[y][x][1] = 0; }
        frame(&m, rim, 0); unchanged();
        motion_all(2, 1); frame(&m, rim, 0);
        float moving = contrast(); within_neighbours();
        // Slow enough for a part of it.
        motion_all(0.1f, 0); frame(&m, rim, 0);
        float slow = contrast();
        printf("%s: contrast standing 1, slow %.3f, moving %.3f\n", rim ? "rim finish" : "kernel", slow, moving);
        assert(moving > 1.1f && slow > 1.0f && slow < moving);
    }
    // By night and in the sun, with the exposure that brings each to lie around one, the same share.
    motion_all(2, 1);
    float got[2];
    for (int k = 0; k < 2; k++) { float light = k ? 20 : 0.2f; stripes(light, 0.8f, 1, 0.6f); m = args(0, k ? 0.05f : 5); frame(&m, 0, 0); got[k] = contrast(); }
    printf("by night %.3f, in the sun %.3f\n", got[0], got[1]);
    assert(fabsf(got[0] - got[1]) < 0.05f * got[0]);
    // Coloured lamps far above white keep their color and stay within their neighbours.
    for (int c = 0; c < 3; c++) for (float light = 1; light < 4000; light *= 4) {
        stripes(light, c == 0 ? 1 : 0.02f, c == 1 ? 1 : 0.02f, c == 2 ? 1 : 0.02f);
        m = args(0, 1); frame(&m, 0, 0);
        for (int y = 2; y < H - 2; y++) for (int x = 2; x < W - 2; x++) {
            float big = (float)shown[y][x][c], was = (float)pic[y][x][c], little = (float)shown[y][x][(c + 1) % 3];
            float hi = fmaxf(fmaxf((float)pic[y][x - 1][c], (float)pic[y][x + 1][c]), was);
            assert(isfinite(big) && big <= hi * 1.01f && fabsf(little / big - 0.02f) < 0.001f);
        }
    }
    // Into the title's RGB9E5 texture, the same numbers.
    stripes(1, 0.8f, 1, 0.6f); m = args(0, 1);
    for (int rim = 0; rim < 2; rim++) {
        frame(&m, rim, 0); frame(&m, rim, 1);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            float g = ((words[y][x] >> 9) & 511u) * ldexpf(1, (int)(words[y][x] >> 27) - 24);
            assert(fabsf(g - (float)shown[y][x][1]) < 0.01f);
        }
    }
    // An outline the search marked stays unsharpened and the smoothing keeps it between its neighbours; elsewhere as before.
    for (int y = 0; y < H / 2; y++) for (int x = 0; x < W / 4; x++) marks[y][x][0] = 1;
    stripes(1, 1, 1, 1); frame(&m, 1, 0);
    double left = 0, right = 0;
    for (int y = 4; y < H - 4; y++) for (int x = 4; x < W / 2 - 6; x++) {
        left += steep(shown, x, y) - steep(pic, x, y);
        right += steep(shown, x + W / 2, y) - steep(pic, x + W / 2, y);
    }
    assert(left <= 0 && right > 0);
    puts("mfx-motion: PASS");
    return 0;
}
OBJC
/usr/bin/clang -mmacosx-version-min=15.0 -O1 -fobjc-arc -Wall -Wno-unused-function -iquote "$ROOT/bridge/metal" "$TMP/test.m" \
    -framework Foundation -framework Metal -o "$TMP/test"
# What the switch says behind the measured kind of scaler and behind another one.
HAYT_METALFX_MOTION_SHARP=0 "$TMP/test" 00
env -u HAYT_METALFX_MOTION_SHARP "$TMP/test" 00
HAYT_METALFX_MOTION_SHARP=auto "$TMP/test" 10
HAYT_METALFX_RIM=1 HAYT_METALFX_MOTION_SHARP=1 "$TMP/test" 11
