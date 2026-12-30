#!/bin/sh
# HDR10 output on a screen with less room than the picture: the highlight roll-off (bridge/metal/hdr-tone.h) through the
# real present shader on Metal against a CPU reference over 0 to 10000 nits, and the HUD brought to the paper white
# (bridge/metal/hdr-hud.h): which pass is taken, and what the dimming pass does to a layer.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/hdr-tone.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

{
    cat <<'HEAD'
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <assert.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef unsigned long long u64;
typedef int NTSTATUS;
#define OBJ(h) ((__bridge id)(void *)(uintptr_t)(h))
enum { K_PASS = 1, K_END_PASS = 2, K_DRAW = 3, K_DRAW_INDEXED = 4 };
static id<MTLDevice> device;
static struct { void (*on_main_thread)(dispatch_block_t); } *macdrv;
#pragma clang diagnostic ignored "-Wunused-function"
static void fg_present_invalidate_surface(void) {}
static uint64_t now_ns(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static NSWindow *disp_window_for_layer_main(void) { return nil; }
static void make_resident(id<MTLAllocation> a) { (void)a; }
#include "hdr.h"
#include "hdr-tone.h"
HEAD
    awk '/^static NSString \*const PRESENT_SOURCE = @/{on=1} on{print; if (/";$/) exit}' "$ROOT/bridge/metal/layer-hud.h"
    awk '/^static BOOL fg_scene_one_draw/{on=1} on{print; if (/^}/) exit}' "$ROOT/bridge/metal/fg-scene.h"
    cat <<'BODY'
#include "hdr-hud.h"

// The reference, in double precision: ITU-R BT.2100's curve and BT.2390's knee.
static double pq(double y)
{
    if (y <= 0.0) return 0.0;
    double p = pow(y, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}
static double light(double e)
{
    if (e <= 0.0) return 0.0;
    double p = pow(e, 1.0 / 78.84375), n = p - 0.8359375;
    return n > 0.0 ? pow(n / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125) : 0.0;
}
// What the layer must hold for a pixel of the title's picture (nits), with `headroom` and a picture up to `source` nits.
static void reference(const double nits[3], double headroom, double source, double out[3])
{
    const double most = fmax(nits[0], fmax(nits[1], nits[2])), peak = headroom * 203.0;
    double factor = 1.0;
    if (peak < source && most > 0.0) {
        const double whole = pq(source / 10000.0), top = pq(peak / 10000.0) / whole, knee = fmax(1.5 * top - 0.5, 0.0);
        double e = fmin(pq(most / 10000.0) / whole, 1.0);
        if (e > knee) {
            const double s = (e - knee) / (1.0 - knee);
            e = (2 * s * s * s - 3 * s * s + 1) * knee + (s * s * s - 2 * s * s + s) * (1 - knee) + (-2 * s * s * s + 3 * s * s) * top;
            factor = fmin(light(e * whole) * 10000.0, peak) / most;
        }
    }
    for (int i = 0; i < 3; i++) out[i] = pq(nits[i] * factor / 10000.0 * (100.0 / 203.0));
}

static id<MTLRenderPipelineState> make_pipe(id<MTLLibrary> lib, NSString *frag)
{
    NSError *e = nil;
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [lib newFunctionWithName:frag];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) { fprintf(stderr, "pipeline %s: %s\n", frag.UTF8String, e.localizedDescription.UTF8String); exit(1); }
    return p;
}

#define N 4096
static id<MTLTexture> line(MTLPixelFormat format, NSUInteger w, NSUInteger h, MTLTextureUsage usage)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.usage = usage;
    d.storageMode = MTLStorageModeShared;
    return [device newTextureWithDescriptor:d];
}

static void draw(id<MTLCommandQueue> q, id<MTLRenderPipelineState> p, id<MTLTexture> in, id<MTLTexture> to, float (*out)[4])
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
    rp.colorAttachments[0].texture = to;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
    [enc setRenderPipelineState:p];
    hdr_tone_bind(enc);
    [enc setFragmentTexture:in atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    [to getBytes:out bytesPerRow:N * 16 fromRegion:MTLRegionMake2D(0, 0, N, 1) mipmapLevel:0];
}

static void roll_off(id<MTLCommandQueue> q)
{
    NSError *e = nil;
    id<MTLLibrary> plain = hdr_library(PRESENT_SOURCE, 0, &e);
    id<MTLLibrary> toned = hdr_library([PRESENT_SOURCE stringByAppendingString:HDR_TONE_SOURCE], 0, &e);
    assert(plain && toned);
    id<MTLRenderPipelineState> as_is = make_pipe(plain, @"present_fragment");
    id<MTLRenderPipelineState> nearest = make_pipe(toned, @"tone_present_fragment");
    id<MTLRenderPipelineState> linear = make_pipe(toned, @"tone_present_linear_fragment");
    id<MTLTexture> in = line(MTLPixelFormatRGBA32Float, N, 1, MTLTextureUsageShaderRead);
    id<MTLTexture> to = line(MTLPixelFormatRGBA32Float, N, 1, MTLTextureUsageRenderTarget);
    static float src[N][4], got[N][4], was[N][4];
    static double nits[N][3];
    // Greys from 0 to 10000 nits, even in PQ, then three colours over the same range.
    static const double colour[4][3] = { { 1, 1, 1 }, { 1, 0.25, 0.05 }, { 0.1, 0.4, 1 }, { 0.6, 1, 0.3 } };
    for (int i = 0; i < N; i++) {
        const int group = i / (N / 4);
        const double v = light((double)(i % (N / 4)) / (N / 4 - 1)) * 10000.0;
        for (int c = 0; c < 3; c++) {
            nits[i][c] = v * colour[group][c];
            src[i][c] = (float)pq(nits[i][c] / 10000.0);
        }
        src[i][3] = 1;
    }
    [in replaceRegion:MTLRegionMake2D(0, 0, N, 1) mipmapLevel:0 withBytes:src bytesPerRow:N * 16];
    draw(q, as_is, in, to, was);

    static const double headrooms[] = { 1.0, 1.6, 2.5, 3.2, 4.5 }, sources[] = { 1000, 4000 };
    double worst = 0;
    for (int h = 0; h < 5; h++) for (int s = 0; s < 2; s++) {
        assert(hdr_tone_next(headrooms[h], sources[s]));
        struct hdr_tone t;
        assert(hdr_tone_numbers(headrooms[h], sources[s], &t));
        for (int filter = 0; filter < 2; filter++) {
            draw(q, filter ? linear : nearest, in, to, got);
            double last = 0;
            long untouched = 0;
            for (int i = 0; i < N; i++) {
                double want[3];
                reference(nits[i], headrooms[h], sources[s], want);
                for (int c = 0; c < 3; c++) {
                    const double err = fabs(got[i][c] - want[c]) * 1023;
                    worst = fmax(worst, err);
                    assert(err < 0.6); // under one 10-bit code
                }
                // Below the knee: the very bits of the present without a roll-off.
                if (fmax(src[i][0], fmax(src[i][1], src[i][2])) <= t.under) {
                    assert(!memcmp(got[i], was[i], sizeof(got[i])));
                    untouched++;
                }
                // Nothing over what the screen shows; a brighter grey is never shown darker.
                const double shown = light(fmax(got[i][0], fmax(got[i][1], got[i][2]))) * 10000 * 203.0 / 100.0;
                assert(shown <= headrooms[h] * 203.0 * 1.004);
                if (i < N / 4) {
                    assert(got[i][0] >= last - 2e-5); // float noise on the flat top, a fiftieth of a 10-bit code
                    last = got[i][0];
                }
                // One factor for the three: the channels' light keeps its ratios.
                const double m = fmax(light(got[i][0]), fmax(light(got[i][1]), light(got[i][2])));
                const double was_most = fmax(nits[i][0], fmax(nits[i][1], nits[i][2]));
                if (m > 1e-4) for (int c = 0; c < 3; c++) assert(fabs(light(got[i][c]) / m - nits[i][c] / was_most) < 0.01);
            }
            assert(untouched > N / 4);
        }
    }
    // Room for all of it, HDR screen unknown, or nothing sensible: no roll-off at all.
    assert(!hdr_tone_next(1000.0 / 203.0, 1000) && !hdr_tone_next(8, 1000) && !hdr_tone_next(16, 1600));
    assert(!hdr_tone_next(0, 1000) && !hdr_tone_next(0.5, 1000) && !hdr_tone_next(NAN, 1000));
    assert(hdr_tone_next(4.8, 1000));
    printf("hdr-tone: roll-off within %.3f of a 10-bit code of the reference\n", worst);
}

static void easing(void)
{
    assert(hdr_tone_ease(0, 3.2, 0) == 3.2); // nothing known before
    // Toward the screen's answer and never past it, down faster than up, and there in the end.
    const double down = hdr_tone_ease(4, 2, 0.1), up = hdr_tone_ease(2, 4, 0.1);
    assert(down < 4 && down > 2 && up > 2 && up < 4 && (4 - down) > (up - 2) * 2);
    double v = 1;
    for (int i = 0; i < 1200; i++) {
        const double next = hdr_tone_ease(v, 3.2, 1.0 / 120);
        assert(next >= v && next <= 3.2 && next - v < 0.05); // no step a frame can show
        v = next;
    }
    assert(v == 3.2);
}

static void put_pass(u64 *o, id<MTLTexture> t, u64 actions)
{
    memset(o, 0, 53 * sizeof(u64));
    o[0] = (u64)(uintptr_t)(__bridge void *)t;
    o[2] = actions; // load in the low 16 bits, 1: clear
}

static void hud(id<MTLCommandQueue> q)
{
    const MTLTextureUsage use = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> picture = line(MTLPixelFormatRGB10A2Unorm, 64, 36, use);
    id<MTLTexture> scene = line(MTLPixelFormatRG11B10Float, 64, 36, use);
    id<MTLTexture> layer = line(MTLPixelFormatRGBA8Unorm, 64, 36, use);
    id<MTLTexture> small = line(MTLPixelFormatRGBA8Unorm, 32, 18, use);
    u64 o_scene[53], o_layer[53], o_small[53], o_over[53];
    put_pass(o_scene, scene, 0);
    put_pass(o_layer, layer, 1);
    put_pass(o_small, small, 1);
    put_pass(o_over, scene, 0);
    // One draw, then two: only the first is the layer going over the scene.
    const u64 one[] = { K_DRAW | (1 << 16), K_END_PASS | (1 << 16) };
    const u64 two[] = { K_DRAW | (1 << 16), K_DRAW | (1 << 16), K_END_PASS | (1 << 16) };

    unsetenv("HAYT_HDR_PAPER_WHITE");
    hdr_hud_next(picture, YES, 0); // the title's own 300 where not said
    assert(fabs(hdr_hud_k - 203.0 / 300.0) < 1e-9);
    hdr_hud_next(picture, YES, 465);
    assert(fabs(hdr_hud_k - 203.0 / 465.0) < 1e-9);
    hdr_hud_next(picture, YES, 100); // never brighter
    assert(hdr_hud_k == 1);
    hdr_hud_next(picture, NO, 465);  // SDR: nothing
    assert(hdr_hud_k == 1);
    assert(!hdr_hud_pass(o_scene, one, 0, 2) && !hdr_hud_pass(o_layer, one, 0, 2) && !hdr_hud_pass(o_over, one, 0, 2));

    hdr_hud_next(picture, YES, 465);
    assert(!hdr_hud_pass(o_scene, two, 0, 3));
    assert(!hdr_hud_pass(o_layer, one, 0, 2));
    assert(!hdr_hud_over(o_over, two, 0, 3) && hdr_hud_over(o_over, one, 0, 2));
    assert(hdr_hud_pass(o_over, one, 0, 2) == layer);
    assert(!hdr_hud_pass(o_over, one, 0, 2)); // once a frame
    // A layer of another size, or one not cleared, is none of the HUD's.
    hdr_hud_next(picture, YES, 465);
    hdr_hud_pass(o_scene, one, 0, 2);
    hdr_hud_pass(o_small, one, 0, 2);
    assert(!hdr_hud_pass(o_over, one, 0, 2));
    hdr_hud_next(picture, YES, 465);
    put_pass(o_layer, layer, 0);
    hdr_hud_pass(o_scene, one, 0, 2);
    hdr_hud_pass(o_layer, one, 0, 2);
    assert(!hdr_hud_pass(o_over, one, 0, 2));

    // The dimming itself: the light by paper white / title white, alpha as it was.
    for (int srgb = 0; srgb < 2; srgb++) {
        const MTLPixelFormat f = srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
        id<MTLTexture> t = line(f, 4, 1, use);
        const uint8_t in[4][4] = { { 255, 255, 255, 255 }, { 200, 100, 50, 128 }, { 0, 0, 0, 0 }, { 30, 60, 90, 7 } };
        uint8_t out[4][4];
        [t replaceRegion:MTLRegionMake2D(0, 0, 4, 1) mipmapLevel:0 withBytes:in bytesPerRow:16];
        id<MTLRenderPipelineState> dim = hdr_hud_pipeline(f);
        assert(dim);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
        hdr_hud_attach(rp.colorAttachments[0], t);
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        const float k = hdr_hud_blend(f);
        [enc setRenderPipelineState:dim];
        [enc setBlendColorRed:k green:k blue:k alpha:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        [t getBytes:out bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 4, 1) mipmapLevel:0];
        for (int i = 0; i < 4; i++) {
            assert(out[i][3] == in[i][3]);
            for (int c = 0; c < 3; c++) {
                double v = in[i][c] / 255.0, want;
                if (srgb) {
                    double l = v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4);
                    l *= 203.0 / 465.0;
                    want = l <= 0.0031308 ? l * 12.92 : 1.055 * pow(l, 1 / 2.4) - 0.055;
                } else {
                    want = v * pow(203.0 / 465.0, 1 / 2.2);
                }
                assert(fabs(out[i][c] - want * 255) <= 1.0);
            }
        }
    }
}

int main(void)
{
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { puts("hdr-tone: no Metal device, skipped"); return 0; }
        id<MTLCommandQueue> q = [device newCommandQueue];
        easing();
        roll_off(q);
        hud(q);
        puts("hdr-tone: PASS");
    }
    return 0;
}
BODY
} > "$TMP/test.m"

/usr/bin/clang -fobjc-arc -Wall -Werror -O1 -I "$ROOT/bridge/metal" \
    -framework AppKit -framework Metal -framework QuartzCore -framework CoreGraphics \
    "$TMP/test.m" -o "$TMP/test"
MTL_DEBUG_LAYER="${MTL_DEBUG_LAYER:-1}" "$TMP/test"
