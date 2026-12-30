#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
# Raindrops do not take what is around them along in MetalFX's picture (bridge/metal/mfx-drops.h), on the GPU with made-up pictures:
# drops are put as far away as what is behind them; cars, posts, far drops and unknown motion leave the depth as it was.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/mfx-drops.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <math.h>
typedef uint64_t u64;
static id<MTLDevice> device;
static int mfx_is_depth_format(MTLPixelFormat f) { return f == MTLPixelFormatDepth32Float; }
static id<MTLTexture> mfx_ensure_private_tex(__strong id<MTLTexture> *t, u64 *w, u64 *h, u64 *f, u64 *u, NSUInteger tw, NSUInteger th,
                                             MTLPixelFormat pf, MTLTextureUsage us, NSMutableArray *r)
{
    (void)w; (void)h; (void)f; (void)u; (void)r;
    if (*t && (*t).width == tw && (*t).height == th) return *t;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:tw height:th mipmapped:NO];
    d.usage = us; d.storageMode = MTLStorageModePrivate;
    return *t = [device newTextureWithDescriptor:d];
}
#include "mfx-drops.h"
enum { W = 96, H = 56 };
static id<MTLCommandQueue> q;
static float z[H][W], laid[H][W];
static __fp16 mv[H][W][2];
static void fill(float d, float mx, float my) { for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { z[y][x] = d; mv[y][x][0] = mx; mv[y][x][1] = my; } }
static void put(int x, int y, float d, float mx, float my) { z[y][x] = d; mv[y][x][0] = mx; mv[y][x][1] = my; }
static id<MTLTexture> tex(MTLPixelFormat f)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:W height:H mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead; d.storageMode = MTLStorageModePrivate;
    return [device newTextureWithDescriptor:d];
}
// Runs mfx_drops_depth and its kernel; `laid` is what the scaler would get. The title's depth is checked to be unchanged.
static void run(MTLPixelFormat format, float near_z, float sx, float sy)
{
    @autoreleasepool {
        id<MTLTexture> depth = tex(format), motion = tex(MTLPixelFormatRG16Float);
        struct mfx_drop_args a; int r32f = -1;
        id<MTLTexture> out = mfx_drops_depth(&a, &r32f, depth, motion, 0x29, W, H, sx, sy, near_z, nil);
        assert(out && out != depth && r32f == (format == MTLPixelFormatR32Float));
        id<MTLBuffer> zb = [device newBufferWithBytes:z length:sizeof z options:MTLResourceStorageModeShared];
        id<MTLBuffer> mb = [device newBufferWithBytes:mv length:sizeof mv options:MTLResourceStorageModeShared];
        id<MTLBuffer> back = [device newBufferWithLength:sizeof laid options:MTLResourceStorageModeShared];
        id<MTLBuffer> kept = [device newBufferWithLength:sizeof z options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromBuffer:zb sourceOffset:0 sourceBytesPerRow:W * 4 sourceBytesPerImage:sizeof z sourceSize:MTLSizeMake(W, H, 1) toTexture:depth destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [b copyFromBuffer:mb sourceOffset:0 sourceBytesPerRow:W * 4 sourceBytesPerImage:sizeof mv sourceSize:MTLSizeMake(W, H, 1) toTexture:motion destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [b endEncoding];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:mfx_drop_pipeline(r32f)];
        [e setTexture:depth atIndex:0]; [e setTexture:motion atIndex:1]; [e setTexture:out atIndex:2];
        [e setBytes:&a length:sizeof a atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake((W + 7) / 8, (H + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [e endEncoding];
        b = [cb blitCommandEncoder];
        [b copyFromTexture:out sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:back destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:sizeof laid];
        [b copyFromTexture:depth sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(W, H, 1) toBuffer:kept destinationOffset:0 destinationBytesPerRow:W * 4 destinationBytesPerImage:sizeof z];
        [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted);
        memcpy(laid, back.contents, sizeof laid);
        assert(!memcmp(kept.contents, z, sizeof z));
    }
}
static void same(void) { assert(!memcmp(laid, z, sizeof z)); }
static void all(float d) { for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (laid[y][x] != d) { printf("at %d,%d: %g\n", x, y, laid[y][x]); assert(0); } }
int main(void)
{
    device = MTLCreateSystemDefaultDevice();
    if (!device || ![device supportsFamily:MTLGPUFamilyApple7]) { puts("mfx-drops: no Apple Silicon Metal device; skipping GPU check"); return 0; }
    q = [device newCommandQueue];
    if (!mfx_drops_setting()) { // unset or 0: the scaler gets the title's depth
        struct mfx_drop_args a; int r32f;
        assert(!mfx_drops_depth(&a, &r32f, tex(MTLPixelFormatDepth32Float), tex(MTLPixelFormatRG16Float), 0x29, W, H, 1, 1, 0.05f, nil));
        puts("mfx-drops: off"); return 0;
    }
    struct mfx_drop_args a;
    assert(mfx_drop_fit(&a, 0x29, 1280, 720, 1280, 720, 1280, 720, 1, -1, 0.05f) && a.least == 8 && fabsf(a.far_z - 0.0025f) < 1e-7f && a.scale_y == -1);
    assert(mfx_drop_fit(&a, 0x29, 1920, 1080, 1920, 1080, 1920, 1088, 1, 1, NAN) && a.least == 12 && a.far_z == 0);
    // Depth not reversed, motion at output size, textures smaller than the picture, no number.
    assert(!mfx_drop_fit(&a, 0x21, 1280, 720, 1280, 720, 1280, 720, 1, 1, 1) && !mfx_drop_fit(&a, 0x2b, 1280, 720, 1280, 720, 1920, 1080, 1, 1, 1));
    assert(!mfx_drop_fit(&a, 0x29, 1280, 720, 1279, 720, 1280, 720, 1, 1, 1) && !mfx_drop_fit(&a, 0x29, 1280, 720, 1280, 720, 1280, 719, 1, 1, 1));
    assert(!mfx_drop_fit(&a, 0x29, 1280, 720, 1280, 720, 1280, 720, NAN, 1, 1));
    MTLPixelFormat formats[2] = { MTLPixelFormatDepth32Float, MTLPixelFormatR32Float };
    for (int k = 0; k < 2; k++) {
        MTLPixelFormat f = formats[k];
        // A street that stands still and drops in front of it: one and two points wide, and one that falls a little sideways.
        fill(0.006f, 0, 0);
        for (int y = 10; y < 24; y++) put(30, y, 0.035f, 16, -88);
        for (int y = 30; y < 40; y++) { put(50, y, 0.05f, 0, -60); put(51, y, 0.05f, 0, -60); }
        run(f, 0.05f, 1, 1); all(0.006f);
        // The same with the title's numbers in parts of the picture.
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) { mv[y][x][0] /= 1024; mv[y][x][1] /= -512; }
        run(f, 0.05f, 1024, -512); all(0.006f);
        // A car that passes, a fence that is thin but slow, a post and a wire that go across themselves, a drop farther than 20 m,
        // and points whose motion the title does not know: all as they were.
        fill(0.004f, -3, 0.2f);
        for (int y = 20; y < 40; y++) for (int x = 20; x < 60; x++) put(x, y, 0.01f, -40, 1);
        for (int x = 0; x < W; x += 9) for (int y = 0; y < 18; y++) put(x, y, 0.02f, -4, 0.6f);
        for (int y = 0; y < H; y++) put(80, y, 0.05f, 120, 30);
        for (int x = 0; x < W; x++) if (x < 78 || x > 82) put(x, 51, 0.05f, 20, -90);
        put(70, 45, 0.0024f, 0, -80);
        put(10, 45, 0.03f, NAN, NAN); put(12, 45, 0.03f, 65504, 65504); put(14, 45, 0.03f, -INFINITY, 0);
        run(f, 0.05f, 1, 1); same();
        // Rain while the world runs past: the drops move against the street, not against the screen.
        fill(0.006f, -60, 4);
        for (int y = 10; y < 24; y++) put(30, y, 0.035f, -52, -70);
        run(f, 0.05f, 1, 1); all(0.006f);
    }
    puts("mfx-drops: PASS");
    return 0;
}
OBJC
/usr/bin/clang -mmacosx-version-min=15.0 -O1 -fobjc-arc -Wall -Wno-unused-function -iquote "$ROOT/bridge/metal" "$TMP/test.m" \
    -framework Foundation -framework Metal -o "$TMP/test"
HAYT_METALFX_DROPS=1 "$TMP/test"
HAYT_METALFX_DROPS=0 "$TMP/test"
