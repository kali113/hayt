#!/bin/sh
# The contact shadows' smoothing (bridge/metal/cones-smooth.h): noise on a road seen at an angle gets much less, a step in
# depth keeps both sides apart, and the sky stays as it was.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/cones-smooth.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <math.h>
#define CONES_SOURCE_ONLY
#include "cones-smooth.h"
enum { W = 256, H = 128, SKY = 32, EDGE = 128 };
struct args { uint32_t size[2]; int32_t step; float tolerance; };
static float z[H][W];
static uint8_t in[H][W][4], out[H][W][4];
// Mean and spread of a channel over a part of the picture.
static void of(uint8_t p[H][W][4], int x0, int x1, double *mean, double *spread)
{
    double m = 0, s = 0; int n = 0;
    for (int y = SKY + 8; y < H - 8; y++) for (int x = x0; x < x1; x++) { m += p[y][x][2]; n++; }
    m /= n;
    for (int y = SKY + 8; y < H - 8; y++) for (int x = x0; x < x1; x++) s += fabs(p[y][x][2] - m);
    *mean = m; *spread = s / n;
}
int main(void) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) { puts("cones-smooth: no Metal device; skipping"); return 0; }
    NSError *e = nil;
    id<MTLLibrary> l = [d newLibraryWithSource:@(CONES_SOURCE) options:nil error:&e];
    if (!l) { NSLog(@"%@", e); return 1; }
    id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"smooth_cones"] error:&e];
    if (!p) { NSLog(@"%@", e); return 1; }
    if (![d supportsFamily:MTLGPUFamilyApple7]) {
        puts("cones-smooth: no Apple Silicon Metal device; shader compiled, skipping GPU dispatch");
        return 0;
    }
    // The sky, then a road whose stored depth grows downwards, its right half much nearer. The cones point at the viewer
    // (the third channel), more open on the left than on the right, each with noise.
    srand(3);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        z[y][x] = y < SKY ? 0 : (0.01f + 0.0004f * (y - SKY)) * (x < EDGE ? 1 : 3);
        in[y][x][0] = in[y][x][1] = 128;
        in[y][x][2] = (uint8_t)((x < EDGE ? 220 : 160) + rand() % 31 - 15);
        in[y][x][3] = (uint8_t)(x ^ y);
    }
    id<MTLTexture> (^made)(MTLPixelFormat) = ^(MTLPixelFormat f) {
        MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:W height:H mipmapped:NO];
        t.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; t.storageMode = MTLStorageModeShared;
        return [d newTextureWithDescriptor:t];
    };
    id<MTLTexture> cones = made(MTLPixelFormatRGBA8Unorm), between = made(MTLPixelFormatRGBA8Unorm), depth = made(MTLPixelFormatR32Float);
    [cones replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:in bytesPerRow:W * 4];
    [depth replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:z bytesPerRow:W * 4];
    id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
    for (int i = 0; i < 2; i++) {
        struct args a = { { W, H }, 1 << i, 0.03f };
        id<MTLComputeCommandEncoder> c = [cb computeCommandEncoder];
        [c setComputePipelineState:p];
        [c setTexture:i ? between : cones atIndex:0]; [c setTexture:depth atIndex:1]; [c setTexture:i ? cones : between atIndex:2];
        [c setBytes:&a length:sizeof a atIndex:0];
        [c dispatchThreadgroups:MTLSizeMake((W + 7) / 8, (H + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
        [c endEncoding];
    }
    [cb commit]; [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    [cones getBytes:out bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        assert(out[y][x][3] == in[y][x][3]);
        if (y < SKY) assert(!memcmp(out[y][x], in[y][x], 4));
    }
    const int parts[4][2] = { { 8, EDGE - 8 }, { EDGE - 4, EDGE }, { EDGE, EDGE + 4 }, { EDGE + 8, W - 8 } };
    for (int i = 0; i < 4; i++) {
        double m0, s0, m1, s1;
        of(in, parts[i][0], parts[i][1], &m0, &s0); of(out, parts[i][0], parts[i][1], &m1, &s1);
        printf("cones-smooth: columns %d to %d: mean %.1f -> %.1f, noise %.2f -> %.2f\n", parts[i][0], parts[i][1], m0, m1, s0, s1);
        assert(fabs(m1 - m0) < 3 && s1 < 0.6 * s0);
    }
    puts("cones-smooth: PASS");
    return 0;
} }
OBJC
/usr/bin/clang -mmacosx-version-min=15.0 -O1 -fobjc-arc -iquote "$ROOT/bridge/metal" "$TMP/test.m" -framework Foundation -framework Metal -o "$TMP/test"
"$TMP/test"
