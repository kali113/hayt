#!/bin/sh
# HAYT_METAL_AMBIENT_SMOOTH (bridge/metal/ambient-source.h): a box 0.3 m above a road, as a car stands on it. The shade in
# front of it has far less grain with the smoothing in a single frame, is as dark on the whole, and the open road stays as it was.
# Groups of 8x8 and 16x16 threads, which load their points once, give what a group too wide for that (32x2) reads from the textures,
# also at the borders of a picture that ends inside a group.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ambient-smooth.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <math.h>
#include "ambient-source.h"
enum { W = 864, H = 540, CELLS = 2304, FLOOR_AT = 2 * CELLS + 1 };
static float z[H][W], shown[2][H][W]; static uint32_t px[H][W];
static float level(uint32_t v) { return ((v >> 9) & 511) * exp2f((float)(v >> 27) - 24); }
// The grain: how far a point lies from the mean of the 3x3 around it, over the shaded part of the road.
static void grain(float (*v)[W], double *g, double *mean, int *n)
{
    *g = *mean = 0; *n = 0;
    for (int y = 320; y < 420; y++) for (int x = 300; x < 560; x++) {
        if (z[y][x] < 6.5f && fabsf(z[y][x] - 6) < 1e-4f) continue;
        float m = 0; for (int b = -1; b < 2; b++) for (int a = -1; a < 2; a++) m += v[y + b][x + a] / 9;
        if (m > 0.97f) continue;
        *g += fabsf(v[y][x] - m); *mean += m; ++*n;
    }
    *g /= *n; *mean /= *n;
}
int main(void) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) {
        puts("ambient-smooth: no Metal device; skipping");
        return 0;
    }
    NSError *e = nil;
    id<MTLComputePipelineState> raise[2], open = nil, small = nil;
    for (int k = 0; k < 2; k++) {
        MTLCompileOptions *co = [MTLCompileOptions new]; co.mathMode = MTLMathModeSafe;
        co.preprocessorMacros = @{ @"AMBIENT_SHADE": @1, @"AMBIENT_RECIP": @1, @"AMBIENT_SMOOTH": @(k), @"AMBIENT_DEPTH_CACHE": @0, @"AMBIENT_UNROLL": @0, @"AMBIENT_UNROLL_AO": @0, @"AMBIENT_OCCLUSION_UNROLL": @0 };
        id<MTLLibrary> l = [d newLibraryWithSource:@(AMBIENT_SOURCE) options:co error:&e];
        if (!l) { NSLog(@"%@", e); return 1; }
        raise[k] = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"ambient_raise"] error:&e];
        if (k) { open = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"ambient_open"] error:&e]; small = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"ambient_small"] error:&e]; }
    }
    assert(raise[0] && raise[1] && open && small);
    { // The bridge makes this one too, for the frames that reuse the gathered distances.
        MTLCompileOptions *co = [MTLCompileOptions new]; co.mathMode = MTLMathModeSafe;
        co.preprocessorMacros = @{ @"AMBIENT_SHADE": @1, @"AMBIENT_RECIP": @1, @"AMBIENT_SMOOTH": @1, @"AMBIENT_DEPTH_CACHE": @1 };
        id<MTLLibrary> l = [d newLibraryWithSource:@(AMBIENT_SOURCE) options:co error:&e]; if (!l) { NSLog(@"%@", e); return 1; }
        assert([d newComputePipelineStateWithFunction:[l newFunctionWithName:@"ambient_raise"] error:&e]);
    }
    if (![d supportsFamily:MTLGPUFamilyApple7]) {
        puts("ambient-smooth: no Apple Silicon Metal device (paravirtual/headless); shaders compiled, skipping GPU dispatch");
        return 0;
    }
    id<MTLCommandQueue> q = [d newCommandQueue];
    const float near = 0.1f, tan_y = 0.45f;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        float dx = ((x + 0.5f) / W * 2 - 1) * tan_y * W / H, dy = -((y + 0.5f) / H * 2 - 1) * tan_y, far = dy < 0 ? 1.5f / -dy : 1000;
        if (fabsf(dx * 6) < 1 && dy * 6 > -1.2f && dy * 6 < 0.3f && far > 6) far = 6;
        z[y][x] = far;
    }
    static float raw[H][W]; for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) raw[y][x] = near / z[y][x];
    id<MTLTexture> (^tex)(MTLPixelFormat) = ^(MTLPixelFormat f) { MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:W height:H mipmapped:NO]; t.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; t.storageMode = MTLStorageModeShared; return [d newTextureWithDescriptor:t]; };
    id<MTLTexture> depth = tex(MTLPixelFormatR32Float), light = tex(MTLPixelFormatR32Uint), opened = tex(MTLPixelFormatRG16Float), every2;
    { MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float width:(W + 1) / 2 height:(H + 1) / 2 mipmapped:NO]; t.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite; t.storageMode = MTLStorageModePrivate; every2 = [d newTextureWithDescriptor:t]; }
    [depth replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:raw bytesPerRow:W * 4];
    id<MTLBuffer> cells = [d newBufferWithLength:(2 * CELLS + 2 + 288) * 16 options:0], points = [d newBufferWithLength:160 * 90 * 48 options:0];
    float *c = cells.contents; for (int i = 0; i < 3; i++) c[FLOOR_AT * 4 + i] = 1;
    float s[34] = { 0, 1, 0.6f, near, tan_y }; s[6] = 1000; uint32_t *u = (uint32_t *)s; u[7] = W; u[8] = H; u[29] = 5;
    double ms[2] = { 1e9, 1e9 };
    for (int r = 0; r < 24; r++) for (int k = 0; k < 2; k++) {
        memset(px, 0, sizeof px); [light replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:px bytesPerRow:W * 4];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        for (int pass = k ? -1 : 1; pass < 2; pass++) {
            id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder]; [en setComputePipelineState:pass < 0 ? small : pass ? raise[k] : open];
            [en setBuffer:cells offset:0 atIndex:0]; [en setBuffer:points offset:0 atIndex:1]; [en setBytes:s length:sizeof s atIndex:2];
            [en setTexture:light atIndex:0]; [en setTexture:depth atIndex:1]; [en setTexture:opened atIndex:3]; [en setTexture:every2 atIndex:4];
            [en dispatchThreadgroups:MTLSizeMake((W + 7) / 8, (H + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)]; [en endEncoding];
        }
        [cb commit]; [cb waitUntilCompleted]; assert(cb.status == MTLCommandBufferStatusCompleted); ms[k] = fmin(ms[k], 1000 * (cb.GPUEndTime - cb.GPUStartTime));
        [light getBytes:px bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) shown[k][y][x] = level(px[y][x]);
    }
    double g[2], m[2]; int n[2]; for (int k = 0; k < 2; k++) grain(shown[k], &g[k], &m[k], &n[k]);
    // The groups that hold their points against one that does not, with and without light to spread over the surface.
    static uint32_t held[3][H][W]; static float field[160 * 90 * 12];
    srand(7); for (int i = 0; i < 160 * 90 * 12; i++) field[i] = 0.2f + 0.3f * rand() / (float)RAND_MAX;
    memcpy(points.contents, field, sizeof field);
    for (int i = 0; i < CELLS * 4; i++) c[i] = 0.5f;
    for (int i = 0; i < 4; i++) c[CELLS * 4 + i] = 0.5f;
    const int shapes[3][2] = { { 32, 2 }, { 8, 8 }, { 16, 16 } };
    for (int run = 0; run < 4; run++) {
        const int w = run & 1 ? W - 5 : W, h = run & 1 ? H - 3 : H;
        u[7] = w; u[8] = h; s[0] = run & 2 ? 0.8f : 0; s[17] = 0.5f; s[18] = 0.4f; s[19] = 2;
        for (int i = 0; i < 3; i++) c[FLOOR_AT * 4 + i] = run & 2 ? 0.05f : 1; // else the floor hides the spread light
        for (int g = 0; g < 3; g++) {
            const NSUInteger gx = shapes[g][0], gy = shapes[g][1];
            if (gx * gy > raise[1].maxTotalThreadsPerThreadgroup) { printf("groups of %lux%lu: not on this GPU\n", (unsigned long)gx, (unsigned long)gy); continue; }
            memset(px, 0, sizeof px); [light replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:px bytesPerRow:W * 4];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            for (int pass = 0; pass < 3; pass++) {
                id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder]; [en setComputePipelineState:pass == 0 ? small : pass == 1 ? open : raise[1]];
                [en setBuffer:cells offset:0 atIndex:0]; [en setBuffer:points offset:0 atIndex:1]; [en setBytes:s length:sizeof s atIndex:2];
                [en setTexture:light atIndex:0]; [en setTexture:depth atIndex:1]; [en setTexture:opened atIndex:3]; [en setTexture:every2 atIndex:4];
                const NSUInteger tx = pass < 2 ? 8 : gx, ty = pass < 2 ? 8 : gy;
                [en dispatchThreadgroups:MTLSizeMake((w + tx - 1) / tx, (h + ty - 1) / ty, 1) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)]; [en endEncoding];
            }
            [cb commit]; [cb waitUntilCompleted]; assert(cb.status == MTLCommandBufferStatusCompleted);
            [light getBytes:held[g] bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            float most = 0; int differ = 0;
            for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
                const uint32_t a = held[0][y][x], b = held[g][y][x]; differ += a != b;
                for (int k = 0; k < 27; k += 9) most = fmaxf(most, fabsf(((a >> k) & 511) * exp2f((float)(a >> 27) - 24) - ((b >> k) & 511) * exp2f((float)(b >> 27) - 24)));
            }
            printf("%dx%d, light %.1f, groups of %lux%lu: %d points differ, by %.4f at most\n", w, h, s[0], (unsigned long)gx, (unsigned long)gy, differ, most);
            assert(most < 0.01f); // one step of the packed colour, for the compiler's own rounding
        }
    }
    float off = 0; for (int y = 500; y < H; y++) for (int x = 0; x < W; x++) off = fmaxf(off, fabsf(shown[1][y][x] - shown[0][y][x]));
    printf("grain in the shade %.4f, smoothed %.4f (%d and %d points); mean %.3f and %.3f; open road off by %.4f; %.3f and %.3f ms\n", g[0], g[1], n[0], n[1], m[0], m[1], off, ms[0], ms[1]);
    assert(g[1] < 0.35 * g[0] && fabs(m[1] - m[0]) < 0.03 && off < 0.01);
    if (getenv("OUT")) for (int k = 0; k < 2; k++) { NSString *f = [NSString stringWithFormat:@"%s-%d.pgm", getenv("OUT"), k]; FILE *o = fopen(f.UTF8String, "wb"); fprintf(o, "P5 %d %d 255\n", W, H); for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) fputc((int)(255 * fminf(shown[k][y][x], 1)), o); fclose(o); }
    puts("ambient-smooth: PASS"); return 0;
} }
OBJC
/usr/bin/clang -mmacosx-version-min=15.0 -O1 -fobjc-arc -iquote "$ROOT/bridge/metal" "$TMP/test.m" -framework Foundation -framework Metal -o "$TMP/test"
"$TMP/test"
