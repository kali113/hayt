// SPDX-License-Identifier: GPL-3.0-or-later
// The flow's finest search, before the median can hide a changed vector (tools/tests/fg-still.sh). Adapted from Silvex (NOTICE).
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include "fg-settle-source.h"
#ifdef BEFORE
#include "before.h"        // the search as it was: original
#endif

enum { RADIUS = 4, SIDE = 8 + 2 * RADIUS };

static void check(bool ok, const char *what)
{
    if (!ok) { fprintf(stderr, "fg-still: FAILED: %s\n", what); exit(1); }
}

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;

static id<MTLLibrary> library(NSString *src)
{
    NSError *e = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&e];
    if (!lib) fprintf(stderr, "%s\n", e.localizedDescription.UTF8String);
    check(lib != nil, "library");
    return lib;
}

static id<MTLComputePipelineState> search(NSString *src)
{
    MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
    int radius = RADIUS;
    bool top = false, finest = true;
    [v setConstantValue:&radius type:MTLDataTypeInt atIndex:0];
    [v setConstantValue:&top type:MTLDataTypeBool atIndex:1];
    [v setConstantValue:&finest type:MTLDataTypeBool atIndex:2];
    NSError *e = nil;
    id<MTLFunction> f = [library(src) newFunctionWithName:@"search" constantValues:v error:&e];
    id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
    check(p && p.maxTotalThreadsPerThreadgroup >= 64, "search pipeline");
    return p;
}

static id<MTLTexture> texture(int w, int h, MTLPixelFormat format, const void *data)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = data ? MTLTextureUsageShaderRead : MTLTextureUsageShaderWrite;
    id<MTLTexture> t = [device newTextureWithDescriptor:d];
    check(t != nil, "texture");
    if (data) [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:data bytesPerRow:w * (format == MTLPixelFormatR8Unorm ? 1 : 4)];
    return t;
}

// Returns the GPU's time in microseconds.
static double run(id<MTLComputePipelineState> p, NSArray<id<MTLTexture>> *t)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:p];
    for (NSUInteger i = 0; i < 4; i++) [ce setTexture:t[i] atIndex:i];
    [ce setThreadgroupMemoryLength:128 atIndex:0];
    [ce setThreadgroupMemoryLength:SIDE * SIDE * 2 atIndex:1];
    [ce setThreadgroupMemoryLength:16 atIndex:2];
    [ce dispatchThreadgroups:MTLSizeMake(t[3].width, t[3].height, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status == MTLCommandBufferStatusCompleted, "dispatch");
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
}

// What the shader makes of each byte of an R8 texture.
static __attribute__((unused)) void bytes_read(short *as)
{
    uint8_t all[256];
    for (int i = 0; i < 256; i++) all[i] = (uint8_t)i;
    id<MTLLibrary> lib = library(@"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void conv(texture2d<half, access::read> t [[texture(0)]], device short *o [[buffer(0)]], uint p [[thread_position_in_grid]]) { o[p] = short(t.read(uint2(p, 0)).r * 255.0h); }");
    NSError *e = nil;
    id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"conv"] error:&e];
    id<MTLBuffer> out = [device newBufferWithLength:512 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:p];
    [ce setTexture:texture(256, 1, MTLPixelFormatR8Unorm, all) atIndex:0];
    [ce setBuffer:out offset:0 atIndex:0];
    [ce dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check(cb.status == MTLCommandBufferStatusCompleted, "conversion");
    memcpy(as, out.contents, 512);
}

static __attribute__((unused)) int clampi(int v, int n) { return v < 0 ? 0 : v >= n ? n - 1 : v; }

// One block as the search defines it: the least sum of differences, then the shorter way from the guess, then the first; and no
// motion where the block is at least as like what stands at the same place.
static __attribute__((unused)) void expect(const uint8_t *a, const uint8_t *b, int w, int h, const short *as, int bx, int by, const int16_t *guess, int16_t *out, int *stilled)
{
    const int x0 = bx * 8, y0 = by * 8;
#define AT(img, x, y) as[img[clampi(y, h) * w + clampi(x, w)]]
    uint32_t low = UINT32_MAX;
    for (int oy = 0; oy <= 2 * RADIUS; oy++) for (int ox = 0; ox <= 2 * RADIUS; ox++) {
        uint32_t sad = 0;
        for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++)
            sad += abs(AT(a, x0 + x, y0 + y) - AT(b, x0 + x + guess[0] + ox - RADIUS, y0 + y + guess[1] + oy - RADIUS));
        int far = abs(ox - RADIUS) + abs(oy - RADIUS);
        uint32_t score = sad << 16 | (uint32_t)(far < 63 ? far : 63) << 10 | (uint32_t)oy << 5 | (uint32_t)ox;
        if (score < low) low = score;
    }
    uint32_t still = 0;
    for (int y = 0; y < 8; y++) for (int x = 0; x < 8; x++) still += abs(AT(a, x0 + x, y0 + y) - AT(b, x0 + x, y0 + y));
#undef AT
    out[0] = (int16_t)(guess[0] + (int)(low & 31) - RADIUS);
    out[1] = (int16_t)(guess[1] + (int)(low >> 5 & 31) - RADIUS);
    if (still <= low >> 16) { *stilled += out[0] || out[1]; out[0] = out[1] = 0; }
}

static uint32_t seed = 1;
static uint32_t rnd(void) { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

// A pair of pictures and guesses of kind `k`.
static void pair(int k, int w, int h, uint8_t *a, uint8_t *b, int16_t *guess, int blocks)
{
    const int dx = (int)(rnd() % 13) - 6, dy = (int)(rnd() % 13) - 6, base = rnd() & 255;
    for (int i = 0; i < w * h; i++) a[i] = k == 4 ? base : k == 5 ? (rnd() & 1) * 255 : k == 6 ? ((i % w + i / w) & 3) * 85 : (uint8_t)rnd();
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        const int i = y * w + x;
        const uint8_t moved = a[clampi(y + dy, h) * w + clampi(x + dx, w)];
        if (k == 1) b[i] = moved;
        else if (k == 2) b[i] = (uint8_t)rnd();
        else if (k == 3) b[i] = (uint8_t)((a[i] + moved) / 2);                          // between standing and moving
        else if (k == 7) b[i] = (uint8_t)clampi(a[i] + (int)(rnd() % 3) - 1, 256);      // standing, a little noise
        else if (k == 8) { a[i] = 255; b[i] = 0; }                                      // the greatest sum there is
        else b[i] = rnd() % 97 ? a[i] : (uint8_t)rnd();                                 // standing, a few pixels changed
    }
    for (int i = 0; i < 2 * blocks; i++) guess[i] = rnd() & 1 ? 0 : (int16_t)((int)(rnd() % 41) - 20);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        check(queue != nil, "device");
        id<MTLComputePipelineState> now = search(FG_FLOW_SOURCE);
        const bool timing = argc == 2 && !strcmp(argv[1], "timing");
#ifdef BEFORE
        check(timing && ![original isEqualToString:FG_FLOW_SOURCE], "unchanged source");
        id<MTLComputePipelineState> ps[] = { search(original), now };
        const int w = 1920, h = 1080, nx = w / 8, ny = h / 8;
        uint8_t *a = malloc(w * h), *b = malloc(w * h);
        int16_t *guess = calloc((size_t)nx * ny, 4);
        pair(1, w, h, a, b, guess, nx * ny);
        NSArray *t = @[ texture(w, h, MTLPixelFormatR8Unorm, a), texture(w, h, MTLPixelFormatR8Unorm, b),
                        texture(nx, ny, MTLPixelFormatRG16Sint, guess), texture(nx, ny, MTLPixelFormatRG16Sint, NULL) ];
        double sum[2] = { 0, 0 };
        for (int i = 0; i < 20; i++) run(ps[i & 1], t);
        for (int i = 0; i < 800; i++) {
            const int which = (i + 1) / 2 & 1;          // before, after, after, before
            @autoreleasepool { sum[which] += run(ps[which], t); }
        }
        printf("fg-still: finest search, %dx%d on %s: before %.1f us, after %.1f us (mean of 400)\n", w, h, device.name.UTF8String, sum[0] / 400, sum[1] / 400);
        free(a); free(b); free(guess);
#else
        check(!timing, "timing needs a commit to compare with");
        short as[256];
        bytes_read(as);
        int pairs = 0, blocks = 0, stilled = 0;
        for (int k = 0; k < 900; k++) @autoreleasepool {
            const int big = k < 9, w = big ? 479 : 1 + rnd() % 80, h = big ? 269 : 1 + rnd() % 56;
            const int nx = (w + 7) / 8, ny = (h + 7) / 8, n = nx * ny;
            uint8_t *a = malloc(w * h), *b = malloc(w * h);
            int16_t *guess = malloc(n * 4), *got = malloc(n * 4);
            pair(k % 9, w, h, a, b, guess, n);
            NSArray *t = @[ texture(w, h, MTLPixelFormatR8Unorm, a), texture(w, h, MTLPixelFormatR8Unorm, b),
                            texture(nx, ny, MTLPixelFormatRG16Sint, guess), texture(nx, ny, MTLPixelFormatRG16Sint, NULL) ];
            run(now, t);
            [(id<MTLTexture>)t[3] getBytes:got bytesPerRow:nx * 4 fromRegion:MTLRegionMake2D(0, 0, nx, ny) mipmapLevel:0];
            for (int i = 0; i < n; i++) {
                int16_t want[2];
                expect(a, b, w, h, as, i % nx, i / nx, guess + 2 * i, want, &stilled);
                if (want[0] != got[2 * i] || want[1] != got[2 * i + 1]) {
                    fprintf(stderr, "pair %d (kind %d, %dx%d), block %d: %d,%d and not %d,%d\n", k, k % 9, w, h, i, got[2 * i], got[2 * i + 1], want[0], want[1]);
                    check(false, "a vector differs");
                }
            }
            pairs++;
            blocks += n;
            free(a); free(b); free(guess); free(got);
        }
        check(stilled > 100 && stilled < blocks / 2, "the pairs do not try the check for standing still");
        printf("fg-still: %d pairs, %d vectors as worked out, %d of them set to no motion\n", pairs, blocks, stilled);
#endif
    }
    return 0;
}
