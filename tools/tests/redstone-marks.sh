#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# bridge/metal/redstone-marks.h on a real graphics chip: a small mark that goes with the world is drawn at its own place on a picture at a quarter and at three quarters of the way, and a mark that stands
# still where it stands. No file of AMD's, no window.
set -eu
command -v sw_vers > /dev/null 2>&1 || { echo "redstone-marks: needs a Mac, not run"; exit 0; }
here="$(cd "$(dirname "$0")/../../bridge/metal" && pwd)"
work="$(mktemp -d "${TMPDIR:-/tmp}/hayt-redstone-marks.XXXXXX")"
trap 'rm -r "$work"' EXIT
cat > "$work/test.m" <<'M'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <unistd.h>
#include "redstone-marks.h"
enum { W = 1920, H = 1080, RW = 1280, RH = 720, SIZE = 40, STEP = 24 };
static id<MTLDevice> device;
static id<MTLTexture> texture(MTLPixelFormat format, NSUInteger w, NSUInteger h)
{
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [device newTextureWithDescriptor:d];
}
static uint8_t *plane(void) { static uint8_t p[W * H * 4]; return p; }
static void fill(id<MTLTexture> t, uint8_t v, int bytes) { memset(plane(), v, W * H * 4); [t replaceRegion:MTLRegionMake2D(0, 0, t.width, t.height) mipmapLevel:0 withBytes:plane() bytesPerRow:t.width * (NSUInteger)bytes]; }
static void square(id<MTLTexture> t, NSUInteger x, NSUInteger y, int bytes) { memset(plane(), 255, SIZE * SIZE * 4); [t replaceRegion:MTLRegionMake2D(x, y, SIZE, SIZE) mipmapLevel:0 withBytes:plane() bytesPerRow:(NSUInteger)(SIZE * bytes)]; }
// A wide hint of uneven blocks, more tiles than a group of threads: what the search hands out tile by tile.
enum { BAR_W = 512, BAR_H = 128 };
static int block(int x, int y) { uint32_t q = (uint32_t)(x / 7) * 2654435761u + (uint32_t)(y / 7) * 40503u; return (q * 1664525u >> 13 & 1u) != 0; }
static void bar(id<MTLTexture> t, NSUInteger x, NSUInteger y, int bytes)
{
    for (int v = 0; v < BAR_H; v++) for (int h = 0; h < BAR_W; h++) memset(plane() + (v * BAR_W + h) * bytes, block(h, v) ? 255 : 0, (size_t)bytes);
    [t replaceRegion:MTLRegionMake2D(x, y, BAR_W, BAR_H) mipmapLevel:0 withBytes:plane() bytesPerRow:(NSUInteger)(BAR_W * bytes)];
}
static int lit(id<MTLTexture> t, NSUInteger x, NSUInteger y) { uint8_t p[4]; [t getBytes:p bytesPerRow:4 fromRegion:MTLRegionMake2D(x, y, 1, 1) mipmapLevel:0]; return p[1] > 200; }
int main(void)
{
    @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { puts("redstone-marks: no Metal device, not run"); return 0; }
        // Up to five minutes: on a busy Mac the compiler service keeps the programs waiting far longer than they take.
        for (int i = 0; i < 3000 && !rs_marks_ready(device) && atomic_load(&mk_made) < 2; i++) usleep(100000);
        if (!rs_marks_ready(device)) { puts("not so: its programs are not there"); return 1; }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLFence> fence = [device newFence];
        id<MTLTexture> hud = texture(MTLPixelFormatBGRA8Unorm, W, H), scene = texture(MTLPixelFormatBGRA8Unorm, W, H), cover = texture(MTLPixelFormatR8Unorm, W, H), to = texture(MTLPixelFormatBGRA8Unorm, W, H),
            motion = texture(MTLPixelFormatRG16Float, RW, RH);
        // The world goes STEP pixels to the right with every picture: from now to before that is to the left, in pixels of the motion's own size.
        __fp16 *v = calloc(RW * RH * 2, sizeof *v);
        for (int i = 0; i < RW * RH; i++) v[i * 2] = (__fp16)(-(float)STEP * RW / W);
        [motion replaceRegion:MTLRegionMake2D(0, 0, RW, RH) mipmapLevel:0 withBytes:v bytesPerRow:RW * 4];
        fill(scene, 60, 4);
        int bad = 0;
        for (int n = 0; n < 6; n++) {
            const NSUInteger x = 600 + (NSUInteger)n * STEP, y = 500;
            fill(hud, 60, 4); fill(cover, 0, 1);
            square(hud, x, y, 4); square(cover, x, y, 1);
            square(hud, 1500, 900, 4); square(cover, 1500, 900, 1);
            bar(hud, x, 160, 4);
            [cover replaceRegion:MTLRegionMake2D(x, 160, BAR_W, BAR_H) mipmapLevel:0 withBytes:memset(plane(), 255, BAR_W * BAR_H) bytesPerRow:BAR_W];
            for (int q = 1; q <= 3; q += 2) {
                const float t = (float)q / 4;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (q == 1 && !rs_marks_find(cb, fence, hud, scene, motion, (uint64_t)n + 1, n == 0)) { puts("not so: it does not look for them"); return 1; }
                rs_marks_put(cb, fence, scene, hud, scene, cover, to, t);
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) { printf("not so: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
                const int stands = lit(to, 1520, 920) && !lit(to, 1495, 920) && !lit(to, 1545, 920);
                // How far behind its place on the next real picture it is.
                const int back = (int)((1 - t) * STEP + 0.5f), goes = lit(to, x - (NSUInteger)back + 2, y + 20) && !lit(to, x - (NSUInteger)back - 3, y + 20) && !lit(to, x - (NSUInteger)back + SIZE + 3, y + 20);
                // The wide one, drawn where it stood on the made picture: its blocks' pattern, pixel for pixel.
                int off = 0;
                for (int v = 10; v < BAR_H - 10; v += 5) for (int h = 40; h < BAR_W - 40; h += 5)
                    if (h % 7 > 0 && h % 7 < 6 && v % 7 > 0 && v % 7 < 6) off += lit(to, x - (NSUInteger)back + (NSUInteger)h, 160 + (NSUInteger)v) != block(h, v);
                if (n >= 2 && off) { bad++; printf("not so: picture %d at %.2f: %d points of the wide one are not in their place\n", n, t, off); }
                if (!stands || (n >= 2 && !goes)) { bad++; printf("not so: picture %d at %.2f: the one that stands %d, the one that goes %d\n", n, t, stands, goes); }
            }
        }
        if (!bad) puts("redstone-marks: right");
        return bad != 0;
    }
}
M
/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -std=gnu11 -O1 -fobjc-arc -Wall -Wextra -Wno-unused-function -Wno-unused-variable -Wno-unused-const-variable -Werror -I"$here" "$work/test.m" -framework Foundation -framework Metal -o "$work/test"
"$work/test"
