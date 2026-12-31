#!/bin/sh
# HAYT_METALFX_FG_FAST_GATE without a display and without title files: when made pictures stop and start again, and on a Mac
# what the counting program says of drawn motion.
set -eu
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/hayt-fast-gate.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
clang -std=c11 -Wall -Wextra -Werror -I. -x c -o "$tmp/steps" - <<'C'
#include <assert.h>
#include <stdio.h>
#include "bridge/metal/fg-fast-gate.h"
int main(void)
{
    const uint32_t fast = FG_RISK | FG_FAST | FG_BRISK, brisk = FG_RISK | FG_BRISK;
    // Pictures are made while nothing is too fast, a brisk pan and a passing car (risk alone) included.
    unsigned left = 0;
    for (int i = 0; i < 10; i++) { left = fg_fast_next(left, i % 3 == 0 ? brisk : i % 3 == 1 ? FG_RISK : 0); assert(!left); }
    // One frame too fast stops them. They start again after three calm frames in a row; a passing car counts as calm.
    assert((left = fg_fast_next(left, fast)));
    assert((left = fg_fast_next(left, 0)) && (left = fg_fast_next(left, FG_RISK)) && !(left = fg_fast_next(left, 0)));
    // A brisk or fast frame between begins the count again, and brisk ones alone never end it.
    left = fg_fast_next(0, fast);
    left = fg_fast_next(left, 0); left = fg_fast_next(left, 0); left = fg_fast_next(left, brisk);
    assert(left == FG_FAST_CALM);
    for (int i = 0; i < 100; i++) assert((left = fg_fast_next(left, brisk)));
    left = fg_fast_next(left, 0); left = fg_fast_next(left, 0); left = fg_fast_next(left, fast);
    assert(left == FG_FAST_CALM);
    // Around the upper limit it does not go back and forth.
    int changes = 0;
    for (int i = 0; i < 1000; i++) { unsigned was = left; left = fg_fast_next(left, i & 1 ? fast : brisk); changes += !was != !left; }
    assert(!changes);
    puts("fg-fast-gate: steps passed");
    return 0;
}
C
"$tmp/steps"
[ "$(uname -s)" = Darwin ] || { echo 'fg-fast-gate: SKIP the counting program (no Metal here)'; exit 0; }
cat > "$tmp/count.m" <<'M'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include "tools/metal/fg-projection/projected.h"
#include "bridge/metal/fg-fast-gate.h"
// Two render sizes: the limits go by the picture's width.
static void at_size(id<MTLDevice> d, id<MTLCommandQueue> q, int w, int h)
{
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [d newTextureWithDescriptor:td];
    float *m = malloc((size_t)w * h * 8);
    // How far (in widths) how much of the picture moves (from the bottom up), and what is expected.
    const struct { float x, y, share, scale; uint32_t want; } cases[] = {
        { 0, 0, 1, 1, 0 },
        { 0.04f, 0, 1, 1, FG_RISK | FG_BRISK },
        { -0.04f, 0.035f, 1, 1, FG_RISK | FG_FAST | FG_BRISK }, // 0.053 slantwise
        { 0.06f, 0, 1, 1, FG_RISK | FG_FAST | FG_BRISK },
        { 0.06f, 0, 0.6f, 1, FG_RISK | FG_FAST | FG_BRISK },
        { 0.06f, 0, 0.4f, 1, FG_RISK },                         // a road under a still sky
        { 0.06f, 0, 1, 0.5f, FG_RISK },                         // the scale counts: 0.03
        { NAN, NAN, 1, 1, 0 },
    };
    for (unsigned c = 0; c < sizeof cases / sizeof *cases; c++) {
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            const BOOL moves = y >= h * (1 - cases[c].share);
            m[(y * w + x) * 2] = moves ? cases[c].x * w : 0;
            m[(y * w + x) * 2 + 1] = moves ? cases[c].y * w : 0;
        }
        [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:m bytesPerRow:w * 8];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        id<MTLBuffer> word = fg_motion_risk(ce, t, cases[c].scale, cases[c].scale);
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const uint32_t got = *(const uint32_t *)word.contents;
        if (cb.status != MTLCommandBufferStatusCompleted || got != cases[c].want) {
            fprintf(stderr, "fg-fast-gate: %dx%d case %u: %u, expected %u\n", w, h, c, got, cases[c].want);
            exit(1);
        }
    }
    free(m);
}
int main(void)
{
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d || !fg_project_compile(d)) { puts("fg-fast-gate: SKIP the counting program (projection unavailable)"); return 0; }
        id<MTLCommandQueue> q = [d newCommandQueue];
        at_size(d, q, 1120, 630);
        at_size(d, q, 2240, 1260);
        puts("fg-fast-gate: counting program passed");
    }
    return 0;
}
M
clang -Wall -Wno-unused-function -Wno-unused-variable -fobjc-arc -mmacosx-version-min=26.0 -I. -framework Foundation -framework Metal "$tmp/count.m" -o "$tmp/count"
"$tmp/count"
