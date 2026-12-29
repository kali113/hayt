#!/bin/sh
# Regression test for #633 one-way fg_split_refusals latch fix
# (bridge/metal/fg-split-repeat.h + fg-scene.h).
# Verifies 8+ refusals saturate at 8, fg_split_refusals_reset() clears back to 0,
# a clean projection resets refusals, and fg_scene_on() recovers on an HDR10 scene.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-fg-scene-latch.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/test.m" <<'OBJC'
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
enum { K_PASS = 1, K_END_PASS = 2, K_DRAW = 3, K_DRAW_INDEXED = 4 };
#define OBJ(h) ((__bridge id)(void *)(uintptr_t)(h))

static id<MTLDevice> device;
static BOOL mfx_fg_enabled = YES;
static int mfx_redstone_enabled = 0;
static BOOL fg_project_enabled = YES;
static BOOL fg_project_failed = NO;
static id<MTLComputePipelineState> fg_settle_pso;
static id<MTLTexture> fg_composite_target;
static const void *fg_scene_target;
static id<MTLTexture> fg_scene_layer;
static BOOL fg_scene_taken, fg_scene_shown;
static struct { NSUInteger w, h; MTLPixelFormat format; BOOL pq; } fg_scene_out;
static id<MTLComputePipelineState> fg_scene_pso;
static BOOL fg_scene_failed;
static int fg_settle_mode(void) { return 1; }
static BOOL fg_composite_check(const u64 *o, const u64 *w, u64 at, u64 count, void *out)
{
    (void)o; (void)w; (void)at; (void)count; (void)out;
    return YES;
}

#include "fg-split-repeat.h"
#include "fg-scene.h"

int main(void) {
    @autoreleasepool {
        // 1. Drive 10 consecutive refusals -> saturates at 8.
        fg_split_refusals_reset();
        assert(fg_split_refusals == 0);
        for (int i = 0; i < 10; i++) {
            fg_split_refused(YES, NO);
        }
        assert(fg_split_refusals == 8);

        // 2. Explicit reset on mode/scene transition must clear the latch.
        fg_split_refusals_reset();
        assert(fg_split_refusals == 0);

        // 3. Refusals followed by a clean projection must also clear to 0.
        for (int i = 0; i < 5; i++) {
            fg_split_refused(YES, NO);
        }
        assert(fg_split_refusals == 5);
        fg_split_refused(YES, YES);
        assert(fg_split_refusals == 0);

        // 4. Verify fg_scene_on() compiles FG_SCENE_SOURCE and activates on HDR10 output.
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            puts("fg-scene-latch: PASS (counter/reset verified; no Metal device for shader check)");
            return 0;
        }
        NSError *err = nil;
        id<MTLLibrary> dummyLib = [device newLibraryWithSource:FG_SCENE_SOURCE options:nil error:&err];
        assert(dummyLib != nil);
        id<MTLFunction> fn = [dummyLib newFunctionWithName:@"wmScene"];
        assert(fn != nil);
        fg_settle_pso = [device newComputePipelineStateWithFunction:fn error:&err];
        assert(fg_settle_pso != nil);

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGB10A2Unorm
                                                                                      width:64
                                                                                     height:64
                                                                                  mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> hdrTex = [device newTextureWithDescriptor:td];
        assert(hdrTex != nil);

        fg_scene_next(hdrTex, YES);
        assert(fg_scene_on() == YES);
        assert(fg_scene_pso != nil);
        assert(!fg_scene_failed);

        puts("fg-scene-latch: PASS (refusal saturation, reset recovery, and HDR10 fg_scene_on verified)");
        return 0;
    }
}
OBJC

/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wno-unused-function \
    -iquote "$REPO/bridge/metal" -x objective-c "$TMP/test.m" \
    -framework Foundation -framework Metal -o "$TMP/test"
"$TMP/test"
