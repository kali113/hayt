#!/bin/sh
# Standalone roundtrip test for Hayt's built-in opt-in Metal visual capture hook
# (bridge/metal/visual-shot.h).
# 1. Verifies zero activation when env vars are unset.
# 2. Triggers capture on a synthetic 64x64 Metal texture, drains the I/O queue,
#    and verifies a valid PNG (\x89PNG, 64x64 IHDR) is written cleanly.
# 3. Starts the flash watch through the trigger file, gives it drawn pictures with one
#    black area, and verifies the three pictures around it are saved.
set -eu

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hayt-visual-shot.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/test.m" <<'OBJC'
#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
#define HAYT_HAVE_MTL4 0
static id<MTLDevice> device;

#include "visual-shot.h"

int main(int argc, char **argv) {
    @autoreleasepool {
        int expect_on = (argc > 1 && strcmp(argv[1], "on") == 0);
        if (!expect_on) {
            assert(visual_shot_enabled() == 0);
            assert(visual_shot_next_path() == nil);
            assert(visual_shot_trigger_hotkey() == 0);
            puts("visual-shot-roundtrip (off): PASS");
            return 0;
        }
        assert(visual_shot_enabled() == 1);
        NSString *path = visual_shot_next_path();
        assert(path != nil);

        // Verify in-game hotkey writes a 6-frame burst trigger cleanly when armed.
        assert(visual_shot_trigger_hotkey() == 1);
        dispatch_sync(visual_shot_io_queue(), ^{});
        NSString *hkPath = visual_shot_next_path();
        assert(hkPath != nil && [hkPath hasSuffix:@"/snap-hk-01-b0.png"]);

        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            puts("visual-shot-roundtrip (on): no Metal device; trigger parsing verified");
            return 0;
        }
        id<MTLTexture> tex = visual_shot_make_tex(device, 64, 64);
        assert(tex != nil);
        uint8_t pixels[64 * 64 * 4];
        for (size_t i = 0; i < sizeof(pixels); i += 4) {
            pixels[i + 0] = 0x20; // B
            pixels[i + 1] = 0x80; // G
            pixels[i + 2] = 0xe0; // R
            pixels[i + 3] = 0xff; // A
        }
        [tex replaceRegion:MTLRegionMake2D(0, 0, 64, 64)
               mipmapLevel:0
                 withBytes:pixels
               bytesPerRow:64 * 4];
        visual_shot_finish(tex, path, 1, YES);
        dispatch_sync(visual_shot_io_queue(), ^{});

        NSData *png = [NSData dataWithContentsOfFile:path];
        assert(png != nil && png.length > 32);
        const uint8_t *b = png.bytes;
        const uint8_t magic[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
        assert(memcmp(b, magic, 8) == 0);
        // IHDR width and height (big-endian u32 at offsets 16 and 20).
        uint32_t w = ((uint32_t)b[16] << 24) | ((uint32_t)b[17] << 16) | ((uint32_t)b[18] << 8) | b[19];
        uint32_t h = ((uint32_t)b[20] << 24) | ((uint32_t)b[21] << 16) | ((uint32_t)b[22] << 8) | b[23];
        assert(w == 64 && h == 64);
        printf("visual-shot-roundtrip (on): PASS (%s, %ux%u, %lu bytes)\n",
               path.UTF8String, w, h, (unsigned long)png.length);

        // The flash watch: nothing before it is started, then one find in twelve pictures.
        assert(flash_watch_slot(640, 360, MTLPixelFormatBGRA8Unorm) == -1 && fw_kept == 0);
        NSString *trigger = [NSString stringWithUTF8String:visual_shot_trig_buf];
        assert([@".watch 1\n" writeToFile:trigger atomically:YES encoding:NSUTF8StringEncoding error:NULL]);
        assert(visual_shot_next_path() != nil); // the burst of the hotkey above still runs
        assert(atomic_load(&fw_on));
        uint8_t *pic = malloc(640 * 360 * 4);
        for (int i = 0; i < 12; i++) {
            for (int y = 0; y < 360; y++) for (int x = 0; x < 640; x++) {
                const uint32_t c = (uint32_t)(x / 20 * 7919 + y / 20 * 104729) * 2654435761u;
                const BOOL gone = i == 6 && x >= 200 && x < 400 && y >= 200;
                for (int k = 0; k < 3; k++) pic[(y * 640 + x) * 4 + k] = gone ? 0 : (uint8_t)(60 + (c >> (8 * k + 8) & 127));
                pic[(y * 640 + x) * 4 + 3] = 255;
            }
            const int slot = flash_watch_slot(640, 360, MTLPixelFormatBGRA8Unorm);
            assert(slot >= 0);
            [fw_tex[slot] replaceRegion:MTLRegionMake2D(0, 0, 640, 360) mipmapLevel:0 withBytes:pic bytesPerRow:640 * 4];
            atomic_store(&fw_busy[slot], 1);
            fw_next++;
            flash_watch_finish(slot, fw_seq, YES);
            dispatch_sync(flash_watch_queue(), ^{});
        }
        free(pic);
        assert(fw_finds == 1);
        dispatch_sync(visual_shot_io_queue(), ^{});
        for (int i = 0; i < 4; i++) {
            NSString *saved = [NSString stringWithFormat:@"%s/watch-01-b%d.png", visual_shot_dir_buf, i];
            assert([[NSFileManager defaultManager] fileExistsAtPath:saved] == (i < 3));
        }
        // Its end gives the pictures back.
        flash_watch_start(0);
        dispatch_sync(flash_watch_queue(), ^{});
        assert(flash_watch_slot(640, 360, MTLPixelFormatBGRA8Unorm) == -1 && fw_kept == 0);
        puts("flash watch: PASS");
        return 0;
    }
}
OBJC

/usr/bin/clang -arch arm64 -mmacosx-version-min=15.0 -O2 -fobjc-arc -Wall -Wno-unused-function \
    -iquote "$REPO/bridge/metal" -x objective-c "$TMP/test.m" \
    -framework Foundation -framework Metal -framework AppKit -o "$TMP/test"

# 1. Opt-in disabled by default.
env -u HAYT_VISUAL_SHOT_DIR -u HAYT_VISUAL_SHOT_TRIGGER "$TMP/test" off

# 2. Triggered roundtrip PNG capture.
mkdir -p "$TMP/shots"
printf 'roundtrip 1 1\n' > "$TMP/shots/.trigger"
HAYT_VISUAL_SHOT_DIR="$TMP/shots" HAYT_VISUAL_SHOT_TRIGGER="$TMP/shots/.trigger" "$TMP/test" on
