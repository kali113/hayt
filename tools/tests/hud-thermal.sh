#!/bin/sh
# Verifies thermal pressure helpers, Retina CoreText HUD rasterizer (normal, FG active,
# and pipeline compiling states), and live Metal shader compilation of PRESENT_SOURCE
# in bridge/metal/layer-hud.h. Set HAYT_HUD_TEST_OUT=/dir to save PNG previews.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HUD="$ROOT/bridge/metal/layer-hud.h"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/hud-thermal-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

python3 - "$HUD" "$TMP/hud_extract.h" <<'PYEOF'
import sys

src = open(sys.argv[1], "r", encoding="utf-8").read()

def extract(start_marker, end_marker, include_end=True):
    i = src.index(start_marker)
    j = src.index(end_marker, i)
    return src[i:j + (len(end_marker) if include_end else 0)]

present_src = extract("static NSString *const PRESENT_SOURCE =", '    "}\\n";')
thermal_and_raster = extract(
    "static const char *hud_thermal_name(int level)",
    "\nstatic id<MTLTexture> hud_tex_ring[3];",
    include_end=False,
)

with open(sys.argv[2], "w", encoding="utf-8") as out:
    out.write("#import <Foundation/Foundation.h>\n")
    out.write("#import <Metal/Metal.h>\n")
    out.write("#include <CoreGraphics/CoreGraphics.h>\n")
    out.write("#include <CoreText/CoreText.h>\n")
    out.write("#include <ImageIO/ImageIO.h>\n")
    out.write("#include <notify.h>\n")
    out.write("#include <math.h>\n")
    out.write("#include <stdio.h>\n")
    out.write("#include <stdlib.h>\n")
    out.write("#include <string.h>\n\n")
    out.write(present_src + "\n\n")
    out.write(thermal_and_raster + "\n")
PYEOF

cat > "$TMP/test_hud.m" <<'OBJC'
#include "hud_extract.h"

static void check(int cond, const char *msg)
{
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        exit(1);
    }
}

static void save_png_if_requested(const char *name, const uint8_t *bgra, uint32_t w, uint32_t h)
{
    const char *dir = getenv("HAYT_HUD_TEST_OUT");
    if (!dir || !*dir) return;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(
        (void *)bgra, w, h, 8, (size_t)w * 4u, cs,
        (CGBitmapInfo)kCGImageAlphaPremultipliedFirst | (CGBitmapInfo)kCGBitmapByteOrder32Little);
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    NSString *path = [NSString stringWithFormat:@"%s/%s.png", dir, name];
    CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:path];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, NULL);
    CGImageDestinationAddImage(dst, img, NULL);
    check(CGImageDestinationFinalize(dst), "write PNG preview");
    CFRelease(dst);
    CGImageRelease(img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
}

static void test_state(const char *name, const struct hud_state *st)
{
    uint8_t *px = NULL;
    uint32_t w = 0, h = 0;
    check(hud_rasterize_bgra(st, &px, &w, &h) == 1, "hud_rasterize_bgra returns 1");
    check(px != NULL && w >= 300 && h >= 60, "HUD image dimensions reasonable");
    size_t nonzero_alpha = 0, bright_rgb = 0;
    size_t total = (size_t)w * (size_t)h;
    for (size_t i = 0; i < total; i++) {
        uint8_t b = px[i * 4 + 0], g = px[i * 4 + 1], r = px[i * 4 + 2], a = px[i * 4 + 3];
        if (a > 128) nonzero_alpha++;
        if (r > 180 || g > 180 || b > 180) bright_rgb++;
    }
    check(nonzero_alpha > total / 2, "HUD pill filled with opaque/semi-opaque glass");
    check(bright_rgb > 100, "HUD contains crisp bright glyph pixels");
    save_png_if_requested(name, px, w, h);
    free(px);
}

int main(void)
{
    @autoreleasepool {
        // 1. Verify thermal level names
        check(strcmp(hud_thermal_name(0), "nominal") == 0, "thermal 0 == nominal");
        check(strcmp(hud_thermal_name(1), "moderate") == 0, "thermal 1 == moderate");
        check(strcmp(hud_thermal_name(2), "heavy") == 0, "thermal 2 == heavy");
        check(strcmp(hud_thermal_name(3), "trapping") == 0, "thermal 3 == trapping");
        check(strcmp(hud_thermal_name(4), "sleeping") == 0, "thermal 4 == sleeping");
        check(strcmp(hud_thermal_name(99), "unknown") == 0, "thermal 99 == unknown");

        // 2. Verify live thermal level read on macOS
        int level = hud_read_thermal_level();
        check(level >= 0 && level <= 4, "live hud_read_thermal_level() in [0, 4]");

        // 3. Rasterize 5 HUD states at 2x Retina scale
        const char *out_dir = getenv("HAYT_HUD_TEST_OUT");
        if (out_dir && *out_dir) {
            [[NSFileManager defaultManager] createDirectoryAtPath:[NSString stringWithUTF8String:out_dir]
                                      withIntermediateDirectories:YES attributes:nil error:nil];
        }

        struct hud_state s1;
        memset(&s1, 0, sizeof(s1));
        strcpy(s1.fps_str, "38.8");
        strcpy(s1.ms_str, "25.8");
        strcpy(s1.cpu_str, "42%");
        strcpy(s1.ram_str, "14.2 GB");
        s1.fps_tier = 0;
        s1.thermal_level = 0;
        s1.scale_half = 4;
        strcpy(s1.upscale_str, "MFX TEMP");
        s1.upscale_style = HUD_UPSCALE_STYLE_MFX;
        strcpy(s1.runtime_str, "CROSSARCH");
        test_state("hud-normal", &s1);

        struct hud_state s2 = s1;
        strcpy(s2.fps_str, "73.7");
        strcpy(s2.ms_str, "27.1");
        strcpy(s2.cpu_str, "58%");
        strcpy(s2.ram_str, "16.8 GB");
        s2.fg_active = 1;
        s2.fg_armed = 1;
        s2.fg_kind = HUD_FG_METALFX;
        s2.thermal_level = 2;
        strcpy(s2.upscale_str, "FSR4 LITE");
        s2.upscale_style = HUD_UPSCALE_STYLE_FSR4;
        strcpy(s2.runtime_str, "MAST");
        test_state("hud-mfx-fg-fsr4", &s2);

        struct hud_state s3 = s2;
        s3.fg_kind = HUD_FG_REDSTONE;
        s3.thermal_level = 1;
        strcpy(s3.upscale_str, "FSR4 LITE-RG");
        s3.upscale_style = HUD_UPSCALE_STYLE_FSR4;
        test_state("hud-redstone-rg", &s3);

        struct hud_state s4 = s1;
        strcpy(s4.fps_str, "60.0");
        strcpy(s4.ms_str, "16.7");
        strcpy(s4.cpu_str, "18%");
        strcpy(s4.ram_str, "11.4 GB");
        s4.fg_active = 0;
        s4.fg_armed = 1;
        s4.fg_kind = HUD_FG_REDSTONE;
        s4.fg_building = 1;
        s4.upscale_idle = 1;
        strcpy(s4.upscale_str, "MFX TEMP");
        s4.upscale_style = HUD_UPSCALE_STYLE_MFX;
        strcpy(s4.runtime_str, "MAST");
        test_state("hud-redstone-init", &s4);

        struct hud_state s5 = s2;
        s5.compiling = 1;
        s5.bar_permille = 680;
        strcpy(s5.upscale_str, "BILINEAR");
        s5.upscale_style = HUD_UPSCALE_STYLE_NEUTRAL;
        strcpy(s5.runtime_str, "FEX");
        strcpy(s5.pipe_left_str, "Pipelines 42 left · 180 done");
        strcpy(s5.pipe_right_str, "0:14 · ETA 0:04");
        test_state("hud-compiling", &s5);

        // 4. Compile live Metal shader library from PRESENT_SOURCE
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("hud-thermal.sh: ok (live thermal=%d [%s], 5 Retina HUD states rasterized, no Metal device)\n",
                   level, hud_thermal_name(level));
            return 0;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:PRESENT_SOURCE options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "FAIL: PRESENT_SOURCE Metal compile failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return 1;
        }
        check([lib newFunctionWithName:@"fps_hud_vertex"] != nil, "fps_hud_vertex present");
        check([lib newFunctionWithName:@"fps_hud_fragment"] != nil, "fps_hud_fragment present");

        printf("hud-thermal.sh: ok (live thermal=%d [%s], 5 Retina HUD states rasterized, PRESENT_SOURCE compiled)\n",
               level, hud_thermal_name(level));
    }
    return 0;
}
OBJC

clang -fobjc-arc -Wall -Wextra -Werror -I"$TMP" "$TMP/test_hud.m" \
    -framework Foundation -framework Metal -framework CoreGraphics -framework CoreText -framework ImageIO \
    -o "$TMP/test_hud"
"$TMP/test_hud"