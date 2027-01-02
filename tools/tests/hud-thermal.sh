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
    out.write("#include <string.h>\n")
    out.write("#include <strings.h>\n\n")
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

static uint32_t test_state(const char *name, const struct hud_state *st)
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
    return w;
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

        // 2a. Verify Row 1 FPS, presented ms, and muted base-FPS formatting
        {
            char f[16], m[16], r[16];
            hud_format_primary_metrics(f, sizeof(f), m, sizeof(m), r, sizeof(r), -1.0, -1.0);
            check(strcmp(f, "--.-") == 0 && strcmp(m, "--.-") == 0 && r[0] == '\0', "startup placeholder metrics");

            hud_format_primary_metrics(f, sizeof(f), m, sizeof(m), r, sizeof(r), 38.8, -1.0);
            check(strcmp(f, "38.8") == 0 && strcmp(m, "25.8") == 0 && r[0] == '\0', "native FPS and ms");

            hud_format_primary_metrics(f, sizeof(f), m, sizeof(m), r, sizeof(r), 25.0, 50.0);
            check(strcmp(f, "50.0") == 0 && strcmp(m, "20.0") == 0 && strcmp(r, "(25 real)") == 0, "FG 2x presented ms and base FPS");

            hud_format_primary_metrics(f, sizeof(f), m, sizeof(m), r, sizeof(r), 29.8, 119.2);
            check(strcmp(f, "119.2") == 0 && strcmp(m, "8.4") == 0 && strcmp(r, "(30 real)") == 0, "FG 4x presented ms and rounded base FPS");
        }

        // 2b. Verify plain-language shader caching row formatting and big-batch ETA gating
        {
            char l[40], r[32];
            hud_format_compiling_row(l, sizeof(l), r, sizeof(r), 12, 5.0);
            check(strcmp(l, "Caching shaders · 12 left") == 0, "small burst left label");
            check(strcmp(r, "Temp FPS dip") == 0, "small burst omits ETA");

            hud_format_compiling_row(l, sizeof(l), r, sizeof(r), 120, 0.0);
            check(strcmp(l, "Caching shaders · 120 left") == 0, "big batch unmeasured left label");
            check(strcmp(r, "Temp FPS dip") == 0, "big batch without rate omits ETA");

            hud_format_compiling_row(l, sizeof(l), r, sizeof(r), 120, 4.0);
            check(strcmp(l, "Caching shaders · 120 left") == 0, "big batch left label");
            check(strcmp(r, "Temp FPS dip · ~0:30") == 0, "big batch with rate shows rough ETA");

            hud_format_compiling_row(l, sizeof(l), r, sizeof(r), 0, 4.0);
            check(strcmp(l, "Caching shaders · done") == 0, "done tail left label");
            check(strcmp(r, "Saved") == 0, "done tail right label");
        }

        // 2c. Verify exact resolution badge formatting (upscale vs 1:1 native vs fallback)
        {
            char res[36];
            hud_format_resolution(res, sizeof(res), 1600, 900, 2560, 1440);
            check(strcmp(res, "1600\xc3\x97" "900 \xe2\x86\x92 2560\xc3\x97" "1440") == 0, "1440p upscale res badge");

            hud_format_resolution(res, sizeof(res), 1120, 624, 1920, 1080);
            check(strcmp(res, "1120\xc3\x97" "624 \xe2\x86\x92 1920\xc3\x97" "1080") == 0, "1080p upscale res badge");

            hud_format_resolution(res, sizeof(res), 2560, 1440, 2560, 1440);
            check(strcmp(res, "2560\xc3\x97" "1440") == 0, "1:1 native omits arrow");

            hud_format_resolution(res, sizeof(res), 0, 0, 1920, 1080);
            check(strcmp(res, "1920\xc3\x97" "1080") == 0, "missing input falls back to output");

            hud_format_resolution(res, sizeof(res), 0, 0, 0, 0);
            check(res[0] == '\0', "zero dims stay empty");
        }

        // 2d. Verify runtime badge hides Mast default and keeps CROSSARCH / FEX visible
        {
            check(strcmp(hud_runtime_badge_for_env(1, NULL, NULL, NULL), "") == 0, "mast_host hides badge");
            check(strcmp(hud_runtime_badge_for_env(0, "1", NULL, NULL), "") == 0, "HAYT_MAST=1 hides badge");
            check(strcmp(hud_runtime_badge_for_env(0, NULL, "mast", NULL), "") == 0, "translator=mast hides badge");
            check(strcmp(hud_runtime_badge_for_env(0, NULL, "arm64-mast", NULL), "") == 0, "translator=arm64-mast hides badge");
            check(strcmp(hud_runtime_badge_for_env(0, NULL, "crossarch", NULL), "CROSSARCH") == 0, "translator=crossarch shows badge");
            check(strcmp(hud_runtime_badge_for_env(0, NULL, "arm64-crossarch", NULL), "CROSSARCH") == 0, "translator=arm64-crossarch shows badge");
            check(strcmp(hud_runtime_badge_for_env(0, NULL, "fex", NULL), "FEX") == 0, "translator=fex shows badge");
            check(strcmp(hud_runtime_badge_for_env(0, NULL, "arm64-fex", NULL), "FEX") == 0, "translator=arm64-fex shows badge");
            check(strcmp(hud_runtime_badge_for_env(0, NULL, NULL, "/tmp/wineprefix-arm64-play-crossarch"), "CROSSARCH") == 0, "prefix crossarch shows badge");
            check(strcmp(hud_runtime_badge_for_env(0, NULL, NULL, "/tmp/wineprefix-arm64-play"), "FEX") == 0, "prefix arm64-play shows FEX badge");
        }

        // 3. Rasterize HUD states at 2x Retina scale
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
        hud_format_resolution(s1.res_str, sizeof(s1.res_str), 1600, 900, 2560, 1440);
        strcpy(s1.runtime_str, "CROSSARCH");
        test_state("hud-normal", &s1);

        struct hud_state s2 = s1;
        hud_format_primary_metrics(
            s2.fps_str, sizeof(s2.fps_str),
            s2.ms_str, sizeof(s2.ms_str),
            s2.real_fps_str, sizeof(s2.real_fps_str),
            36.9, 73.7);
        strcpy(s2.cpu_str, "58%");
        strcpy(s2.ram_str, "16.8 GB");
        s2.fg_active = 1;
        s2.fg_armed = 1;
        s2.fg_kind = HUD_FG_METALFX;
        s2.thermal_level = 2;
        strcpy(s2.upscale_str, "FSR4 LITE");
        s2.upscale_style = HUD_UPSCALE_STYLE_FSR4;
        s2.runtime_str[0] = '\0';
        uint32_t w_with_res = test_state("hud-mfx-fg-fsr4", &s2);
        struct hud_state s2_no_res = s2;
        s2_no_res.res_str[0] = '\0';
        uint32_t w_no_res = test_state("hud-mfx-fg-fsr4-no-res", &s2_no_res);
        check(w_with_res > w_no_res, "resolution badge widens pill beyond no-res width");

        struct hud_state s3 = s2;
        s3.fg_kind = HUD_FG_REDSTONE;
        s3.thermal_level = 1;
        strcpy(s3.upscale_str, "FSR4 LITE-RG");
        s3.upscale_style = HUD_UPSCALE_STYLE_FSR4;
        uint32_t w_sdr = test_state("hud-redstone-rg", &s3);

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
        hud_format_resolution(s4.res_str, sizeof(s4.res_str), 1600, 900, 2560, 1440);
        s4.runtime_str[0] = '\0';
        test_state("hud-redstone-init", &s4);

        struct hud_state s5 = s2;
        s5.compiling = 1;
        s5.bar_permille = 680;
        strcpy(s5.upscale_str, "BILINEAR");
        s5.upscale_style = HUD_UPSCALE_STYLE_NEUTRAL;
        hud_format_resolution(s5.res_str, sizeof(s5.res_str), 1120, 624, 1920, 1080);
        strcpy(s5.runtime_str, "FEX");
        hud_format_compiling_row(s5.pipe_left_str, sizeof(s5.pipe_left_str),
                                 s5.pipe_right_str, sizeof(s5.pipe_right_str), 42, 5.0);
        test_state("hud-compiling", &s5);

        struct hud_state s5b = s5;
        hud_format_compiling_row(s5b.pipe_left_str, sizeof(s5b.pipe_left_str),
                                 s5b.pipe_right_str, sizeof(s5b.pipe_right_str), 142, 7.8);
        test_state("hud-compiling-big-batch", &s5b);

        struct hud_state s6 = s3;
        s6.fg_rs_mult = 4;
        s6.hdr_state = 2;
        uint32_t w_hdr = test_state("hud-redstone-hdr-active", &s6);
        check(w_hdr > w_sdr, "HDR badge widens pill beyond SDR width");

        struct hud_state s7 = s6;
        s7.hdr_state = 1;
        uint32_t w_hdr_idle = test_state("hud-redstone-hdr-armed", &s7);
        check(w_hdr_idle == w_hdr, "armed HDR badge matches active HDR width");

        struct hud_state s8 = s2;
        strcpy(s8.snap_badge_str, "SNAP SAVED (6f)");
        test_state("hud-snap-toast", &s8);

        struct hud_state s9 = s1;
        strcpy(s9.upscale_str, "GAME");
        s9.upscale_style = HUD_UPSCALE_STYLE_NEUTRAL;
        hud_format_resolution(s9.res_str, sizeof(s9.res_str), 2560, 1440, 2560, 1440);
        s9.runtime_str[0] = '\0';
        test_state("hud-native-1to1", &s9);

        // 4. Compile live Metal shader library from PRESENT_SOURCE
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("hud-thermal.sh: ok (live thermal=%d [%s], 8 Retina HUD states rasterized, no Metal device)\n",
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

        printf("hud-thermal.sh: ok (live thermal=%d [%s], 8 Retina HUD states rasterized, PRESENT_SOURCE compiled)\n",
               level, hud_thermal_name(level));
    }
    return 0;
}
OBJC

clang -fobjc-arc -Wall -Wextra -Werror -I"$TMP" "$TMP/test_hud.m" \
    -framework Foundation -framework Metal -framework CoreGraphics -framework CoreText -framework ImageIO \
    -o "$TMP/test_hud"
"$TMP/test_hud"