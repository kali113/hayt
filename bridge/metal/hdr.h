// `HAYT_HDR=1` (crates/hayt-gpu/src/hdr.rs, off unless set): native HDR10 output on a screen with extended
// dynamic range (EDR) headroom. Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//
// The layer takes BT.2020 in PQ (`MTLPixelFormatBGR10A2Unorm`, `kCGColorSpaceITUR_2100_PQ`,
// `wantsExtendedDynamicRangeContent`), which is what the title writes into its HDR10 scene plane, so that plane is
// shown with its colours as they are, only brought to the layer's white (HDR_LAYER_WHITE). SDR pictures (the title's UI plane, an SDR scene, the FPS counter, panels) go through
// `out_colour()`: sRGB to linear, BT.709 to BT.2020 primaries, then PQ with diffuse white at `hdr_paper_white()`
// nits. Decided once, so the title (`XDisplayTryEnableHdrMode`, through `hdr_display`) and the layer always agree.
// Without the switch none of this runs: the layer, its format and the present shaders are as before.
// Included once, before layer-hud.h.

// The nits SDR white is mapped to in PQ: BT.2408's reference white.
#define HDR_REFERENCE_WHITE 203.0
// The nits a layer in kCGColorSpaceITUR_2100_PQ shows as bright as SDR white (CoreGraphics takes 203, the layer does
// not: 50 nits came out at half of SDR white beside it, macOS 27.0.1). Everything written to the layer is brought from
// the reference white to this one, or the whole picture is twice as bright as it should be.
#define HDR_LAYER_WHITE 100.0

// `HAYT_HDR_PAPER_WHITE`: diffuse white of SDR pictures, 80 to 500 nits, 203 unless set.
static float hdr_paper_white(void)
{
    const char *e = getenv("HAYT_HDR_PAPER_WHITE");
    float nits = e ? strtof(e, NULL) : 0.0f;
    return nits > 0.0f && isfinite(nits) ? fminf(fmaxf(nits, 80.0f), 500.0f) : (float)HDR_REFERENCE_WHITE;
}

// `HAYT_HDR_SHADOWS`: how much the darkest parts of the title's HDR10 picture are lifted, 0 to 4; 0 unless set. Light far
// under 2 % of SDR white is shown at up to 1 + this many times, and the lift is gone at about 10 %, so lamps, signs and the
// sky stay as they are. By night much of that picture is under 1 % of white. Only the scene: SDR pictures (the UI) stay.
static double hdr_shadows(void)
{
    const char *e = getenv("HAYT_HDR_SHADOWS");
    double lift = e && e[0] ? strtod(e, NULL) : 0.0;
    return lift > 0.0 && lift <= 4.0 ? lift : 0.0;
}

// The screens' headroom over SDR white (best of all screens), now and at most; filled by hdr_headroom.
static double hdr_now, hdr_most;

// The headroom HDR10 output uses (the ratio of the brightest PQ value shown to 203 nits), or 0.0 for SDR:
// `HAYT_HDR` unset or 0, or no screen with headroom over 1.0. Asked once, on the main thread; not called from
// the main thread.
static double hdr_headroom(void)
{
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    static double found = -1.0;
    pthread_mutex_lock(&lock);
    if (found < 0.0) {
        int want_hdr = 0;
#ifdef HAYT_BRIDGE_CONFIG_VERSION
        if (g_bridge_cfg_set) {
            want_hdr = g_bridge_cfg.hdr_enabled != 0;
        } else
#endif
        {
            const char *e = getenv("HAYT_HDR");
            want_hdr = e && strcmp(e, "0") != 0;
        }
        found = 0.0;
        if (want_hdr) {
            __block double most = 0.0, now = 0.0;
            dispatch_block_t look = ^{
                for (NSScreen *s in NSScreen.screens) {
                    double m = s.maximumPotentialExtendedDynamicRangeColorComponentValue;
                    double n = s.maximumExtendedDynamicRangeColorComponentValue;
                    if (m > most) most = m;
                    if (n > now) now = n;
                }
            };
#ifdef HAYT_HAVE_ON_MAIN_THREAD
            if (!macdrv && !g_mast_host) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
            hayt_on_main_thread(look);
#else
            if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
            if (macdrv) macdrv->on_main_thread(look);
            else look();
#endif
            hdr_now = now;
            hdr_most = most;
            // The headroom now is 1.0 until an EDR layer is on screen, or a little more when macOS has just begun to
            // raise it (1.2 of 16 seen on an XDR screen: the title was told 244 nits and had no highlights). The most is
            // over the screen's lowest SDR brightness (16x: 1600 nits at 100-nit white, not 16 x 203). So the most counts
            // up to 1000 nits, and the headroom now only when it is more than that, up to 1600.
            if (most > 1.0) found = fmax(fmin(now, 1600.0 / HDR_REFERENCE_WHITE), fmin(most, 1000.0 / HDR_REFERENCE_WHITE));
            if (found > 0.0)
                fprintf(stderr, "hayt_metal: HAYT_HDR: HDR10 output on: screen headroom %.2fx now, %.2fx at most; "
                                "reporting %.0f nits, paper white %.0f nits, shadows lifted by %.2f\n",
                        now, most, found * HDR_REFERENCE_WHITE, hdr_paper_white(), hdr_shadows());
            else
                fprintf(stderr, "hayt_metal: HAYT_HDR: no screen has EDR headroom (%.2fx now, %.2fx at most); staying SDR\n",
                        now, most);
        }
    }
    double h = found;
    pthread_mutex_unlock(&lock);
    return h;
}

static int hdr_on(void)
{
    return hdr_headroom() > 0.0;
}

// The format of the layer and of every present pipeline: BGRA8 as before, or BGR10A2 for HDR10.
static MTLPixelFormat hdr_present_format(void)
{
    return hdr_on() ? MTLPixelFormatBGR10A2Unorm : MTLPixelFormatBGRA8Unorm;
}

// HDR10 on the layer, on the main thread, over what make_layer set (the format and the sRGB colour space).
static void hdr_tag_layer(CAMetalLayer *l)
{
    fg_present_invalidate_surface();
    l.pixelFormat = MTLPixelFormatBGR10A2Unorm;
    CGColorSpaceRef pq = CGColorSpaceCreateWithName(kCGColorSpaceITUR_2100_PQ);
    if (pq) {
        l.colorspace = pq;
        CGColorSpaceRelease(pq);
    }
    l.wantsExtendedDynamicRangeContent = YES;
    // No tone mapping by macOS: highlights are rolled off by hdr-tone.h alone.
    l.EDRMetadata = nil;
}

// Put before PRESENT_SOURCE for HDR10 output. HDR_OUT 1: `out_colour()` makes an SDR colour BT.2020 PQ with
// diffuse white at PAPER_WHITE nits; HDR_OUT 0: it takes the title's PQ plane; both by LAYER_SCALE. Without this
// prefix (SDR output) PRESENT_SOURCE defines `out_colour(c)` as `(c)`.
static NSString *const OUT_COLOUR_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#define HAYT_OUT_COLOUR 1\n"
    "static float3 hdr_pow(float3 v, float e) {\n"
    "    return select(float3(0.0), pow(max(v, float3(1e-7)), e), v > float3(0.0));\n"
    "}\n"
    // `y`: light, 1.0 at 10000 nits.
    "static float3 hdr_pq(float3 y) {\n"
    "    float3 p = hdr_pow(y * LAYER_SCALE, 0.1593017578125);\n"
    "    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);\n"
    "}\n"
    "#if HDR_OUT\n"
    "static float3 out_colour(float3 c) {\n"
    "    float3 l = hdr_pow(saturate(c), 2.2);\n"
    "    float3 w = float3(dot(l, float3(0.6274039, 0.3292830, 0.0433131)),\n"
    "                      dot(l, float3(0.0690973, 0.9195404, 0.0113623)),\n"
    "                      dot(l, float3(0.0163914, 0.0880133, 0.8955953)));\n"
    "    return hdr_pq(w * (PAPER_WHITE / 10000.0));\n"
    "}\n"
    "#elif defined(HDR_PQ_LUT) && HDR_PQ_LUT\n"
    // PQ(LAYER_SCALE * PQ^-1(c)) is 1D and smooth across [0, 1]; 257 double-precision knots
    // avoid 12 pow() calls per pixel and preserve near-black PQ codes 1..8 without floor clamping.
    "static float3 out_colour(float3 c) {\n"
    "    float3 pos = saturate(c) * 256.0f;\n"
    "    uint3 i0 = min(uint3(pos), uint3(255u));\n"
    "    float3 f = pos - float3(i0);\n"
    "    float3 v0 = float3(hdr_pq_scale_lut[i0.r], hdr_pq_scale_lut[i0.g], hdr_pq_scale_lut[i0.b]);\n"
    "    float3 v1 = float3(hdr_pq_scale_lut[i0.r + 1u], hdr_pq_scale_lut[i0.g + 1u], hdr_pq_scale_lut[i0.b + 1u]);\n"
    "    return mix(v0, v1, f);\n"
    "}\n"
    "#else\n"
    "static float3 out_colour(float3 c) {\n"
    "    float3 p = pow(saturate(c), 1.0 / 78.84375);\n"
    "    float3 y = hdr_pow(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125);\n"
    "#if LIFTS\n"
    // By the point's light as the screen shows it, 1.0 at SDR white; one factor for all three, so the colour stays.
    "    y *= 1.0 + SHADOW_LIFT * exp(-50.0 * WHITES * LAYER_SCALE * dot(y, float3(0.2627, 0.6780, 0.0593)));\n"
    "#endif\n"
    "    return hdr_pq(y);\n"
    "}\n"
    "#endif\n";

// 257-knot table for PQ(scale * PQ^-1(c)) on c in [0, 1], computed in double precision.
static NSString *hdr_pq_lut_source(double scale)
{
    static const double m1 = 0.1593017578125, m2 = 78.84375;
    static const double c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
    NSMutableString *s = [NSMutableString stringWithCapacity:4096];
    [s appendString:@"constant float hdr_pq_scale_lut[257] = {\n"];
    for (int i = 0; i <= 256; i++) {
        double c = (double)i / 256.0, out = 0.0;
        if (c > 0.0) {
            double p = pow(c, 1.0 / m2);
            double num = p - c1;
            if (num > 0.0) {
                double y = pow(num / (c2 - c3 * p), 1.0 / m1);
                double q = pow(y * scale, m1);
                out = pow((c1 + c2 * q) / (1.0 + c3 * q), m2);
            }
        }
        [s appendFormat:@"%.8ff%s", (float)out, i < 256 ? ((i % 8 == 7) ? ",\n" : ",") : "\n};\n"];
    }
    return s;
}

// A present library for HDR10 output, `convert` choosing HDR_OUT.
static id<MTLLibrary> hdr_library(NSString *present_source, int convert, NSError **e)
{
    double scale = HDR_LAYER_WHITE / HDR_REFERENCE_WHITE;
    int lifts = hdr_shadows() > 0.0 ? 1 : 0;
    int use_lut = (!convert && !lifts) ? 1 : 0;
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.preprocessorMacros = @{
        @"HDR_OUT" : @(convert ? 1 : 0),
        @"HDR_PQ_LUT" : @(use_lut),
        @"PAPER_WHITE" : [NSString stringWithFormat:@"%.1ff", hdr_paper_white()],
        @"LAYER_SCALE" : [NSString stringWithFormat:@"%.6ff", scale],
        @"LIFTS" : @(lifts),
        @"SHADOW_LIFT" : [NSString stringWithFormat:@"%.4ff", hdr_shadows()],
        @"WHITES" : [NSString stringWithFormat:@"%.1ff", 10000.0 / HDR_LAYER_WHITE],
    };
    NSString *prefix = use_lut
        ? [hdr_pq_lut_source(scale) stringByAppendingString:OUT_COLOUR_SOURCE]
        : OUT_COLOUR_SOURCE;
    return [device newLibraryWithSource:[prefix stringByAppendingString:present_source] options:o error:e];
}

// 30: what HDR10 output can show, in nits; `on` 0 for SDR. The headrooms are the screens' (for the log).
struct display_args { u64 on; double max_nits, paper_white, headroom_now, headroom_most; };
static NTSTATUS hdr_display(void *p)
{
    struct display_args *a = p;
    @autoreleasepool {
        double h = hdr_headroom();
        a->on = h > 0.0;
        a->max_nits = h * HDR_REFERENCE_WHITE;
        a->paper_white = hdr_paper_white();
        a->headroom_now = hdr_now;
        a->headroom_most = hdr_most;
    }
    return 0;
}
