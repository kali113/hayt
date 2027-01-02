// The Metal layer on a window (make_layer), the FPS overlay's numbers (fill_fps_hud) and the present pipelines
// (make_present_pipeline), moved out of tools/macos/build-metal-bridge.sh to keep that file under the repository's
// 512 KiB limit.
// Included once, at the same place, inside the bridge source.
#include "env-switch.h"

#include <CoreGraphics/CoreGraphics.h>
#include <CoreText/CoreText.h>
#include <notify.h>

// 2: a Metal layer on window `hwnd`'s client area, through winemac.
struct layer_args { u64 hwnd, ok, width, height; char err[128]; };
static void install_hud_key_monitor_main(void);
static NTSTATUS make_layer(void *p)
{
    struct layer_args *a = p;
    @autoreleasepool {
        if (!device) {
            SAY(a->err, "no device yet");
            return 0;
        }
        if (g_mast_host) {
            if (!layer) {
                if (!g_mast_host->window_layer) {
                    SAY(a->err, "Mast host has no window_layer");
                    return 0;
                }
                void *raw = g_mast_host->window_layer(a->hwnd);
                if (!raw) {
                    SAY(a->err, "Mast window_layer returned NULL");
                    return 0;
                }
                layer = (__bridge_transfer CAMetalLayer *)raw;
                g_mast_hwnd = a->hwnd;
                int hdr = hdr_on();
                hayt_on_main_thread(^{
                    layer.device = device;
                    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                    if (hayt_env_unless_off("HAYT_METAL_COLORSPACE")) {
                        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                        layer.colorspace = srgb;
                        CGColorSpaceRelease(srgb);
                    }
                    if (hdr) hdr_tag_layer(layer);
                    if (!hayt_env_unless_off("HAYT_METAL_DISPLAY_SYNC")) layer.displaySyncEnabled = NO;
                    install_mouse_monitor_main();
                    install_hud_key_monitor_main();
                    NSWindow *mw = disp_window_for_layer_main();
                    if (mw) {
                        disp_observe_main(mw);
                        disp_look_main(mw);
                    }
                    disp_watch_main();
                });
            }
            CGSize size = fit_layer();
            a->width = size.width;
            a->height = size.height;
            a->ok = 1;
            return 0;
        }
        if (!macdrv) macdrv = dlsym(RTLD_DEFAULT, "macdrv_functions");
        if (!macdrv) {
            SAY(a->err, "winemac's macdrv_functions not found");
            return 0;
        }
        if (!layer) {
            void *data = macdrv->get_win_data((void *)a->hwnd);
            if (!data) {
                SAY(a->err, "no winemac data for the window");
                return 0;
            }
            void *view = *(void **)((char *)data + 24);
            metal_view = view ? macdrv->view_create_metal_view(view, (__bridge void *)device) : NULL;
            layer = metal_view ? (__bridge CAMetalLayer *)macdrv->view_get_metal_layer(metal_view) : nil;
            macdrv->release_win_data(data);
            if (!layer) {
                SAY(a->err, view ? "no Metal layer on the window's view" : "the window has no view yet");
                return 0;
            }
            // `HAYT_HDR`: asked here, as hdr_headroom goes to the main thread itself.
            int hdr = hdr_on();
            macdrv->on_main_thread(^{
                layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
                // The title writes sRGB-encoded colour. A layer with no colour space (the default, and Wine's
                // view sets none) is not colour matched, so a wide-gamut (Display P3) screen shows it
                // over-saturated. `HAYT_METAL_COLORSPACE=0` leaves the layer unmatched, as before.
                if (hayt_env_unless_off("HAYT_METAL_COLORSPACE")) {
                    CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                    layer.colorspace = srgb;
                    CGColorSpaceRelease(srgb);
                }
                // HDR10 output (hdr.h) replaces both: BGR10A2, BT.2020 PQ, EDR.
                if (hdr) hdr_tag_layer(layer);
                // `HAYT_METAL_DISPLAY_SYNC=0` presents without waiting for the display's refresh,
                // lifting the cap at the display rate (tearing possible). Default: on, as before.
                if (!hayt_env_unless_off("HAYT_METAL_DISPLAY_SYNC")) layer.displaySyncEnabled = NO;
                NSView *metal = (__bridge NSView *)metal_view;
                if ([metal isKindOfClass:[NSView class]]) install_left_title(metal.window);
#if defined(__aarch64__)
                sync_arm64_metal_view(metal_view);
#endif
                install_mouse_monitor_main();
                install_hud_key_monitor_main();
                NSWindow *ww = disp_window_for_layer_main();
                if (ww) {
                    disp_observe_main(ww);
                    disp_look_main(ww);
                }
                disp_watch_main();
            });
        }
        CGSize size = fit_layer();
        a->width = size.width;
        a->height = size.height;
        a->ok = 1;
    }
    return 0;
}

// The present pass: a full-screen triangle that samples the plane at the
// nearest texel centre for each drawable pixel (composite.rs's rule), plus
// an optional live FPS HUD pill (disable with HAYT_METAL_FPS_OVERLAY=0).
static id<MTLRenderPipelineState> present_pipeline, present_linear_pipeline, overlay_pipeline, fps_hud_pipeline, panel_pipeline;
// The HUD uniform (32 bytes, shared vertex contract with `panel_pipeline`).
struct fps_hud_uniform {
    float rect[4];
    float inv_target[4];
};
static id<MTLRenderPipelineState> fg_guard_pipeline, fg_edge_pipeline, fg_guard_split_pipeline, fg_edge_split_pipeline;
// `out_colour()`: what an SDR colour is on the layer; the colour itself unless hdr.h's OUT_COLOUR_SOURCE comes
// first (`HAYT_HDR`), so SDR output compiles to the same shaders as before.
static NSString *const PRESENT_SOURCE = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "#ifndef HAYT_OUT_COLOUR\n"
    "#define out_colour(c) (c)\n"
    "#endif\n"
    "struct V { float4 position [[position]]; float2 uv; };\n"
    "vertex V present_vertex(uint id [[vertex_id]]) {\n"
    "    float2 uv = float2((id << 1) & 2, id & 2);\n"
    "    V v; v.position = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); v.uv = uv; return v;\n"
    "}\n"
    "fragment float4 present_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    return float4(out_colour(plane.read(at).rgb), 1);\n"
    "}\n"
    "fragment float4 present_linear_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    constexpr sampler s(filter::linear, address::clamp_to_edge);\n"
    "    return float4(out_colour(plane.sample(s, v.uv).rgb), 1);\n"
    "}\n"
    "inline float3 guard_color(float3 m, float3 a, float3 b) {\n"
    "    float3 center = (a + b) * 0.5f;\n"
    "    float3 luma = float3(0.2126f, 0.7152f, 0.0722f);\n"
    "    float change = dot(abs(a - b), luma);\n"
    "    float error = dot(m - center, luma);\n"
    "    float agree = 1.0f - smoothstep(0.065f, 0.21f, change);\n"
    "    float reject = smoothstep(0.008f, 0.038f, abs(error) - 0.6f * change);\n"
    "    // A bright marking can cross this pixel entirely between real frames.\n"
    "    float highlight = smoothstep(0.81f, 0.94f, dot(m, luma)) * smoothstep(0.02f, 0.08f, error);\n"
    "    return mix(m, center, agree * reject * (1.0f - highlight));\n"
    "}\n"
    "inline bool is_ui_pixel(texture2d<float> ui, texture2d<float> curr, float2 uv, bool expand) {\n"
    "    int2 sz = int2(curr.get_width(), curr.get_height());\n"
    "    int2 p = clamp(int2(uv * float2(sz)), int2(0), sz - 1);\n"
    "    float3 d0 = abs(ui.read(uint2(p)).rgb - curr.read(uint2(p)).rgb);\n"
    "    if (max(max(d0.r, d0.g), d0.b) > 0.002f) return true;\n"
    "    if (!expand) return false;\n"
    "    for (int dy = -1; dy <= 1; ++dy) {\n"
    "        for (int dx = -1; dx <= 1; ++dx) {\n"
    "            if (dx == 0 && dy == 0) continue;\n"
    "            uint2 q = uint2(clamp(p + int2(dx, dy), int2(0), sz - 1));\n"
    "            float3 dn = abs(ui.read(q).rgb - curr.read(q).rgb);\n"
    "            if (max(max(dn.r, dn.g), dn.b) > 0.002f) return true;\n"
    "        }\n"
    "    }\n"
    "    return false;\n"
    "}\n"
    "inline float3 edge_guard_color(float3 guarded, float3 b, float2 uv, texture2d<float> prev,\n"
    "    texture2d<float> curr, texture2d<float, access::read> motion,\n"
    "    texture2d<float, access::read> depth, float4 params) {\n"
    "    constexpr sampler bilinear(filter::linear, address::clamp_to_edge);\n"
    "    // A slow foreground silhouette can pick up road pixels even when\n"
    "    // the two rendered colours disagree because the camera is bobbing.\n"
    "    float3 difference = abs(guarded - b);\n"
    "    if (max(max(difference.r, difference.g), difference.b) < 0.025f) return guarded;\n"
    "    int2 size = int2(motion.get_width(), motion.get_height());\n"
    "    int2 p = clamp(int2(uv * float2(size)), int2(0), size - 1);\n"
    "    float2 velocity = motion.read(uint2(p)).xy * params.xy;\n"
    "    float speed = length(velocity);\n"
    "    float z = depth.read(uint2(p)).r;\n"
    "    float nearZ = params.z > 0 ? z : 1.0f - z;\n"
    "    if (!isfinite(speed) || speed >= 8.0f || nearZ <= 0.0f) return guarded;\n"
    "    // Require a depth step and a large velocity jump at the same edge.\n"
    "    // This also works on side views, with either depth convention.\n"
    "    constexpr int2 taps[] = { int2(0,3), int2(0,-3), int2(3,0), int2(-3,0),\n"
    "                              int2(0,8), int2(0,-8), int2(8,0), int2(-8,0) };\n"
    "    float edge = 0;\n"
    "    for (uint i = 0; i < 8; ++i) {\n"
    "        uint2 q = uint2(clamp(p + taps[i], int2(0), size - 1));\n"
    "        float other = depth.read(q).r;\n"
    "        other = params.z > 0 ? other : 1.0f - other;\n"
    "        float2 mv = motion.read(q).xy * params.xy;\n"
    "        float jump = length(mv - velocity);\n"
    "        if (other < nearZ * 0.93f && length(mv) > speed + 6.0f)\n"
    "            edge = max(edge, smoothstep(6.0f, 14.0f, jump));\n"
    "    }\n"
    "    if (edge <= 0) return guarded;\n"
    "    // Reconstruct the foreground halfway along its own motion. Refuse\n"
    "    // the correction where the two reprojected samples do not agree.\n"
    "    float2 delta = velocity * 0.5f / float2(size);\n"
    "    float3 now = curr.sample(bilinear, uv - delta).rgb;\n"
    "    float3 old = prev.sample(bilinear, uv + delta).rgb;\n"
    "    float confidence = 1.0f - smoothstep(0.06f, 0.18f, length(now - old));\n"
    "    float weight = edge * confidence * (1.0f - smoothstep(4.0f, 8.0f, speed));\n"
    "    return mix(guarded, (now + old) * 0.5f, weight);\n"
    "}\n"
    "fragment float4 fg_guard_fragment(V v [[stage_in]], texture2d<float> mid [[texture(0)]],\n"
    "    texture2d<float> prev [[texture(1)]], texture2d<float> curr [[texture(2)]],\n"
    "    constant uint &linear [[buffer(0)]]) {\n"
    "    constexpr sampler bilinear(filter::linear, address::clamp_to_edge);\n"
    "    constexpr sampler point(filter::nearest, address::clamp_to_edge);\n"
    "    float3 m = linear ? mid.sample(bilinear, v.uv).rgb : mid.sample(point, v.uv).rgb;\n"
    "    float3 a = linear ? prev.sample(bilinear, v.uv).rgb : prev.sample(point, v.uv).rgb;\n"
    "    float3 b = linear ? curr.sample(bilinear, v.uv).rgb : curr.sample(point, v.uv).rgb;\n"
    "    return float4(guard_color(m, a, b), 1);\n"
    "}\n"
    "fragment float4 fg_guard_split_fragment(V v [[stage_in]], texture2d<float> mid [[texture(0)]],\n"
    "    texture2d<float> prev [[texture(1)]], texture2d<float> curr [[texture(2)]],\n"
    "    texture2d<float> ui [[texture(3)]], constant uint &linear [[buffer(0)]]) {\n"
    "    constexpr sampler bilinear(filter::linear, address::clamp_to_edge);\n"
    "    constexpr sampler point(filter::nearest, address::clamp_to_edge);\n"
    "    float3 m = linear ? mid.sample(bilinear, v.uv).rgb : mid.sample(point, v.uv).rgb;\n"
    "    bool expand = linear != 0 || mid.get_width() != curr.get_width() || mid.get_height() != curr.get_height();\n"
    "    if (is_ui_pixel(ui, curr, v.uv, expand)) return float4(m, 1);\n"
    "    float3 a = linear ? prev.sample(bilinear, v.uv).rgb : prev.sample(point, v.uv).rgb;\n"
    "    float3 b = linear ? curr.sample(bilinear, v.uv).rgb : curr.sample(point, v.uv).rgb;\n"
    "    return float4(guard_color(m, a, b), 1);\n"
    "}\n"
    "fragment float4 fg_edge_fragment(V v [[stage_in]], texture2d<float> mid [[texture(0)]],\n"
    "    texture2d<float> prev [[texture(1)]], texture2d<float> curr [[texture(2)]],\n"
    "    texture2d<float, access::read> motion [[texture(3)]], texture2d<float, access::read> depth [[texture(4)]],\n"
    "    constant uint &linear [[buffer(0)]], constant float4 &params [[buffer(1)]]) {\n"
    "    constexpr sampler bilinear(filter::linear, address::clamp_to_edge);\n"
    "    constexpr sampler point(filter::nearest, address::clamp_to_edge);\n"
    "    float3 m = linear ? mid.sample(bilinear, v.uv).rgb : mid.sample(point, v.uv).rgb;\n"
    "    float3 a = linear ? prev.sample(bilinear, v.uv).rgb : prev.sample(point, v.uv).rgb;\n"
    "    float3 b = linear ? curr.sample(bilinear, v.uv).rgb : curr.sample(point, v.uv).rgb;\n"
    "    return float4(edge_guard_color(guard_color(m, a, b), b, v.uv, prev, curr, motion, depth, params), 1);\n"
    "}\n"
    "fragment float4 fg_edge_split_fragment(V v [[stage_in]], texture2d<float> mid [[texture(0)]],\n"
    "    texture2d<float> prev [[texture(1)]], texture2d<float> curr [[texture(2)]],\n"
    "    texture2d<float, access::read> motion [[texture(3)]], texture2d<float, access::read> depth [[texture(4)]],\n"
    "    texture2d<float> ui [[texture(5)]], constant uint &linear [[buffer(0)]], constant float4 &params [[buffer(1)]]) {\n"
    "    constexpr sampler bilinear(filter::linear, address::clamp_to_edge);\n"
    "    constexpr sampler point(filter::nearest, address::clamp_to_edge);\n"
    "    float3 m = linear ? mid.sample(bilinear, v.uv).rgb : mid.sample(point, v.uv).rgb;\n"
    "    bool expand = linear != 0 || mid.get_width() != curr.get_width() || mid.get_height() != curr.get_height();\n"
    "    if (is_ui_pixel(ui, curr, v.uv, expand)) return float4(m, 1);\n"
    "    float3 a = linear ? prev.sample(bilinear, v.uv).rgb : prev.sample(point, v.uv).rgb;\n"
    "    float3 b = linear ? curr.sample(bilinear, v.uv).rgb : curr.sample(point, v.uv).rgb;\n"
    "    return float4(edge_guard_color(guard_color(m, a, b), b, v.uv, prev, curr, motion, depth, params), 1);\n"
    "}\n"
    "fragment float4 overlay_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv * float2(size)), size - 1);\n"
    "    float4 c = plane.read(at);\n"
    "    if (c.a <= 0.0f) discard_fragment();\n"
    "    return float4(out_colour(c.rgb), c.a);\n"
    "}\n"
    "struct FpsHud {\n"
    "    float4 rect;\n"
    "    float4 inv_target;\n"
    "};\n"
    "vertex V fps_hud_vertex(uint id [[vertex_id]], constant FpsHud &h [[buffer(0)]]) {\n"
    "    const float2 c[6] = { float2(0,0), float2(1,0), float2(0,1), float2(1,0), float2(1,1), float2(0,1) };\n"
    "    float2 k = c[id];\n"
    "    float2 px = h.rect.xy + k * h.rect.zw;\n"
    "    float2 ndc = float2(px.x * h.inv_target.x * 2.0 - 1.0, 1.0 - px.y * h.inv_target.y * 2.0);\n"
    "    V o; o.position = float4(ndc, 0.0, 1.0); o.uv = k * h.rect.zw; return o;\n"
    "}\n"
    "fragment float4 fps_hud_fragment(V v [[stage_in]], texture2d<float> hud_tex [[texture(0)]]) {\n"
    "    uint2 size = uint2(hud_tex.get_width(), hud_tex.get_height());\n"
    "    uint2 at = min(uint2(v.uv), size - 1);\n"
    "    float4 c = hud_tex.read(at);\n"
    "    if (c.a <= 0.001f) discard_fragment();\n"
    "    float3 rgb = c.rgb / c.a;\n"
    "    return float4(out_colour(rgb), c.a);\n"
    "}\n"
    // A panel of the layer's own (entry 18): its texels as they are, one to a pixel of the drawable.
    "fragment float4 panel_fragment(V v [[stage_in]], texture2d<float> plane [[texture(0)]]) {\n"
    "    uint2 size = uint2(plane.get_width(), plane.get_height());\n"
    "    uint2 at = min(uint2(v.uv), size - 1);\n"
    "    return float4(out_colour(plane.read(at).rgb), 1);\n"
    "}\n";

// What the environment asks for; F9 or the F10 settings menu changes `fps_overlay_on` while the title runs.
static int fps_overlay_env(void)
{
    return hayt_env_unless_off("HAYT_METAL_FPS_OVERLAY");
}
static _Atomic int fps_overlay_on = -1;
static int fps_overlay_enabled(void)
{
    int cur = atomic_load_explicit(&fps_overlay_on, memory_order_relaxed);
    if (cur < 0) {
        cur = fps_overlay_env();
        atomic_store_explicit(&fps_overlay_on, cur, memory_order_relaxed);
    }
    return cur;
}
static void fps_overlay_set(int on)
{
    atomic_store_explicit(&fps_overlay_on, on ? 1 : 0, memory_order_relaxed);
}
static void fps_overlay_toggle_hotkey(void)
{
    int next = !fps_overlay_enabled();
    fps_overlay_set(next);
    fprintf(stderr, "hayt_metal: FPS HUD %s (F9)\n", next ? "shown" : "hidden");
}

// The pipeline queue as the PE side last told it (each present): pipelines queued and not made yet, and made so far.
static _Atomic u64 hud_pipes_left, hud_pipes_done;

// macOS thermal pressure level (0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping;
// from heavy on macOS lowers GPU clocks). Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
static const char *hud_thermal_name(int level)
{
    switch (level) {
    case 0: return "nominal";
    case 1: return "moderate";
    case 2: return "heavy";
    case 3: return "trapping";
    case 4: return "sleeping";
    default: return "unknown";
    }
}

static int hud_read_thermal_level(void)
{
    static int thermal_token = -1;
    if (thermal_token == -1) {
        if (notify_register_check("com.apple.system.thermalpressurelevel", &thermal_token) != NOTIFY_STATUS_OK)
            thermal_token = -2;
    }
    uint64_t level = 0;
    if (thermal_token >= 0 && notify_get_state(thermal_token, &level) == NOTIFY_STATUS_OK)
        return (int)level;
    return (int)[NSProcessInfo processInfo].thermalState;
}

enum hud_fg_kind {
    HUD_FG_NONE = 0,
    HUD_FG_METALFX = 1,
    HUD_FG_REDSTONE = 2,
};

enum hud_upscale_style {
    HUD_UPSCALE_STYLE_NONE = 0,
    HUD_UPSCALE_STYLE_FSR4 = 1,
    HUD_UPSCALE_STYLE_MFX = 2,
    HUD_UPSCALE_STYLE_NEUTRAL = 3,
};

struct hud_state {
    char fps_str[16];
    char ms_str[16];
    char real_fps_str[16];
    char cpu_str[16];
    char ram_str[16];
    char runtime_str[16];
    char snap_badge_str[24];
    char upscale_str[20];
    char res_str[36];
    char pipe_left_str[40];
    char pipe_right_str[32];
    int fg_active;
    int fg_armed;
    int fg_kind;       // enum hud_fg_kind
    int fg_rs_mult;    // Redstone multiplier (2, 3, or 4)
    int fg_building;   // 1 while Redstone compiles its neural graph in the background
    int hdr_state;     // 0 SDR/hidden, 1 HDR10 layer on SDR frame, 2 HDR10 PQ active
    int upscale_style; // enum hud_upscale_style
    int upscale_idle;  // 1 when last upscaler has not run recently (menu / paused)
    int fps_tier;      // 0 good (>=28), 1 warn (20..28), 2 bad (<20)
    int thermal_level; // -1 unavailable, 0..4 macOS thermal pressure
    int compiling;
    int bar_permille;  // 0..1000
    int scale_half;    // backing scale quantized to 0.5x steps (2 => 1.0x, 4 => 2.0x)
};

static void hud_rounded_rect_path(CGContextRef ctx, CGRect r, CGFloat rad)
{
    CGFloat max_r = 0.5 * fmin(r.size.width, r.size.height);
    if (rad > max_r) rad = max_r;
    CGFloat x0 = CGRectGetMinX(r), x1 = CGRectGetMaxX(r);
    CGFloat y0 = CGRectGetMinY(r), y1 = CGRectGetMaxY(r);
    CGContextBeginPath(ctx);
    CGContextMoveToPoint(ctx, x0 + rad, y0);
    CGContextAddArcToPoint(ctx, x1, y0, x1, y0 + rad, rad);
    CGContextAddArcToPoint(ctx, x1, y1, x1 - rad, y1, rad);
    CGContextAddArcToPoint(ctx, x0, y1, x0, y1 - rad, rad);
    CGContextAddArcToPoint(ctx, x0, y0, x0 + rad, y0, rad);
    CGContextClosePath(ctx);
}

static CTFontRef hud_make_font(CGFloat size, int weight_kind, int tabular)
{
    // weight_kind: 0 regular, 1 medium, 2 semibold, 3 bold
    CTFontUIFontType ui_type = weight_kind >= 3 ? kCTFontUIFontEmphasizedSystem : kCTFontUIFontSystem;
    CTFontRef base = CTFontCreateUIFontForLanguage(ui_type, size, NULL);
    if (!base) base = CTFontCreateWithName(CFSTR("HelveticaNeue"), size, NULL);
    if (!tabular && weight_kind != 1 && weight_kind != 2) return base;

    CFMutableDictionaryRef attrs = CFDictionaryCreateMutable(
        NULL, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    if (weight_kind == 1 || weight_kind == 2) {
        double wval = weight_kind == 1 ? 0.23 : 0.30;
        CFNumberRef wnum = CFNumberCreate(NULL, kCFNumberDoubleType, &wval);
        CFMutableDictionaryRef traits = CFDictionaryCreateMutable(
            NULL, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFDictionarySetValue(traits, kCTFontWeightTrait, wnum);
        CFDictionarySetValue(attrs, kCTFontTraitsAttribute, traits);
        CFRelease(wnum);
        CFRelease(traits);
    }
    if (tabular) {
        int ftype = kNumberSpacingType;
        int fsel = kMonospacedNumbersSelector;
        CFNumberRef nt = CFNumberCreate(NULL, kCFNumberIntType, &ftype);
        CFNumberRef ns = CFNumberCreate(NULL, kCFNumberIntType, &fsel);
        CFMutableDictionaryRef fdict = CFDictionaryCreateMutable(
            NULL, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFDictionarySetValue(fdict, kCTFontFeatureTypeIdentifierKey, nt);
        CFDictionarySetValue(fdict, kCTFontFeatureSelectorIdentifierKey, ns);
        const void *arr_vals[1] = { fdict };
        CFArrayRef farr = CFArrayCreate(NULL, arr_vals, 1, &kCFTypeArrayCallBacks);
        CFDictionarySetValue(attrs, kCTFontFeatureSettingsAttribute, farr);
        CFRelease(nt);
        CFRelease(ns);
        CFRelease(fdict);
        CFRelease(farr);
    }
    CTFontDescriptorRef desc = CTFontDescriptorCreateWithAttributes(attrs);
    CTFontRef out = CTFontCreateCopyWithAttributes(base, size, NULL, desc);
    CFRelease(desc);
    CFRelease(attrs);
    CFRelease(base);
    return out;
}

static CTLineRef hud_make_line(const char *utf8, CTFontRef font, CGFloat r, CGFloat g, CGFloat b, CGFloat a, CGColorSpaceRef cs)
{
    CGFloat comps[4] = { r, g, b, a };
    CGColorRef col = CGColorCreate(cs, comps);
    CFStringRef str = CFStringCreateWithCString(NULL, utf8, kCFStringEncodingUTF8);
    if (!str) { CGColorRelease(col); return NULL; }
    const void *keys[2] = { kCTFontAttributeName, kCTForegroundColorAttributeName };
    const void *vals[2] = { font, col };
    CFDictionaryRef attrs = CFDictionaryCreate(NULL, keys, vals, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFAttributedStringRef astr = CFAttributedStringCreate(NULL, str, attrs);
    CTLineRef line = CTLineCreateWithAttributedString(astr);
    CFRelease(astr);
    CFRelease(attrs);
    CFRelease(str);
    CGColorRelease(col);
    return line;
}

static CGFloat hud_line_width(CTLineRef line)
{
    if (!line) return 0.0;
    return (CGFloat)CTLineGetTypographicBounds(line, NULL, NULL, NULL);
}

static void hud_draw_line(CGContextRef ctx, CTLineRef line, CGFloat x, CGFloat y_top_baseline, CGFloat h_pt)
{
    if (!line) return;
    CGContextSetTextMatrix(ctx, CGAffineTransformIdentity);
    CGContextSetTextPosition(ctx, x, h_pt - y_top_baseline);
    CTLineDraw(line, ctx);
}

// Formats Row 1's primary FPS, presented frame interval (ms), and optional muted
// base-FPS sublabel when frame generation is active.
static void hud_format_primary_metrics(
    char *fps_out, size_t fps_sz,
    char *ms_out, size_t ms_sz,
    char *real_out, size_t real_sz,
    double real_fps, double shown_fps)
{
    real_out[0] = '\0';
    if (real_fps < 0.0) {
        snprintf(fps_out, fps_sz, "--.-");
        snprintf(ms_out, ms_sz, "--.-");
        return;
    }
    double rf = real_fps > 999.9 ? 999.9 : real_fps;
    if (shown_fps >= 0.0) {
        double sf = shown_fps > 999.9 ? 999.9 : shown_fps;
        double sms = sf > 0.01 ? (1000.0 / sf) : 999.9;
        if (sms > 999.9) sms = 999.9;
        double rf_cap = rf > 999.0 ? 999.0 : rf;
        snprintf(fps_out, fps_sz, "%.1f", sf);
        snprintf(ms_out, ms_sz, "%.1f", sms);
        snprintf(real_out, real_sz, "(%.0f real)", rf_cap);
    } else {
        double rms = rf > 0.01 ? (1000.0 / rf) : 999.9;
        if (rms > 999.9) rms = 999.9;
        snprintf(fps_out, fps_sz, "%.1f", rf);
        snprintf(ms_out, ms_sz, "%.1f", rms);
    }
}

// Plain-language shader-caching row for the in-game FPS HUD.
// Only appends a rough ETA on large batches (>= 50 queued) once a stable rate exists.
static void hud_format_compiling_row(
    char *left, size_t left_sz,
    char *right, size_t right_sz,
    uint64_t pipes_left, double rate)
{
    if (pipes_left == 0) {
        snprintf(left, left_sz, "Caching shaders · done");
        snprintf(right, right_sz, "Saved");
        return;
    }
    snprintf(left, left_sz, "Caching shaders · %llu left", (unsigned long long)pipes_left);
    if (pipes_left >= 50 && rate > 0.01) {
        uint64_t s = (uint64_t)((double)pipes_left / rate);
        if (s < 1) s = 1;
        char eta[16];
        if (s >= 3600) {
            snprintf(eta, sizeof(eta), "%llu:%02llu:%02llu",
                     (unsigned long long)(s / 3600),
                     (unsigned long long)((s / 60) % 60),
                     (unsigned long long)(s % 60));
        } else {
            snprintf(eta, sizeof(eta), "%llu:%02llu",
                     (unsigned long long)(s / 60),
                     (unsigned long long)(s % 60));
        }
        snprintf(right, right_sz, "Temp FPS dip · ~%s", eta);
    } else {
        snprintf(right, right_sz, "Temp FPS dip");
    }
}

// Formats the resolution badge (e.g. "1600×900 → 2560×1440", or "2560×1440" when 1:1 native).
static void hud_format_resolution(
    char *out, size_t out_sz,
    uint32_t in_w, uint32_t in_h,
    uint32_t out_w, uint32_t out_h)
{
    if (!out || out_sz == 0) return;
    out[0] = '\0';
    if (in_w == 0 || in_h == 0) {
        if (out_w > 0 && out_h > 0) snprintf(out, out_sz, "%u\xc3\x97%u", out_w, out_h);
        return;
    }
    if (out_w == 0 || out_h == 0 || (in_w == out_w && in_h == out_h)) {
        snprintf(out, out_sz, "%u\xc3\x97%u", in_w, in_h);
        return;
    }
    snprintf(out, out_sz, "%u\xc3\x97%u \xe2\x86\x92 %u\xc3\x97%u", in_w, in_h, out_w, out_h);
}

// Hides the default Mast badge to keep Row 2 compact; shows CROSSARCH / FEX on Wine.
static const char *hud_runtime_badge_for_env(int mast_host, const char *mast_env, const char *tr, const char *pfx)
{
    if (mast_host) return "";
    if (mast_env && strcmp(mast_env, "1") == 0) return "";
    if (tr && *tr) {
        if (strcasecmp(tr, "mast") == 0 || strcasecmp(tr, "arm64-mast") == 0) return "";
        if (strcasecmp(tr, "fex") == 0 || strcasecmp(tr, "arm64-fex") == 0) return "FEX";
        if (strcasecmp(tr, "crossarch") == 0 || strcasecmp(tr, "arm64-crossarch") == 0 || strcasecmp(tr, "arm64") == 0)
            return "CROSSARCH";
    }
    if (pfx && *pfx) {
        if (strstr(pfx, "crossarch")) return "CROSSARCH";
        if (strstr(pfx, "arm64-play")) return "FEX";
    }
    return "CROSSARCH";
}

// Rasterize the modern dark-glass Retina FPS/Heat/ms HUD pill into premultiplied BGRA8 pixels.
// Pure C/CoreGraphics/CoreText: zero AppKit window or main-thread requirements.
static int hud_rasterize_bgra(const struct hud_state *st, uint8_t **out_pixels, uint32_t *out_w, uint32_t *out_h)
{
    static CTFontRef f_fps = NULL, f_ms = NULL, f_label = NULL, f_val = NULL, f_badge = NULL, f_res = NULL, f_hint = NULL, f_pipe = NULL;
    static CGColorSpaceRef cs_srgb = NULL;
    if (!cs_srgb) {
        cs_srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        f_fps = hud_make_font(15.0, 3, 1);
        f_ms = hud_make_font(12.5, 2, 1);
        f_label = hud_make_font(9.5, 1, 0);
        f_val = hud_make_font(10.5, 2, 1);
        f_badge = hud_make_font(8.5, 3, 0);
        f_res = hud_make_font(8.5, 2, 1);
        f_hint = hud_make_font(9.0, 1, 0);
        f_pipe = hud_make_font(9.5, 1, 1);
    }

    const CGFloat pad_x = 12.0;
    const CGFloat h_pt = st->compiling ? 80.0 : 50.0;
    const CGFloat sc = st->scale_half >= 2 ? (CGFloat)st->scale_half * 0.5 : 2.0;

    // Build all text lines first so the pill fits its exact typographic width cleanly.
    const char *fg_badge_txt = "FG";
    CGFloat fg_tr = 0.03, fg_tg = 0.07, fg_tb = 0.11, fg_ta = 1.0;
    CGFloat fg_fr = 0.22, fg_fg = 0.78, fg_fb = 0.98, fg_fa = 0.96;
    if (st->fg_kind == HUD_FG_REDSTONE) {
        int rs_mult = st->fg_rs_mult;
        fg_badge_txt = rs_mult == 4 ? "REDSTONE 4x" : (rs_mult == 3 ? "REDSTONE 3x" : "REDSTONE");
        fg_tr = 0.99; fg_tg = 0.99; fg_tb = 1.00; fg_ta = 1.0;
        fg_fr = 0.90; fg_fg = 0.24; fg_fb = 0.22; fg_fa = 0.96;
    } else if (st->fg_kind == HUD_FG_METALFX) {
        fg_badge_txt = "MFX FG";
    }
    CTLineRef l_fg_badge = st->fg_active ? hud_make_line(fg_badge_txt, f_badge, fg_tr, fg_tg, fg_tb, fg_ta, cs_srgb) : NULL;
    CGFloat fps_r = 0.96, fps_g = 0.98, fps_b = 1.0;
    if (!st->fg_active) {
        if (st->fps_tier == 0) { fps_r = 0.30; fps_g = 0.91; fps_b = 0.54; }
        else if (st->fps_tier == 1) { fps_r = 1.00; fps_g = 0.82; fps_b = 0.28; }
        else { fps_r = 1.00; fps_g = 0.38; fps_b = 0.36; }
    }
    CTLineRef l_fps = hud_make_line(st->fps_str, f_fps, fps_r, fps_g, fps_b, 0.99, cs_srgb);
    CTLineRef l_fps_u = hud_make_line("FPS", f_label, 1.0, 1.0, 1.0, 0.48, cs_srgb);
    CTLineRef l_ms = hud_make_line(st->ms_str, f_ms, 0.94, 0.96, 0.98, 0.96, cs_srgb);
    CTLineRef l_ms_u = hud_make_line("ms", f_label, 1.0, 1.0, 1.0, 0.48, cs_srgb);
    CTLineRef l_real = (st->fg_active && st->real_fps_str[0])
        ? hud_make_line(st->real_fps_str, f_pipe, 1.0, 1.0, 1.0, 0.56, cs_srgb) : NULL;
    const char *fg_idle_txt = "FG idle";
    CGFloat fi_tr = 0.55, fi_tg = 0.82, fi_tb = 0.96, fi_ta = 0.72;
    CGFloat fi_fr = 0.22, fi_fg = 0.78, fi_fb = 0.98, fi_fa = 0.12;
    CGFloat fi_sr = 0.35, fi_sg = 0.80, fi_sb = 0.98, fi_sa = 0.32;
    if (st->fg_kind == HUD_FG_REDSTONE) {
        fg_idle_txt = st->fg_building ? "REDSTONE init" : "REDSTONE idle";
        fi_tr = 1.00; fi_tg = 0.68; fi_tb = 0.60; fi_ta = 0.92;
        fi_fr = 0.92; fi_fg = 0.28; fi_fb = 0.24; fi_fa = 0.16;
        fi_sr = 0.98; fi_sg = 0.42; fi_sb = 0.34; fi_sa = 0.44;
    } else if (st->fg_kind == HUD_FG_METALFX) {
        fg_idle_txt = "MFX FG idle";
        fi_ta = 0.82;
        fi_sa = 0.34;
    }
    CTLineRef l_fg_idle = (!st->fg_active && st->fg_armed)
        ? hud_make_line(fg_idle_txt, f_badge, fi_tr, fi_tg, fi_tb, fi_ta, cs_srgb) : NULL;
    CTLineRef l_f9 = hud_make_line("F9", f_badge, 1.0, 1.0, 1.0, 0.72, cs_srgb);
    CTLineRef l_hide = hud_make_line("Hide", f_hint, 1.0, 1.0, 1.0, 0.48, cs_srgb);

    CTLineRef l_cpu_k = hud_make_line("CPU", f_label, 1.0, 1.0, 1.0, 0.44, cs_srgb);
    CTLineRef l_cpu_v = hud_make_line(st->cpu_str, f_val, 0.92, 0.94, 0.97, 0.94, cs_srgb);
    CTLineRef l_ram_k = hud_make_line("RAM", f_label, 1.0, 1.0, 1.0, 0.44, cs_srgb);
    CTLineRef l_ram_v = hud_make_line(st->ram_str, f_val, 0.92, 0.94, 0.97, 0.94, cs_srgb);
    CTLineRef l_heat_k = st->thermal_level >= 0 ? hud_make_line("HEAT", f_label, 1.0, 1.0, 1.0, 0.44, cs_srgb) : NULL;
    char tbuf[8];
    snprintf(tbuf, sizeof(tbuf), "%d", st->thermal_level > 9 ? 9 : (st->thermal_level < 0 ? 0 : st->thermal_level));
    CTLineRef l_heat_v = st->thermal_level >= 0 ? hud_make_line(tbuf, f_val, 0.92, 0.94, 0.97, 0.94, cs_srgb) : NULL;

    CGFloat up_r = 0.86, up_g = 0.89, up_b = 0.94, up_a = 0.86;
    CGFloat up_fr = 1.00, up_fg = 1.00, up_fb = 1.00, up_fa = 0.08;
    CGFloat up_sr = 1.00, up_sg = 1.00, up_sb = 1.00, up_sa = 0.24;
    if (st->upscale_style == HUD_UPSCALE_STYLE_FSR4) {
        up_r = 1.00; up_g = 0.78; up_b = 0.44; up_a = 0.96;
        up_fr = 0.98; up_fg = 0.56; up_fb = 0.16; up_fa = 0.16;
        up_sr = 1.00; up_sg = 0.64; up_sb = 0.24; up_sa = 0.42;
    } else if (st->upscale_style == HUD_UPSCALE_STYLE_MFX) {
        up_r = 0.78; up_g = 0.84; up_b = 1.00; up_a = 0.96;
        up_fr = 0.42; up_fg = 0.56; up_fb = 1.00; up_fa = 0.16;
        up_sr = 0.54; up_sg = 0.66; up_sb = 1.00; up_sa = 0.40;
    }
    if (st->upscale_idle) {
        up_a *= 0.62;
        up_fa *= 0.55;
        up_sa *= 0.65;
    }
    CTLineRef l_upscale = st->upscale_str[0]
        ? hud_make_line(st->upscale_str, f_badge, up_r, up_g, up_b, up_a, cs_srgb) : NULL;

    CGFloat res_r = 0.88, res_g = 0.91, res_b = 0.96, res_a = 0.92;
    CGFloat res_fr = 1.00, res_fg = 1.00, res_fb = 1.00, res_fa = 0.08;
    CGFloat res_sr = 1.00, res_sg = 1.00, res_sb = 1.00, res_sa = 0.22;
    if (st->upscale_idle) {
        res_a *= 0.62;
        res_fa *= 0.55;
        res_sa *= 0.65;
    }
    CTLineRef l_res = st->res_str[0]
        ? hud_make_line(st->res_str, f_res, res_r, res_g, res_b, res_a, cs_srgb) : NULL;

    CGFloat rt_r = 0.88, rt_g = 0.91, rt_b = 0.95, rt_a = 0.90;
    CGFloat rt_fr = 1.00, rt_fg = 1.00, rt_fb = 1.00, rt_fa = 0.10;
    CGFloat rt_sr = 1.00, rt_sg = 1.00, rt_sb = 1.00, rt_sa = 0.26;
    if (strcmp(st->runtime_str, "MAST") == 0) {
        rt_r = 0.48; rt_g = 0.96; rt_b = 0.78; rt_a = 0.96;
        rt_fr = 0.18; rt_fg = 0.85; rt_fb = 0.62; rt_fa = 0.16;
        rt_sr = 0.24; rt_sg = 0.88; rt_sb = 0.66; rt_sa = 0.42;
    } else if (strcmp(st->runtime_str, "CROSSARCH") == 0) {
        rt_r = 0.74; rt_g = 0.88; rt_b = 1.00; rt_a = 0.94;
        rt_fr = 0.36; rt_fg = 0.68; rt_fb = 1.00; rt_fa = 0.14;
        rt_sr = 0.46; rt_sg = 0.74; rt_sb = 1.00; rt_sa = 0.36;
    }
    CTLineRef l_runtime = st->runtime_str[0]
        ? hud_make_line(st->runtime_str, f_badge, rt_r, rt_g, rt_b, rt_a, cs_srgb) : NULL;
    CTLineRef l_snap = st->snap_badge_str[0]
        ? hud_make_line(st->snap_badge_str, f_badge, 0.34, 0.96, 0.62, 0.98, cs_srgb) : NULL;

    CGFloat hdr_r = 1.00, hdr_g = 0.88, hdr_b = 0.42, hdr_a = 0.98;
    CGFloat hdr_fr = 0.98, hdr_fg = 0.78, hdr_fb = 0.22, hdr_fa = 0.18;
    CGFloat hdr_sr = 1.00, hdr_sg = 0.84, hdr_sb = 0.34, hdr_sa = 0.48;
    if (st->hdr_state == 1) {
        hdr_a *= 0.62;
        hdr_fa *= 0.55;
        hdr_sa *= 0.65;
    }
    CTLineRef l_hdr = st->hdr_state > 0
        ? hud_make_line("HDR", f_badge, hdr_r, hdr_g, hdr_b, hdr_a, cs_srgb) : NULL;

    CTLineRef l_pipe_l = st->compiling ? hud_make_line(st->pipe_left_str, f_pipe, 1.0, 0.80, 0.30, 0.96, cs_srgb) : NULL;
    int pipe_saved = st->compiling && strcmp(st->pipe_right_str, "Saved") == 0;
    CTLineRef l_pipe_r = st->compiling
        ? (pipe_saved
            ? hud_make_line(st->pipe_right_str, f_pipe, 0.30, 0.91, 0.54, 0.96, cs_srgb)
            : hud_make_line(st->pipe_right_str, f_pipe, 1.00, 0.42, 0.38, 0.98, cs_srgb))
        : NULL;

    CGFloat w_fg_badge = l_fg_badge ? (hud_line_width(l_fg_badge) + 10.0) : 0.0;
    CGFloat w_fg_idle = l_fg_idle ? (hud_line_width(l_fg_idle) + 10.0) : 0.0;
    CGFloat w_f9_cap = hud_line_width(l_f9) + 9.0;
    CGFloat w_hint = w_f9_cap + 4.0 + hud_line_width(l_hide);
    CGFloat w_hdr_badge = l_hdr ? (hud_line_width(l_hdr) + 10.0) : 0.0;
    CGFloat w_up_badge = l_upscale ? (hud_line_width(l_upscale) + 10.0) : 0.0;
    CGFloat w_res_badge = l_res ? (hud_line_width(l_res) + 10.0) : 0.0;
    CGFloat w_rt_badge = l_runtime ? (hud_line_width(l_runtime) + 10.0) : 0.0;
    CGFloat w_snap_badge = l_snap ? (hud_line_width(l_snap) + 10.0) : 0.0;

    CGFloat w_fg_slot = l_fg_badge ? (w_fg_badge + 6.0) : (l_fg_idle ? (w_fg_idle + 6.0) : 0.0);
    CGFloat row1_left = w_fg_slot
                      + hud_line_width(l_fps) + 3.0 + hud_line_width(l_fps_u)
                      + 9.0 + 1.0 + 9.0
                      + hud_line_width(l_ms) + 2.5 + hud_line_width(l_ms_u)
                      + (l_real ? (7.0 + hud_line_width(l_real)) : 0.0);
    CGFloat row1_w = row1_left + 16.0 + w_hint;

    CGFloat row2_w = hud_line_width(l_cpu_k) + 3.5 + hud_line_width(l_cpu_v)
                   + 14.0
                   + hud_line_width(l_ram_k) + 3.5 + hud_line_width(l_ram_v);
    if (l_heat_k) {
        row2_w += 14.0 + hud_line_width(l_heat_k) + 4.5 + 5.5 + 3.5 + hud_line_width(l_heat_v);
    }
    CGFloat badges_w = 0.0;
    if (l_hdr) badges_w += w_hdr_badge;
    if (l_upscale) badges_w += (badges_w > 0.0 ? 5.0 : 0.0) + w_up_badge;
    if (l_res) badges_w += (badges_w > 0.0 ? 5.0 : 0.0) + w_res_badge;
    if (l_runtime) badges_w += (badges_w > 0.0 ? 5.0 : 0.0) + w_rt_badge;
    if (l_snap) badges_w += (badges_w > 0.0 ? 5.0 : 0.0) + w_snap_badge;
    if (badges_w > 0.0) {
        row2_w += 14.0 + badges_w;
    }

    CGFloat row3_w = st->compiling ? (hud_line_width(l_pipe_l) + 16.0 + hud_line_width(l_pipe_r)) : 0.0;
    CGFloat content_w = fmax(row1_w, fmax(row2_w, row3_w));
    CGFloat w_pt = ceil(content_w + pad_x * 2.0);
    if (w_pt < 220.0) w_pt = 220.0;

    uint32_t w_px = (uint32_t)ceil(w_pt * sc);
    uint32_t h_px = (uint32_t)ceil(h_pt * sc);
    size_t stride = (size_t)w_px * 4u;
    uint8_t *pixels = (uint8_t *)calloc((size_t)h_px, stride);
    if (!pixels) {
        if (l_fg_badge) CFRelease(l_fg_badge);
        if (l_fps) CFRelease(l_fps);
        if (l_fps_u) CFRelease(l_fps_u);
        if (l_ms) CFRelease(l_ms);
        if (l_ms_u) CFRelease(l_ms_u);
        if (l_real) CFRelease(l_real);
        if (l_fg_idle) CFRelease(l_fg_idle);
        if (l_f9) CFRelease(l_f9);
        if (l_hide) CFRelease(l_hide);
        if (l_cpu_k) CFRelease(l_cpu_k);
        if (l_cpu_v) CFRelease(l_cpu_v);
        if (l_ram_k) CFRelease(l_ram_k);
        if (l_ram_v) CFRelease(l_ram_v);
        if (l_heat_k) CFRelease(l_heat_k);
        if (l_heat_v) CFRelease(l_heat_v);
        if (l_upscale) CFRelease(l_upscale);
        if (l_res) CFRelease(l_res);
        if (l_runtime) CFRelease(l_runtime);
        if (l_hdr) CFRelease(l_hdr);
        if (l_snap) CFRelease(l_snap);
        if (l_pipe_l) CFRelease(l_pipe_l);
        if (l_pipe_r) CFRelease(l_pipe_r);
        return 0;
    }

    CGContextRef ctx = CGBitmapContextCreate(
        pixels, w_px, h_px, 8, stride, cs_srgb,
        (CGBitmapInfo)kCGImageAlphaPremultipliedFirst | (CGBitmapInfo)kCGBitmapByteOrder32Little);
    if (!ctx) {
        free(pixels);
        if (l_fg_badge) CFRelease(l_fg_badge);
        if (l_fps) CFRelease(l_fps);
        if (l_fps_u) CFRelease(l_fps_u);
        if (l_ms) CFRelease(l_ms);
        if (l_ms_u) CFRelease(l_ms_u);
        if (l_real) CFRelease(l_real);
        if (l_fg_idle) CFRelease(l_fg_idle);
        if (l_f9) CFRelease(l_f9);
        if (l_hide) CFRelease(l_hide);
        if (l_cpu_k) CFRelease(l_cpu_k);
        if (l_cpu_v) CFRelease(l_cpu_v);
        if (l_ram_k) CFRelease(l_ram_k);
        if (l_ram_v) CFRelease(l_ram_v);
        if (l_heat_k) CFRelease(l_heat_k);
        if (l_heat_v) CFRelease(l_heat_v);
        if (l_upscale) CFRelease(l_upscale);
        if (l_res) CFRelease(l_res);
        if (l_runtime) CFRelease(l_runtime);
        if (l_hdr) CFRelease(l_hdr);
        if (l_snap) CFRelease(l_snap);
        if (l_pipe_l) CFRelease(l_pipe_l);
        if (l_pipe_r) CFRelease(l_pipe_r);
        return 0;
    }
    CGContextSetShouldAntialias(ctx, true);
    CGContextSetAllowsAntialiasing(ctx, true);
    CGContextSetShouldSmoothFonts(ctx, false);
    CGContextScaleCTM(ctx, sc, sc);

    // Background dark-glass rounded pill with subtle vertical gradient and crisp inner border.
    CGFloat inset = 0.5 / sc;
    CGRect pill = CGRectMake(inset, inset, w_pt - inset * 2.0, h_pt - inset * 2.0);
    CGContextSaveGState(ctx);
    hud_rounded_rect_path(ctx, pill, 9.0);
    CGContextClip(ctx);
    CGFloat g_comps[8] = {
        0.055, 0.071, 0.102, 0.84, // top
        0.035, 0.047, 0.071, 0.78, // bottom
    };
    CGFloat g_locs[2] = { 0.0, 1.0 };
    CGGradientRef grad = CGGradientCreateWithColorComponents(cs_srgb, g_comps, g_locs, 2);
    CGContextDrawLinearGradient(ctx, grad, CGPointMake(0, h_pt), CGPointMake(0, 0), 0);
    CGGradientRelease(grad);
    // Subtle top specular highlight hairline.
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 0.08);
    CGContextFillRect(ctx, CGRectMake(8.0, h_pt - 1.0 / sc - 0.5, w_pt - 16.0, 1.0 / sc));
    CGContextRestoreGState(ctx);

    hud_rounded_rect_path(ctx, pill, 9.0);
    CGContextSetRGBStrokeColor(ctx, 1.0, 1.0, 1.0, 0.16);
    CGContextSetLineWidth(ctx, 1.0 / sc);
    CGContextStrokePath(ctx);

    // Row 1: Primary FPS | ms (+ FG badge or idle tag) and right-aligned F9 Hide hint.
    CGFloat x = pad_x;
    const CGFloat r1_base = 22.5;
    if (l_fg_badge) {
        CGRect br = CGRectMake(x, h_pt - 10.0 - 14.5, w_fg_badge, 14.5);
        hud_rounded_rect_path(ctx, br, 4.0);
        CGContextSetRGBFillColor(ctx, fg_fr, fg_fg, fg_fb, fg_fa);
        CGContextFillPath(ctx);
        hud_draw_line(ctx, l_fg_badge, x + 5.0, r1_base - 2.0, h_pt);
        x += w_fg_badge + 6.0;
    } else if (l_fg_idle) {
        CGRect ir = CGRectMake(x, h_pt - 10.0 - 14.5, w_fg_idle, 14.5);
        hud_rounded_rect_path(ctx, ir, 4.0);
        CGContextSetRGBFillColor(ctx, fi_fr, fi_fg, fi_fb, fi_fa);
        CGContextFillPath(ctx);
        hud_rounded_rect_path(ctx, ir, 4.0);
        CGContextSetRGBStrokeColor(ctx, fi_sr, fi_sg, fi_sb, fi_sa);
        CGContextSetLineWidth(ctx, 1.0 / sc);
        CGContextStrokePath(ctx);
        hud_draw_line(ctx, l_fg_idle, x + 5.0, r1_base - 2.0, h_pt);
        x += w_fg_idle + 6.0;
    }
    hud_draw_line(ctx, l_fps, x, r1_base, h_pt);
    x += hud_line_width(l_fps) + 3.0;
    hud_draw_line(ctx, l_fps_u, x, r1_base - 0.5, h_pt);
    x += hud_line_width(l_fps_u) + 9.0;

    // Vertical hairline separator.
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 0.18);
    CGContextFillRect(ctx, CGRectMake(x, h_pt - 11.0 - 12.0, 1.0 / sc, 12.0));
    x += 1.0 + 9.0;

    hud_draw_line(ctx, l_ms, x, r1_base - 0.5, h_pt);
    x += hud_line_width(l_ms) + 2.5;
    hud_draw_line(ctx, l_ms_u, x, r1_base - 0.5, h_pt);
    x += hud_line_width(l_ms_u);
    if (l_real) {
        x += 7.0;
        hud_draw_line(ctx, l_real, x, r1_base - 0.5, h_pt);
    }

    // Right-aligned F9 Hide hint.
    CGFloat hx = w_pt - pad_x - w_hint;
    CGRect kr = CGRectMake(hx, h_pt - 10.5 - 13.5, w_f9_cap, 13.5);
    hud_rounded_rect_path(ctx, kr, 3.5);
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 0.08);
    CGContextFillPath(ctx);
    hud_rounded_rect_path(ctx, kr, 3.5);
    CGContextSetRGBStrokeColor(ctx, 1.0, 1.0, 1.0, 0.22);
    CGContextSetLineWidth(ctx, 1.0 / sc);
    CGContextStrokePath(ctx);
    hud_draw_line(ctx, l_f9, hx + 4.5, r1_base - 2.0, h_pt);
    hud_draw_line(ctx, l_hide, hx + w_f9_cap + 4.0, r1_base - 2.0, h_pt);

    // Row 2: CPU · RAM · HEAT dot + level.
    CGFloat x2 = pad_x;
    const CGFloat r2_base = 40.5;
    hud_draw_line(ctx, l_cpu_k, x2, r2_base, h_pt);
    x2 += hud_line_width(l_cpu_k) + 3.5;
    hud_draw_line(ctx, l_cpu_v, x2, r2_base, h_pt);
    x2 += hud_line_width(l_cpu_v);

    // Subtle separator dot.
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 0.28);
    CGContextFillEllipseInRect(ctx, CGRectMake(x2 + 6.0, h_pt - r2_base + 2.5, 2.0, 2.0));
    x2 += 14.0;

    hud_draw_line(ctx, l_ram_k, x2, r2_base, h_pt);
    x2 += hud_line_width(l_ram_k) + 3.5;
    hud_draw_line(ctx, l_ram_v, x2, r2_base, h_pt);
    x2 += hud_line_width(l_ram_v);

    if (l_heat_k) {
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 0.28);
        CGContextFillEllipseInRect(ctx, CGRectMake(x2 + 6.0, h_pt - r2_base + 2.5, 2.0, 2.0));
        x2 += 14.0;

        hud_draw_line(ctx, l_heat_k, x2, r2_base, h_pt);
        x2 += hud_line_width(l_heat_k) + 4.5;

        // Colored thermal dot (0 green, 1 yellow, 2 orange, 3-4 red).
        if (st->thermal_level <= 0) CGContextSetRGBFillColor(ctx, 0.30, 0.90, 0.52, 1.0);
        else if (st->thermal_level == 1) CGContextSetRGBFillColor(ctx, 1.00, 0.82, 0.24, 1.0);
        else if (st->thermal_level == 2) CGContextSetRGBFillColor(ctx, 1.00, 0.56, 0.20, 1.0);
        else CGContextSetRGBFillColor(ctx, 1.00, 0.34, 0.32, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(x2, h_pt - r2_base + 0.8, 5.5, 5.5));
        x2 += 5.5 + 3.5;
        hud_draw_line(ctx, l_heat_v, x2, r2_base, h_pt);
    }

    CGFloat rx_right = w_pt - pad_x;
    if (l_snap) {
        CGFloat sx = rx_right - w_snap_badge;
        CGRect sr = CGRectMake(sx, h_pt - 30.5 - 13.5, w_snap_badge, 13.5);
        hud_rounded_rect_path(ctx, sr, 3.5);
        CGContextSetRGBFillColor(ctx, 0.12, 0.72, 0.42, 0.24);
        CGContextFillPath(ctx);
        hud_rounded_rect_path(ctx, sr, 3.5);
        CGContextSetRGBStrokeColor(ctx, 0.28, 0.92, 0.58, 0.64);
        CGContextSetLineWidth(ctx, 1.0 / sc);
        CGContextStrokePath(ctx);
        hud_draw_line(ctx, l_snap, sx + 5.0, r2_base, h_pt);
        rx_right = sx - 5.0;
    }
    if (l_runtime) {
        CGFloat rx = rx_right - w_rt_badge;
        CGRect rr = CGRectMake(rx, h_pt - 30.5 - 13.5, w_rt_badge, 13.5);
        hud_rounded_rect_path(ctx, rr, 3.5);
        CGContextSetRGBFillColor(ctx, rt_fr, rt_fg, rt_fb, rt_fa);
        CGContextFillPath(ctx);
        hud_rounded_rect_path(ctx, rr, 3.5);
        CGContextSetRGBStrokeColor(ctx, rt_sr, rt_sg, rt_sb, rt_sa);
        CGContextSetLineWidth(ctx, 1.0 / sc);
        CGContextStrokePath(ctx);
        hud_draw_line(ctx, l_runtime, rx + 5.0, r2_base, h_pt);
        rx_right = rx - 5.0;
    }
    if (l_res) {
        CGFloat resx = rx_right - w_res_badge;
        CGRect resr = CGRectMake(resx, h_pt - 30.5 - 13.5, w_res_badge, 13.5);
        hud_rounded_rect_path(ctx, resr, 3.5);
        CGContextSetRGBFillColor(ctx, res_fr, res_fg, res_fb, res_fa);
        CGContextFillPath(ctx);
        hud_rounded_rect_path(ctx, resr, 3.5);
        CGContextSetRGBStrokeColor(ctx, res_sr, res_sg, res_sb, res_sa);
        CGContextSetLineWidth(ctx, 1.0 / sc);
        CGContextStrokePath(ctx);
        hud_draw_line(ctx, l_res, resx + 5.0, r2_base, h_pt);
        rx_right = resx - 5.0;
    }
    if (l_upscale) {
        CGFloat ux = rx_right - w_up_badge;
        CGRect ur = CGRectMake(ux, h_pt - 30.5 - 13.5, w_up_badge, 13.5);
        hud_rounded_rect_path(ctx, ur, 3.5);
        CGContextSetRGBFillColor(ctx, up_fr, up_fg, up_fb, up_fa);
        CGContextFillPath(ctx);
        hud_rounded_rect_path(ctx, ur, 3.5);
        CGContextSetRGBStrokeColor(ctx, up_sr, up_sg, up_sb, up_sa);
        CGContextSetLineWidth(ctx, 1.0 / sc);
        CGContextStrokePath(ctx);
        hud_draw_line(ctx, l_upscale, ux + 5.0, r2_base, h_pt);
        rx_right = ux - 5.0;
    }
    if (l_hdr) {
        CGFloat hx_b = rx_right - w_hdr_badge;
        CGRect hr = CGRectMake(hx_b, h_pt - 30.5 - 13.5, w_hdr_badge, 13.5);
        hud_rounded_rect_path(ctx, hr, 3.5);
        CGContextSetRGBFillColor(ctx, hdr_fr, hdr_fg, hdr_fb, hdr_fa);
        CGContextFillPath(ctx);
        hud_rounded_rect_path(ctx, hr, 3.5);
        CGContextSetRGBStrokeColor(ctx, hdr_sr, hdr_sg, hdr_sb, hdr_sa);
        CGContextSetLineWidth(ctx, 1.0 / sc);
        CGContextStrokePath(ctx);
        hud_draw_line(ctx, l_hdr, hx_b + 5.0, r2_base, h_pt);
    }

    // Optional pipeline compile status row + smooth rounded progress bar.
    if (st->compiling) {
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 0.11);
        CGContextFillRect(ctx, CGRectMake(pad_x, h_pt - 48.0, w_pt - pad_x * 2.0, 1.0 / sc));
        hud_draw_line(ctx, l_pipe_l, pad_x, 62.0, h_pt);
        CGFloat rw = hud_line_width(l_pipe_r);
        hud_draw_line(ctx, l_pipe_r, w_pt - pad_x - rw, 62.0, h_pt);

        CGFloat bar_w = w_pt - pad_x * 2.0;
        CGFloat bar_h = 3.5;
        CGRect track = CGRectMake(pad_x, h_pt - 68.0 - bar_h, bar_w, bar_h);
        hud_rounded_rect_path(ctx, track, bar_h * 0.5);
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 0.14);
        CGContextFillPath(ctx);

        CGFloat frac = (CGFloat)(st->bar_permille < 0 ? 0 : (st->bar_permille > 1000 ? 1000 : st->bar_permille)) / 1000.0;
        if (frac > 0.005) {
            CGFloat fw = fmax(bar_h, bar_w * frac);
            CGRect fill = CGRectMake(pad_x, h_pt - 68.0 - bar_h, fw, bar_h);
            hud_rounded_rect_path(ctx, fill, bar_h * 0.5);
            CGContextSetRGBFillColor(ctx, 1.0, 0.80, 0.30, 0.96);
            CGContextFillPath(ctx);
        }
    }

    CGContextRelease(ctx);
    if (l_fg_badge) CFRelease(l_fg_badge);
    if (l_fps) CFRelease(l_fps);
    if (l_fps_u) CFRelease(l_fps_u);
    if (l_ms) CFRelease(l_ms);
    if (l_ms_u) CFRelease(l_ms_u);
    if (l_real) CFRelease(l_real);
    if (l_fg_idle) CFRelease(l_fg_idle);
    if (l_f9) CFRelease(l_f9);
    if (l_hide) CFRelease(l_hide);
    if (l_cpu_k) CFRelease(l_cpu_k);
    if (l_cpu_v) CFRelease(l_cpu_v);
    if (l_ram_k) CFRelease(l_ram_k);
    if (l_ram_v) CFRelease(l_ram_v);
    if (l_heat_k) CFRelease(l_heat_k);
    if (l_heat_v) CFRelease(l_heat_v);
    if (l_upscale) CFRelease(l_upscale);
    if (l_res) CFRelease(l_res);
    if (l_runtime) CFRelease(l_runtime);
    if (l_hdr) CFRelease(l_hdr);
    if (l_snap) CFRelease(l_snap);
    if (l_pipe_l) CFRelease(l_pipe_l);
    if (l_pipe_r) CFRelease(l_pipe_r);

    *out_pixels = pixels;
    *out_w = w_px;
    *out_h = h_px;
    return 1;
}

static id<MTLTexture> hud_tex_ring[3];
static unsigned hud_tex_idx;
static struct hud_state hud_prev_state;
static int hud_prev_valid;

#define HAYT_HUD_SNAP_TOAST 1
static _Atomic u64 hud_snap_toast_until_ns;
static _Atomic int hud_snap_toast_frames;
static void hud_flash_snap_toast(int frames)
{
    int n = frames < 1 ? 1 : (frames > 16 ? 16 : frames);
    atomic_store_explicit(&hud_snap_toast_frames, n, memory_order_relaxed);
    atomic_store_explicit(&hud_snap_toast_until_ns, now_ns() + 2500000000ull, memory_order_relaxed);
}
static id<MTLTexture> fg_hud_tex;

// When frame generation presented each of its last made frames, and which engine produced it, for the counter.
// Written and read on the presenting thread (256 slots covers 4x at 120+ Hz without wrapping).
enum { FG_SHOWN_RING = 256 };
static u64 fg_shown_ts[FG_SHOWN_RING];
static uint8_t fg_shown_kind[FG_SHOWN_RING];
static _Atomic unsigned fg_shown_head;
static void fg_note_shown_kind(int kind)
{
    unsigned slot = atomic_fetch_add_explicit(&fg_shown_head, 1u, memory_order_relaxed) & (FG_SHOWN_RING - 1u);
    fg_shown_ts[slot] = now_ns();
    fg_shown_kind[slot] = (uint8_t)kind;
}
static void fg_note_shown(void)
{
    fg_note_shown_kind(HUD_FG_METALFX);
}

static _Atomic int hud_fg_rs_building;
static void hud_note_rs_building(int building)
{
    atomic_store_explicit(&hud_fg_rs_building, building ? 1 : 0, memory_order_relaxed);
}

static _Atomic int hud_fg_rs_mult;
static void hud_note_rs_multiplier(int mult)
{
    atomic_store_explicit(&hud_fg_rs_mult, mult, memory_order_relaxed);
}

enum hud_upscale_actual {
    HUD_UP_NONE = 0,
    HUD_UP_FSR4 = 1,
    HUD_UP_MFX_TEMPORAL = 2,
    HUD_UP_MFX_SPATIAL = 3,
    HUD_UP_BILINEAR = 4,
};
static _Atomic int hud_upscale_last;
static _Atomic u64 hud_upscale_last_ns;
static _Atomic u64 hud_upscale_dims;
static void hud_note_upscaler(int kind, uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h)
{
    if (in_w > 0 && in_h > 0 && out_w > 0 && out_h > 0
        && in_w <= 65535u && in_h <= 65535u && out_w <= 65535u && out_h <= 65535u) {
        u64 packed = ((u64)(in_w & 0xffffu) << 48)
                   | ((u64)(in_h & 0xffffu) << 32)
                   | ((u64)(out_w & 0xffffu) << 16)
                   | (u64)(out_h & 0xffffu);
        atomic_store_explicit(&hud_upscale_dims, packed, memory_order_relaxed);
    }
    atomic_store_explicit(&hud_upscale_last, kind, memory_order_relaxed);
    atomic_store_explicit(&hud_upscale_last_ns, now_ns(), memory_order_relaxed);
}

static const char *hud_fsr4_label(void)
{
    static dispatch_once_t once;
    static const char *label = "FSR4 LITE";
    dispatch_once(&once, ^{
        const char *m = getenv("HAYT_FSR4_MODE");
        if (!m || !*m || strcasecmp(m, "lite") == 0) label = "FSR4 LITE";
        else if (strcasecmp(m, "lite-rg") == 0) label = "FSR4 LITE-RG";
        else if (strcasecmp(m, "lite-pixfix") == 0) label = "FSR4 PIXFIX";
        else if (strcasecmp(m, "full") == 0) label = "FSR4 FULL";
        else if (strcasecmp(m, "full-rg") == 0) label = "FSR4 FULL-RG";
        else if (strcasecmp(m, "full-exact") == 0) label = "FSR4 EXACT";
        else if (strcasecmp(m, "full-lossy") == 0) label = "FSR4 LOSSY";
        else label = "FSR4";
    });
    return label;
}

static int hud_bridge_upscaler_configured(void)
{
    static dispatch_once_t once;
    static int configured;
    dispatch_once(&once, ^{
        const char *e = getenv("HAYT_FIDELITYFX_METALFX");
        if (!e) return;
        while (*e == ' ' || *e == '\t' || *e == '\r' || *e == '\n') e++;
        size_t len = strlen(e);
        while (len > 0 && (e[len - 1] == ' ' || e[len - 1] == '\t' || e[len - 1] == '\r' || e[len - 1] == '\n')) len--;
        configured = (len == 8 && strncmp(e, "temporal", 8) == 0)
                  || (len == 7 && strncmp(e, "spatial", 7) == 0)
                  || (len == 8 && strncmp(e, "bilinear", 8) == 0)
                  || (len == 1 && e[0] == '1');
    });
    return configured;
}

static void hud_set_upscaler_state(struct hud_state *st, int kind, int idle)
{
    switch (kind) {
    case HUD_UP_FSR4:
        snprintf(st->upscale_str, sizeof(st->upscale_str), "%s", hud_fsr4_label());
        st->upscale_style = HUD_UPSCALE_STYLE_FSR4;
        break;
    case HUD_UP_MFX_TEMPORAL:
        snprintf(st->upscale_str, sizeof(st->upscale_str), "MFX TEMP");
        st->upscale_style = HUD_UPSCALE_STYLE_MFX;
        break;
    case HUD_UP_MFX_SPATIAL:
        snprintf(st->upscale_str, sizeof(st->upscale_str), "MFX SPATIAL");
        st->upscale_style = HUD_UPSCALE_STYLE_MFX;
        break;
    case HUD_UP_BILINEAR:
        snprintf(st->upscale_str, sizeof(st->upscale_str), "BILINEAR");
        st->upscale_style = HUD_UPSCALE_STYLE_NEUTRAL;
        break;
    default:
        st->upscale_str[0] = '\0';
        st->upscale_style = HUD_UPSCALE_STYLE_NONE;
        break;
    }
    st->upscale_idle = idle ? 1 : 0;
}

static void hud_fill_upscaler(
    struct hud_state *st, u64 now, int present_scaled,
    uint32_t plane_w, uint32_t plane_h, uint32_t disp_w, uint32_t disp_h)
{
    int last_up = atomic_load_explicit(&hud_upscale_last, memory_order_relaxed);
    u64 last_ns = atomic_load_explicit(&hud_upscale_last_ns, memory_order_relaxed);
    u64 packed = atomic_load_explicit(&hud_upscale_dims, memory_order_relaxed);
    uint32_t up_in_w = (uint32_t)((packed >> 48) & 0xffffu);
    uint32_t up_in_h = (uint32_t)((packed >> 32) & 0xffffu);
    uint32_t up_out_w = (uint32_t)((packed >> 16) & 0xffffu);
    uint32_t up_out_h = (uint32_t)(packed & 0xffffu);
    int recent = (last_up != HUD_UP_NONE && last_ns != 0 && now >= last_ns && (now - last_ns) <= 1500000000ull);
    if (recent) {
        hud_set_upscaler_state(st, last_up, 0);
        uint32_t in_w = up_in_w ? up_in_w : plane_w;
        uint32_t in_h = up_in_h ? up_in_h : plane_h;
        uint32_t out_w = (present_scaled && disp_w && disp_h) ? disp_w : (up_out_w ? up_out_w : disp_w);
        uint32_t out_h = (present_scaled && disp_w && disp_h) ? disp_h : (up_out_h ? up_out_h : disp_h);
        hud_format_resolution(st->res_str, sizeof(st->res_str), in_w, in_h, out_w, out_h);
    } else if (present_scaled) {
        hud_set_upscaler_state(st, HUD_UP_MFX_SPATIAL, 0);
        hud_format_resolution(st->res_str, sizeof(st->res_str), plane_w, plane_h, disp_w, disp_h);
    } else if (last_up != HUD_UP_NONE) {
        hud_set_upscaler_state(st, last_up, 1);
        uint32_t in_w = up_in_w ? up_in_w : plane_w;
        uint32_t in_h = up_in_h ? up_in_h : plane_h;
        uint32_t out_w = up_in_w ? up_out_w : disp_w;
        uint32_t out_h = up_in_w ? up_out_h : disp_h;
        hud_format_resolution(st->res_str, sizeof(st->res_str), in_w, in_h, out_w, out_h);
    } else {
        if (!hud_bridge_upscaler_configured()) {
            snprintf(st->upscale_str, sizeof(st->upscale_str), "GAME");
            st->upscale_style = HUD_UPSCALE_STYLE_NEUTRAL;
            st->upscale_idle = 0;
        }
        hud_format_resolution(st->res_str, sizeof(st->res_str), plane_w, plane_h, disp_w, disp_h);
    }
}

static const char *hud_runtime_label(void)
{
    return hud_runtime_badge_for_env(
        g_mast_host != 0,
        hayt_env_is_1("HAYT_MAST") ? "1" : NULL,
        getenv("HAYT_ARM64_TRANSLATOR"),
        getenv("WINEPREFIX"));
}

static float hud_compute_scale(float target_w)
{
    static float user_mult = -1.0f;
    if (user_mult < 0.0f) {
        const char *e = getenv("HAYT_METAL_HUD_SCALE");
        int v = e ? atoi(e) : 0;
        if (v >= 1 && v <= 6) user_mult = 0.5f + 0.25f * (float)v;
        else user_mult = 1.0f;
    }
    const CGSize window = hud_window_points; // one copy: the main thread writes it
    float backing = window.width > 0.0f ? (target_w / window.width) : 2.0f;
    float sc = backing * user_mult;
    if (sc < 1.0f) sc = 1.0f;
    if (sc > 3.0f) sc = 3.0f;
    return sc;
}

// Compute HUD metrics, re-rasterizing only when displayed values or scale change (max 5 Hz).
// Returns the ready-to-bind 1:1 Retina texture and populates `hud` with exact pixel coordinates.
static id<MTLTexture> update_fps_hud(
    struct fps_hud_uniform *hud, int fg_armed_kind, int present_scaled, int hdr_pq,
    uint32_t plane_w, uint32_t plane_h, uint32_t disp_w, uint32_t disp_h,
    float target_w, float view_w, float view_h)
{
    static u64 ts[64];
    static int head = 0, count = 0;
    static double disp_fps = -1.0, disp_shown = -1.0;
    static int disp_fg_kind = HUD_FG_NONE;
    static u64 last_update = 0;
    static double disp_cpu = -1.0, disp_ram_gb = -1.0;
    static int disp_thermal = -1;
    static u64 last_sys_update = 0;
    static int have_cpu = 0;
    static u64 prev_active = 0, prev_total = 0;

    u64 now = now_ns();
    ts[head] = now;
    head = (head + 1) & 63;
    if (count < 64) count++;

    if (count >= 2 && (last_update == 0 || now - last_update >= 200000000ull)) {
        int n = 1;
        u64 oldest = now;
        for (int i = 1; i < count; i++) {
            u64 t = ts[(head - 1 - i) & 63];
            if (now - t > 500000000ull && n >= 2) break;
            oldest = t;
            n++;
        }
        if (n >= 2 && now > oldest) {
            double dt = (double)(now - oldest) * 1e-9;
            disp_fps = (double)(n - 1) / dt;
            int made = 0;
            u64 newest_fg_ts = 0;
            int newest_fg_kind = HUD_FG_NONE;
            for (int i = 0; i < FG_SHOWN_RING; i++) {
                if (fg_shown_ts[i] > oldest && fg_shown_ts[i] <= now) {
                    made++;
                    if (fg_shown_ts[i] >= newest_fg_ts) {
                        newest_fg_ts = fg_shown_ts[i];
                        newest_fg_kind = (int)fg_shown_kind[i];
                    }
                }
            }
            disp_shown = made ? (double)(n - 1 + made) / dt : -1.0;
            disp_fg_kind = made ? newest_fg_kind : HUD_FG_NONE;
            last_update = now;
        }
    }

    if (last_sys_update == 0 || now - last_sys_update >= 500000000ull) {
        last_sys_update = now;
        host_cpu_load_info_data_t cpu;
        mach_msg_type_number_t ccnt = HOST_CPU_LOAD_INFO_COUNT;
        if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&cpu, &ccnt) == KERN_SUCCESS) {
            u64 active = (u64)cpu.cpu_ticks[CPU_STATE_USER]
                       + (u64)cpu.cpu_ticks[CPU_STATE_SYSTEM]
                       + (u64)cpu.cpu_ticks[CPU_STATE_NICE];
            u64 total = active + (u64)cpu.cpu_ticks[CPU_STATE_IDLE];
            if (have_cpu && total > prev_total) {
                double pct = 100.0 * (double)(active - prev_active) / (double)(total - prev_total);
                if (pct < 0.0) pct = 0.0;
                if (pct > 100.0) pct = 100.0;
                disp_cpu = pct;
            }
            prev_active = active;
            prev_total = total;
            have_cpu = 1;
        }
        task_vm_info_data_t vm;
        mach_msg_type_number_t vcnt = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vcnt) == KERN_SUCCESS) {
            u64 bytes = vm.phys_footprint ? (u64)vm.phys_footprint : (u64)vm.resident_size;
            disp_ram_gb = (double)bytes / 1073741824.0;
        }
        int thermal = hud_read_thermal_level();
        if (thermal >= 0 && thermal != disp_thermal) {
            fprintf(stderr, "hayt_metal: thermal pressure level %d (%s)\n", thermal, hud_thermal_name(thermal));
        }
        disp_thermal = thermal;
    }

    static u64 sess_start = 0, sess_done0 = 0, empty_since = 0, last_busy = 0;
    static u64 rate_t[48], rate_d[48];
    static int rate_head = 0, rate_n = 0;
    static u64 rate_last = 0;
    u64 pipes_left = atomic_load_explicit(&hud_pipes_left, memory_order_relaxed);
    u64 pipes_done = atomic_load_explicit(&hud_pipes_done, memory_order_relaxed);
    if (pipes_left > 0) last_busy = now;
    int compiling = pipes_left > 0 || (last_busy > 0 && now - last_busy < 750000000ull);
    if (compiling) {
        empty_since = 0;
        if (sess_start == 0) { sess_start = now; sess_done0 = pipes_done; rate_n = 0; }
    } else if (sess_start != 0) {
        if (empty_since == 0) empty_since = now;
        else if (now - empty_since > 3000000000ull) sess_start = 0;
    }
    if (sess_start != 0 && (rate_last == 0 || now - rate_last >= 500000000ull)) {
        rate_last = now;
        rate_t[rate_head] = now; rate_d[rate_head] = pipes_done;
        rate_head = (rate_head + 1) % 48;
        if (rate_n < 48) rate_n++;
    }

    struct hud_state st;
    memset(&st, 0, sizeof(st));
    float sc = hud_compute_scale(target_w);
    st.scale_half = (int)lrintf(sc * 2.0f);
    if (st.scale_half < 2) st.scale_half = 2;
    st.fg_armed = fg_armed_kind != HUD_FG_NONE ? 1 : 0;
    st.fg_rs_mult = atomic_load_explicit(&hud_fg_rs_mult, memory_order_relaxed);
    st.hdr_state = hdr_on() ? (hdr_pq ? 2 : 1) : 0;
    st.thermal_level = disp_thermal;
    snprintf(st.runtime_str, sizeof(st.runtime_str), "%s", hud_runtime_label());
    u64 snap_until = atomic_load_explicit(&hud_snap_toast_until_ns, memory_order_relaxed);
    if (snap_until > now) {
        int nf = atomic_load_explicit(&hud_snap_toast_frames, memory_order_relaxed);
        if (nf < 1) nf = 1;
        snprintf(st.snap_badge_str, sizeof(st.snap_badge_str), "SNAP SAVED (%df)", nf);
    } else if (atomic_load_explicit(&sip_percent, memory_order_relaxed) >= 0) { // switch-in-play.h
        snprintf(st.snap_badge_str, sizeof(st.snap_badge_str), "TEST %d %%", atomic_load_explicit(&sip_percent, memory_order_relaxed));
    }
    hud_fill_upscaler(&st, now, present_scaled, plane_w, plane_h, disp_w, disp_h);

    hud_format_primary_metrics(
        st.fps_str, sizeof(st.fps_str),
        st.ms_str, sizeof(st.ms_str),
        st.real_fps_str, sizeof(st.real_fps_str),
        disp_fps, disp_shown);
    if (disp_fps >= 0.0) {
        if (disp_shown >= 0.0) {
            st.fg_active = 1;
            st.fg_kind = disp_fg_kind ? disp_fg_kind : (fg_armed_kind ? fg_armed_kind : HUD_FG_METALFX);
        } else {
            st.fg_kind = fg_armed_kind;
            st.fg_building = (fg_armed_kind == HUD_FG_REDSTONE)
                && atomic_load_explicit(&hud_fg_rs_building, memory_order_relaxed);
        }
        st.fps_tier = (disp_fps >= 28.0) ? 0 : (disp_fps >= 20.0 ? 1 : 2);
    } else {
        st.fg_kind = fg_armed_kind;
        st.fg_building = (fg_armed_kind == HUD_FG_REDSTONE)
            && atomic_load_explicit(&hud_fg_rs_building, memory_order_relaxed);
        st.fps_tier = 0;
    }
    if (disp_cpu >= 0.0) snprintf(st.cpu_str, sizeof(st.cpu_str), "%.0f%%", disp_cpu);
    else snprintf(st.cpu_str, sizeof(st.cpu_str), "--%%");
    if (disp_ram_gb >= 0.0) snprintf(st.ram_str, sizeof(st.ram_str), "%.1f GB", disp_ram_gb > 99.9 ? 99.9 : disp_ram_gb);
    else snprintf(st.ram_str, sizeof(st.ram_str), "--.- GB");

    if (compiling && sess_start != 0) {
        st.compiling = 1;
        u64 done_s = pipes_done > sess_done0 ? pipes_done - sess_done0 : 0;
        double rate = 0.0;
        if (rate_n >= 4) {
            int newest = (rate_head + 47) % 48, oldest = (rate_head + 48 - rate_n) % 48;
            double dt = (double)(rate_t[newest] - rate_t[oldest]) * 1e-9;
            if (dt > 0.5 && rate_d[newest] >= rate_d[oldest]) rate = (double)(rate_d[newest] - rate_d[oldest]) / dt;
        }
        hud_format_compiling_row(
            st.pipe_left_str, sizeof(st.pipe_left_str),
            st.pipe_right_str, sizeof(st.pipe_right_str),
            pipes_left, rate);
        u64 all = done_s + pipes_left;
        double frac = all ? ((double)done_s / (double)all) : 1.0;
        st.bar_permille = (int)lrint(frac * 1000.0);
    }

    id<MTLTexture> tex = hud_tex_ring[hud_tex_idx % 3u];
    if (!hud_prev_valid || !tex || memcmp(&st, &hud_prev_state, sizeof(st)) != 0) {
        uint8_t *pixels = NULL;
        uint32_t w_px = 0, h_px = 0;
        if (hud_rasterize_bgra(&st, &pixels, &w_px, &h_px) && pixels && w_px > 0 && h_px > 0) {
            unsigned slot = (hud_tex_idx + 1u) % 3u;
            id<MTLTexture> dst = hud_tex_ring[slot];
            if (!dst || dst.width != w_px || dst.height != h_px) {
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                              width:w_px height:h_px mipmapped:NO];
                td.usage = MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModeShared;
                dst = [device newTextureWithDescriptor:td];
                if (dst) {
                    make_resident(dst);
                    hud_tex_ring[slot] = dst;
                }
            }
            if (dst) {
                [dst replaceRegion:MTLRegionMake2D(0, 0, w_px, h_px) mipmapLevel:0 withBytes:pixels bytesPerRow:(NSUInteger)w_px * 4u];
                hud_tex_idx = slot;
                hud_prev_state = st;
                hud_prev_valid = 1;
                tex = dst;
            }
            free(pixels);
        }
    }

    memset(hud, 0, sizeof(*hud));
    if (tex) {
        float margin = floorf(12.0f * ((float)st.scale_half * 0.5f));
        hud->rect[0] = margin;
        hud->rect[1] = margin;
        hud->rect[2] = (float)tex.width;
        hud->rect[3] = (float)tex.height;
        hud->inv_target[0] = view_w > 0.0f ? 1.0f / view_w : 0.0f;
        hud->inv_target[1] = view_h > 0.0f ? 1.0f / view_h : 0.0f;
    }
    return tex;
}

static void fit_fps_hud_rect(struct fps_hud_uniform *hud, id<MTLTexture> tex, float target_w, float view_w, float view_h)
{
    if (!tex) return;
    float sc = hud_compute_scale(target_w);
    float margin = floorf(12.0f * sc);
    hud->rect[0] = margin;
    hud->rect[1] = margin;
    hud->rect[2] = (float)tex.width;
    hud->rect[3] = (float)tex.height;
    hud->inv_target[0] = view_w > 0.0f ? 1.0f / view_w : 0.0f;
    hud->inv_target[1] = view_h > 0.0f ? 1.0f / view_h : 0.0f;
}

// `HAYT_HDR` (hdr.h): with HDR10 output the present pipelines are BGR10A2, and present_fragment and
// present_linear_fragment come twice: converting an SDR picture to PQ, or showing the title's HDR10 plane as it is.
// hdr_pick_present puts the pair for this present's picture in present_pipeline and present_linear_pipeline.
static id<MTLRenderPipelineState> hdr_present_sdr[2], hdr_present_pq[2];
static id<MTLRenderPipelineState> hdr_pick_present(int pq)
{
    if (hdr_present_pq[0]) {
        present_pipeline = pq ? hdr_present_pq[0] : hdr_present_sdr[0];
        present_linear_pipeline = pq ? hdr_present_pq[1] : hdr_present_sdr[1];
    }
    return present_pipeline;
}

// `pq`: the picture is the title's HDR10 plane (present_args.pq); nothing changes for SDR output.
static id<MTLRenderPipelineState> make_present_pipeline(int pq)
{
    if (present_pipeline) return hdr_pick_present(pq);
    NSError *e = nil;
    int hdr = hdr_on();
    id<MTLLibrary> library = hdr ? hdr_library(PRESENT_SOURCE, 1, &e)
                                 : [device newLibraryWithSource:PRESENT_SOURCE options:nil error:&e];
    if (!library) {
        fprintf(stderr, "hayt_metal: present shader failed: %s\n", e.localizedDescription.UTF8String ?: "?");
        return nil;
    }
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [library newFunctionWithName:@"present_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"present_fragment"];
    d.colorAttachments[0].pixelFormat = hdr_present_format();
    present_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    d.fragmentFunction = [library newFunctionWithName:@"present_linear_fragment"];
    present_linear_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    if (hdr) {
        // The same two compiled without the conversion, for the HDR10 plane; the vertex program is the same.
        hdr_present_sdr[0] = present_pipeline;
        hdr_present_sdr[1] = present_linear_pipeline;
        id<MTLLibrary> as_is = hdr_library(PRESENT_SOURCE, 0, &e);
        d.fragmentFunction = [as_is newFunctionWithName:@"present_fragment"];
        hdr_present_pq[0] = d.fragmentFunction ? [device newRenderPipelineStateWithDescriptor:d error:&e] : nil;
        d.fragmentFunction = [as_is newFunctionWithName:@"present_linear_fragment"];
        hdr_present_pq[1] = d.fragmentFunction ? [device newRenderPipelineStateWithDescriptor:d error:&e] : nil;
        if (!present_pipeline || !present_linear_pipeline || !hdr_present_pq[0] || !hdr_present_pq[1]) {
            fprintf(stderr, "hayt_metal: HAYT_HDR: HDR10 present pipelines failed: %s\n", e.localizedDescription.UTF8String ?: "?");
            hdr_present_pq[0] = nil;
        }
    }
    // Reject inconsistent intermediate colors in the existing presentation
    // pass, before drawing the HUD. Only the guard reads both rendered frames.
    // Their thresholds are for SDR colours; frames made by interpolation are shown unguarded with HDR10 output.
    if (hayt_env_is_1("HAYT_METALFX_FG_GUARD") && hdr)
        fprintf(stderr, "hayt_metal: HAYT_HDR: FG colour and motion edge guards are off with HDR10 output\n");
    else if (hayt_env_is_1("HAYT_METALFX_FG_GUARD")) {
        d.fragmentFunction = [library newFunctionWithName:@"fg_guard_fragment"];
        fg_guard_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
        d.fragmentFunction = [library newFunctionWithName:@"fg_guard_split_fragment"];
        fg_guard_split_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
        if (hayt_env_is_1("HAYT_METALFX_FG_EDGE")) {
            d.fragmentFunction = [library newFunctionWithName:@"fg_edge_fragment"];
            fg_edge_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
            d.fragmentFunction = [library newFunctionWithName:@"fg_edge_split_fragment"];
            fg_edge_split_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
            fprintf(stderr, "hayt_metal: FG motion edge guard %s\n",
                    fg_edge_pipeline ? "enabled" : (e.localizedDescription.UTF8String ?: "unavailable"));
        }
        fprintf(stderr, "hayt_metal: FG color guard %s\n",
                fg_guard_pipeline ? "enabled" : (e.localizedDescription.UTF8String ?: "unavailable"));
    }
    // The overlay plane over it: lerp by the overlay's alpha (composite.rs).
    d.fragmentFunction = [library newFunctionWithName:@"overlay_fragment"];
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOne;
    overlay_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // Live FPS HUD overlay (drawn on top of game & UI overlay).
    d.vertexFunction = [library newFunctionWithName:@"fps_hud_vertex"];
    d.fragmentFunction = [library newFunctionWithName:@"fps_hud_fragment"];
    fps_hud_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    // The layer's own panels (entry 18): the counter's rectangle, a texture's texels in it.
    d.fragmentFunction = [library newFunctionWithName:@"panel_fragment"];
    d.colorAttachments[0].blendingEnabled = NO;
    panel_pipeline = [device newRenderPipelineStateWithDescriptor:d error:&e];
    return hdr_pick_present(pq);
}
